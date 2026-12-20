//! Process-global, per-VSCore refcounted Vulkan context (`VkCtx`).
//!
//! Design invariants:
//! - VapourSynth has no per-core plugin storage or core-destruction callback, so `VkCtx` lives in
//!   a mutex-guarded global map keyed by `*vs.Core`, refcounted by filter instances (`acquire`/`release`).
//! - Never owns a `VSGPUExecPool`: each filter instance owns its own exec pool.
//! - Uses `vulkan-zig` dynamically loaded via `VSVulkanCoreHandles.getInstanceProcAddr` and
//!   `vkGetDeviceProcAddr` (zero static `libvulkan` dependency).

const std = @import("std");
const vk = @import("vulkan");
const vapoursynth = @import("vapoursynth");
const vs = vapoursynth.vapoursynth4;
const vsvk = vapoursynth.vsvulkan4;

const allocator = std.heap.c_allocator;
pub const threaded_io: std.Io = std.Io.Threaded.global_single_threaded.io();

pub fn isGpuApiSupported(api_ver: c_int) bool {
    return api_ver == vs.makeVersion(4, 3);
}

threadlocal var last_vk_err: [256]u8 = @splat(0);

pub fn clearLastError() void {
    last_vk_err[0] = 0;
}

pub fn setLastError(msg: []const u8) void {
    const n = @min(msg.len, last_vk_err.len - 1);
    @memcpy(last_vk_err[0..n], msg[0..n]);
    last_vk_err[n] = 0;
}

pub fn lastError() []const u8 {
    return std.mem.sliceTo(&last_vk_err, 0);
}

/// Formats a message and delivers it through VapourSynth's logging framework (`vsapi.logMessage`).
/// Caller must NOT hold any plugin mutex (e.g. `registry_lock`) or Vulkan queue lock, because
/// Python log handlers acquire the GIL.
pub fn logMessage(
    vsapi: *const vs.API,
    core: *vs.Core,
    level: vs.MessageType,
    comptime fmt: []const u8,
    args: anytype,
) void {
    var buf: [512]u8 = undefined;
    const msg = std.fmt.bufPrintSentinel(&buf, fmt, args, 0) catch blk: {
        var w: std.Io.Writer = .fixed(buf[0 .. buf.len - 1]);
        w.print(fmt, args) catch {};
        buf[w.end] = 0;
        break :blk buf[0..w.end :0];
    };
    vsapi.logMessage.?(level, msg.ptr, core);
}

pub const DeviceCaps = struct {
    vendor_id: u32 = 0,
    device_id: u32 = 0,
    max_wg_invocations: u32 = 256,
    max_compute_work_group_count: [3]u32 = .{ 65535, 65535, 65535 },
    max_shared_mem: u32 = 16384,
    max_push_constants: u32 = 128,
    subgroup_size: u32 = 32,
    min_subgroup_size: u32 = 32,
    max_subgroup_size: u32 = 32,
    max_compute_workgroup_subgroups: u32 = 0,
    subgroup_size_control_compute: bool = false,
    timestamp_period: f32 = 0.0,
    timestamp_valid_bits: u32 = 0,
    shader_int64: bool = false,
    shader_float16: bool = false,
    shader_float64: bool = false,
    has_exec_props: bool = false,
    unified_memory: bool = false,
    /// Hardware shader core count (NVIDIA SMs via `VK_NV_shader_sm_builtins`, AMD CUs via
    /// `VK_AMD_shader_core_properties[2]`), or `0` when the driver does not report it.
    compute_units: u32 = 0,
    /// Resident warps/wavefronts per compute unit, or `0` when unknown.
    warps_per_cu: u32 = 0,

    /// NVIDIA Turing (RTX 20 / GTX 16): the only recent NVIDIA generation with 32 resident warps
    /// per SM (Volta/Pascal 64, Ampere GA10x/Ada/consumer Blackwell 48). Verified on the RTX 2060
    /// and 2080 Ti; needs `VK_NV_shader_sm_builtins` (`warps_per_cu == 0` otherwise).
    pub fn isNvTuring(self: DeviceCaps) bool {
        return self.vendor_id == 0x10de and self.warps_per_cu == 32;
    }

    /// NVIDIA consumer Blackwell (GB202..GB207, RTX 50): PCI device ids 0x2B00..0x2FFF. Data-center
    /// GB100 (0x29xx) is excluded. Verified ids: 0x2B85 (RTX 5090), 0x2D05 (RTX 5060).
    pub fn isNvBlackwell(self: DeviceCaps) bool {
        return self.vendor_id == 0x10de and self.device_id >= 0x2B00 and self.device_id <= 0x2FFF;
    }
};

pub const VkCtx = struct {
    core: *vs.Core,
    vsapi: *const vs.API,
    vkapi: *const vsvk.API,
    handles: vsvk.CoreHandles,
    refcount: usize = 0,

    vki: *vk.InstanceWrapper,
    inst: vk.InstanceProxy,
    vkd: *vk.DeviceWrapper,
    dev: vk.DeviceProxy,
    pdev: vk.PhysicalDevice,

    caps: DeviceCaps = .{},
    pipeline_cache: vk.PipelineCache = .null,
    amd_wave32: bool = false,

    pub fn logCore(self: *const VkCtx, level: vs.MessageType, comptime fmt: []const u8, args: anytype) void {
        logMessage(self.vsapi, self.core, level, fmt, args);
    }

    fn create(core: *vs.Core, vsapi: *const vs.API, vkapi: *const vsvk.API, err_out: *[256]u8) !*VkCtx {
        var handles: vsvk.CoreHandles = .{};
        var errbuf: [256]u8 = @splat(0);
        if (vkapi.getVulkanHandles.?(core, &handles, &errbuf, errbuf.len) != 0) {
            const msg = std.mem.sliceTo(&errbuf, 0);
            if (msg.len > 0) {
                _ = std.fmt.bufPrintSentinel(err_out, "vszip: getVulkanHandles failed: {s}", .{msg}, 0) catch {};
            }
            return error.VulkanHandlesFailed;
        }
        if (handles.instance == null or handles.physicalDevice == null or handles.device == null or handles.getInstanceProcAddr == null) {
            return error.VulkanHandlesFailed;
        }

        const vk_inst: vk.Instance = @ptrCast(handles.instance.?);
        const vk_pdev: vk.PhysicalDevice = @ptrCast(handles.physicalDevice.?);
        const vk_dev: vk.Device = @ptrCast(handles.device.?);
        const get_inst_proc: vk.PfnGetInstanceProcAddr = @ptrCast(handles.getInstanceProcAddr.?);

        const vki = try allocator.create(vk.InstanceWrapper);
        errdefer allocator.destroy(vki);
        vki.* = vk.InstanceWrapper.load(vk_inst, get_inst_proc);
        const inst = vk.InstanceProxy.init(vk_inst, vki);

        const get_dev_proc = vki.dispatch.vkGetDeviceProcAddr orelse return error.VulkanHandlesFailed;
        const vkd = try allocator.create(vk.DeviceWrapper);
        errdefer allocator.destroy(vkd);
        vkd.* = vk.DeviceWrapper.load(vk_dev, get_dev_proc);
        const dev = vk.DeviceProxy.init(vk_dev, vkd);

        // Query authoritative physical device features & properties (`VSVulkan4.h:338-341`).
        var f12: vk.PhysicalDeviceVulkan12Features = .{};
        var f13: vk.PhysicalDeviceVulkan13Features = .{ .p_next = &f12 };
        var f2: vk.PhysicalDeviceFeatures2 = .{ .p_next = &f13, .features = .{} };
        inst.getPhysicalDeviceFeatures2(vk_pdev, &f2);

        // Enumerate supported physical-device extensions before querying optional vendor property structs.
        var has_exec_props = false;
        var has_nv_sm = false;
        var has_amd_cu = false;
        var has_amd_cu2 = false;
        var ext_count: u32 = 0;
        if (inst.enumerateDeviceExtensionProperties(vk_pdev, null, &ext_count, null)) |_| {
            if (ext_count > 0) {
                if (allocator.alloc(vk.ExtensionProperties, ext_count)) |exts| {
                    defer allocator.free(exts);
                    if (inst.enumerateDeviceExtensionProperties(vk_pdev, null, &ext_count, exts.ptr)) |_| {
                        for (exts[0..ext_count]) |e| {
                            const name = std.mem.sliceTo(&e.extension_name, 0);
                            if (std.mem.eql(u8, name, "VK_KHR_pipeline_executable_properties")) {
                                has_exec_props = (vkd.dispatch.vkGetPipelineExecutablePropertiesKHR != null and
                                    vkd.dispatch.vkGetPipelineExecutableStatisticsKHR != null);
                            } else if (std.mem.eql(u8, name, "VK_NV_shader_sm_builtins")) {
                                has_nv_sm = true;
                            } else if (std.mem.eql(u8, name, "VK_AMD_shader_core_properties")) {
                                has_amd_cu = true;
                            } else if (std.mem.eql(u8, name, "VK_AMD_shader_core_properties2")) {
                                has_amd_cu2 = true;
                            }
                        }
                    } else |_| {}
                } else |_| {}
            }
        } else |_| {}

        var subgroup_props: vk.PhysicalDeviceSubgroupProperties = .{
            .subgroup_size = 32,
            .supported_stages = .{},
            .supported_operations = .{},
            .quad_operations_in_all_stages = .false,
        };
        var subgroup_size_props: vk.PhysicalDeviceSubgroupSizeControlProperties = .{
            .p_next = &subgroup_props,
            .min_subgroup_size = 32,
            .max_subgroup_size = 32,
            .max_compute_workgroup_subgroups = 0,
            .required_subgroup_size_stages = .{},
        };
        var nv_sm_props: vk.PhysicalDeviceShaderSMBuiltinsPropertiesNV = .{
            .shader_sm_count = 0,
            .shader_warps_per_sm = 0,
        };
        var amd_cu_props: vk.PhysicalDeviceShaderCorePropertiesAMD = std.mem.zeroes(vk.PhysicalDeviceShaderCorePropertiesAMD);
        amd_cu_props.s_type = .physical_device_shader_core_properties_amd;
        var amd_cu2_props: vk.PhysicalDeviceShaderCoreProperties2AMD = .{
            .shader_core_features = .{},
            .active_compute_unit_count = 0,
        };
        var p_next: ?*anyopaque = &subgroup_size_props;
        if (has_nv_sm) {
            nv_sm_props.p_next = p_next;
            p_next = &nv_sm_props;
        }
        if (has_amd_cu) {
            amd_cu_props.p_next = p_next;
            p_next = &amd_cu_props;
        }
        if (has_amd_cu2) {
            amd_cu2_props.p_next = p_next;
            p_next = &amd_cu2_props;
        }
        var props2: vk.PhysicalDeviceProperties2 = .{
            .p_next = p_next,
            .properties = undefined,
        };
        inst.getPhysicalDeviceProperties2(vk_pdev, &props2);

        var compute_units: u32 = 0;
        var warps_per_cu: u32 = 0;
        if (has_nv_sm and nv_sm_props.shader_sm_count > 0) {
            compute_units = nv_sm_props.shader_sm_count;
            warps_per_cu = nv_sm_props.shader_warps_per_sm;
        } else if (has_amd_cu2 and amd_cu2_props.active_compute_unit_count > 0) {
            compute_units = amd_cu2_props.active_compute_unit_count;
            if (has_amd_cu) {
                warps_per_cu = amd_cu_props.simd_per_compute_unit *| amd_cu_props.wavefronts_per_simd;
            }
        } else if (has_amd_cu) {
            compute_units = amd_cu_props.shader_engine_count *|
                amd_cu_props.shader_arrays_per_engine_count *|
                amd_cu_props.compute_units_per_shader_array;
            warps_per_cu = amd_cu_props.simd_per_compute_unit *| amd_cu_props.wavefronts_per_simd;
        }

        // Query compute queue family timestampValidBits.
        var qf_count: u32 = 0;
        inst.getPhysicalDeviceQueueFamilyProperties2(vk_pdev, &qf_count, null);
        var ts_bits: u32 = 0;
        if (qf_count > 0 and handles.computeQueueFamily < qf_count) {
            const qf_props = try allocator.alloc(vk.QueueFamilyProperties2, qf_count);
            defer allocator.free(qf_props);
            for (qf_props) |*q| q.* = .{ .queue_family_properties = undefined };
            inst.getPhysicalDeviceQueueFamilyProperties2(vk_pdev, &qf_count, qf_props.ptr);
            ts_bits = qf_props[handles.computeQueueFamily].queue_family_properties.timestamp_valid_bits;
        }

        var core_info: vsvk.CoreInfo = .{};
        _ = vkapi.getVulkanCoreInfo.?(core, &core_info, &errbuf, errbuf.len);

        const caps: DeviceCaps = .{
            .vendor_id = props2.properties.vendor_id,
            .device_id = props2.properties.device_id,
            .max_wg_invocations = props2.properties.limits.max_compute_work_group_invocations,
            .max_compute_work_group_count = props2.properties.limits.max_compute_work_group_count,
            .max_shared_mem = props2.properties.limits.max_compute_shared_memory_size,
            .max_push_constants = props2.properties.limits.max_push_constants_size,
            .subgroup_size = subgroup_props.subgroup_size,
            .min_subgroup_size = subgroup_size_props.min_subgroup_size,
            .max_subgroup_size = subgroup_size_props.max_subgroup_size,
            .max_compute_workgroup_subgroups = subgroup_size_props.max_compute_workgroup_subgroups,
            .subgroup_size_control_compute = f13.subgroup_size_control == .true and
                subgroup_size_props.required_subgroup_size_stages.compute,
            .timestamp_period = props2.properties.limits.timestamp_period,
            .timestamp_valid_bits = ts_bits,
            .shader_int64 = f2.features.shader_int_64 == .true,
            .shader_float16 = f12.shader_float_16 == .true,
            .shader_float64 = f2.features.shader_float_64 == .true,
            .has_exec_props = has_exec_props,
            .unified_memory = core_info.unifiedMemory != 0,
            .compute_units = compute_units,
            .warps_per_cu = warps_per_cu,
        };

        if (!caps.shader_int64) {
            _ = std.fmt.bufPrintSentinel(
                err_out,
                "vszip: Vulkan device lacks optional shaderInt64 required for PhysicalStorageBuffer64 kernels",
                .{},
                0,
            ) catch {};
            return error.UnsupportedShaderInt64;
        }

        const cache = try dev.createPipelineCache(&.{}, null);
        errdefer dev.destroyPipelineCache(cache, null);

        const amd_wave32_capable = caps.subgroup_size_control_compute and
            caps.min_subgroup_size <= 32 and caps.max_subgroup_size >= 32;
        const amd_wave32 = caps.vendor_id == 0x1002 and amd_wave32_capable;

        const self = try allocator.create(VkCtx);
        self.* = .{
            .core = core,
            .vsapi = vsapi,
            .vkapi = vkapi,
            .handles = handles,
            .refcount = 0,
            .vki = vki,
            .inst = inst,
            .vkd = vkd,
            .dev = dev,
            .pdev = vk_pdev,
            .caps = caps,
            .pipeline_cache = cache,
            .amd_wave32 = amd_wave32,
        };
        return self;
    }

    fn destroy(self: *VkCtx) void {
        if (self.pipeline_cache != .null) {
            self.dev.destroyPipelineCache(self.pipeline_cache, null);
        }
        allocator.destroy(self.vkd);
        allocator.destroy(self.vki);
        allocator.destroy(self);
    }

    pub fn getBufferAddress(self: *const VkCtx, buf: vsvk.VkBuffer) u64 {
        const vk_buf: vk.Buffer = @fromBackingInt(@backingInt(buf));
        return self.dev.getBufferDeviceAddress(&.{ .buffer = vk_buf });
    }

    pub fn createPushOnlyLayout(self: *const VkCtx, push_bytes: u32) !vk.PipelineLayout {
        const range = vk.PushConstantRange{
            .stage_flags = .{ .compute = true },
            .offset = 0,
            .size = push_bytes,
        };
        return try self.dev.createPipelineLayout(&.{
            .set_layout_count = 0,
            .p_set_layouts = null,
            .push_constant_range_count = if (push_bytes > 0) 1 else 0,
            .p_push_constant_ranges = if (push_bytes > 0) @ptrCast(&range) else null,
        }, null);
    }

    pub fn destroyPipeline(self: *const VkCtx, pipe: vk.Pipeline) void {
        if (pipe != .null) self.dev.destroyPipeline(pipe, null);
    }

    pub fn destroyPipelineLayout(self: *const VkCtx, layout: vk.PipelineLayout) void {
        if (layout != .null) self.dev.destroyPipelineLayout(layout, null);
    }

    pub const PipelineSpec = struct {
        spv: []const u8,
        entry: [*:0]const u8,
        layout: vk.PipelineLayout,
        spec_info: ?*const vk.SpecializationInfo = null,
        required_subgroup_size: ?u32 = null,
        /// Workgroup invocation count used to check `maxComputeWorkgroupSubgroups`
        /// when applying the automatic AMD wave32 default (all non-vcheck kernels are <= 256).
        wg_invocations: u32 = 256,
        debug_label: []const u8 = "",
    };

    pub fn createComputePipeline(self: *const VkCtx, spec: PipelineSpec) !vk.Pipeline {
        if (spec.spv.len == 0 or spec.spv.len % 4 != 0) return error.InvalidSpirv;
        // Vulkan 1.4 guarantees `maintenance5`, so chain `VkShaderModuleCreateInfo` directly onto
        // `stage.p_next` (`gpufilter.h:1101-1111`) instead of creating long-lived `VkShaderModule`s.
        var scratch_words: ?[]u32 = null;
        defer if (scratch_words) |w| allocator.free(w);
        const code_ptr: [*]const u32 = if (@intFromPtr(spec.spv.ptr) % @alignOf(u32) == 0)
            @ptrCast(@alignCast(spec.spv.ptr))
        else blk: {
            const words = try allocator.alloc(u32, spec.spv.len / 4);
            scratch_words = words;
            @memcpy(std.mem.sliceAsBytes(words), spec.spv);
            break :blk words.ptr;
        };

        var mod_info: vk.ShaderModuleCreateInfo = .{
            .code_size = spec.spv.len,
            .p_code = code_ptr,
        };
        var stage_pnext: ?*const anyopaque = &mod_info;

        const use_amd_wave32 = spec.required_subgroup_size == null and
            self.amd_wave32 and
            @as(u64, self.caps.max_compute_workgroup_subgroups) * 32 >= spec.wg_invocations;
        const req_sg_size: ?u32 = spec.required_subgroup_size orelse if (use_amd_wave32) 32 else null;
        var req_sg: vk.PipelineShaderStageRequiredSubgroupSizeCreateInfo = .{
            .p_next = stage_pnext,
            .required_subgroup_size = req_sg_size orelse 0,
        };
        var stage_flags: vk.PipelineShaderStageCreateFlags = .{};
        if (req_sg_size != null) {
            if (spec.required_subgroup_size != null) {
                stage_flags.require_full_subgroups = true;
            }
            stage_pnext = &req_sg;
        }

        const info = vk.ComputePipelineCreateInfo{
            .stage = .{
                .p_next = stage_pnext,
                .flags = stage_flags,
                .stage = .{ .compute = true },
                .module = .null,
                .p_name = spec.entry,
                .p_specialization_info = spec.spec_info,
            },
            .layout = spec.layout,
            .base_pipeline_handle = .null,
            .base_pipeline_index = -1,
        };

        var pipelines = [_]vk.Pipeline{.null};
        const res = try self.dev.createComputePipelines(self.pipeline_cache, &.{info}, null, &pipelines);
        const pipeline = pipelines[0];
        if (res != .success and res != .pipeline_compile_required) {
            return error.PipelineCreateFailed;
        }
        return pipeline;
    }
};

var registry_lock: std.Io.Mutex = .init;
var contexts: std.ArrayList(*VkCtx) = .empty;

pub fn acquire(core: *vs.Core, vsapi: *const vs.API) !*VkCtx {
    clearLastError();
    const vkapi = vsapi.getVulkanAPI.?();
    var err_msg: [256]u8 = @splat(0);
    const res: anyerror!*VkCtx = blk: {
        registry_lock.lockUncancelable(threaded_io);
        defer registry_lock.unlock(threaded_io);

        for (contexts.items) |ctx| {
            if (ctx.core == core) {
                ctx.refcount += 1;
                break :blk ctx;
            }
        }

        const ctx = VkCtx.create(core, vsapi, vkapi, &err_msg) catch |err| break :blk err;
        contexts.append(allocator, ctx) catch |err| {
            ctx.destroy();
            break :blk err;
        };
        ctx.refcount = 1;
        break :blk ctx;
    };
    return res catch |err| {
        // Log after releasing `registry_lock` so Python log handlers cannot deadlock on the GIL.
        const msg = std.mem.sliceTo(&err_msg, 0);
        if (msg.len > 0) {
            setLastError(msg);
            logMessage(vsapi, core, .Critical, "{s}", .{msg});
        }
        return err;
    };
}

pub fn release(ctx: *VkCtx) void {
    registry_lock.lockUncancelable(threaded_io);
    defer registry_lock.unlock(threaded_io);

    ctx.refcount -= 1;
    if (ctx.refcount == 0) {
        for (contexts.items, 0..) |c, idx| {
            if (c == ctx) {
                _ = contexts.swapRemove(idx);
                break;
            }
        }
        ctx.destroy();
    }
}
