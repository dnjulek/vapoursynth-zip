//! Per-filter Vulkan execution pool, buffer ownership helpers, and VapourSynth utilities.
//!
//! Ownership rules enforced here:
//! - `ExecPool`: strictly ONE per filter instance, created in `create`. In `free`, call
//!   `drainForTeardown()` FIRST; only if it returns `true` (`drained` or `device_lost`), destroy
//!   filter buffers/pipelines/layouts and release `VkCtx`, then call `free()` LAST (so the pool's
//!   `VSVulkanDevice` ref keeps `VkDevice` alive through every `vkDestroy*` call).
//! - `FrameScratch`: per-frame `VSGPUBuffer` handed to `gpuExecUsesBuffer` (ownership transfers
//!   to the recording context, which destroys it after GPU completion).
//! - `FilterBuffer`: filter-lifetime device-local `VSGPUBuffer` uploaded in `create`, NEVER handed
//!   to `gpuExecUsesBuffer`, destroyed in `free` AFTER `ExecPool.drainForTeardown()`.

const std = @import("std");
const vk = @import("vulkan");
const vapoursynth = @import("vapoursynth");
const vs = vapoursynth.vapoursynth4;
const vsvk = vapoursynth.vsvulkan4;
const ZAPI = vapoursynth.ZAPI;
const vkctx = @import("vkctx.zig");
const io = @import("gpu").io;

pub const logCore = vkctx.logMessage;

fn formatWithDetail(buf: *[512]u8, prefix: []const u8) [:0]const u8 {
    const detail = vkctx.lastError();
    if (detail.len > 0) {
        return std.fmt.bufPrintSentinel(buf, "{s}: {s}", .{ prefix, detail }, 0) catch blk: {
            var w: std.Io.Writer = .fixed(buf[0 .. buf.len - 1]);
            w.print("{s}: {s}", .{ prefix, detail }) catch {};
            buf[w.end] = 0;
            break :blk buf[0..w.end :0];
        };
    }
    return std.fmt.bufPrintSentinel(buf, "{s}.", .{prefix}, 0) catch blk: {
        var w: std.Io.Writer = .fixed(buf[0 .. buf.len - 1]);
        w.print("{s}.", .{prefix}) catch {};
        buf[w.end] = 0;
        break :blk buf[0..w.end :0];
    };
}

/// Sets a `create()` error on `map_out`, appending the thread-local VapourSynth/Vulkan error
/// detail when present (matching `gpufilter.h` / `gpuresize.cpp`).
pub fn setCreateError(map_out: anytype, prefix: []const u8) void {
    var buf: [512]u8 = undefined;
    map_out.setError(formatWithDetail(&buf, prefix));
}

/// Sets a `getFrame()` filter error on `zapi`, appending the thread-local VapourSynth/Vulkan
/// error detail when present (matching `gpufilter.h` / `gpuresize.cpp`).
pub fn setFrameError(zapi: ZAPI, prefix: []const u8) void {
    var buf: [512]u8 = undefined;
    zapi.setFilterError(formatWithDetail(&buf, prefix));
}

pub const ExecPool = struct {
    core: *vs.Core,
    vsapi: *const vs.API,
    vkapi: *const vsvk.API,
    handle: *vsvk.GPUExecPool,

    pub fn init(ctx: *const vkctx.VkCtx, queue: vsvk.QueueType) !ExecPool {
        vkctx.clearLastError();
        var errbuf: [256]u8 = @splat(0);
        const handle = ctx.vkapi.createGPUExecPool.?(ctx.core, queue, &errbuf, errbuf.len) orelse {
            const msg = std.mem.sliceTo(&errbuf, 0);
            if (msg.len > 0) {
                vkctx.setLastError(msg);
                ctx.logCore(.Critical, "vszip: createGPUExecPool failed: {s}", .{msg});
            }
            return error.CreateExecPoolFailed;
        };
        return .{ .core = ctx.core, .vsapi = ctx.vsapi, .vkapi = ctx.vkapi, .handle = handle };
    }

    /// Waits for a specific submitted timeline value on this pool (safe in `getFrame` under `.Parallel`,
    /// does not serialize concurrent frames on sibling pool slots).
    pub fn waitValue(self: *const ExecPool, value: u64) vsvk.DrainResult {
        vkctx.clearLastError();
        var errbuf: [256]u8 = @splat(0);
        const res = self.vkapi.gpuExecWaitValue.?(self.handle, value, &errbuf, errbuf.len);
        if (res != .drained) {
            const msg = std.mem.sliceTo(&errbuf, 0);
            if (msg.len > 0) {
                vkctx.setLastError(msg);
                logCore(self.vsapi, self.core, .Critical, "vszip: gpuExecWaitValue({d}) returned {s}: {s}", .{ value, @tagName(res), msg });
            }
        }
        return res;
    }

    /// Waits for all submissions on this pool to finish and all release callbacks to run.
    /// Setup/teardown only (never call from `getFrame` while sibling threads acquire on the pool).
    pub fn waitIdle(self: *const ExecPool) vsvk.DrainResult {
        vkctx.clearLastError();
        var errbuf: [256]u8 = @splat(0);
        const res = self.vkapi.gpuExecPoolWaitIdle.?(self.handle, &errbuf, errbuf.len);
        if (res != .drained) {
            const msg = std.mem.sliceTo(&errbuf, 0);
            if (msg.len > 0) {
                vkctx.setLastError(msg);
                logCore(self.vsapi, self.core, .Critical, "vszip: gpuExecPoolWaitIdle returned {s}: {s}", .{ @tagName(res), msg });
            }
        }
        return res;
    }

    /// Drains the pool for filter teardown; returns `true` when it is safe to destroy filter
    /// GPU resources (`.drained` or `.device_lost`, matching `gpufilter.h:345`).
    pub fn drainForTeardown(self: *const ExecPool) bool {
        return self.waitIdle().isSafeToDestroy();
    }

    /// Releases the pool handle; call LAST in `free()` (only when `drainForTeardown()` returned `true`)
    /// so its `VSVulkanDevice` reference keeps `VkDevice` alive through all `vkDestroy*` calls.
    pub fn free(self: *const ExecPool) void {
        self.vkapi.freeGPUExecPool.?(self.handle);
    }

    /// Acquire one recording context for this thread (fatal if this thread already holds one).
    pub fn acquire(self: *const ExecPool) !ExecRecording {
        vkctx.clearLastError();
        var errbuf: [256]u8 = @splat(0);
        const rec = self.vkapi.gpuExecAcquire.?(self.handle, &errbuf, errbuf.len) orelse {
            const msg = std.mem.sliceTo(&errbuf, 0);
            if (msg.len > 0) {
                vkctx.setLastError(msg);
                logCore(self.vsapi, self.core, .Critical, "vszip: gpuExecAcquire failed: {s}", .{msg});
            }
            return error.ExecAcquireFailed;
        };
        const raw_cmd = self.vkapi.gpuExecCommandBuffer.?(rec);
        return .{
            .core = self.core,
            .vsapi = self.vsapi,
            .vkapi = self.vkapi,
            .handle = rec,
            .cmd = @ptrCast(raw_cmd.?),
            .done = false,
        };
    }
};

pub const ExecRecording = struct {
    core: *vs.Core,
    vsapi: *const vs.API,
    vkapi: *const vsvk.API,
    handle: *vsvk.GPUExecContext,
    cmd: vk.CommandBuffer,
    done: bool = false,

    pub fn readsFrame(self: *const ExecRecording, frame: *const vs.Frame) void {
        self.vkapi.gpuExecReadsFrame.?(self.handle, frame);
    }

    pub fn writesPlane(self: *const ExecRecording, frame: *vs.Frame, plane: c_int) void {
        self.vkapi.gpuExecWritesPlane.?(self.handle, frame, plane);
    }

    /// Transfers ownership of `buf` to this submission (the core destroys it after GPU completion).
    pub fn usesBuffer(self: *const ExecRecording, buf: *vsvk.GPUBuffer) void {
        self.vkapi.gpuExecUsesBuffer.?(self.handle, buf);
    }

    pub fn submit(self: *ExecRecording) !u64 {
        vkctx.clearLastError();
        var signaled: u64 = 0;
        var errbuf: [256]u8 = @splat(0);
        self.done = true;
        if (self.vkapi.gpuExecSubmit.?(self.handle, &signaled, &errbuf, errbuf.len) != 0) {
            const msg = std.mem.sliceTo(&errbuf, 0);
            if (msg.len > 0) {
                vkctx.setLastError(msg);
                logCore(self.vsapi, self.core, .Critical, "vszip: gpuExecSubmit failed: {s}", .{msg});
            }
            return error.ExecSubmitFailed;
        }
        return signaled;
    }

    pub fn abandon(self: *ExecRecording) void {
        if (!self.done) {
            self.done = true;
            self.vkapi.gpuExecAbandon.?(self.handle);
        }
    }
};

/// Per-frame scratch buffer: create in `getFrame`, immediately hand to `rec.usesBuffer(s.handle)`.
pub const FrameScratch = struct {
    handle: *vsvk.GPUBuffer,
    buffer: vk.Buffer,
    address: u64,
    size: u64,
    mapped: ?*anyopaque,

    pub fn createDeviceLocal(ctx: *const vkctx.VkCtx, size: u64) !FrameScratch {
        vkctx.clearLastError();
        var info: vsvk.BufferInfo = .{};
        var errbuf: [256]u8 = @splat(0);
        const usage: u32 = @bitCast(vk.BufferUsageFlags{
            .storage_buffer = true,
            .shader_device_address = true,
            .indirect_buffer = true,
            .transfer_src = true,
            .transfer_dst = true,
        });
        const req: u32 = @bitCast(vk.MemoryPropertyFlags{ .device_local = true });
        const buf = ctx.vkapi.createGPUBuffer.?(ctx.core, size, usage, req, req, &info, &errbuf, errbuf.len) orelse {
            const msg = std.mem.sliceTo(&errbuf, 0);
            if (msg.len > 0) {
                vkctx.setLastError(msg);
                ctx.logCore(.Critical, "vszip: createGPUBuffer({d}) failed: {s}", .{ size, msg });
            }
            return error.CreateBufferFailed;
        };
        return .{
            .handle = buf,
            .buffer = @fromBackingInt(@backingInt(info.buffer)),
            .address = info.address,
            .size = info.size,
            .mapped = info.mapped,
        };
    }
};

/// Batches filter-lifetime `FilterBuffer` uploads into a single command buffer, one
/// `COPY -> COMPUTE_SHADER` barrier, and one `waitIdle()` (`gpufilter.h:1141-1199`).
/// On ReBAR / unified memory (`mapped != null` and host-coherent), copies directly with zero
/// staging submissions.
pub const StaticUploader = struct {
    ctx: *const vkctx.VkCtx,
    pool: *const ExecPool,
    rec: ?ExecRecording = null,

    pub fn init(ctx: *const vkctx.VkCtx, pool: *const ExecPool) StaticUploader {
        return .{ .ctx = ctx, .pool = pool };
    }

    pub fn deinit(self: *StaticUploader) void {
        if (self.rec) |*r| r.abandon();
    }

    pub fn upload(self: *StaticUploader, bytes: []const u8) !FilterBuffer {
        vkctx.clearLastError();
        var info: vsvk.BufferInfo = .{};
        var errbuf: [256]u8 = @splat(0);
        const alloc_size: u64 = @max(bytes.len, 16);
        const usage: u32 = @bitCast(vk.BufferUsageFlags{
            .storage_buffer = true,
            .shader_device_address = true,
            .transfer_dst = true,
        });
        const req: u32 = @bitCast(vk.MemoryPropertyFlags{
            .device_local = true,
        });
        const pref: u32 = @bitCast(vk.MemoryPropertyFlags{
            .device_local = true,
            .host_visible = true,
            .host_coherent = true,
        });
        const buf = self.ctx.vkapi.createGPUBuffer.?(self.ctx.core, alloc_size, usage, req, pref, &info, &errbuf, errbuf.len) orelse {
            const msg = std.mem.sliceTo(&errbuf, 0);
            if (msg.len > 0) {
                vkctx.setLastError(msg);
                self.ctx.logCore(.Critical, "vszip: createStatic GPUBuffer({d}) failed: {s}", .{ alloc_size, msg });
            }
            return error.CreateBufferFailed;
        };
        errdefer self.ctx.vkapi.destroyGPUBuffer.?(buf);

        if (bytes.len > 0) {
            const coherent_bit: u32 = @bitCast(vk.MemoryPropertyFlags{ .host_coherent = true });
            if (if ((info.memoryFlags & coherent_bit) != 0) info.mappedBytes() else null) |dst| {
                @memcpy(dst[0..bytes.len], bytes);
            } else {
                var stg_info: vsvk.BufferInfo = .{};
                const stg_usage: u32 = @bitCast(vk.BufferUsageFlags{ .transfer_src = true });
                const stg_flags: u32 = @bitCast(vk.MemoryPropertyFlags{
                    .host_visible = true,
                    .host_coherent = true,
                });
                const stg = self.ctx.vkapi.createGPUBuffer.?(self.ctx.core, alloc_size, stg_usage, stg_flags, stg_flags, &stg_info, &errbuf, errbuf.len) orelse {
                    const msg = std.mem.sliceTo(&errbuf, 0);
                    if (msg.len > 0) {
                        vkctx.setLastError(msg);
                        self.ctx.logCore(.Critical, "vszip: createStatic staging GPUBuffer({d}) failed: {s}", .{ alloc_size, msg });
                    }
                    return error.CreateBufferFailed;
                };
                const stg_dst = stg_info.mappedBytes().?;
                @memcpy(stg_dst[0..bytes.len], bytes);

                if (self.rec == null) {
                    self.rec = self.pool.acquire() catch |err| {
                        self.ctx.vkapi.destroyGPUBuffer.?(stg);
                        return err;
                    };
                }
                const r = &self.rec.?;
                r.usesBuffer(stg);

                const region = vk.BufferCopy2{
                    .src_offset = 0,
                    .dst_offset = 0,
                    .size = bytes.len,
                };
                const copy_info = vk.CopyBufferInfo2{
                    .src_buffer = @fromBackingInt(@backingInt(stg_info.buffer)),
                    .dst_buffer = @fromBackingInt(@backingInt(info.buffer)),
                    .region_count = 1,
                    .p_regions = @ptrCast(&region),
                };
                self.ctx.dev.cmdCopyBuffer2(r.cmd, &copy_info);
            }
        }
        return .{
            .vkapi = self.ctx.vkapi,
            .handle = buf,
            .address = info.address,
            .size = info.size,
        };
    }

    pub fn finish(self: *StaticUploader) !void {
        if (self.rec) |*r| {
            // Device-side visibility barrier (`gpufilter.h:1179-1192`): host waitIdle alone
            // is not a memory dependency for subsequent compute reads.
            cmdMemoryBarrier(self.ctx, r.cmd, .{
                .src_stage_mask = .{ .copy = true },
                .src_access_mask = .{ .transfer_write = true },
                .dst_stage_mask = .{ .compute_shader = true },
                .dst_access_mask = .{ .shader_storage_read = true },
            });
            _ = try r.submit();
            if (self.pool.waitIdle() != .drained) return error.UploadWaitFailed;
        }
    }
};

/// Filter-owned host-readable GPU buffer for tiny scalar/stats readbacks (e.g. metric filters).
/// NEVER hand to `gpuExecUsesBuffer`: wait on `ExecPool.waitValue(signaled)` first, recycle only on
/// `.drained` / `.device_lost`, and destroy in `free()` AFTER `ExecPool.drainForTeardown()`.
pub const ReadbackBuffer = struct {
    vkapi: *const vsvk.API,
    handle: *vsvk.GPUBuffer,
    address: u64,
    mapped: []u8,

    pub fn create(ctx: *const vkctx.VkCtx, size: u64) !ReadbackBuffer {
        vkctx.clearLastError();
        var info: vsvk.BufferInfo = .{};
        var errbuf: [256]u8 = @splat(0);
        const alloc_size = @max(size, 16);
        const usage: u32 = @bitCast(vk.BufferUsageFlags{
            .storage_buffer = true,
            .shader_device_address = true,
        });
        const req: u32 = @bitCast(vk.MemoryPropertyFlags{
            .host_visible = true,
            .host_coherent = true,
        });
        const pref: u32 = @bitCast(vk.MemoryPropertyFlags{
            .host_visible = true,
            .host_coherent = true,
            .host_cached = true,
        });
        const buf = ctx.vkapi.createGPUBuffer.?(ctx.core, alloc_size, usage, req, pref, &info, &errbuf, errbuf.len) orelse {
            const msg = std.mem.sliceTo(&errbuf, 0);
            if (msg.len > 0) {
                vkctx.setLastError(msg);
                ctx.logCore(.Critical, "vszip: createGPUBuffer readback({d}) failed: {s}", .{ alloc_size, msg });
            }
            return error.CreateBufferFailed;
        };
        return .{
            .vkapi = ctx.vkapi,
            .handle = buf,
            .address = info.address,
            .mapped = info.mappedBytes().?,
        };
    }

    pub fn deinit(self: *const ReadbackBuffer) void {
        self.vkapi.destroyGPUBuffer.?(self.handle);
    }
};

/// Filter-lifetime read-only device-local buffer (e.g. weights / LUTs): uploaded once in `create()`,
/// NEVER passed to `gpuExecUsesBuffer`, destroyed in `free()` AFTER `ExecPool.drainForTeardown()`.
pub const FilterBuffer = struct {
    vkapi: *const vsvk.API,
    handle: *vsvk.GPUBuffer,
    address: u64,
    size: u64,

    /// Single-buffer convenience wrapper over `StaticUploader`.
    pub fn createStatic(ctx: *const vkctx.VkCtx, pool: *const ExecPool, bytes: []const u8) !FilterBuffer {
        var up = StaticUploader.init(ctx, pool);
        defer up.deinit();
        const fb = try up.upload(bytes);
        errdefer fb.deinit();
        try up.finish();
        return fb;
    }

    pub fn deinit(self: *const FilterBuffer) void {
        self.vkapi.destroyGPUBuffer.?(self.handle);
    }
};

fn cmdMemoryBarrier(ctx: *const vkctx.VkCtx, cmd: vk.CommandBuffer, barrier: vk.MemoryBarrier2) void {
    const dep = vk.DependencyInfo{
        .memory_barrier_count = 1,
        .p_memory_barriers = @ptrCast(&barrier),
    };
    ctx.dev.cmdPipelineBarrier2(cmd, &dep);
}

/// Intra-command-buffer transfer-to-compute memory barrier (e.g. after `vkCmdFillBuffer`).
pub fn cmdTransferToComputeBarrier(ctx: *const vkctx.VkCtx, cmd: vk.CommandBuffer) void {
    cmdMemoryBarrier(ctx, cmd, .{
        .src_stage_mask = .{ .all_transfer = true },
        .src_access_mask = .{ .transfer_write = true },
        .dst_stage_mask = .{ .compute_shader = true },
        .dst_access_mask = .{ .shader_storage_read = true, .shader_storage_write = true },
    });
}

/// Intra-command-buffer compute-to-compute memory barrier (storage write -> storage read).
pub fn cmdComputeBarrier(ctx: *const vkctx.VkCtx, cmd: vk.CommandBuffer) void {
    cmdMemoryBarrier(ctx, cmd, .{
        .src_stage_mask = .{ .compute_shader = true },
        .src_access_mask = .{ .shader_storage_write = true },
        .dst_stage_mask = .{ .compute_shader = true },
        .dst_access_mask = .{ .shader_storage_read = true },
    });
}

/// Intra-command-buffer compute-to-compute read/write memory barrier.
pub fn cmdComputeRWBarrier(ctx: *const vkctx.VkCtx, cmd: vk.CommandBuffer) void {
    cmdMemoryBarrier(ctx, cmd, .{
        .src_stage_mask = .{ .compute_shader = true },
        .src_access_mask = .{ .shader_storage_write = true },
        .dst_stage_mask = .{ .compute_shader = true },
        .dst_access_mask = .{ .shader_storage_read = true, .shader_storage_write = true },
    });
}

/// Combined transfer + compute write -> compute read/write barrier (lets `cmdUpdateBuffer`/`cmdFillBuffer`
/// overlap with an independent preceding compute pass before the consumer stage).
pub fn cmdTransferAndComputeBarrier(ctx: *const vkctx.VkCtx, cmd: vk.CommandBuffer) void {
    cmdMemoryBarrier(ctx, cmd, .{
        .src_stage_mask = .{ .compute_shader = true, .all_transfer = true },
        .src_access_mask = .{ .shader_storage_write = true, .transfer_write = true },
        .dst_stage_mask = .{ .compute_shader = true },
        .dst_access_mask = .{ .shader_storage_read = true, .shader_storage_write = true },
    });
}

/// Compute write -> compute read + indirect dispatch command read barrier.
pub fn cmdComputeToIndirectBarrier(ctx: *const vkctx.VkCtx, cmd: vk.CommandBuffer) void {
    cmdMemoryBarrier(ctx, cmd, .{
        .src_stage_mask = .{ .compute_shader = true },
        .src_access_mask = .{ .shader_storage_write = true },
        .dst_stage_mask = .{ .compute_shader = true, .draw_indirect = true },
        .dst_access_mask = .{ .shader_storage_read = true, .indirect_command_read = true },
    });
}

/// Compute write -> host read barrier (required before reading back a `ReadbackBuffer` after `waitValue`).
pub fn cmdComputeToHostBarrier(ctx: *const vkctx.VkCtx, cmd: vk.CommandBuffer) void {
    cmdMemoryBarrier(ctx, cmd, .{
        .src_stage_mask = .{ .compute_shader = true },
        .src_access_mask = .{ .shader_storage_write = true },
        .dst_stage_mask = .{ .host = true },
        .dst_access_mask = .{ .host_read = true },
    });
}

pub const GpuPlane = struct {
    addr: u64,
    buffer: vk.Buffer,
    size: u64,
    stride_bytes: usize,
    stride_elems: u32,
};

/// Resolves a GPU plane's BDA address, Vulkan buffer, and stride.
/// Infallible on valid planes of `vnode:gpu` inputs and GPU-allocated outputs (`vscore.cpp`
/// enforces GPU residency on `vnode:gpu` boundaries and 32/64-byte row alignment).
/// Callers validate the 4 GiB 32-bit BDA offset limit once in `create()` via `checkVideoInfoFitsU32`.
pub fn resolveGpuPlane(
    ctx: *const vkctx.VkCtx,
    zapi: ZAPI,
    frame: *const vs.Frame,
    plane: c_int,
    bps: usize,
) GpuPlane {
    var pinfo: vsvk.PlaneInfo = .{};
    _ = ctx.vkapi.getGPUPlane.?(frame, plane, &pinfo);
    const stride_bytes: usize = @intCast(zapi.getStride(frame, plane));
    return .{
        .addr = ctx.getBufferAddress(pinfo.buffer),
        .buffer = @fromBackingInt(@backingInt(pinfo.buffer)),
        .size = pinfo.bufferSize,
        .stride_bytes = stride_bytes,
        .stride_elems = @intCast(stride_bytes / bps),
    };
}

pub fn sampleFormatFromVs(fmt: vs.VideoFormat) ?io.SampleFormat {
    if (fmt.sampleType == .Integer and fmt.bitsPerSample == 8) return .u8;
    if (fmt.sampleType == .Integer and fmt.bitsPerSample == 16) return .u16;
    if (fmt.sampleType == .Float and fmt.bitsPerSample == 16) return .f16;
    if (fmt.sampleType == .Float and fmt.bitsPerSample == 32) return .f32;
    return null;
}

pub fn ceilDiv(a: u32, b: u32) u32 {
    return (a + b - 1) / b;
}

/// Guard for 32-bit BDA byte offsets: ensure plane fits strictly under 4 GiB.
pub fn checkPlaneFitsU32(stride_bytes: usize, height: usize) bool {
    const prod = std.math.mul(usize, stride_bytes, height) catch return false;
    return prod < (@as(usize, 1) << 32);
}

/// Conservative `create()`-time check that a plane of `width x height` with `bps` bytes/sample
/// fits strictly under 4 GiB even at maximum VapourSynth row alignment (64 bytes on AVX-512).
pub fn checkPlaneDimsFitU32(width: i32, height: i32, bps: usize) bool {
    if (width <= 0 or height <= 0) return false;
    const row_bytes = std.math.mul(u64, @intCast(width), bps) catch return false;
    const stride = alignUpChecked(row_bytes, 64) catch return false;
    const total = std.math.mul(u64, stride, @intCast(height)) catch return false;
    return total < (@as(u64, 1) << 32);
}

/// `create()`-time check that every plane of `vi` fits strictly under the 4 GiB BDA offset limit
/// (luma plane 0 is always `>=` any chroma plane in both dimensions).
pub fn checkVideoInfoFitsU32(vi: *const vs.VideoInfo) bool {
    return checkPlaneDimsFitU32(vi.width, vi.height, @intCast(vi.format.bytesPerSample));
}

/// Allocates a GPU-resident output frame, aliasing unprocessed planes zero-copy from `src`
/// via `newVideoFrame2` when `all_processed == false`, or calling `newGPUVideoFrame` directly
/// when every plane will be overwritten. Infallible once `VkCtx` is initialized and `src` is GPU.
pub fn allocOutputFrame(
    ctx: *const vkctx.VkCtx,
    vsapi: *const vs.API,
    core: ?*vs.Core,
    vi: *const vs.VideoInfo,
    src: *const vs.Frame,
    process: [3]bool,
    all_processed: bool,
) *vs.Frame {
    if (all_processed) {
        return ctx.vkapi.newGPUVideoFrame.?(&vi.format, vi.width, vi.height, src, core).?;
    }
    const num_planes: usize = @intCast(vi.format.numPlanes);
    var plane_src = [3]?*const vs.Frame{ null, null, null };
    const plane_idx = [3]c_int{ 0, 1, 2 };
    for (0..num_planes) |p| {
        if (!process[p]) plane_src[p] = src;
    }
    return vsapi.newVideoFrame2.?(&vi.format, vi.width, vi.height, &plane_src, &plane_idx, src, core).?;
}

pub fn pushConstants(ctx: *const vkctx.VkCtx, cmd: vk.CommandBuffer, layout: vk.PipelineLayout, value: anytype) void {
    const T = @TypeOf(value);
    comptime {
        const info = @typeInfo(T);
        if (info != .@"struct" or info.@"struct".layout != .@"extern")
            @compileError("pushConstants requires an extern struct");
        if (@sizeOf(T) > 128)
            @compileError("pushConstants exceeds Vulkan 128-byte minimum guarantee");
    }
    const bytes = std.mem.asBytes(&value);
    const info = vk.PushConstantsInfo{
        .layout = layout,
        .stage_flags = .{ .compute = true },
        .offset = 0,
        .size = @sizeOf(T),
        .p_values = bytes.ptr,
    };
    ctx.dev.cmdPushConstants2(cmd, &info);
}

fn specEntryCount(comptime T: type) usize {
    const info = @typeInfo(T).@"struct";
    var total: usize = 0;
    for (info.field_types) |F| {
        total += switch (@typeInfo(F)) {
            .array => |a| a.len,
            else => 1,
        };
    }
    return total;
}

/// Comptime-generated `vk.SpecializationMapEntry` array mapping `T`'s fields sequentially to
/// `constant_id = 0, 1, ...` (unrolling `[N]Elem` array fields into `N` consecutive IDs).
pub fn specEntries(comptime T: type) [specEntryCount(T)]vk.SpecializationMapEntry {
    const info = @typeInfo(T).@"struct";
    if (info.layout != .@"extern") @compileError("SpecData must be an extern struct");
    var entries: [specEntryCount(T)]vk.SpecializationMapEntry = undefined;
    var id: u32 = 0;
    var idx: usize = 0;
    for (info.field_names, info.field_types) |name, F| {
        const base_off: u32 = @offsetOf(T, name);
        switch (@typeInfo(F)) {
            .array => |a| for (0..a.len) |k| {
                entries[idx] = .{
                    .constant_id = id,
                    .offset = base_off + k * @sizeOf(a.child),
                    .size = @sizeOf(a.child),
                };
                id += 1;
                idx += 1;
            },
            else => {
                entries[idx] = .{
                    .constant_id = id,
                    .offset = base_off,
                    .size = @sizeOf(F),
                };
                id += 1;
                idx += 1;
            },
        }
    }
    return entries;
}

/// Builds a `vk.SpecializationInfo` backed by a comptime-generated map entry table for `T`.
pub fn specInfo(comptime T: type, data: *const T) vk.SpecializationInfo {
    const Holder = struct {
        const entries = specEntries(T);
    };
    return .{
        .map_entry_count = Holder.entries.len,
        .p_map_entries = &Holder.entries,
        .data_size = @sizeOf(T),
        .p_data = data,
    };
}

/// Validates a constant-format 8/16-bit int or 16/32-bit float Gray/YUV/RGB clip.
pub fn validateStandardFormat(vi: *const vs.VideoInfo) ?io.SampleFormat {
    const fmt = sampleFormatFromVs(vi.format) orelse return null;
    if (!vi.isConstant()) return null;
    if (vi.format.colorFamily != .Gray and vi.format.colorFamily != .YUV and vi.format.colorFamily != .RGB) return null;
    return fmt;
}

pub const PlaneSelection = struct {
    process: [3]bool,
    all_processed: bool,
};

pub const PlaneParseError = error{ OutOfRange, Duplicate };

/// Parses an optional `planes:int[]` argument; when omitted, selects all `0..num_planes`.
pub fn parsePlanes(map_in: anytype, num_planes: usize) PlaneParseError!PlaneSelection {
    var proc = [3]bool{ false, false, false };
    if (map_in.numElements("planes")) |ne| {
        for (0..ne) |e| {
            const idx = map_in.getAt(i32, "planes", e).?;
            if (idx < 0 or idx >= @as(i32, @intCast(num_planes))) return error.OutOfRange;
            const ui: usize = @intCast(idx);
            if (proc[ui]) return error.Duplicate;
            proc[ui] = true;
        }
    } else {
        for (0..num_planes) |p| proc[p] = true;
    }
    var all_proc = true;
    for (0..num_planes) |p| {
        if (!proc[p]) all_proc = false;
    }
    return .{ .process = proc, .all_processed = all_proc };
}

/// Reads up to 3 per-plane values for `key`, propagating the previous plane's value when omitted.
pub fn perPlane(comptime T: type, map_in: anytype, comptime key: [:0]const u8, base: T) [3]T {
    var out: [3]T = undefined;
    for (0..3) |i| {
        out[i] = map_in.getAt(T, key, i) orelse if (i > 0) out[i - 1] else base;
    }
    return out;
}

/// Reads per-plane `sigma` with subsampling-scaled chroma default (`sigma[0] / sqrt((1<<ssw)*(1<<ssh))`).
pub fn perPlaneSigma(map_in: anytype, comptime key: [:0]const u8, default_val: f32, ssw: u5, ssh: u5) [3]f32 {
    var out: [3]f32 = undefined;
    out[0] = map_in.getAt(f32, key, 0) orelse default_val;
    const chroma_scale: f64 = @sqrt(@as(f64, @floatFromInt((@as(u32, 1) << ssh) * (@as(u32, 1) << ssw))));
    out[1] = map_in.getAt(f32, key, 1) orelse @floatCast(@as(f64, out[0]) / chroma_scale);
    out[2] = map_in.getAt(f32, key, 2) orelse out[1];
    return out;
}

pub fn alignUpChecked(v: u64, a: u64) error{Overflow}!u64 {
    const s = try std.math.add(u64, v, a - 1);
    return s & ~(a - 1);
}

pub fn alignUpU32(v: u32, a: u32) error{Overflow}!u32 {
    const s = try std.math.add(u32, v, a - 1);
    return s & ~(a - 1);
}

/// 256-byte-aligned sub-allocator for per-frame `FrameScratch` layouts, enforcing the `< 4 GiB`
/// 32-bit BDA offset limit on each region.
pub const ScratchArena = struct {
    cursor: u64 = 0,

    pub fn alloc(self: *ScratchArena, bytes: u64) error{ TooLarge, Overflow }!u64 {
        if (bytes >= (@as(u64, 1) << 32)) return error.TooLarge;
        const off = try alignUpChecked(self.cursor, 256);
        self.cursor = try std.math.add(u64, off, @max(bytes, 16));
        return off;
    }

    pub fn totalBytes(self: ScratchArena) u64 {
        return @max(self.cursor, 256);
    }
};
