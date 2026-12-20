//! VapourSynth adapter for `vszip.BilateralDirect`.
//!
//! CPU SIMD 2D spatial-range bilateral filter supporting constant 8–16-bit
//! integer, 16-bit half-float, and 32-bit float Gray/YUV/RGB clips, with an
//! optional joint-bilateral `ref` guide clip. Unprocessed planes are aliased
//! zero-copy; when no plane is processed, the input node is returned directly.

const std = @import("std");
const math = std.math;
const vapoursynth = @import("vapoursynth");

const hz = @import("../helper.zig");
const core = @import("../filters/bilateral_direct.zig");
const residency = @import("residency.zig");

const vs = vapoursynth.vapoursynth4;
const ZAPI = vapoursynth.ZAPI;

const allocator = core.allocator;

pub const filter_name = "BilateralDirect";
pub const residency_mode = residency.Mode.dual;
pub const cpu_params = "clip:vnode;sigma_spatial:float[]:opt;sigma_color:float[]:opt;" ++
    "radius:int[]:opt;ref:vnode:opt;planes:int[]:opt:empty;use_shared_memory:int:opt;";
pub const params = residency.dualParams(cpu_params);
pub const return_type = residency.dual_return;
pub const create = residency.dispatch(filter_name, &.{ "clip", "ref" }, createCpu, struct {
    fn f() residency.CreateFn {
        return @import("../vk/filters/bilateral.zig").create;
    }
}.f);

const Data = struct {
    node: ?*vs.Node = null,
    ref_node: ?*vs.Node = null,
    vi: vs.VideoInfo = undefined,
    process: [3]bool = .{ true, true, true },
    cfg: core.Config = .{},

    fn deinit(self: *Data, vsapi: *const vs.API) void {
        self.cfg.deinit();
        if (self.ref_node) |rn| vsapi.freeNode.?(rn);
        if (self.node) |n| vsapi.freeNode.?(n);
    }
};

fn Filter(comptime T: type, comptime join: bool) type {
    return struct {
        pub fn getFrame(
            n: c_int,
            activation_reason: vs.ActivationReason,
            instance_data: ?*anyopaque,
            _: ?*?*anyopaque,
            frame_ctx: ?*vs.FrameContext,
            core_ptr: ?*vs.Core,
            vsapi: ?*const vs.API,
        ) callconv(.c) ?*const vs.Frame {
            const d: *Data = @ptrCast(@alignCast(instance_data));
            const zapi = ZAPI.init(vsapi, core_ptr, frame_ctx);

            if (activation_reason == .Initial) {
                zapi.requestFrameFilter(n, d.node);
                if (comptime join) zapi.requestFrameFilter(n, d.ref_node);
                return null;
            }
            if (activation_reason != .AllFramesReady) return null;

            const src = zapi.initZFrame(d.node, n);
            defer src.deinit();
            const ref = if (comptime join) zapi.initZFrame(d.ref_node, n) else src;
            defer if (comptime join) ref.deinit();

            const dst = src.newVideoFrameCopyPlanes(d.process);

            const num_planes: usize = @intCast(d.vi.format.numPlanes);
            for (0..num_planes) |p| {
                if (!d.process[p]) continue;
                const w, const h, const dst_stride = dst.getDimensions(T, p).tuple();
                const src_stride = src.getStride(T, p);
                const ref_stride = if (comptime join) ref.getStride(T, p) else src_stride;
                const srcp = src.getReadSlice(T, p);
                const refp = if (comptime join) ref.getReadSlice(T, p) else srcp;
                const dstp = dst.getWriteSlice(T, p);
                core.processPlane(
                    T,
                    join,
                    &d.cfg,
                    p,
                    srcp.ptr,
                    refp.ptr,
                    dstp.ptr,
                    w,
                    h,
                    src_stride,
                    ref_stride,
                    dst_stride,
                ) catch {
                    dst.deinit();
                    zapi.setFilterError(filter_name ++ ": out of memory");
                    return null;
                };
            }

            return dst.frame;
        }
    };
}

fn free(instance_data: ?*anyopaque, _: ?*vs.Core, vsapi: ?*const vs.API) callconv(.c) void {
    const d: *Data = @ptrCast(@alignCast(instance_data));
    d.deinit(vsapi.?);
    allocator.destroy(d);
}

fn selectGetFrame(comptime is_float: bool, bits: i32, join: bool) vs.FilterGetFrame {
    if (is_float) {
        return switch (bits) {
            16 => if (join) &Filter(f16, true).getFrame else &Filter(f16, false).getFrame,
            else => if (join) &Filter(f32, true).getFrame else &Filter(f32, false).getFrame,
        };
    } else {
        return switch (bits) {
            8 => if (join) &Filter(u8, true).getFrame else &Filter(u8, false).getFrame,
            else => if (join) &Filter(u16, true).getFrame else &Filter(u16, false).getFrame,
        };
    }
}

pub fn createCpu(in: ?*const vs.Map, out: ?*vs.Map, _: ?*anyopaque, core_ptr: ?*vs.Core, vsapi: ?*const vs.API) callconv(.c) void {
    var d: Data = .{};
    var keep = false;
    defer if (!keep) d.deinit(vsapi.?);

    const zapi = ZAPI.init(vsapi, core_ptr, null);
    const map_in = zapi.initZMap(in);
    const map_out = zapi.initZMap(out);

    d.node, const vi_in = map_in.getNodeVi("clip").?;
    d.vi = vi_in.*;
    d.ref_node = map_in.getNode("ref");
    if (d.ref_node == d.node) {
        zapi.freeNode(d.ref_node);
        d.ref_node = null;
    }

    const vf = d.vi.format;
    const depth_ok = (vf.sampleType == .Integer and vf.bitsPerSample >= 8 and vf.bitsPerSample <= 16) or
        (vf.sampleType == .Float and (vf.bitsPerSample == 16 or vf.bitsPerSample == 32));
    const fam_ok = vf.colorFamily == .Gray or vf.colorFamily == .YUV or vf.colorFamily == .RGB;
    if (!depth_ok or !fam_ok or !d.vi.isConstant()) {
        map_out.setError(filter_name ++ ": only constant format 8-16 bit integer and 16/32 bit float Gray/YUV/RGB input is supported.");
        return;
    }

    if (d.ref_node) |rn| {
        const ref_vi = zapi.getVideoInfo(rn);
        if (!ref_vi.isConstant()) {
            map_out.setError(filter_name ++ ": \"ref\" clip must have constant format.");
            return;
        }
        if (d.vi.width != ref_vi.width or d.vi.height != ref_vi.height or
            vf.colorFamily != ref_vi.format.colorFamily or
            vf.sampleType != ref_vi.format.sampleType or
            vf.bitsPerSample != ref_vi.format.bitsPerSample or
            vf.subSamplingW != ref_vi.format.subSamplingW or
            vf.subSamplingH != ref_vi.format.subSamplingH)
        {
            map_out.setError(filter_name ++ ": \"ref\" must have the same format and dimensions as \"clip\".");
            return;
        }
        if (ref_vi.numFrames < d.vi.numFrames) {
            map_out.setError(filter_name ++ ": \"ref\" clip has fewer frames than \"clip\".");
            return;
        }
    }

    const ssw: u5 = @intCast(vf.subSamplingW);
    const ssh: u5 = @intCast(vf.subSamplingH);

    // sigma_spatial: per-plane with subsampling-scaled chroma default.
    hz.checkArrayLen(map_in, "sigma_spatial", 3, filter_name, map_out) catch return;
    const n_sp = map_in.numElements("sigma_spatial") orelse 0;
    var sigma_spatial: [3]f32 = undefined;
    for (0..3) |i| {
        if (i < n_sp) {
            const v = map_in.getAt(f64, "sigma_spatial", @intCast(i)).?;
            hz.checkFinite(v, filter_name, "sigma_spatial", @intCast(i), map_out) catch return;
            if (v < 0.0 or v > core.max_sigma) {
                hz.setArgError(map_out, "{s}: sigma_spatial[{d}] must be in 0..{d}.", .{ filter_name, i, core.max_sigma });
                return;
            }
            sigma_spatial[i] = @floatCast(v);
        } else if (i == 0) {
            sigma_spatial[0] = 3.0;
        } else if (i == 1) {
            sigma_spatial[1] = core.chromaSigmaDefault(sigma_spatial[0], ssw, ssh);
        } else {
            sigma_spatial[2] = sigma_spatial[1];
        }
    }

    // sigma_color: per-plane, repeating the last given value (default 0.02).
    hz.checkArrayLen(map_in, "sigma_color", 3, filter_name, map_out) catch return;
    const n_sc = map_in.numElements("sigma_color") orelse 0;
    var sigma_color: [3]f32 = @splat(0.02);
    var last_sc: f32 = 0.02;
    for (0..n_sc) |i| {
        const v = map_in.getAt(f64, "sigma_color", @intCast(i)).?;
        hz.checkFinite(v, filter_name, "sigma_color", @intCast(i), map_out) catch return;
        if (v < 0.0 or v > core.max_sigma) {
            hz.setArgError(map_out, "{s}: sigma_color[{d}] must be in 0..{d}.", .{ filter_name, i, core.max_sigma });
            return;
        }
        last_sc = @floatCast(v);
        sigma_color[i] = last_sc;
    }
    for (n_sc..3) |i| sigma_color[i] = last_sc;

    // radius: per-plane; unspecified planes derive from their sigma_spatial.
    hz.checkArrayLen(map_in, "radius", 3, filter_name, map_out) catch return;
    const n_rad = map_in.numElements("radius") orelse 0;
    var radius: [3]u32 = undefined;
    for (0..3) |i| {
        if (i < n_rad) {
            const v = map_in.getAt(i64, "radius", @intCast(i)).?;
            if (v <= 0 or v > core.max_radius) {
                hz.setArgError(map_out, "{s}: radius must be 1..{d}.", .{ filter_name, core.max_radius });
                return;
            }
            radius[i] = @intCast(v);
        } else {
            radius[i] = core.defaultRadius(sigma_spatial[i]);
        }
    }

    const num_planes: usize = @intCast(vf.numPlanes);
    for (num_planes..3) |p| d.process[p] = false;
    hz.mapGetPlanes(map_in, map_out, &.{}, &d.process, vf.numPlanes, filter_name, &zapi) catch return;

    const eps = math.floatEps(f32);
    var any_proc = false;
    for (0..num_planes) |p| {
        d.process[p] = d.process[p] and sigma_spatial[p] >= eps and sigma_color[p] >= eps;
        if (d.process[p]) any_proc = true;
    }
    if (!any_proc) {
        _ = map_out.consumeNode("clip", d.node.?, .Replace);
        d.node = null;
        return;
    }

    const is_float = vf.sampleType == .Float;
    d.cfg = core.Config.init(
        sigma_spatial,
        sigma_color,
        radius,
        d.process,
        is_float,
        @intCast(vf.bitsPerSample),
    ) catch |err| switch (err) {
        error.RadiusTooLarge => {
            map_out.setError(filter_name ++ ": radius > 128 with large sigma_spatial is not supported; use BilateralRecursive for broad spatial sigmas.");
            return;
        },
        error.OutOfMemory => {
            map_out.setError(filter_name ++ ": out of memory building tap table.");
            return;
        },
    };

    const has_ref = d.ref_node != null;
    const data = allocator.create(Data) catch {
        map_out.setError(filter_name ++ ": out of memory.");
        return;
    };
    data.* = d;
    keep = true;

    const deps = [_]vs.FilterDependency{
        .{ .source = data.node, .requestPattern = .StrictSpatial },
        .{ .source = data.ref_node, .requestPattern = .StrictSpatial },
    };
    const ndeps: usize = if (has_ref) 2 else 1;
    const get_frame = if (is_float)
        selectGetFrame(true, vf.bitsPerSample, has_ref)
    else
        selectGetFrame(false, vf.bytesPerSample * 8, has_ref);

    zapi.createVideoFilter(out, filter_name, &data.vi, get_frame, free, .Parallel, deps[0..ndeps], data);
    if (map_out.getError() != null) free(data, core_ptr, vsapi);
}
