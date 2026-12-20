//! VapourSynth adapter for `vszip.DebandPlacebo`.
//!
//! CPU SIMD port of libplacebo radial debanding supporting constant 8–16-bit
//! integer, 16-bit half-float, and 32-bit float Gray/YUV/RGB clips. Unprocessed
//! planes are aliased zero-copy; `planes=[]` passes through the input node.

const std = @import("std");
const math = std.math;
const vapoursynth = @import("vapoursynth");

const hz = @import("../helper.zig");
const core = @import("../filters/deband_placebo.zig");
const residency = @import("residency.zig");

const vs = vapoursynth.vapoursynth4;
const ZAPI = vapoursynth.ZAPI;

const allocator = core.allocator;

pub const filter_name = "DebandPlacebo";
pub const residency_mode = residency.Mode.dual;
pub const cpu_params = "clip:vnode;iterations:int[]:opt;threshold:float[]:opt;radius:float[]:opt;" ++
    "grain:float[]:opt;planes:int[]:opt:empty;dither:int:opt;dither_algo:int:opt;";
pub const params = residency.dualParams(cpu_params);
pub const return_type = residency.dual_return;
pub const create = residency.dispatch(filter_name, &.{"clip"}, createCpu, struct {
    fn f() residency.CreateFn {
        return @import("../vk/filters/deband.zig").create;
    }
}.f);

const Data = struct {
    node: ?*vs.Node = null,
    vi: vs.VideoInfo = undefined,
    process: [3]bool = .{ true, true, true },
    rank_plane: [3]usize = .{ 0, 1, 2 },
    n_proc: usize = 0,
    cfg: core.Config = .{},

    fn deinit(self: *Data, vsapi: *const vs.API) void {
        if (self.node) |n| vsapi.freeNode.?(n);
    }
};

fn Filter(comptime T: type) type {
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
                return null;
            }
            if (activation_reason != .AllFramesReady) return null;

            const src = zapi.initZFrame(d.node, n);
            defer src.deinit();
            const dst = src.newVideoFrameCopyPlanes(d.process);

            const frame_u: u32 = @bitCast(n);
            const n_proc_u: u32 = @intCast(d.n_proc);
            const zbase: u32 = frame_u *% n_proc_u;

            for (0..d.n_proc) |r| {
                const p = d.rank_plane[r];
                const w, const h, const dst_stride = dst.getDimensions(T, p).tuple();
                const src_stride = src.getStride(T, p);
                const srcp = src.getReadSlice(T, p);
                const dstp = dst.getWriteSlice(T, p);
                const zseed: u32 = (zbase +% @as(u32, @intCast(r))) & 0xFF;
                const apply_dither = (comptime T == u8) and d.cfg.dither_on and (r == 0);
                core.processPlane(
                    T,
                    &d.cfg,
                    p,
                    srcp.ptr,
                    dstp.ptr,
                    w,
                    h,
                    src_stride,
                    dst_stride,
                    zseed,
                    apply_dither,
                );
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

fn parseIntArray(map_in: ZAPI.ZMap(?*const vs.Map), map_out: ZAPI.ZMap(?*vs.Map), comptime key: [:0]const u8, default: u32, max_val: u32) ![3]u32 {
    var out: [3]u32 = @splat(default);
    const n = map_in.numElements(key) orelse return out;
    if (n > 3) {
        hz.setArgError(map_out, "{s}: {s} has too many elements (got {d}, max 3).", .{ filter_name, key, n });
        return error.ValidationError;
    }
    var last: u32 = default;
    for (0..n) |i| {
        const v = map_in.getAt(i64, key, @intCast(i)).?;
        if (v < 0 or v > max_val) {
            hz.setArgError(map_out, "{s}: {s} must be 0..{d}.", .{ filter_name, key, max_val });
            return error.ValidationError;
        }
        last = @intCast(v);
        out[i] = last;
    }
    for (n..3) |i| out[i] = last;
    return out;
}

fn parseFloatArray(map_in: ZAPI.ZMap(?*const vs.Map), map_out: ZAPI.ZMap(?*vs.Map), comptime key: [:0]const u8, default: f32) ![3]f32 {
    var out: [3]f32 = @splat(default);
    const n = map_in.numElements(key) orelse return out;
    if (n > 3) {
        hz.setArgError(map_out, "{s}: {s} has too many elements (got {d}, max 3).", .{ filter_name, key, n });
        return error.ValidationError;
    }
    var last: f32 = default;
    for (0..n) |i| {
        const v = map_in.getAt(f64, key, @intCast(i)).?;
        if (!math.isFinite(v) or v < 0.0 or v > core.max_param_float) {
            hz.setArgError(map_out, "{s}: {s} must be a finite value in 0..1e6.", .{ filter_name, key });
            return error.ValidationError;
        }
        last = @floatCast(v);
        out[i] = last;
    }
    for (n..3) |i| out[i] = last;
    return out;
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

    const vf = d.vi.format;
    const depth_ok = (vf.sampleType == .Integer and vf.bitsPerSample >= 8 and vf.bitsPerSample <= 16) or
        (vf.sampleType == .Float and (vf.bitsPerSample == 16 or vf.bitsPerSample == 32));
    const fam_ok = vf.colorFamily == .Gray or vf.colorFamily == .YUV or vf.colorFamily == .RGB;
    if (!depth_ok or !fam_ok or !d.vi.isConstant()) {
        map_out.setError(filter_name ++ ": only constant format 8-16 bit integer and 16/32 bit float Gray/YUV/RGB input is supported.");
        return;
    }

    const padded_w: u64 = @intCast(hz.ceilN(@intCast(d.vi.width), 64));
    const plane_elems: u64 = padded_w * @as(u64, @intCast(d.vi.height));
    if (plane_elems > math.maxInt(i32)) {
        map_out.setError(filter_name ++ ": plane dimensions exceed 32-bit addressing limit.");
        return;
    }

    const iterations = parseIntArray(map_in, map_out, "iterations", 1, core.max_iterations) catch return;
    const threshold = parseFloatArray(map_in, map_out, "threshold", 3.0) catch return;
    const radius = parseFloatArray(map_in, map_out, "radius", 16.0) catch return;
    const grain = parseFloatArray(map_in, map_out, "grain", 4.0) catch return;

    const dither = map_in.get(bool, "dither") orelse true;
    const dither_algo_i = map_in.get(i64, "dither_algo") orelse 0;
    if (dither_algo_i < 0 or dither_algo_i > 3) {
        map_out.setError(filter_name ++ ": dither_algo must be 0..3 (blue noise / bayer / ordered fixed / white noise).");
        return;
    }
    const dither_algo: core.DitherAlgo = @fromBackingInt(@intCast(@as(u32, @intCast(dither_algo_i))));

    const num_planes: usize = @intCast(vf.numPlanes);
    for (num_planes..3) |p| d.process[p] = false;
    hz.mapGetPlanes(map_in, map_out, &.{}, &d.process, vf.numPlanes, filter_name, &zapi) catch return;

    for (0..num_planes) |p| {
        if (d.process[p]) {
            d.rank_plane[d.n_proc] = p;
            d.n_proc += 1;
        }
    }
    if (d.n_proc == 0) {
        _ = map_out.consumeNode("clip", d.node.?, .Replace);
        d.node = null;
        return;
    }

    var plane_params: [3]core.PlaneParams = undefined;
    for (0..3) |p| {
        plane_params[p] = .{
            .iterations = iterations[p],
            .threshold = threshold[p],
            .radius = radius[p],
            .grain = grain[p],
        };
    }

    const is_float = vf.sampleType == .Float;
    const is_u8 = !is_float and vf.bytesPerSample == 1;
    d.cfg = core.Config.init(
        plane_params,
        is_u8,
        @intCast(vf.bitsPerSample),
        dither,
        dither_algo,
    );

    const data = allocator.create(Data) catch {
        map_out.setError(filter_name ++ ": out of memory.");
        return;
    };
    data.* = d;
    keep = true;

    const deps = [_]vs.FilterDependency{.{
        .source = data.node,
        .requestPattern = .StrictSpatial,
    }};
    const get_frame: vs.FilterGetFrame = if (is_float) switch (vf.bitsPerSample) {
        16 => &Filter(f16).getFrame,
        else => &Filter(f32).getFrame,
    } else switch (vf.bytesPerSample) {
        1 => &Filter(u8).getFrame,
        else => &Filter(u16).getFrame,
    };
    zapi.createVideoFilter(out, filter_name, &data.vi, get_frame, free, .Parallel, &deps, data);
    if (map_out.getError() != null) free(data, core_ptr, vsapi);
}
