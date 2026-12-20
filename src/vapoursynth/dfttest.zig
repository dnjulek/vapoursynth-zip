//! VapourSynth adapter for `vszip.DFTTest`.
//!
//! 2D/3D frequency-domain denoiser (`sbsize=16`, `tbsize` in `{1, 3, 5, 7}`)
//! supporting constant 8–16-bit integer, 16-bit half-float, and 32-bit float
//! Gray/YUV/RGB clips. Unprocessed planes are aliased zero-copy.

const std = @import("std");
const vapoursynth = @import("vapoursynth");

const common = @import("../common.zig");
const hz = @import("../helper.zig");
const core = @import("../filters/dfttest.zig");
const residency = @import("residency.zig");

const vs = vapoursynth.vapoursynth4;
const ZAPI = vapoursynth.ZAPI;

const allocator = core.allocator;
const Scratch = core.Scratch;

pub const filter_name = "DFTTest";
pub const residency_mode = residency.Mode.dual;
pub const cpu_params = "clip:vnode;ftype:int:opt;sigma:float:opt;sigma2:float:opt;pmin:float:opt;" ++
    "pmax:float:opt;sbsize:int:opt;sosize:int:opt;tbsize:int:opt;swin:int:opt;" ++
    "twin:int:opt;sbeta:float:opt;tbeta:float:opt;zmean:int:opt;f0beta:float:opt;" ++
    "slocation:float[]:opt;ssx:float[]:opt;ssy:float[]:opt;sst:float[]:opt;" ++
    "ssystem:int:opt;planes:int[]:opt;";
pub const params = residency.dualParams(cpu_params);
pub const return_type = residency.dual_return;
pub const create = residency.dispatch(filter_name, &.{"clip"}, createCpu, struct {
    fn f() residency.CreateFn {
        return @import("../vk/filters/dfttest.zig").create;
    }
}.f);

const Data = struct {
    node: ?*vs.Node = null,
    vi: vs.VideoInfo = undefined,
    process: [3]bool = .{ true, true, true },
    max_plane_w: usize = 0,
    tab: core.Tables = .{},

    pool_lock: std.Io.Mutex = .init,
    pool: std.ArrayList(*Scratch) = .empty,

    fn deinit(self: *Data, vsapi: *const vs.API) void {
        for (self.pool.items) |s| core.freeScratch(s);
        self.pool.deinit(allocator);
        self.tab.deinit();
        if (self.node) |n| vsapi.freeNode.?(n);
    }

    fn acquireScratch(self: *Data) error{OutOfMemory}!*Scratch {
        {
            self.pool_lock.lockUncancelable(core.io);
            defer self.pool_lock.unlock(core.io);
            if (self.pool.pop()) |s| return s;
        }
        return core.allocScratch(self.max_plane_w, self.tab.tw, self.tab.block_step);
    }

    fn releaseScratch(self: *Data, s: *Scratch) void {
        self.pool_lock.lockUncancelable(core.io);
        defer self.pool_lock.unlock(core.io);
        self.pool.append(allocator, s) catch core.freeScratch(s);
    }
};

fn Filter(comptime T: type) type {
    return struct {
        const In = core.PlaneIn(T);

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

            const r: i64 = d.tab.radius;
            const tw: usize = d.tab.tw;
            const nf: i32 = d.vi.numFrames;

            if (activation_reason == .Initial) {
                var prev_idx: i32 = -1;
                for (0..tw) |t| {
                    const idx = common.clampFrame(n, @as(i64, @intCast(t)) - r, nf);
                    if (idx == prev_idx) continue;
                    prev_idx = idx;
                    zapi.requestFrameFilter(idx, d.node);
                }
                return null;
            }
            if (activation_reason != .AllFramesReady) return null;

            const ZF = @TypeOf(zapi.initZFrame(d.node, n));
            var unique_frames: [7]ZF = undefined;
            var frame_idx: [7]usize = undefined;
            var n_uniq: usize = 0;
            defer for (unique_frames[0..n_uniq]) |f| f.deinit();

            var prev_idx: i32 = -1;
            for (0..tw) |t| {
                const idx = common.clampFrame(n, @as(i64, @intCast(t)) - r, nf);
                if (t > 0 and idx == prev_idx) {
                    frame_idx[t] = frame_idx[t - 1];
                    continue;
                }
                prev_idx = idx;
                unique_frames[n_uniq] = zapi.initZFrame(d.node, idx);
                frame_idx[t] = n_uniq;
                n_uniq += 1;
            }

            const center = unique_frames[frame_idx[d.tab.radius]];
            const dst = center.newVideoFrameCopyPlanes(d.process);

            const scratch = d.acquireScratch() catch return hz.frameOom(&zapi, filter_name, dst);
            defer d.releaseScratch(scratch);

            var src_planes: [7]In = undefined;
            var plane: u32 = 0;
            while (plane < d.vi.format.numPlanes) : (plane += 1) {
                if (!d.process[plane]) continue;
                const w, const h, const dst_stride = dst.getDimensions(T, plane).tuple();
                const dstp = dst.getWriteSlice(T, plane);
                for (0..tw) |t| {
                    const sf = unique_frames[frame_idx[t]];
                    src_planes[t] = .{
                        .ptr = sf.getReadSlice(T, plane).ptr,
                        .stride = sf.getStride(T, plane),
                    };
                }
                core.processPlane(T, &d.tab, scratch, src_planes[0..tw], dstp.ptr, dst_stride, w, h);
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

    hz.mapGetPlanes(map_in, map_out, &.{}, &d.process, vf.numPlanes, filter_name, &zapi) catch return;

    const args: core.Args = .{
        .ftype = map_in.get(i64, "ftype") orelse 0,
        .sigma = map_in.get(f64, "sigma") orelse 8.0,
        .sigma2 = map_in.get(f64, "sigma2") orelse 8.0,
        .pmin = map_in.get(f64, "pmin") orelse 0.0,
        .pmax = map_in.get(f64, "pmax") orelse 500.0,
        .sbsize = map_in.get(i64, "sbsize") orelse 16,
        .sosize = map_in.get(i64, "sosize") orelse 12,
        .tbsize = map_in.get(i64, "tbsize") orelse 3,
        .swin = map_in.get(i64, "swin") orelse 0,
        .twin = map_in.get(i64, "twin") orelse 7,
        .sbeta = map_in.get(f64, "sbeta") orelse 2.5,
        .tbeta = map_in.get(f64, "tbeta") orelse 2.5,
        .zmean = map_in.get(bool, "zmean") orelse true,
        .f0beta = map_in.get(f64, "f0beta") orelse 1.0,
        .ssystem = map_in.get(i64, "ssystem") orelse 0,
        .slocation = map_in.get([]const f64, "slocation"),
        .ssx = map_in.get([]const f64, "ssx"),
        .ssy = map_in.get([]const f64, "ssy"),
        .sst = map_in.get([]const f64, "sst"),
    };

    const num_planes: usize = @intCast(vf.numPlanes);
    const sub_w: u5 = @intCast(vf.subSamplingW);
    const sub_h: u5 = @intCast(vf.subSamplingH);
    const is_float = vf.sampleType == .Float;

    d.tab = core.Tables.init(
        args,
        is_float,
        @intCast(vf.bitsPerSample),
        num_planes,
        d.vi.width,
        d.vi.height,
        sub_w,
        sub_h,
        d.process,
    ) catch |err| {
        hz.setArgError(map_out, "{s}: {s}", .{ filter_name, core.tables.errorMessage(err) });
        return;
    };

    for (0..num_planes) |pi| {
        if (!d.process[pi]) continue;
        const pw: usize = @intCast(if (pi == 0) d.vi.width else d.vi.width >> sub_w);
        d.max_plane_w = @max(d.max_plane_w, pw);
    }

    const data = allocator.create(Data) catch {
        map_out.setError(filter_name ++ ": out of memory.");
        return;
    };
    data.* = d;
    keep = true;

    const deps = [_]vs.FilterDependency{.{
        .source = data.node,
        .requestPattern = if (data.tab.radius > 0) .General else .StrictSpatial,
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
