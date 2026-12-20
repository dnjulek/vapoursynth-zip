const std = @import("std");
const math = std.math;
const vapoursynth = @import("vapoursynth");
const zon = @import("zon");

const hz = @import("../helper.zig");
const core = @import("../filters/nnedi3.zig");
const residency = @import("residency.zig");

const vs = vapoursynth.vapoursynth4;
const vsh = vapoursynth.vshelper;
const ZAPI = vapoursynth.ZAPI;

const allocator = core.allocator;
const Scratch = core.Scratch;

pub const filter_name = "NNEDI3";
pub const residency_mode = residency.Mode.dual;
pub const cpu_params = "clip:vnode;field:int;dh:int:opt;planes:int[]:opt;nsize:int:opt;nns:int:opt;qual:int:opt;etype:int:opt;pscrn:int:opt;int16_predictor:int:opt;";
pub const params = residency.dualParams(cpu_params);
pub const return_type = residency.dual_return;
pub const create = residency.dispatch(filter_name, &.{"clip"}, createCpu, struct {
    fn f() residency.CreateFn {
        return createGpu;
    }
}.f);

fn createGpu(in: ?*const vs.Map, out: ?*vs.Map, _: ?*anyopaque, core_ptr: ?*vs.Core, vsapi: ?*const vs.API) callconv(.c) void {
    const zapi = ZAPI.init(vsapi, core_ptr, null);
    const map_out = zapi.initZMap(out);
    var raw = acquireWeights(&zapi, map_out) catch return;
    defer raw.deinit();
    @import("../vk/filters/nnedi3.zig").createWithWeights(in, out, core_ptr, vsapi, raw.bytes);
}

const Data = struct {
    node: ?*vs.Node = null,
    vi: vs.VideoInfo = undefined,
    process: [3]bool = .{ true, true, true },
    // Deliberately held for the filter's lifetime so multi-node scripts (e.g. QTGMC)
    // share one verified 13.6 MiB raw buffer instead of re-hashing on each create().
    raw_weights: core.weights.RawHandle = .{},
    k: core.Data = .{},

    pool_lock: std.Io.Mutex = .init,
    pool: std.ArrayList(*Scratch) = .empty,

    fn deinit(self: *Data, vsapi: *const vs.API) void {
        for (self.pool.items) |s| core.freeScratch(s);
        self.pool.deinit(allocator);
        self.k.deinit();
        self.raw_weights.deinit();
        if (self.node) |n| vsapi.freeNode.?(n);
    }

    fn acquireScratch(self: *Data, w: usize) error{OutOfMemory}!*Scratch {
        {
            self.pool_lock.lockUncancelable(core.io);
            defer self.pool_lock.unlock(core.io);
            if (self.pool.pop()) |s| return s;
        }
        return core.allocScratch(w);
    }

    fn releaseScratch(self: *Data, s: *Scratch) void {
        self.pool_lock.lockUncancelable(core.io);
        defer self.pool_lock.unlock(core.io);
        self.pool.append(allocator, s) catch core.freeScratch(s);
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
            const src_n: c_int = if (d.k.field > 1) @divTrunc(n, 2) else n;

            if (activation_reason == .Initial) {
                zapi.requestFrameFilter(src_n, d.node);
            } else if (activation_reason == .AllFramesReady) {
                const src = zapi.initZFrame(d.node, src_n);
                defer src.deinit();

                const dst = if (d.k.dh)
                    src.newVideoFrame(.{ .height = d.vi.height })
                else
                    src.newVideoFrameCopyPlanes(d.process);

                const src_props = src.getPropertiesRO();
                const default_parity: u1 = if (d.k.field == 0 or d.k.field == 2) 1 else 0;
                var parity: u1 = default_parity;
                if (d.k.dh) {
                    if (src_props.getReservedProp(.Field)) |f| parity = @intFromBool(f != 0);
                } else if (d.k.field > 1) {
                    parity = switch (src_props.getReservedProp(.FieldBased) orelse .PROGRESSIVE) {
                        .BOTTOM => 1,
                        .TOP => 0,
                        .PROGRESSIVE => default_parity,
                    };
                    if ((n & 1) != 0) parity ^= 1;
                }

                const p0_w: usize = @intCast(d.vi.width);
                const scratch = d.acquireScratch(p0_w) catch return hz.frameOom(&zapi, filter_name, dst);
                defer d.releaseScratch(scratch);

                var plane: u32 = 0;
                while (plane < d.vi.format.numPlanes) : (plane += 1) {
                    if (!d.process[plane]) continue;
                    const srcp = src.getReadSlice(T, plane);
                    const dstp = dst.getWriteSlice(T, plane);
                    const w, _, const src_stride = src.getDimensions(T, plane).tuple();
                    const dst_h = dst.getHeight(plane);
                    const dst_stride = dst.getStride(T, plane);
                    core.processPlane(T, &d.k, scratch, srcp.ptr, src_stride, dstp.ptr, dst_stride, w, dst_h, parity);
                }

                const dst_props = dst.getPropertiesRW();
                dst_props.setReservedProp(.FieldBased, .PROGRESSIVE);
                dst_props.deleteReservedProp(.Field);
                if (d.k.field > 1) {
                    var duration_num = dst_props.getReservedProp(.DurationNum);
                    var duration_den = dst_props.getReservedProp(.DurationDen);
                    if (duration_num != null and duration_den != null) {
                        vsh.muldivRational(&duration_num.?, &duration_den.?, 1, 2);
                        dst_props.setReservedProp(.DurationNum, duration_num.?);
                        dst_props.setReservedProp(.DurationDen, duration_den.?);
                    }
                }

                return dst.frame;
            }

            return null;
        }
    };
}

fn free(instance_data: ?*anyopaque, _: ?*vs.Core, vsapi: ?*const vs.API) callconv(.c) void {
    const d: *Data = @ptrCast(@alignCast(instance_data));
    d.deinit(vsapi.?);
    allocator.destroy(d);
}

fn acquireWeights(zapi: *const ZAPI, map_out: ZAPI.ZMap(?*vs.Map)) error{WeightsFailed}!core.weights.RawHandle {
    if (comptime zon.embed_weights) {
        return core.weights.RawHandle.fromEmbedded(@embedFile("../assets/nnedi3_weights.bin"));
    }
    const plugin = zapi.vsapi.getPluginByID.?("com.julek.vszip", zapi.core) orelse {
        map_out.setError(filter_name ++ ": failed to resolve plugin path for nnedi3_weights.bin.");
        return error.WeightsFailed;
    };
    const raw_path = zapi.vsapi.getPluginPath.?(plugin) orelse {
        map_out.setError(filter_name ++ ": plugin path unavailable for nnedi3_weights.bin.");
        return error.WeightsFailed;
    };
    const plugin_path = std.mem.span(raw_path);
    const dir = std.fs.path.dirname(plugin_path) orelse ".";
    const weights_path = std.fs.path.join(allocator, &.{ dir, "nnedi3_weights.bin" }) catch {
        map_out.setError(filter_name ++ ": out of memory.");
        return error.WeightsFailed;
    };
    defer allocator.free(weights_path);

    return core.weights.acquireFile(weights_path) catch |err| {
        switch (err) {
            error.OpenFailed => hz.setArgError(map_out, "{s}: failed to open weights file '{s}'.", .{ filter_name, weights_path }),
            error.ReadFailed => hz.setArgError(map_out, "{s}: failed to read weights file '{s}'.", .{ filter_name, weights_path }),
            error.InvalidWeights => hz.setArgError(map_out, "{s}: invalid or corrupted weights file '{s}'.", .{ filter_name, weights_path }),
            error.OutOfMemory => map_out.setError(filter_name ++ ": out of memory."),
        }
        return error.WeightsFailed;
    };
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
    if (!depth_ok or !d.vi.isConstant()) {
        map_out.setError(filter_name ++ ": only constant format 8-16 bit integer and 16/32 bit float input is supported.");
        return;
    }

    hz.mapGetPlanes(map_in, map_out, &.{}, &d.process, vf.numPlanes, filter_name, &zapi) catch return;

    const args: core.Data.Args = .{
        .field = map_in.get(i32, "field") orelse 0,
        .dh = map_in.get(bool, "dh") orelse false,
        .nsize = map_in.get(i32, "nsize") orelse 6,
        .nns = map_in.get(i32, "nns") orelse 1,
        .qual = map_in.get(i32, "qual") orelse 1,
        .etype = map_in.get(i32, "etype") orelse 0,
        .pscrn = map_in.get(i32, "pscrn") orelse 2,
        .int16_predictor = map_in.get(bool, "int16_predictor") orelse true,
    };

    const num_planes: usize = @intCast(vf.numPlanes);
    const sub_h: u5 = @intCast(vf.subSamplingH);
    if (core.Data.check(args, num_planes, d.vi.height, sub_h, d.process)) |msg| {
        hz.setArgError(map_out, "{s}: {s}", .{ filter_name, msg });
        return;
    }

    if (args.field > 1) {
        if (d.vi.numFrames > math.maxInt(i32) / 2) {
            map_out.setError(filter_name ++ ": resulting clip is too long.");
            return;
        }
        d.vi.numFrames *= 2;
        if (d.vi.fpsNum != 0) {
            vsh.muldivRational(&d.vi.fpsNum, &d.vi.fpsDen, 2, 1);
        }
    }
    if (args.dh) {
        d.vi.height *= 2;
    }

    d.raw_weights = acquireWeights(&zapi, map_out) catch return;

    const is_float = vf.sampleType == .Float;
    d.k = core.Data.init(args, is_float, @intCast(vf.bitsPerSample), d.raw_weights.bytes) catch |err| {
        switch (err) {
            error.InvalidWeights => map_out.setError(filter_name ++ ": invalid or corrupted weights file."),
            error.OutOfMemory => map_out.setError(filter_name ++ ": out of memory."),
        }
        return;
    };

    const data = allocator.create(Data) catch {
        map_out.setError(filter_name ++ ": out of memory.");
        return;
    };
    data.* = d;
    keep = true;

    const deps = [_]vs.FilterDependency{.{
        .source = data.node,
        .requestPattern = if (data.k.field > 1) .General else .StrictSpatial,
    }};
    const get_frame: vs.FilterGetFrame = if (is_float) switch (vf.bitsPerSample) {
        16 => &Filter(f16).getFrame,
        else => &Filter(f32).getFrame,
    } else switch (vf.bytesPerSample) {
        1 => &Filter(u8).getFrame,
        else => &Filter(u16).getFrame,
    };
    zapi.createVideoFilter(out, filter_name, &data.vi, get_frame, free, .Parallel, &deps, data);
}
