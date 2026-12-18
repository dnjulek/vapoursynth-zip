const std = @import("std");
const math = std.math;

const filter = @import("../filters/planeaverage.zig");
const hz = @import("../helper.zig");
const vszip = @import("../vszip.zig");

const vapoursynth = vszip.vapoursynth;
const vs = vapoursynth.vapoursynth4;
const ZAPI = vapoursynth.ZAPI;

const allocator = std.heap.c_allocator;
pub const filter_name = "PlaneAverage";
pub const params = "clipa:vnode;exclude:int[];clipb:vnode:opt;planes:int[]:opt;prop:data:opt;";

const Data = struct {
    node1: ?*vs.Node = null,
    node2: ?*vs.Node = null,
    vi: *const vs.VideoInfo = undefined,
    exclude: filter.Exclude = undefined,
    peak: f32 = 0,
    planes: [3]bool = .{ true, false, false },
    prop: StringProp = undefined,
};

const StringProp = struct {
    d: [:0]u8,
    a: [:0]u8,
};

fn PlaneAverage(comptime T: type, comptime refb: bool) type {
    return struct {
        pub fn getFrame(n: c_int, activation_reason: vs.ActivationReason, instance_data: ?*anyopaque, _: ?*?*anyopaque, frame_ctx: ?*vs.FrameContext, core: ?*vs.Core, vsapi: ?*const vs.API) callconv(.c) ?*const vs.Frame {
            const d: *Data = @ptrCast(@alignCast(instance_data));
            const zapi = ZAPI.init(vsapi, core, frame_ctx);

            if (activation_reason == .Initial) {
                zapi.requestFrameFilter(n, d.node1);
                if (refb) zapi.requestFrameFilter(n, d.node2);
            } else if (activation_reason == .AllFramesReady) {
                const src = zapi.initZFrame(d.node1, n);
                const ref = if (refb) zapi.initZFrame(d.node2, n);
                const dst = src.copyFrame();
                const props = dst.getPropertiesRW();
                props.deleteKey(d.prop.d);
                props.deleteKey(d.prop.a);

                var plane: u32 = 0;
                while (plane < d.vi.format.numPlanes) : (plane += 1) {
                    if (!(d.planes[plane])) continue;

                    const srcp = src.getReadSlice(T, plane);
                    const w, const h, const stride = src.getDimensions(T, plane).tuple();
                    var avg: f64 = undefined;

                    if (refb) {
                        const refp = ref.getReadSlice(T, plane);
                        const stats = filter.averageRef(T, srcp, refp, stride, w, h, d.exclude, d.peak);
                        props.setFloat(d.prop.d, stats.diff, .Append);
                        avg = stats.avg;
                    } else {
                        avg = filter.average(T, srcp, stride, w, h, d.exclude, d.peak);
                    }

                    props.setFloat(d.prop.a, avg, .Append);
                }

                src.deinit();
                if (refb) ref.deinit();

                return dst.frame;
            }

            return null;
        }
    };
}

fn planeAverageFree(instance_data: ?*anyopaque, core: ?*vs.Core, vsapi: ?*const vs.API) callconv(.c) void {
    const d: *Data = @ptrCast(@alignCast(instance_data));
    const zapi = ZAPI.init(vsapi, core, null);

    switch (d.exclude) {
        .i => allocator.free(d.exclude.i),
        .f => allocator.free(d.exclude.f),
    }

    allocator.free(d.prop.d);
    allocator.free(d.prop.a);

    if (d.node2) |node| zapi.freeNode(node);
    zapi.freeNode(d.node1);
    allocator.destroy(d);
}

pub fn create(in: ?*const vs.Map, out: ?*vs.Map, _: ?*anyopaque, core: ?*vs.Core, vsapi: ?*const vs.API) callconv(.c) void {
    var d: Data = .{};

    const zapi = ZAPI.init(vsapi, core, null);
    const map_in = zapi.initZMap(in);
    const map_out = zapi.initZMap(out);
    d.node1, d.vi = map_in.getNodeVi("clipa").?;
    const dt = hz.DataType.select(map_out, d.node1, d.vi, filter_name, true) catch return;

    d.node2 = map_in.getNode("clipb");
    const refb = d.node2 != null;
    const nodes = [_]?*vs.Node{ d.node1, d.node2 };
    if (refb) {
        hz.compareNodes(map_out, &nodes, .BIGGER_THAN, filter_name, &zapi) catch return;
    }

    hz.mapGetPlanes(map_in, map_out, &nodes, &d.planes, d.vi.format.numPlanes, filter_name, &zapi) catch return;
    d.peak = @floatFromInt(math.shl(u64, 1, d.vi.format.bitsPerSample) - 1);

    const prop_in = map_in.getData("prop", 0) orelse "psm";
    d.prop = .{
        .d = allocator.printSentinel("{s}Diff", .{prop_in}, 0) catch unreachable,
        .a = allocator.printSentinel("{s}Avg", .{prop_in}, 0) catch unreachable,
    };

    const exclude_in = map_in.getIntArray("exclude");
    if (exclude_in) |ein| {
        if (d.vi.format.sampleType == .Float) {
            d.exclude = filter.Exclude{ .f = allocator.alloc(f32, ein.len) catch unreachable };
            for (d.exclude.f, ein) |*df, *ei| {
                df.* = @floatFromInt(ei.*);
            }
        } else if (dt == .U32) {
            map_out.setError(filter_name ++ ": exclude is not supported for 32-bit integer clips.");
            allocator.free(d.prop.d);
            allocator.free(d.prop.a);
            if (d.node2) |node| zapi.freeNode(node);
            zapi.freeNode(d.node1);
            return;
        } else {
            // The kernels compare the i32-widened pixel against i32 excludes,
            // so a value outside T's storage range can never match — strip
            // them here (the conventional never-match sentinel is
            // exclude=[-1]) so getFrame takes the compare-free fast path on
            // an empty slice.
            const tmax: i64 = if (dt == .U8) math.maxInt(u8) else math.maxInt(u16);
            var m: usize = 0;
            for (ein) |e| {
                if (e >= 0 and e <= tmax) m += 1;
            }
            d.exclude = filter.Exclude{ .i = allocator.alloc(i32, m) catch unreachable };
            var idx: usize = 0;
            for (ein) |e| {
                if (e >= 0 and e <= tmax) {
                    d.exclude.i[idx] = @intCast(e);
                    idx += 1;
                }
            }
        }
    }

    const data: *Data = allocator.create(Data) catch unreachable;
    data.* = d;

    const rp2: vs.RequestPattern = if (refb and (d.vi.numFrames <= zapi.getVideoInfo(d.node2).numFrames)) .StrictSpatial else .FrameReuseLastOnly;
    const deps = [_]vs.FilterDependency{
        .{ .source = d.node1, .requestPattern = .StrictSpatial },
        .{ .source = d.node2, .requestPattern = rp2 },
    };

    const gf: vs.FilterGetFrame = hz.selectRefFilter(PlaneAverage, dt, refb, true);

    const ndeps: usize = if (refb) 2 else 1;
    zapi.createVideoFilter(out, filter_name, d.vi, gf, planeAverageFree, .Parallel, deps[0..ndeps], data);
}
