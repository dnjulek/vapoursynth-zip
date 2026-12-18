const std = @import("std");
const math = std.math;

const hz = @import("../helper.zig");
const vszip = @import("../vszip.zig");

const vapoursynth = vszip.vapoursynth;
const vs = vapoursynth.vapoursynth4;
const ZAPI = vapoursynth.ZAPI;

const allocator = std.heap.c_allocator;
pub const filter_name = "AdaptiveBinarize";
pub const params = "clip:vnode;clip2:vnode;c:int:opt;";

const Data = struct {
    node: ?*vs.Node = null,
    node2: ?*vs.Node = null,
    vi: *const vs.VideoInfo = undefined,
    c: i16 = 0,
};

const vec_len = std.simd.suggestVectorLength(i16) orelse 16;
const IV = @Vector(vec_len, i16);
const u8_0: @Vector(vec_len, u8) = @splat(0);
const u8_255: @Vector(vec_len, u8) = @splat(255);

fn adaptiveBinarizeGetFrame(n: c_int, activation_reason: vs.ActivationReason, instance_data: ?*anyopaque, _: ?*?*anyopaque, frame_ctx: ?*vs.FrameContext, core: ?*vs.Core, vsapi: ?*const vs.API) callconv(.c) ?*const vs.Frame {
    const d: *Data = @ptrCast(@alignCast(instance_data));
    const zapi = ZAPI.init(vsapi, core, frame_ctx);

    if (activation_reason == .Initial) {
        zapi.requestFrameFilter(n, d.node);
        zapi.requestFrameFilter(n, d.node2);
    } else if (activation_reason == .AllFramesReady) {
        const src = zapi.initZFrame(d.node, n);
        const src2 = zapi.initZFrame(d.node2, n);

        defer src.deinit();
        defer src2.deinit();
        const dst = src.newVideoFrame(.{});

        var plane: u32 = 0;
        while (plane < d.vi.format.numPlanes) : (plane += 1) {
            var srcp = src.getReadSlice(u8, plane);
            var srcp2 = src2.getReadSlice(u8, plane);
            var dstp = dst.getWriteSlice(u8, plane);
            const w, const h, const stride = src.getDimensions(u8, plane).tuple();

            // tab[src1 + 255 - src2] == 255 exactly when src2 - src1 >= c
            const cv: IV = @splat(d.c);
            var y: u32 = 0;
            while (y < h) : (y += 1) {
                var x: u32 = 0;
                while (x + vec_len <= w) : (x += vec_len) {
                    const s1: IV = @intCast(@as(@Vector(vec_len, u8), srcp[x..][0..vec_len].*));
                    const s2: IV = @intCast(@as(@Vector(vec_len, u8), srcp2[x..][0..vec_len].*));
                    dstp[x..][0..vec_len].* = @select(u8, (s2 - s1) >= cv, u8_255, u8_0);
                }
                while (x < w) : (x += 1) {
                    dstp[x] = if (@as(i16, srcp2[x]) - @as(i16, srcp[x]) >= d.c) 255 else 0;
                }

                srcp = srcp[stride..];
                srcp2 = srcp2[stride..];
                dstp = dstp[stride..];
            }
        }

        const dst_prop = dst.getPropertiesRW();
        dst_prop.setReservedProp(.Range, .FULL);
        return dst.frame;
    }

    return null;
}

fn adaptiveBinarizeFree(instance_data: ?*anyopaque, core: ?*vs.Core, vsapi: ?*const vs.API) callconv(.c) void {
    const d: *Data = @ptrCast(@alignCast(instance_data));
    const zapi = ZAPI.init(vsapi, core, null);

    zapi.freeNode(d.node);
    zapi.freeNode(d.node2);
    allocator.destroy(d);
}

pub fn create(in: ?*const vs.Map, out: ?*vs.Map, _: ?*anyopaque, core: ?*vs.Core, vsapi: ?*const vs.API) callconv(.c) void {
    var d: Data = .{};
    const zapi = ZAPI.init(vsapi, core, null);
    const map_in = zapi.initZMap(in);
    const map_out = zapi.initZMap(out);

    d.node, d.vi = map_in.getNodeVi("clip").?;
    d.node2 = map_in.getNode("clip2");

    const nodes = [_]?*vs.Node{ d.node, d.node2 };
    hz.compareNodes(map_out, &nodes, .BIGGER_THAN, filter_name, &zapi) catch return;

    if ((d.vi.format.sampleType != .Integer) or (d.vi.format.bitsPerSample != 8)) {
        map_out.setError(filter_name ++ ": only 8 bit int format supported.");
        zapi.freeNode(d.node);
        zapi.freeNode(d.node2);
        return;
    }

    const c_param = map_in.get(i32, "c") orelse 3;
    // src2 - src1 ranges [-255, 255], so clamping keeps all comparisons intact
    d.c = @intCast(math.clamp(c_param, -256, 256));

    const data: *Data = allocator.create(Data) catch unreachable;
    data.* = d;

    const deps = [_]vs.FilterDependency{
        .{ .source = d.node, .requestPattern = .StrictSpatial },
        .{ .source = d.node2, .requestPattern = .StrictSpatial },
    };

    zapi.createVideoFilter(out, filter_name, d.vi, adaptiveBinarizeGetFrame, adaptiveBinarizeFree, .Parallel, &deps, data);
}
