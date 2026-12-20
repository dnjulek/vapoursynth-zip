//! avszip_DebandPlacebo(clip, int[] "iterations", float[] "threshold",
//!   float[] "radius", float[] "grain", int[] "planes", bool "dither",
//!   int "dither_algo")
//!
//! CPU SIMD port of libplacebo radial debanding (`filters/deband_placebo.zig`),
//! bit-exact with `vszip.DebandPlacebo`. Supports 8–16-bit integer and 32-bit
//! float planar Y, YUV(A), and RGB(A) clips; alpha passes through untouched.

const std = @import("std");
const math = std.math;
const avs = @import("avisynth");

const core = @import("../filters/deband_placebo.zig");
const hz = @import("helper.zig");
const common = @import("../common.zig");

pub const filter_name = "avszip_DebandPlacebo";
pub const params = "c[iterations]i*[threshold]f*[radius]f*[grain]f*[planes]i*[dither]b[dither_algo]i";

const Data = struct {
    format: avs.Format,
    process: [3]bool = .{ true, true, true },
    rank_plane: [3]usize = .{ 0, 1, 2 },
    n_proc: usize = 0,
    cfg: core.Config = .{},

    pub fn deinit(_: *Data) void {}

    fn process4(self: *const Data) [4]bool {
        return .{ self.process[0], self.process[1], self.process[2], false };
    }
};

const F = avs.Filter(Data, filter_name);

fn Get(comptime T: type) type {
    return struct {
        fn getFrame(d: *Data, ctx: *avs.FrameCtx, n: c_int) !avs.Frame {
            const src = try ctx.childFrame(n);
            defer src.release();

            const dst = try ctx.newFrame(src);
            errdefer dst.release();
            hz.copyUnprocessed(ctx.env(), dst, src, d.format, &d.process4());

            const frame_u: u32 = @bitCast(n);
            const n_proc_u: u32 = @intCast(d.n_proc);
            const zbase: u32 = frame_u *% n_proc_u;

            for (0..d.n_proc) |r| {
                const p = d.rank_plane[r];
                const id = d.format.planeId(p);
                const sp = src.plane(T, id);
                const dp = dst.planeMut(T, id);
                const zseed: u32 = (zbase +% @as(u32, @intCast(r))) & 0xFF;
                const apply_dither = (comptime T == u8) and d.cfg.dither_on and (r == 0);
                core.processPlane(
                    T,
                    &d.cfg,
                    p,
                    sp.fullSlice().ptr,
                    dp.fullSlice().ptr,
                    @intCast(dp.width),
                    @intCast(dp.height),
                    @intCast(sp.stride()),
                    @intCast(dp.stride()),
                    zseed,
                    apply_dither,
                );
            }

            return dst;
        }
    };
}

fn parseIntArray(ctx: *avs.Create, arg: anytype, comptime key: []const u8, default: u32, max_val: u32) ![3]u32 {
    var out: [3]u32 = @splat(default);
    const v = arg.arg(key);
    if (!v.isDefined()) return out;
    const n = v.len();
    if (n > 3) return ctx.fail(key ++ " has too many elements (got {d}, max 3).", .{n});
    var last: u32 = default;
    for (0..n) |i| {
        const e = v.at(i);
        if (!e.isInt()) return ctx.fail(key ++ "[{d}] must be an integer.", .{i});
        const iv = e.asInt();
        if (iv < 0 or iv > max_val) return ctx.fail(key ++ " must be 0..{d}.", .{max_val});
        last = @intCast(iv);
        out[i] = last;
    }
    for (n..3) |i| out[i] = last;
    return out;
}

fn parseFloatArray(ctx: *avs.Create, arg: anytype, comptime key: []const u8, default: f32) ![3]f32 {
    var out: [3]f32 = @splat(default);
    const v = arg.arg(key);
    if (!v.isDefined()) return out;
    const n = v.len();
    if (n > 3) return ctx.fail(key ++ " has too many elements (got {d}, max 3).", .{n});
    var last: f32 = default;
    for (0..n) |i| {
        const e = v.at(i);
        if (!e.isFloat()) return ctx.fail(key ++ "[{d}] must be a number.", .{i});
        const fv = e.asFloat();
        if (!math.isFinite(fv) or fv < 0.0 or fv > core.max_param_float) {
            return ctx.fail(key ++ " must be a finite value in 0..1e6.", .{});
        }
        last = @floatCast(fv);
        out[i] = last;
    }
    for (n..3) |i| out[i] = last;
    return out;
}

pub fn create(ctx: *avs.Create) !avs.Value {
    const arg = ctx.named(params);
    const clip = try ctx.clip(0, "clip");
    defer clip.release();
    const vi = clip.videoInfo();
    const format = try hz.planarFormat(ctx, vi);

    if (vi.width > core.max_dim or vi.height > core.max_dim) {
        return ctx.fail("width and height must be <= 16777216.", .{});
    }
    // Assumes parent pitch fits in 32-bit element addressing (any real frame;
    // a zero-copy Crop of a multi-GiB parent clip would exceed i32 stride*h).
    const padded_w: u64 = @intCast(common.ceilN(@intCast(vi.width), 64));
    const plane_elems: u64 = padded_w * @as(u64, @intCast(vi.height));
    if (plane_elems > math.maxInt(i32)) {
        return ctx.fail("plane dimensions exceed 32-bit addressing limit.", .{});
    }

    const iterations = try parseIntArray(ctx, arg, "iterations", 1, core.max_iterations);
    const threshold = try parseFloatArray(ctx, arg, "threshold", 3.0);
    const radius = try parseFloatArray(ctx, arg, "radius", 16.0);
    const grain = try parseFloatArray(ctx, arg, "grain", 4.0);
    const dither = try arg.boolean("dither", true);
    const dither_algo_i = try arg.int(i64, "dither_algo", 0, 0, 3);
    const dither_algo: core.DitherAlgo = @fromBackingInt(@intCast(@as(u32, @intCast(dither_algo_i))));

    const process4 = try arg.planes("planes", format.color_planes, true);
    var process: [3]bool = .{ process4[0], process4[1], process4[2] };
    for (format.color_planes..3) |p| process[p] = false;

    var rank_plane: [3]usize = .{ 0, 1, 2 };
    var n_proc: usize = 0;
    for (0..format.color_planes) |p| {
        if (process[p]) {
            rank_plane[n_proc] = p;
            n_proc += 1;
        }
    }
    if (n_proc == 0) {
        return avs.Create.returnClip(clip.retain());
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

    const is_u8 = !format.isFloat() and format.bits == 8;
    const cfg = core.Config.init(
        plane_params,
        is_u8,
        @intCast(format.bits),
        dither,
        dither_algo,
    );

    const d: Data = .{
        .format = format,
        .process = process,
        .rank_plane = rank_plane,
        .n_proc = n_proc,
        .cfg = cfg,
    };
    const gf = switch (format.sample) {
        inline else => |s| F.getFrame(Get(s.Type()).getFrame),
    };
    const out = try F.create(ctx.env, clip, d, gf, .{ .mt_mode = .nice });
    return avs.Create.returnClip(out);
}
