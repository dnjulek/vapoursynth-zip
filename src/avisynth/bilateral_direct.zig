//! avszip_BilateralDirect(clip, float[] "sigma_spatial", float[] "sigma_color",
//!   int[] "radius", clip "ref", int[] "planes")
//!
//! CPU SIMD 2D spatial-range bilateral filter (`filters/bilateral_direct.zig`),
//! bit-exact with `vszip.BilateralDirect`. Supports 8–16-bit integer and 32-bit
//! float planar Y, YUV(A), and RGB(A) clips; alpha passes through untouched.

const std = @import("std");
const math = std.math;
const avs = @import("avisynth");

const core = @import("../filters/bilateral_direct.zig");
const hz = @import("helper.zig");

pub const filter_name = "avszip_BilateralDirect";
pub const params = "c[sigma_spatial]f*[sigma_color]f*[radius]i*[ref]c[planes]i*";

const Data = struct {
    format: avs.Format,
    ref: avs.OwnedClip = .{},
    process: [3]bool = .{ true, true, true },
    cfg: core.Config = .{},

    pub fn deinit(self: *Data) void {
        self.cfg.deinit();
        self.ref.deinit();
    }

    fn process4(self: *const Data) [4]bool {
        return .{ self.process[0], self.process[1], self.process[2], false };
    }
};

const F = avs.Filter(Data, filter_name);

fn Get(comptime T: type, comptime join: bool) type {
    return struct {
        fn getFrame(d: *Data, ctx: *avs.FrameCtx, n: c_int) !avs.Frame {
            const src = try ctx.childFrame(n);
            defer src.release();
            const ref = if (comptime join) try ctx.getFrame(d.ref.get(), n) else src;
            defer if (comptime join) ref.release();

            const dst = try ctx.newFrame(src);
            errdefer dst.release();
            hz.copyUnprocessed(ctx.env(), dst, src, d.format, &d.process4());

            for (0..d.format.color_planes) |p| {
                if (!d.process[p]) continue;
                const id = d.format.planeId(p);
                const sp = src.plane(T, id);
                const rp = if (comptime join) ref.plane(T, id) else sp;
                const dp = dst.planeMut(T, id);
                try core.processPlane(
                    T,
                    join,
                    &d.cfg,
                    p,
                    sp.fullSlice().ptr,
                    rp.fullSlice().ptr,
                    dp.fullSlice().ptr,
                    @intCast(dp.width),
                    @intCast(dp.height),
                    @intCast(sp.stride()),
                    @intCast(rp.stride()),
                    @intCast(dp.stride()),
                );
            }

            return dst;
        }
    };
}

pub fn create(ctx: *avs.Create) !avs.Value {
    const arg = ctx.named(params);
    const clip = try ctx.clip(0, "clip");
    defer clip.release();
    const vi = clip.videoInfo();
    const format = try hz.planarFormat(ctx, vi);

    // sigma_spatial: per-plane with subsampling-scaled chroma default.
    var sp_buf: [3]f64 = undefined;
    const sp_given = (try arg.floatArray(f64, "sigma_spatial", &sp_buf, 0.0, core.max_sigma)) orelse sp_buf[0..0];
    var sigma_spatial: [3]f32 = undefined;
    for (0..3) |i| {
        if (i < sp_given.len) {
            sigma_spatial[i] = @floatCast(sp_given[i]);
        } else if (i == 0) {
            sigma_spatial[0] = 3.0;
        } else if (i == 1) {
            sigma_spatial[1] = core.chromaSigmaDefault(sigma_spatial[0], format.ssw, format.ssh);
        } else {
            sigma_spatial[2] = sigma_spatial[1];
        }
    }

    // sigma_color: per-plane, repeating the last given value (default 0.02).
    const sc_f64 = try arg.perPlaneFloat(f64, "sigma_color", 0.02, 0.0, core.max_sigma);
    const sigma_color: [3]f32 = .{ @floatCast(sc_f64[0]), @floatCast(sc_f64[1]), @floatCast(sc_f64[2]) };

    // radius: per-plane; unspecified planes derive from their sigma_spatial.
    var rad_buf: [3]u32 = undefined;
    const rad_given = (try arg.intArray(u32, "radius", &rad_buf, 1, core.max_radius)) orelse rad_buf[0..0];
    var radius: [3]u32 = undefined;
    for (0..3) |i| {
        radius[i] = if (i < rad_given.len) rad_given[i] else core.defaultRadius(sigma_spatial[i]);
    }

    const ref = try arg.optClip("ref");
    errdefer if (ref) |r| r.release();
    if (ref) |r| try hz.compareClips(ctx, &.{ vi, r.videoInfo() }, .BIGGER_THAN, .color_only);

    const process4 = try arg.planes("planes", format.color_planes, true);
    var process: [3]bool = .{ process4[0], process4[1], process4[2] };
    for (format.color_planes..3) |p| process[p] = false;

    const eps = math.floatEps(f32);
    var any_proc = false;
    for (0..format.color_planes) |p| {
        process[p] = process[p] and sigma_spatial[p] >= eps and sigma_color[p] >= eps;
        if (process[p]) any_proc = true;
    }
    if (!any_proc) {
        if (ref) |r| r.release();
        return avs.Create.returnClip(clip.retain());
    }

    var cfg = core.Config.init(
        sigma_spatial,
        sigma_color,
        radius,
        process,
        format.isFloat(),
        @intCast(format.bits),
    ) catch |err| switch (err) {
        error.RadiusTooLarge => return ctx.fail("radius > 128 with large sigma_spatial is not supported; use avszip_BilateralRecursive for broad spatial sigmas.", .{}),
        error.OutOfMemory => return ctx.fail("out of memory building tap table.", .{}),
    };
    errdefer cfg.deinit();

    const d: Data = .{
        .format = format,
        .ref = .{ .clip = ref },
        .process = process,
        .cfg = cfg,
    };
    const gf = switch (format.sample) {
        inline else => |s| if (ref != null)
            F.getFrame(Get(s.Type(), true).getFrame)
        else
            F.getFrame(Get(s.Type(), false).getFrame),
    };
    const out = try F.create(ctx.env, clip, d, gf, .{ .mt_mode = .nice });
    return avs.Create.returnClip(out);
}
