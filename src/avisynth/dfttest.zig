//! avszip_DFTTest(clip, int "ftype", float "sigma", float "sigma2", float "pmin",
//!   float "pmax", int "sbsize", int "sosize", int "tbsize", int "swin", int "twin",
//!   float "sbeta", float "tbeta", bool "zmean", float "f0beta", float[] "slocation",
//!   float[] "ssx", float[] "ssy", float[] "sst", int "ssystem", int[] "planes")
//!
//! 2D/3D frequency-domain denoiser (`filters/dfttest.zig`), bit-exact with vszip.
//! 8–16-bit integer and 32-bit float planar formats; alpha passes through untouched.
//! Planes go to the kernel in place at their own pitch: the kernel fills a rolling
//! mirror-padded f32 strip from active samples only, so cropped sources need no
//! canonical copy.

const std = @import("std");
const math = std.math;
const avs = @import("avisynth");

const core = @import("../filters/dfttest.zig");
const hz = @import("helper.zig");
const common = @import("../common.zig");

const allocator = core.allocator;
const Scratch = core.Scratch;

pub const filter_name = "avszip_DFTTest";
pub const params = "c[ftype]i[sigma]f[sigma2]f[pmin]f[pmax]f[sbsize]i[sosize]i[tbsize]i" ++
    "[swin]i[twin]i[sbeta]f[tbeta]f[zmean]b[f0beta]f[slocation]f*[ssx]f*[ssy]f*[sst]f*" ++
    "[ssystem]i[planes]i*";

const Data = struct {
    format: avs.Format,
    num_frames: c_int,
    process: [3]bool = .{ true, true, true },
    max_plane_w: usize = 0,
    tab: core.Tables = .{},

    pool_lock: std.Io.Mutex = .init,
    pool: std.ArrayList(*Scratch) = .empty,

    pub fn deinit(self: *Data) void {
        for (self.pool.items) |s| core.freeScratch(s);
        self.pool.deinit(allocator);
        self.tab.deinit();
    }

    fn acquire(self: *Data) error{OutOfMemory}!*Scratch {
        {
            self.pool_lock.lockUncancelable(common.io);
            defer self.pool_lock.unlock(common.io);
            if (self.pool.pop()) |s| return s;
        }
        return core.allocScratch(self.max_plane_w, self.tab.tw, self.tab.block_step);
    }

    fn release(self: *Data, s: *Scratch) void {
        self.pool_lock.lockUncancelable(common.io);
        defer self.pool_lock.unlock(common.io);
        self.pool.append(allocator, s) catch core.freeScratch(s);
    }

    fn process4(self: *const Data) [4]bool {
        return .{ self.process[0], self.process[1], self.process[2], false };
    }
};

const F = avs.Filter(Data, filter_name);

fn Get(comptime T: type) type {
    return struct {
        const In = core.PlaneIn(T);

        fn getFrame(d: *Data, ctx: *avs.FrameCtx, n: c_int) !avs.Frame {
            const r: i64 = d.tab.radius;
            const tw: usize = d.tab.tw;

            var unique_frames: [7]avs.Frame = undefined;
            var frame_idx: [7]usize = undefined;
            var n_uniq: usize = 0;
            defer for (unique_frames[0..n_uniq]) |f| f.release();

            var prev_idx: i32 = -1;
            for (0..tw) |t| {
                const idx = common.clampFrame(n, @as(i64, @intCast(t)) - r, d.num_frames);
                if (t > 0 and idx == prev_idx) {
                    frame_idx[t] = frame_idx[t - 1];
                    continue;
                }
                prev_idx = idx;
                unique_frames[n_uniq] = try ctx.childFrame(idx);
                frame_idx[t] = n_uniq;
                n_uniq += 1;
            }

            const center = unique_frames[frame_idx[d.tab.radius]];
            const dst = try ctx.newFrame(center);
            errdefer dst.release();
            hz.copyUnprocessed(ctx.env(), dst, center, d.format, &d.process4());

            const scratch = d.acquire() catch return ctx.fail("out of memory.", .{});
            defer d.release(scratch);

            var src_planes: [7]In = undefined;
            for (0..d.format.color_planes) |plane| {
                if (!d.process[plane]) continue;
                const id = d.format.planeId(plane);
                const dp = dst.planeMut(T, id);
                for (0..tw) |t| {
                    const sp = unique_frames[frame_idx[t]].plane(T, id);
                    src_planes[t] = .{
                        .ptr = sp.fullSlice().ptr,
                        .stride = sp.stride(),
                    };
                }
                core.processPlane(T, &d.tab, scratch, src_planes[0..tw], dp.fullSlice().ptr, dp.stride(), dp.width, dp.height);
            }

            return dst;
        }
    };
}

fn intArg(arg: anytype, comptime key: []const u8, default: i64) !i64 {
    return arg.int(i64, key, default, math.minInt(i64), math.maxInt(i64));
}

fn optFloat(arg: anytype, comptime key: []const u8, default: f64) f64 {
    const v = arg.arg(key);
    if (!v.isDefined()) return default;
    return v.asFloat();
}

fn optCurve(ctx: *avs.Create, arg: anytype, comptime key: []const u8) !?[]f64 {
    const v = arg.arg(key);
    if (!v.isDefined()) return null;
    const len = v.len();
    if (len == 0) return &.{};
    const buf = allocator.alloc(f64, len) catch return ctx.fail("out of memory.", .{});
    errdefer allocator.free(buf);
    for (buf, 0..) |*dst, k| {
        const e = v.at(k);
        if (!e.isFloat()) return ctx.fail(key ++ "[{d}] must be a number.", .{k});
        dst.* = e.asFloat();
    }
    return buf;
}

fn freeOptCurve(opt: ?[]f64) void {
    if (opt) |s| {
        if (s.len > 0) allocator.free(s);
    }
}

pub fn create(ctx: *avs.Create) !avs.Value {
    const arg = ctx.named(params);
    const clip = try ctx.clip(0, "clip");
    defer clip.release();
    const vi = clip.videoInfo();
    const format = try hz.planarFormat(ctx, vi);

    const process4 = try arg.planes("planes", format.color_planes, true);
    const process: [3]bool = .{ process4[0], process4[1], process4[2] };

    const slocation = try optCurve(ctx, arg, "slocation");
    defer freeOptCurve(slocation);
    const ssx = try optCurve(ctx, arg, "ssx");
    defer freeOptCurve(ssx);
    const ssy = try optCurve(ctx, arg, "ssy");
    defer freeOptCurve(ssy);
    const sst = try optCurve(ctx, arg, "sst");
    defer freeOptCurve(sst);

    const eargs: core.Args = .{
        .ftype = try intArg(arg, "ftype", 0),
        .sigma = optFloat(arg, "sigma", 8.0),
        .sigma2 = optFloat(arg, "sigma2", 8.0),
        .pmin = optFloat(arg, "pmin", 0.0),
        .pmax = optFloat(arg, "pmax", 500.0),
        .sbsize = try intArg(arg, "sbsize", 16),
        .sosize = try intArg(arg, "sosize", 12),
        .tbsize = try intArg(arg, "tbsize", 3),
        .swin = try intArg(arg, "swin", 0),
        .twin = try intArg(arg, "twin", 7),
        .sbeta = optFloat(arg, "sbeta", 2.5),
        .tbeta = optFloat(arg, "tbeta", 2.5),
        .zmean = try arg.boolean("zmean", true),
        .f0beta = optFloat(arg, "f0beta", 1.0),
        .ssystem = try intArg(arg, "ssystem", 0),
        .slocation = slocation,
        .ssx = ssx,
        .ssy = ssy,
        .sst = sst,
    };

    const tab = core.Tables.init(
        eargs,
        format.isFloat(),
        format.bits,
        format.color_planes,
        vi.width,
        vi.height,
        format.ssw,
        format.ssh,
        process,
    ) catch |err| return ctx.fail("{s}", .{core.tables.errorMessage(err)});
    errdefer tab.deinit();

    var max_plane_w: usize = 0;
    for (0..format.color_planes) |pi| {
        if (!process[pi]) continue;
        max_plane_w = @max(max_plane_w, format.planeWidth(@intCast(vi.width), pi));
    }

    const d: Data = .{
        .format = format,
        .num_frames = vi.num_frames,
        .process = process,
        .max_plane_w = max_plane_w,
        .tab = tab,
    };
    const gf = switch (format.sample) {
        inline else => |s| F.getFrame(Get(s.Type()).getFrame),
    };
    const out = try F.create(ctx.env, clip, d, gf, .{ .mt_mode = .nice });
    return avs.Create.returnClip(out);
}
