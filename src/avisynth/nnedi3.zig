//! avszip_NNEDI3(clip, int field, bool "dh", int[] "planes", int "nsize",
//!   int "nns", int "qual", int "etype", int "pscrn", bool "int16_predictor")
//!
//! Neural-network edge-directed interpolation (overflow-proof 14-bit INT16-HQ
//! predictor by default, opt-out to exact FP32 via `int16_predictor=false`).
//! field 2/3 bob doubles frame count and framerate; `_FieldBased` is set to 0,
//! `_Field` is deleted, and `_DurationNum/_DurationDen` halve when bobbing.

const std = @import("std");
const math = std.math;
const avs = @import("avisynth");
const c = avs.c;

const core = @import("../filters/nnedi3.zig");
const hz = @import("helper.zig");
const common = @import("../common.zig");

const allocator = std.heap.c_allocator;
const Scratch = core.Scratch;
const embedded_weights = @embedFile("../assets/nnedi3_weights.bin");

pub const filter_name = "avszip_NNEDI3";
pub const params = "c[field]i[dh]b[planes]i*[nsize]i[nns]i[qual]i[etype]i[pscrn]i[int16_predictor]b";

const PoolEntry = struct { s: *Scratch, w: usize };

const Data = struct {
    format: avs.Format,
    process: [3]bool = .{ true, true, true },
    k: core.Data = .{},

    pool_lock: std.Io.Mutex = .init,
    pool: std.ArrayList(PoolEntry) = .empty,

    pub fn deinit(self: *Data) void {
        for (self.pool.items) |e| core.freeScratch(e.s);
        self.pool.deinit(allocator);
        self.k.deinit();
    }

    fn acquire(self: *Data, w: usize) error{OutOfMemory}!PoolEntry {
        {
            self.pool_lock.lockUncancelable(common.io);
            defer self.pool_lock.unlock(common.io);
            if (self.pool.pop()) |e| {
                if (e.w >= w) return e;
                core.freeScratch(e.s);
            }
        }
        return .{ .s = try core.allocScratch(w), .w = w };
    }

    fn release(self: *Data, e: PoolEntry) void {
        self.pool_lock.lockUncancelable(common.io);
        defer self.pool_lock.unlock(common.io);
        self.pool.append(allocator, e) catch core.freeScratch(e.s);
    }
};

const F = avs.Filter(Data, filter_name);

fn reduce(num: *u64, den: *u64) void {
    const g = std.math.gcd(num.*, den.*);
    if (g > 1) {
        num.* /= g;
        den.* /= g;
    }
}

fn Get(comptime T: type) type {
    return struct {
        fn getFrame(d: *Data, ctx: *avs.FrameCtx, n: c_int) !avs.Frame {
            const env = ctx.env();
            const k = &d.k;
            const src_n: c_int = if (k.field > 1) @divTrunc(n, 2) else n;
            const src = try ctx.childFrame(src_n);
            defer src.release();
            const dst = try ctx.newFrame(src);
            errdefer dst.release();

            if (!k.dh) {
                hz.copyUnprocessed(env, dst, src, d.format, &d.process);
            }

            const src_props = src.propsRO(env);
            const default_parity: u1 = if (k.field == 0 or k.field == 2) 1 else 0;
            var parity: u1 = default_parity;
            if (k.dh) {
                if (src_props.getInt("_Field", 0)) |f| {
                    parity = @intFromBool(f != 0);
                } else |_| {}
            } else if (k.field > 1) {
                parity = switch (src_props.intOr("_FieldBased", 0)) {
                    1 => 1, // bottom field first
                    2 => 0, // top field first
                    else => default_parity,
                };
                if ((n & 1) != 0) parity ^= 1;
            }

            const sp0 = src.plane(T, d.format.planeId(0));
            const entry = d.acquire(sp0.width) catch return ctx.fail("out of memory.", .{});
            defer d.release(entry);

            for (0..d.format.color_planes) |plane| {
                if (!d.process[plane]) continue;
                const id = d.format.planeId(plane);
                const sp = src.plane(T, id);
                const dp = dst.planeMut(T, id);
                core.processPlane(T, k, entry.s, sp.fullSlice().ptr, sp.stride(), dp.fullSlice().ptr, dp.stride(), sp.width, dp.height, parity);
            }

            const props = dst.propsRW(env);
            props.setInt("_FieldBased", 0, .replace) catch {};
            _ = props.delete("_Field");
            if (k.field > 1) {
                const ro = props.ro();
                if (ro.getInt("_DurationNum", 0)) |num0| {
                    if (ro.getInt("_DurationDen", 0)) |den0| {
                        var num: u64 = @intCast(@max(num0, 0));
                        var den: u64 = @as(u64, @intCast(@max(den0, 0))) * 2;
                        reduce(&num, &den);
                        props.setInt("_DurationNum", @intCast(num), .replace) catch {};
                        props.setInt("_DurationDen", @intCast(den), .replace) catch {};
                    } else |_| {}
                } else |_| {}
            }
            return dst;
        }
    };
}

pub fn create(ctx: *avs.Create) !avs.Value {
    const arg = ctx.named(params);
    const clip = try ctx.clip(0, "clip");
    defer clip.release();
    const vi_in = clip.videoInfo();
    const format = try hz.planarFormat(ctx, vi_in);
    var vi = vi_in.*;

    const big = math.maxInt(i32);
    const process4 = try arg.planes("planes", format.color_planes, true);
    const process: [3]bool = .{ process4[0], process4[1], process4[2] };

    const eargs: core.Data.Args = .{
        .field = try arg.int(i32, "field", null, -big, big),
        .dh = try arg.boolean("dh", false),
        .nsize = try arg.int(i32, "nsize", 6, -big, big),
        .nns = try arg.int(i32, "nns", 1, -big, big),
        .qual = try arg.int(i32, "qual", 1, -big, big),
        .etype = try arg.int(i32, "etype", 0, -big, big),
        .pscrn = try arg.int(i32, "pscrn", 2, -big, big),
        .int16_predictor = try arg.boolean("int16_predictor", true),
    };

    if (core.Data.check(eargs, format.color_planes, vi.height, format.ssh, process)) |msg| {
        return ctx.fail("{s}", .{msg});
    }
    if (eargs.dh and format.has_alpha) {
        return ctx.fail("dh=true is not supported for clips with an alpha plane.", .{});
    }

    if (eargs.field > 1) {
        if (vi.num_frames > math.maxInt(i32) / 2) return ctx.fail("resulting clip is too long.", .{});
        vi.num_frames *= 2;
        if (vi.fps_numerator != 0) {
            var num: u64 = @as(u64, vi.fps_numerator) * 2;
            var den: u64 = vi.fps_denominator;
            reduce(&num, &den);
            if (num > math.maxInt(c_uint) or den > math.maxInt(c_uint)) return ctx.fail("resulting frame rate overflows.", .{});
            vi.fps_numerator = @intCast(num);
            vi.fps_denominator = @intCast(den);
        }
    }
    if (eargs.dh) {
        vi.height *= 2;
    }
    c.avs_set_field_based(&vi, 0);

    const k = core.Data.init(eargs, format.isFloat(), format.bits, embedded_weights) catch |err| switch (err) {
        error.InvalidWeights => return ctx.fail("invalid or corrupted embedded weights.", .{}),
        error.OutOfMemory => return ctx.fail("out of memory.", .{}),
    };
    errdefer k.deinit();

    const d: Data = .{
        .format = format,
        .process = process,
        .k = k,
    };
    const gf = switch (format.sample) {
        inline else => |s| F.getFrame(Get(s.Type()).getFrame),
    };
    const out = try F.create(ctx.env, clip, d, gf, .{ .mt_mode = .nice, .vi = vi });
    return avs.Create.returnClip(out);
}
