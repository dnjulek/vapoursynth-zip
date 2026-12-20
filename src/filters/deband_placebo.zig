//! DebandPlacebo: CPU SIMD port of libplacebo / `vszipvk.Deband`.
//!
//! Host-independent kernel (shared by VapourSynth `vszip.DebandPlacebo` and
//! AviSynth+ `avszip_DebandPlacebo`). Supports 8–16-bit integer (`u8`, `u16`
//! with arbitrary `bits` in 8..16 via `peak = (1 << bits) - 1`), `f16`
//! (hardware F16C RTZ matching GPU `vszipvk.Deband` 0 ULP), and `f32`.
//!
//! Core optimizations:
//! - Row-hoisted `V`-wide PCG3D (`V=16` AVX-512, `V=8` AVX2+FMA, `V=4` SSE2/NEON)
//!   with dead-state elimination on the grain pass (`pcg3dGrainVec`).
//! - Direct 30-bit integer-quadrant `sinCosFromU32V` (0 `vroundps`, 0 Cody-Waite,
//!   < 1 ULP accuracy) with an identical scalar tail for bit-exact AVX2/AVX-512
//!   determinism.
//! - Native `[0, peak]` integer arithmetic + `vcvtps2dq` RTE store (`simd_fast_tiled`).
//! - Pure-interior `256x32` 2D L2 cache tiling with thin border strips.
//! - Padded `64x(64+16)` blue-noise / Bayer dither LUT for branchless vector loads.

const std = @import("std");
const math = std.math;
const common = @import("../common.zig");
const simd = @import("simd.zig");

pub const allocator = common.kernel_allocator;

pub const max_iterations: u32 = 32;
pub const max_param_float: f64 = 1.0e6;

pub const V: comptime_int = if (simd.use_avx512f) 16 else if (simd.use_avx2 and simd.has_fma) 8 else 4;
const F32V = @Vector(V, f32);
const I32V = @Vector(V, i32);
const U32V = @Vector(V, u32);

const inv_u32: f32 = 0x1p-32;
const inv_u24: f32 = 0x1p-24;

// Padded 64x(64+16) dither LUT so `row[gx & 63 ..][0..V]` is always a single
// contiguous vector load with zero wrap branches (V <= 16).
const dlut_sizeb = 6;
const dlut_size = 1 << dlut_sizeb;
const dlut_len = dlut_size * dlut_size;
const dlut_stride = dlut_size + 16;
const dlut_padded_len = dlut_size * dlut_stride;

pub const DitherAlgo = enum(u32) {
    blue_noise = 0,
    bayer = 1,
    fixed = 2,
    white = 3,
};

pub const PlaneParams = struct {
    iterations: u32 = 1,
    threshold: f32 = 3.0,
    radius: f32 = 16.0,
    grain: f32 = 4.0,
};

pub const Config = struct {
    plane: [3]PlaneParams = .{ .{}, .{}, .{} },
    dither_on: bool = false,
    dither_algo: DitherAlgo = .blue_noise,
    bits: u6 = 8,
    dlut: ?[]align(64) f32 = null,

    pub fn init(
        plane: [3]PlaneParams,
        is_u8: bool,
        bits: u6,
        dither: bool,
        dither_algo: DitherAlgo,
    ) error{OutOfMemory}!Config {
        var cfg: Config = .{
            .plane = plane,
            .dither_on = dither and is_u8,
            .dither_algo = dither_algo,
            .bits = bits,
            .dlut = null,
        };
        if (cfg.dither_on and (dither_algo == .blue_noise or dither_algo == .bayer)) {
            const raw = try allocator.alloc(f32, dlut_len);
            defer allocator.free(raw);
            if (dither_algo == .blue_noise) {
                try generateBlueNoise(raw);
            } else {
                generateBayer(raw);
            }
            const padded = try allocator.alignedAlloc(f32, .@"64", dlut_padded_len);
            for (0..dlut_size) |row| {
                const src_r = raw[row * dlut_size ..][0..dlut_size];
                const dst_r = padded[row * dlut_stride ..][0..dlut_stride];
                @memcpy(dst_r[0..dlut_size], src_r);
                @memcpy(dst_r[dlut_size..dlut_stride], src_r[0..16]);
            }
            cfg.dlut = padded;
        }
        return cfg;
    }

    pub fn deinit(self: *Config) void {
        if (self.dlut) |buf| {
            allocator.free(buf);
            self.dlut = null;
        }
    }
};

// ---------------------------------------------------------------------------
// SIMD math primitives
// ---------------------------------------------------------------------------

inline fn cvtTruncI32(v: F32V) I32V {
    return @intFromFloat(v);
}

/// Fast 24-bit unsigned u32 -> [0, 1) f32 (exact f32 significand width).
inline fn u32ToUnitFast(u: U32V) F32V {
    const hi24: I32V = @bitCast(u >> @splat(8));
    return @as(F32V, @floatFromInt(hi24)) * @as(F32V, @splat(inv_u24));
}

/// Exact 32-bit unsigned u32 -> [0, 1) f32 (used for white-noise dither parity).
inline fn u32ToUnitExact(u: U32V) F32V {
    if (comptime V == 16 and simd.use_avx512f) {
        return @as(F32V, @floatFromInt(u)) * @as(F32V, @splat(inv_u32));
    }
    const hi: I32V = @bitCast(u >> @splat(16));
    const lo: I32V = @bitCast(u & @as(U32V, @splat(0xFFFF)));
    const f_hi: F32V = @floatFromInt(hi);
    const f_lo: F32V = @floatFromInt(lo);
    return simd.madd(F32V, f_hi, @splat(65536.0 * inv_u32), f_lo * @as(F32V, @splat(inv_u32)));
}

/// Direct 30-bit integer-quadrant u32 phase -> (sin, cos) on [0, 2*pi).
/// Avoids u32->f32 conversion, vroundps, and Cody-Waite range reduction while
/// maintaining < 1 ULP accuracy.
pub inline fn sinCosFromU32V(st1: U32V) struct { s: F32V, c: F32V } {
    const scale: F32V = @splat(@floatCast(math.pi / @as(f64, 1 << 33)));
    const rem_i: I32V = @bitCast(st1 << @splat(2));
    const r: F32V = @as(F32V, @floatFromInt(rem_i)) * scale;
    const r2 = r * r;

    var sp: F32V = @splat(-1.9515295891e-4);
    sp = simd.madd(F32V, sp, r2, @splat(8.3321608736e-3));
    sp = simd.madd(F32V, sp, r2, @splat(-1.6666654611e-1));
    const s = simd.madd(F32V, r * r2, sp, r);

    var cp: F32V = @splat(2.443315711809948e-5);
    cp = simd.madd(F32V, cp, r2, @splat(-1.388731625493765e-3));
    cp = simd.madd(F32V, cp, r2, @splat(4.166664568298827e-2));
    cp = simd.madd(F32V, cp, r2, @splat(-0.5));
    const c = simd.madd(F32V, r2, cp, @splat(1.0));

    const u = st1 +% @as(U32V, @splat(0x2000_0000));
    const u_sh1 = u << @splat(1);
    const swap_i: I32V = @bitCast(u_sh1);
    const swap = swap_i < @as(I32V, @splat(0));
    const s_raw = @select(f32, swap, c, s);
    const c_raw = @select(f32, swap, s, c);

    const sign_bit: U32V = @splat(0x8000_0000);
    const s_sign = u & sign_bit;
    const c_sign = (u ^ u_sh1) & sign_bit;
    return .{
        .s = @bitCast(@as(U32V, @bitCast(s_raw)) ^ s_sign),
        .c = @bitCast(@as(U32V, @bitCast(c_raw)) ^ c_sign),
    };
}

/// Scalar counterpart of `sinCosFromU32V` so `< V` tail pixels are bit-exact
/// identical across `V=4`, `V=8`, and `V=16`.
pub inline fn sinCosFromU32Scalar(st1: u32) struct { s: f32, c: f32 } {
    const scale: f32 = @floatCast(math.pi / @as(f64, 1 << 33));
    const rem_i: i32 = @bitCast(st1 << 2);
    const r: f32 = @as(f32, @floatFromInt(rem_i)) * scale;
    const r2 = r * r;

    var sp: f32 = -1.9515295891e-4;
    sp = simd.madd(f32, sp, r2, 8.3321608736e-3);
    sp = simd.madd(f32, sp, r2, -1.6666654611e-1);
    const s = simd.madd(f32, r * r2, sp, r);

    var cp: f32 = 2.443315711809948e-5;
    cp = simd.madd(f32, cp, r2, -1.388731625493765e-3);
    cp = simd.madd(f32, cp, r2, 4.166664568298827e-2);
    cp = simd.madd(f32, cp, r2, -0.5);
    const c = simd.madd(f32, r2, cp, 1.0);

    const u = st1 +% 0x2000_0000;
    const u_sh1 = u << 1;
    const swap = @as(i32, @bitCast(u_sh1)) < 0;
    const s_raw = if (swap) c else s;
    const c_raw = if (swap) s else c;

    const s_sign = u & 0x8000_0000;
    const c_sign = (u ^ u_sh1) & 0x8000_0000;
    return .{
        .s = @bitCast(@as(u32, @bitCast(s_raw)) ^ s_sign),
        .c = @bitCast(@as(u32, @bitCast(c_raw)) ^ c_sign),
    };
}

// ---------------------------------------------------------------------------
// PCG3D PRNG (Mark Jarzynski & Marc Olano, matching GPU vszipvk)
// ---------------------------------------------------------------------------

pub inline fn pcg3dScalar(v_in: [3]u32) [3]u32 {
    var x = v_in[0] *% 1664525 +% 1013904223;
    var y = v_in[1] *% 1664525 +% 1013904223;
    var z = v_in[2] *% 1664525 +% 1013904223;
    x +%= y *% z;
    y +%= z *% x;
    z +%= x *% y;
    x ^= x >> 16;
    y ^= y >> 16;
    z ^= z >> 16;
    x +%= y *% z;
    y +%= z *% x;
    z +%= x *% y;
    return .{ x, y, z };
}

inline fn pcg3dVec(st: [3]U32V) [3]U32V {
    const mul: U32V = @splat(1664525);
    const add: U32V = @splat(1013904223);
    var x = st[0] *% mul +% add;
    var y = st[1] *% mul +% add;
    var z = st[2] *% mul +% add;
    x +%= y *% z;
    y +%= z *% x;
    z +%= x *% y;
    x ^= x >> @splat(16);
    y ^= y >> @splat(16);
    z ^= z >> @splat(16);
    x +%= y *% z;
    y +%= z *% x;
    z +%= x *% y;
    return .{ x, y, z };
}

inline fn pcg3dFirstVec(x_lcg: U32V, y0: U32V, z0: U32V, yz: U32V) [3]U32V {
    var x = x_lcg +% yz;
    var y = y0 +% z0 *% x;
    var z = z0 +% x *% y;
    x ^= x >> @splat(16);
    y ^= y >> @splat(16);
    z ^= z >> @splat(16);
    x +%= y *% z;
    y +%= z *% x;
    z +%= x *% y;
    return .{ x, y, z };
}

/// Final PCG3D step when only `st[0]` is needed (grain pass): skips dead y/z.
inline fn pcg3dGrainVec(st: [3]U32V) U32V {
    const mul: U32V = @splat(1664525);
    const add: U32V = @splat(1013904223);
    var x = st[0] *% mul +% add;
    var y = st[1] *% mul +% add;
    var z = st[2] *% mul +% add;
    x +%= y *% z;
    y +%= z *% x;
    z +%= x *% y;
    x ^= x >> @splat(16);
    y ^= y >> @splat(16);
    z ^= z >> @splat(16);
    return x +% y *% z;
}

inline fn pcg3dFirstGrainVec(x_lcg: U32V, y0: U32V, z0: U32V, yz: U32V) U32V {
    var x = x_lcg +% yz;
    var y = y0 +% z0 *% x;
    var z = z0 +% x *% y;
    x ^= x >> @splat(16);
    y ^= y >> @splat(16);
    z ^= z >> @splat(16);
    return x +% y *% z;
}

// ---------------------------------------------------------------------------
// Blue noise & Bayer 64x64 LUT generation (init-only; verbatim vszipvk)
// ---------------------------------------------------------------------------

// MSVC/UCRT rand() LCG for void-and-cluster tie-breaks (matching libplacebo/vszipvk).
const CrtRand = struct {
    state: u32 = 1,
    fn next(self: *CrtRand) u32 {
        self.state = self.state *% 214013 +% 2531011;
        return (self.state >> 16) & 0x7fff;
    }
};

// Init-only CRT exp/log so void-and-cluster ties match libplacebo / vszipvk bit-exact.
const libm = struct {
    extern "c" fn exp(x: f64) f64;
    extern "c" fn log(x: f64) f64;
};

const u64_max_f: f64 = 18446744073709551616.0;
const bn_radius = dlut_size / 2 - 1;
const bn_middle = bn_radius | (bn_radius << dlut_sizeb);
const bn_gsize = bn_radius * 2 + 1;
const bn_gsize2 = bn_gsize * bn_gsize;

fn bnXY(x: usize, y: usize) usize {
    return x | (y << dlut_sizeb);
}

const BnCtx = struct {
    gauss: [dlut_len]u64,
    randomat: [dlut_len]u32,
    calcmat: [dlut_len]bool,
    gaussmat: [dlut_len]u64,
    unimat: [dlut_len]u32,
    rng: CrtRand,
};

fn bnMakegauss(k: *BnCtx) void {
    @memset(&k.gauss, 0);
    const sigma = -libm.log(1.5 / u64_max_f * @as(f64, bn_gsize2)) / @as(f64, bn_radius);
    var gy: usize = 0;
    while (gy <= bn_radius) : (gy += 1) {
        var gx: usize = 0;
        while (gx <= gy) : (gx += 1) {
            const cx: i64 = @as(i64, @intCast(gx)) - bn_radius;
            const cy: i64 = @as(i64, @intCast(gy)) - bn_radius;
            const sq: f64 = @floatFromInt(cx * cx + cy * cy);
            const e = libm.exp(-@sqrt(sq) * sigma);
            const v: u64 = @intFromFloat(e / @as(f64, bn_gsize2) * u64_max_f);
            const g1 = bn_gsize - 1;
            k.gauss[bnXY(gx, gy)] = v;
            k.gauss[bnXY(gy, gx)] = v;
            k.gauss[bnXY(gx, g1 - gy)] = v;
            k.gauss[bnXY(gy, g1 - gx)] = v;
            k.gauss[bnXY(g1 - gx, gy)] = v;
            k.gauss[bnXY(g1 - gy, gx)] = v;
            k.gauss[bnXY(g1 - gx, g1 - gy)] = v;
            k.gauss[bnXY(g1 - gy, g1 - gx)] = v;
        }
    }
}

fn bnSetbit(k: *BnCtx, c: usize) void {
    if (k.calcmat[c]) return;
    k.calcmat[c] = true;
    var m: usize = 0;
    var g: usize = (bn_middle + dlut_len - c) & (dlut_len - 1);
    while (g < dlut_len) : (g += 1) {
        k.gaussmat[m] += k.gauss[g];
        m += 1;
    }
    g = 0;
    while (m < dlut_len) : (m += 1) {
        k.gaussmat[m] += k.gauss[g];
        g += 1;
    }
}

fn bnGetmin(k: *BnCtx) usize {
    var min: u64 = math.maxInt(u64);
    var resnum: u32 = 0;
    for (0..dlut_len) |c| {
        if (k.calcmat[c]) continue;
        const total = k.gaussmat[c];
        if (total <= min) {
            if (total != min) {
                min = total;
                resnum = 0;
            }
            k.randomat[resnum] = @intCast(c);
            resnum += 1;
        }
    }
    if (resnum == 1) return k.randomat[0];
    if (resnum == dlut_len) return dlut_len / 2;
    return k.randomat[k.rng.next() % resnum];
}

pub fn generateBlueNoise(data: []f32) error{OutOfMemory}!void {
    const k = try allocator.create(BnCtx);
    defer allocator.destroy(k);
    k.rng = .{};
    @memset(&k.calcmat, false);
    @memset(&k.gaussmat, 0);
    bnMakegauss(k);
    for (0..dlut_len) |c| {
        const r = bnGetmin(k);
        bnSetbit(k, r);
        k.unimat[r] = @intCast(c);
    }
    const inv: f32 = 1.0 / @as(f32, @floatFromInt(dlut_len));
    for (0..dlut_size) |y| {
        for (0..dlut_size) |x| {
            data[x + y * dlut_size] = @as(f32, @floatFromInt(k.unimat[bnXY(x, y)])) * inv;
        }
    }
}

pub fn generateBayer(data: []f32) void {
    data[0] = 0.0;
    var sz: usize = 1;
    while (sz < dlut_size) : (sz *= 2) {
        for (0..sz) |y| {
            for (0..sz) |x| {
                const pos = y * dlut_size + x;
                const offs = [3]usize{ sz * dlut_size + sz, sz, sz * dlut_size };
                for (offs, 1..) |off, i| {
                    const inc = @as(f64, @floatFromInt(i)) / (4.0 * @as(f64, @floatFromInt(sz * sz)));
                    data[pos + off] = @floatCast(@as(f64, data[pos]) + inc);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 8-bit dithering (4 modes matching vszipvk / libplacebo)
// ---------------------------------------------------------------------------

inline fn ditherBiasScalar(gx: u32, gy: u32, algo: DitherAlgo, dlut: ?[*]const f32) f32 {
    return switch (algo) {
        .blue_noise, .bayer => dlut.?[(gy & 63) * dlut_stride + (gx & 63)],
        .fixed => blk: {
            var bx: u32 = (gx & 15) ^ (gy & 15);
            var by: u32 = gy & 15;
            bx = (bx | (bx << 2)) & 0x3333_3333;
            by = (by | (by << 2)) & 0x3333_3333;
            bx = (bx | (bx << 1)) & 0x5555_5555;
            by = (by | (by << 1)) & 0x5555_5555;
            var b: u32 = bx +% (by << 1);
            b = ((b *% 0x0802) & 0x22110) | ((b *% 0x8020) & 0x88440);
            b = 0x10101 *% b;
            b = (b >> 16) & 0xFF;
            break :blk @as(f32, @floatFromInt(b)) * (1.0 / 256.0);
        },
        .white => blk: {
            const ws = pcg3dScalar(.{ gx, gy, 0 });
            break :blk @as(f32, @floatFromInt(ws[0])) * inv_u32;
        },
    };
}

inline fn ditherQuant8Scalar(res_nat: f32, gx: u32, gy: u32, algo: DitherAlgo, dlut: ?[*]const f32) u8 {
    const bias = ditherBiasScalar(gx, gy, algo, dlut);
    const norm = res_nat * (1.0 / 255.0);
    const r = if (@abs(norm) < 1e-5) @as(f32, 0.0) else norm;
    const q = @floor(simd.madd(f32, 255.0, r, bias));
    const qi: u32 = @intFromFloat(@min(@max(q, 0.0), 255.0));
    return @truncate(qi);
}

inline fn ditherQuant8Vec(
    comptime dmode: i32,
    res_nat: F32V,
    gx0: u32,
    gy: u32,
    algo: DitherAlgo,
    dlut: ?[*]const f32,
) @Vector(V, u8) {
    var bias: F32V = undefined;
    if (comptime dmode == 0) {
        // Blue noise or Bayer: padded 64x80 LUT guarantees branchless vector load.
        const row = dlut.? + (gy & 63) * dlut_stride;
        bias = row[gx0 & 63 ..][0..V].*;
    } else if (algo == .fixed) {
        const iota = comptime blk: {
            var a: [V]u32 = undefined;
            for (0..V) |i| a[i] = @intCast(i);
            break :blk a;
        };
        const gx: U32V = @as(U32V, @splat(gx0)) +% @as(U32V, iota);
        const gyv: U32V = @splat(gy & 15);
        var bx = (gx & @as(U32V, @splat(15))) ^ gyv;
        var by = gyv;
        bx = (bx | (bx << @splat(2))) & @as(U32V, @splat(0x3333_3333));
        by = (by | (by << @splat(2))) & @as(U32V, @splat(0x3333_3333));
        bx = (bx | (bx << @splat(1))) & @as(U32V, @splat(0x5555_5555));
        by = (by | (by << @splat(1))) & @as(U32V, @splat(0x5555_5555));
        var b = bx +% (by << @splat(1));
        b = ((b *% @as(U32V, @splat(0x0802))) & @as(U32V, @splat(0x22110))) |
            ((b *% @as(U32V, @splat(0x8020))) & @as(U32V, @splat(0x88440)));
        b = @as(U32V, @splat(0x10101)) *% b;
        b = (b >> @splat(16)) & @as(U32V, @splat(0xFF));
        const bi: I32V = @bitCast(b);
        bias = @as(F32V, @floatFromInt(bi)) * @as(F32V, @splat(1.0 / 256.0));
    } else {
        const iota = comptime blk: {
            var a: [V]u32 = undefined;
            for (0..V) |i| a[i] = @intCast(i);
            break :blk a;
        };
        const ws = pcg3dVec(.{ @as(U32V, @splat(gx0)) +% @as(U32V, iota), @splat(gy), @splat(0) });
        bias = u32ToUnitExact(ws[0]);
    }
    const zero: F32V = @splat(0.0);
    const norm = res_nat * @as(F32V, @splat(1.0 / 255.0));
    const r = @select(f32, @abs(norm) < @as(F32V, @splat(1e-5)), zero, norm);
    const q = simd.floorV(V, simd.madd(F32V, @splat(255.0), r, bias));
    const qi: U32V = @bitCast(cvtTruncI32(@min(@max(q, zero), @as(F32V, @splat(255.0)))));
    const out: @Vector(V, u8) = @truncate(qi);
    return out;
}

// ---------------------------------------------------------------------------
// 4-corner load & deband step
// ---------------------------------------------------------------------------

inline fn load4CornersAvg(
    comptime T: type,
    src: [*]const T,
    xp_v: I32V,
    xn_v: I32V,
    yp_s_v: I32V,
    yn_s_v: I32V,
) F32V {
    const xpa: [V]i32 = xp_v;
    const xna: [V]i32 = xn_v;
    const ypa: [V]i32 = yp_s_v;
    const yna: [V]i32 = yn_s_v;

    if (comptime T == u8 or T == u16) {
        var sums: [V]i32 = undefined;
        inline for (0..V) |l| {
            const yp: usize = @intCast(ypa[l]);
            const yn: usize = @intCast(yna[l]);
            const xp: usize = @intCast(xpa[l]);
            const xn: usize = @intCast(xna[l]);
            const s0: i32 = src[yp + xp];
            const s1: i32 = src[yp + xn];
            const s2: i32 = src[yn + xn];
            const s3: i32 = src[yn + xp];
            sums[l] = (s0 + s1) + (s2 + s3);
        }
        return @as(F32V, @floatFromInt(@as(I32V, sums))) * @as(F32V, @splat(0.25));
    } else if (comptime T == f16) {
        var c0: [V]f16 = undefined;
        var c1: [V]f16 = undefined;
        var c2: [V]f16 = undefined;
        var c3: [V]f16 = undefined;
        inline for (0..V) |l| {
            const yp: usize = @intCast(ypa[l]);
            const yn: usize = @intCast(yna[l]);
            const xp: usize = @intCast(xpa[l]);
            const xn: usize = @intCast(xna[l]);
            c0[l] = src[yp + xp];
            c1[l] = src[yp + xn];
            c2[l] = src[yn + xn];
            c3[l] = src[yn + xp];
        }
        const f0: F32V = @floatCast(@as(@Vector(V, f16), c0));
        const f1: F32V = @floatCast(@as(@Vector(V, f16), c1));
        const f2: F32V = @floatCast(@as(@Vector(V, f16), c2));
        const f3: F32V = @floatCast(@as(@Vector(V, f16), c3));
        return (((f0 + f1) + f2) + f3) * @as(F32V, @splat(0.25));
    } else {
        var avgs: [V]f32 = undefined;
        inline for (0..V) |l| {
            const yp: usize = @intCast(ypa[l]);
            const yn: usize = @intCast(yna[l]);
            const xp: usize = @intCast(xpa[l]);
            const xn: usize = @intCast(xna[l]);
            avgs[l] = (((src[yp + xp] + src[yp + xn]) + src[yn + xn]) + src[yn + xp]) * 0.25;
        }
        return avgs;
    }
}

inline fn debandStep(
    comptime T: type,
    comptime interior: bool,
    src: [*]const T,
    res: F32V,
    st0: U32V,
    st1: U32V,
    px_f_v: F32V,
    py_f_v: F32V,
    max_x_v: F32V,
    max_y_v: F32V,
    stride_v: I32V,
    radius_i: f32,
    bound_i: f32,
) F32V {
    const dist = u32ToUnitFast(st0) * @as(F32V, @splat(radius_i));
    const sc = sinCosFromU32V(st1);
    const dx = dist * sc.c;
    const dy = dist * sc.s;
    const zero_v: F32V = @splat(0.0);

    var xp_v: I32V = undefined;
    var xn_v: I32V = undefined;
    var yp_v: I32V = undefined;
    var yn_v: I32V = undefined;
    if (comptime interior) {
        xp_v = cvtTruncI32(px_f_v + dx);
        xn_v = cvtTruncI32(px_f_v - dx);
        yp_v = cvtTruncI32(py_f_v + dy);
        yn_v = cvtTruncI32(py_f_v - dy);
    } else {
        xp_v = cvtTruncI32(@min(@max(simd.floorV(V, px_f_v + dx), zero_v), max_x_v));
        xn_v = cvtTruncI32(@min(@max(simd.floorV(V, px_f_v - dx), zero_v), max_x_v));
        yp_v = cvtTruncI32(@min(@max(simd.floorV(V, py_f_v + dy), zero_v), max_y_v));
        yn_v = cvtTruncI32(@min(@max(simd.floorV(V, py_f_v - dy), zero_v), max_y_v));
    }
    const avg = load4CornersAvg(T, src, xp_v, xn_v, yp_v *% stride_v, yn_v *% stride_v);
    const bound: F32V = @splat(bound_i);
    return @select(f32, @abs(res - avg) > bound, res, avg);
}

/// Non-inline row-range worker: keeping this out-of-line avoids 6x L1i code
/// bloat in the tiled plane driver (+24% 16T speedup on Zen 3).
fn processRowRange(
    comptime T: type,
    comptime interior: bool,
    comptime fixed_iters: u32,
    comptime has_grain: bool,
    comptime dmode: i32,
    src: [*]const T,
    dst: [*]T,
    w: u32,
    h: u32,
    src_stride: u32,
    dst_stride: u32,
    gy: u32,
    x_start: u32,
    x_end: u32,
    p: PlaneParams,
    peak_f: f32,
    zseed: u32,
    algo: DitherAlgo,
    dlut: ?[*]const f32,
) void {
    const scale_p: f32 = if (comptime T == u8 or T == u16) peak_f else 1.0;
    const threshold_s = (p.threshold / 1000.0) * scale_p;
    const grain_s = (p.grain / 1000.0) * scale_p;
    const stride_v: I32V = @splat(@intCast(src_stride));
    const py_f_v: F32V = @splat(@as(f32, @floatFromInt(gy)) + 0.5);
    const max_x_v: F32V = @splat(@floatFromInt(w - 1));
    const max_y_v: F32V = @splat(@floatFromInt(h - 1));
    const zero_v: F32V = @splat(0.0);
    const peak_v: F32V = @splat(peak_f);

    const y0_s = gy *% 1664525 +% 1013904223;
    const z0_s = zseed *% 1664525 +% 1013904223;
    const y0_v: U32V = @splat(y0_s);
    const z0_v: U32V = @splat(z0_s);
    const yz_v: U32V = @splat(y0_s *% z0_s);

    const iota_u = comptime blk: {
        var a: [V]u32 = undefined;
        for (0..V) |i| a[i] = @intCast(i);
        break :blk a;
    };
    const iota_f = comptime blk: {
        var a: [V]f32 = undefined;
        for (0..V) |i| a[i] = @as(f32, @floatFromInt(i)) + 0.5;
        break :blk a;
    };

    const src_row = @as(usize, gy) * src_stride;
    const dst_row = @as(usize, gy) * dst_stride;
    var gx: u32 = x_start;
    var x_lcg: U32V = (@as(U32V, @splat(gx)) +% @as(U32V, iota_u)) *% @as(U32V, @splat(1664525)) +% @as(U32V, @splat(1013904223));
    const x_lcg_step: U32V = @splat(@as(u32, V) *% 1664525);
    var px_f_v: F32V = @as(F32V, @splat(@floatFromInt(@as(i32, @intCast(gx))))) + @as(F32V, iota_f);
    const v_step_f: F32V = @splat(@as(f32, V));

    while (gx + V <= x_end) : ({
        gx += V;
        x_lcg +%= x_lcg_step;
        px_f_v += v_step_f;
    }) {
        var res: F32V = switch (T) {
            u8 => @floatFromInt(@as(@Vector(V, u8), src[src_row + gx ..][0..V].*)),
            u16 => @floatFromInt(@as(@Vector(V, u16), src[src_row + gx ..][0..V].*)),
            f16 => @floatCast(@as(@Vector(V, f16), src[src_row + gx ..][0..V].*)),
            f32 => src[src_row + gx ..][0..V].*,
            else => @compileError("unsupported sample type"),
        };

        var st: [3]U32V = undefined;
        if (comptime fixed_iters > 0) {
            inline for (1..fixed_iters + 1) |i| {
                st = if (i == 1) pcg3dFirstVec(x_lcg, y0_v, z0_v, yz_v) else pcg3dVec(st);
                const fi: f32 = @floatFromInt(i);
                res = debandStep(T, interior, src, res, st[0], st[1], px_f_v, py_f_v, max_x_v, max_y_v, stride_v, fi * p.radius, threshold_s * (1.0 / fi));
            }
        } else if (p.iterations > 0) {
            var i: u32 = 1;
            while (i <= p.iterations) : (i += 1) {
                st = if (i == 1) pcg3dFirstVec(x_lcg, y0_v, z0_v, yz_v) else pcg3dVec(st);
                const fi: f32 = @floatFromInt(i);
                res = debandStep(T, interior, src, res, st[0], st[1], px_f_v, py_f_v, max_x_v, max_y_v, stride_v, fi * p.radius, threshold_s / fi);
            }
        }

        if (comptime has_grain) {
            const gx_rng = if (comptime fixed_iters > 0)
                pcg3dGrainVec(st)
            else if (p.iterations == 0)
                pcg3dFirstGrainVec(x_lcg, y0_v, z0_v, yz_v)
            else
                pcg3dGrainVec(st);
            const g0 = u32ToUnitFast(gx_rng);
            res = simd.madd(F32V, @min(@abs(res), @as(F32V, @splat(grain_s))), g0 - @as(F32V, @splat(0.5)), res);
        }

        switch (T) {
            u8 => {
                if (comptime dmode >= 0) {
                    dst[dst_row + gx ..][0..V].* = ditherQuant8Vec(dmode, res, gx, gy, algo, dlut);
                } else {
                    const cl = @min(@max(res, zero_v), peak_v);
                    const qi = simd.cvtRoundI32(V, cl);
                    dst[dst_row + gx ..][0..V].* = simd.intCastSignedToUnsigned(@Vector(V, u8), qi);
                }
            },
            u16 => {
                const cl = @min(@max(res, zero_v), peak_v);
                const qi = simd.cvtRoundI32(V, cl);
                dst[dst_row + gx ..][0..V].* = simd.intCastSignedToUnsigned(@Vector(V, u16), qi);
            },
            f16 => {
                dst[dst_row + gx ..][0..V].* = simd.f32ToF16RtzV(V, res);
            },
            f32 => {
                dst[dst_row + gx ..][0..V].* = res;
            },
            else => @compileError("unsupported sample type"),
        }
    }

    // Scalar tail (< V pixels): identical math (sinCosFromU32Scalar + madd + RTE)
    // so output is bit-exact across V=4/8/16.
    const py_f = @as(f32, @floatFromInt(gy)) + 0.5;
    const max_x_f: f32 = @floatFromInt(w - 1);
    const max_y_f: f32 = @floatFromInt(h - 1);
    while (gx < x_end) : (gx += 1) {
        var state = [3]u32{ gx, gy, zseed };
        var res: f32 = switch (T) {
            u8, u16 => @floatFromInt(src[src_row + gx]),
            f16 => @floatCast(src[src_row + gx]),
            f32 => src[src_row + gx],
            else => @compileError("unsupported sample type"),
        };
        if (p.iterations > 0) {
            const px_f = @as(f32, @floatFromInt(gx)) + 0.5;
            var i: u32 = 1;
            while (i <= p.iterations) : (i += 1) {
                state = pcg3dScalar(state);
                const fi: f32 = @floatFromInt(i);
                const r0 = @as(f32, @floatFromInt(state[0] >> 8)) * inv_u24;
                const dist = r0 * (fi * p.radius);
                const sc = sinCosFromU32Scalar(state[1]);
                const dx = dist * sc.c;
                const dy = dist * sc.s;
                const xp: usize = @intFromFloat(@min(@max(@floor(px_f + dx), 0.0), max_x_f));
                const xn: usize = @intFromFloat(@min(@max(@floor(px_f - dx), 0.0), max_x_f));
                const yp: usize = @as(usize, @intFromFloat(@min(@max(@floor(py_f + dy), 0.0), max_y_f))) * src_stride;
                const yn: usize = @as(usize, @intFromFloat(@min(@max(@floor(py_f - dy), 0.0), max_y_f))) * src_stride;
                const avg: f32 = if (comptime T == u8 or T == u16) blk: {
                    const s0: i32 = src[yp + xp];
                    const s1: i32 = src[yp + xn];
                    const s2: i32 = src[yn + xn];
                    const s3: i32 = src[yn + xp];
                    break :blk @as(f32, @floatFromInt((s0 + s1) + (s2 + s3))) * 0.25;
                } else blk: {
                    const f0: f32 = if (comptime T == f16) @floatCast(src[yp + xp]) else src[yp + xp];
                    const f1: f32 = if (comptime T == f16) @floatCast(src[yp + xn]) else src[yp + xn];
                    const f2: f32 = if (comptime T == f16) @floatCast(src[yn + xn]) else src[yn + xn];
                    const f3: f32 = if (comptime T == f16) @floatCast(src[yn + xp]) else src[yn + xp];
                    break :blk (((f0 + f1) + f2) + f3) * 0.25;
                };
                const bound = if (comptime fixed_iters > 0) threshold_s * (1.0 / fi) else threshold_s / fi;
                res = if (@abs(res - avg) > bound) res else avg;
            }
        }
        if (comptime has_grain) {
            state = pcg3dScalar(state);
            const g0 = @as(f32, @floatFromInt(state[0] >> 8)) * inv_u24;
            res = simd.madd(f32, @min(@abs(res), grain_s), g0 - 0.5, res);
        }
        switch (T) {
            u8 => {
                if (comptime dmode >= 0) {
                    dst[dst_row + gx] = ditherQuant8Scalar(res, gx, gy, algo, dlut);
                } else {
                    const cl = @min(@max(res, 0.0), peak_f);
                    dst[dst_row + gx] = @intFromFloat(simd.roundNearestEven(cl));
                }
            },
            u16 => {
                const cl = @min(@max(res, 0.0), peak_f);
                dst[dst_row + gx] = @intFromFloat(simd.roundNearestEven(cl));
            },
            f16 => dst[dst_row + gx] = @bitCast(simd.f32ToF16Rtz(res)),
            f32 => dst[dst_row + gx] = res,
            else => @compileError("unsupported sample type"),
        }
    }
}

fn processPlaneTiled(
    comptime T: type,
    comptime fixed_iters: u32,
    comptime has_grain: bool,
    comptime dmode: i32,
    src: [*]const T,
    dst: [*]T,
    w: u32,
    h: u32,
    src_stride: u32,
    dst_stride: u32,
    p: PlaneParams,
    peak_f: f32,
    zseed: u32,
    algo: DitherAlgo,
    dlut: ?[*]const f32,
) void {
    const max_dim: u32 = @max(w, h);
    const margin_f: f64 = @as(f64, @floatFromInt(p.iterations)) * @as(f64, p.radius) + 1.0;
    const margin: u32 = if (margin_f >= @as(f64, @floatFromInt(max_dim))) max_dim else @intFromFloat(@ceil(margin_f));
    const y_in_start: u32 = @min(margin, h);
    const y_in_end: u32 = if (h > margin) h - margin else 0;
    const x_in_start: u32 = @min(margin, w);
    const x_in_end: u32 = if (w > margin) w - margin else 0;

    if (y_in_start >= y_in_end or x_in_start >= x_in_end) {
        for (0..h) |gy_u| {
            processRowRange(T, false, fixed_iters, has_grain, dmode, src, dst, w, h, src_stride, dst_stride, @intCast(gy_u), 0, w, p, peak_f, zseed, algo, dlut);
        }
        return;
    }

    // Top border rows
    for (0..y_in_start) |gy_u| {
        processRowRange(T, false, fixed_iters, has_grain, dmode, src, dst, w, h, src_stride, dst_stride, @intCast(gy_u), 0, w, p, peak_f, zseed, algo, dlut);
    }

    // Middle band: thin left/right border strips + pure-interior 256x32 L2 tiles
    const TW: u32 = 256;
    const TH: u32 = 32;
    var ty: u32 = y_in_start;
    while (ty < y_in_end) : (ty += TH) {
        const ty_end = @min(ty + TH, y_in_end);
        if (x_in_start > 0) {
            for (ty..ty_end) |gy_u| {
                processRowRange(T, false, fixed_iters, has_grain, dmode, src, dst, w, h, src_stride, dst_stride, @intCast(gy_u), 0, x_in_start, p, peak_f, zseed, algo, dlut);
            }
        }
        var tx: u32 = x_in_start;
        while (tx < x_in_end) : (tx += TW) {
            const tx_end = @min(tx + TW, x_in_end);
            for (ty..ty_end) |gy_u| {
                processRowRange(T, true, fixed_iters, has_grain, dmode, src, dst, w, h, src_stride, dst_stride, @intCast(gy_u), tx, tx_end, p, peak_f, zseed, algo, dlut);
            }
        }
        if (x_in_end < w) {
            for (ty..ty_end) |gy_u| {
                processRowRange(T, false, fixed_iters, has_grain, dmode, src, dst, w, h, src_stride, dst_stride, @intCast(gy_u), x_in_end, w, p, peak_f, zseed, algo, dlut);
            }
        }
    }

    // Bottom border rows
    for (y_in_end..h) |gy_u| {
        processRowRange(T, false, fixed_iters, has_grain, dmode, src, dst, w, h, src_stride, dst_stride, @intCast(gy_u), 0, w, p, peak_f, zseed, algo, dlut);
    }
}

/// Process one plane of `T` (`u8`, `u16`, `f16`, or `f32`).
/// `src_stride` and `dst_stride` are in elements of `T`.
pub fn processPlane(
    comptime T: type,
    cfg: *const Config,
    plane_idx: usize,
    src: [*]const T,
    dst: [*]T,
    w: u32,
    h: u32,
    src_stride: u32,
    dst_stride: u32,
    zseed: u32,
    apply_dither: bool,
) void {
    if (w == 0 or h == 0) return;
    const p = cfg.plane[plane_idx];
    const has_g = p.grain > 0.0;
    const do_dither = (comptime T == u8) and apply_dither;

    // Fast copy when no debanding, no grain, and no dithering.
    if (p.iterations == 0 and !has_g and !do_dither) {
        for (0..h) |gy| {
            @memcpy(dst[gy * dst_stride ..][0..w], src[gy * src_stride ..][0..w]);
        }
        return;
    }

    const peak_f: f32 = if (comptime T == u8)
        255.0
    else if (comptime T == u16)
        @floatFromInt((@as(u32, 1) << @as(u5, @intCast(cfg.bits))) - 1)
    else
        1.0;

    const dlut_ptr: ?[*]const f32 = if (cfg.dlut) |buf| buf.ptr else null;
    const dm: i32 = if (comptime T == u8)
        (if (!do_dither) -1 else if (cfg.dither_algo == .blue_noise or cfg.dither_algo == .bayer) 0 else 2)
    else
        -1;

    inline for (.{ true, false }) |hg| {
        if (has_g == hg) {
            if (comptime T == u8) {
                inline for (.{ -1, 0, 2 }) |d_c| {
                    if (dm == d_c) {
                        switch (p.iterations) {
                            1 => return processPlaneTiled(T, 1, hg, d_c, src, dst, w, h, src_stride, dst_stride, p, peak_f, zseed, cfg.dither_algo, dlut_ptr),
                            2 => return processPlaneTiled(T, 2, hg, d_c, src, dst, w, h, src_stride, dst_stride, p, peak_f, zseed, cfg.dither_algo, dlut_ptr),
                            3 => return processPlaneTiled(T, 3, hg, d_c, src, dst, w, h, src_stride, dst_stride, p, peak_f, zseed, cfg.dither_algo, dlut_ptr),
                            else => return processPlaneTiled(T, 0, hg, d_c, src, dst, w, h, src_stride, dst_stride, p, peak_f, zseed, cfg.dither_algo, dlut_ptr),
                        }
                    }
                }
            } else {
                switch (p.iterations) {
                    1 => return processPlaneTiled(T, 1, hg, -1, src, dst, w, h, src_stride, dst_stride, p, peak_f, zseed, cfg.dither_algo, dlut_ptr),
                    2 => return processPlaneTiled(T, 2, hg, -1, src, dst, w, h, src_stride, dst_stride, p, peak_f, zseed, cfg.dither_algo, dlut_ptr),
                    3 => return processPlaneTiled(T, 3, hg, -1, src, dst, w, h, src_stride, dst_stride, p, peak_f, zseed, cfg.dither_algo, dlut_ptr),
                    else => return processPlaneTiled(T, 0, hg, -1, src, dst, w, h, src_stride, dst_stride, p, peak_f, zseed, cfg.dither_algo, dlut_ptr),
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Host-free unit tests
// ---------------------------------------------------------------------------

test "sinCosFromU32V matches scalar and std.math across all quadrants" {
    const samples = [_]u32{
        0x0000_0000, 0x0000_0001, 0x1FFF_FFFF, 0x2000_0000,
        0x3FFF_FFFF, 0x4000_0000, 0x5FFF_FFFF, 0x6000_0000,
        0x8000_0000, 0xA000_0000, 0xC000_0000, 0xDFFF_FFFF,
        0xE000_0000, 0xFFFF_FFFF, 0x1234_5678, 0x9ABC_DEF0,
    };
    var idx: usize = 0;
    while (idx + V <= samples.len) : (idx += V) {
        const uv: U32V = samples[idx..][0..V].*;
        const vsc = sinCosFromU32V(uv);
        const sa: [V]f32 = vsc.s;
        const ca: [V]f32 = vsc.c;
        for (0..V) |l| {
            const u = samples[idx + l];
            const ssc = sinCosFromU32Scalar(u);
            try std.testing.expectEqual(@as(u32, @bitCast(ssc.s)), @as(u32, @bitCast(sa[l])));
            try std.testing.expectEqual(@as(u32, @bitCast(ssc.c)), @as(u32, @bitCast(ca[l])));
            const th: f64 = @as(f64, @floatFromInt(u)) * (2.0 * math.pi / 4294967296.0);
            try std.testing.expectApproxEqAbs(@as(f32, @floatCast(@sin(th))), sa[l], 2e-6);
            try std.testing.expectApproxEqAbs(@as(f32, @floatCast(@cos(th))), ca[l], 2e-6);
        }
    }
}

test "f32ToF16RtzV matches scalar f32ToF16Rtz" {
    const vals = [_]f32{
        0.0,       -0.0,      1.0,       -1.0,
        0.5,       0.3333333, 65504.0,   100000.0,
        -100000.0, 1e-6,      1e-10,     0.1234567,
        0.9999999, 123.456,   -0.000123, 0.00006103515625,
    };
    var idx: usize = 0;
    while (idx + V <= vals.len) : (idx += V) {
        const vv: F32V = vals[idx..][0..V].*;
        const out_v: [V]u16 = @bitCast(simd.f32ToF16RtzV(V, vv));
        for (0..V) |l| {
            try std.testing.expectEqual(simd.f32ToF16Rtz(vals[idx + l]), out_v[l]);
        }
    }
}

test "generateBlueNoise and generateBayer are uniform permutations of [0, 1)" {
    var bn: [dlut_len]f32 = undefined;
    try generateBlueNoise(&bn);
    var seen_bn: [dlut_len]bool = @splat(false);
    for (bn) |v| {
        const idx: usize = @intFromFloat(@round(v * @as(f32, @floatFromInt(dlut_len))));
        try std.testing.expect(!seen_bn[idx]);
        seen_bn[idx] = true;
    }

    var bay: [dlut_len]f32 = undefined;
    generateBayer(&bay);
    var seen_bay: [dlut_len]bool = @splat(false);
    for (bay) |v| {
        const idx: usize = @intFromFloat(@round(v * @as(f32, @floatFromInt(dlut_len))));
        try std.testing.expect(!seen_bay[idx]);
        seen_bay[idx] = true;
    }
}

test "processPlane handles tiny 1x1, odd widths, separate strides, and 10-bit peak" {
    var cfg = try Config.init(.{ .{}, .{}, .{} }, false, 10, false, .blue_noise);
    defer cfg.deinit();

    // 1x1 tiny frame
    const s1 = [_]u16{512};
    var d1 = [_]u16{0};
    processPlane(u16, &cfg, 0, &s1, &d1, 1, 1, 1, 1, 0, false);
    try std.testing.expect(d1[0] <= 1023);

    // Odd 37x19 with distinct src_stride=48, dst_stride=64
    var src: [19 * 48]u16 = @splat(500);
    var dst: [19 * 64]u16 = @splat(0);
    for (0..19) |y| for (0..37) |x| {
        src[y * 48 + x] = @intCast((x * 11 + y * 17) % 1024);
    };
    processPlane(u16, &cfg, 0, &src, &dst, 37, 19, 48, 64, 3, false);
    for (0..19) |y| for (0..37) |x| {
        try std.testing.expect(dst[y * 64 + x] <= 1023);
    };
}
