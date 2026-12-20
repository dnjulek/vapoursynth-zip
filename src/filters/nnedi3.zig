//! Host-free CPU NNEDI3 interpolation core.
//!
//! Two predictor backends sharing the same 6-row ring buffer and wide FP32 prescreener:
//! - Default (`int16_predictor=true`): Neuron-major `8W×1P` (`cv<=4` sm + el fused)
//!   overflow-proof 14-bit dynamic INT16-HQ GEMM (`vpmaddwd` on AVX/AVX2 / `vpdpwssd` on
//!   AVX-512 VNNI / `pmaddwd` on SSE2), zero input transpose, `B=64` L1D weight reuse.
//!   ~1.43× faster on QTGMC (`nsize=1, nns=4, qual=2`, ~108 dB vs FP32 in 16-bit), and
//!   88–104 dB across other INT16 nets. High-sensitivity softmax nets (`nsize=2, nns=4`;
//!   `nsize∈{3,6}, nns=4, qual=2`; `nsize=3, nns=2, qual=2`) automatically fall back to
//!   exact FP32 in `Data.init`. Because `epilogueNM` reduces across `V` neuron lanes,
//!   INT16 output may differ by ±1 LSB u16 (~3e-7 f32) between AVX2 (`V=8`) and AVX-512 (`V=16`).
//! - Exact FP32 (`int16_predictor=false`): Pixel-major `MR=4 x NR=3*V` FP32 GEMM
//!   (`gemm_f32_p24x4`), 100% deterministic and byte-identical across FMA targets
//!   (AVX2 / AVX-512 / NEON).

const std = @import("std");
const builtin = @import("builtin");
const common = @import("../common.zig");
const simd = @import("simd.zig");
pub const weights = @import("nnedi3_weights.zig");

pub const io = common.io;
pub const allocator = common.kernel_allocator;
pub const PackedWeights = weights.PackedWeights;

pub const margin_h: usize = 24;
pub const margin_v: usize = 3;

/// Target SIMD width in f32 lanes:
/// - 16 on AVX-512F (`znver4-sse4a`, `x86_64_v4`)
/// - 8 on AVX2+FMA (`haswell`, `x86_64_v3`)
/// - 4 on SSE2 (`x86_64`, `x86_64-macos`) and AArch64 NEON
pub const V: comptime_int = blk: {
    if (builtin.target.cpu.arch == .x86_64) {
        if (simd.use_avx512f) break :blk 16;
        if (simd.use_avx2 and simd.has_fma) break :blk 8;
        break :blk 4;
    }
    break :blk 4;
};

pub const F32V = @Vector(V, f32);
pub const I32V = @Vector(V, i32);
pub const U32V = @Vector(V, u32);
pub const I16V = @Vector(2 * V, i16);
pub const P_BATCH: comptime_int = 3 * V;
pub const NM_BATCH: comptime_int = 64;
const Q_CAP: comptime_int = @max(P_BATCH, NM_BATCH);

/// Host-independent NNEDI3 configuration (owned by VS and AVS adapters).
pub const Data = struct {
    field: u2 = 0,
    dh: bool = false,
    nsize: u3 = 6,
    nns_sel: u3 = 1,
    qual: u2 = 1,
    etype: u1 = 0,
    pscrn: u3 = 2,
    int16_predictor: bool = true,
    peak_f: f32 = 0.0,
    pw: PackedWeights = .{},

    pub const Args = struct {
        field: i32,
        dh: bool,
        nsize: i32,
        nns: i32,
        qual: i32,
        etype: i32,
        pscrn: i32,
        int16_predictor: bool = true,
    };

    /// Shared argument validation (no filter-name prefix).
    pub fn check(a: Args, num_planes: usize, height: i32, sub_h: u5, process: [3]bool) ?[:0]const u8 {
        if (a.field < 0 or a.field > 3) return "field must be 0, 1, 2, or 3.";
        if (a.dh and a.field > 1) return "field must be 0 or 1 when dh=True.";
        if (a.nsize < 0 or a.nsize > 6) return "nsize must be between 0 and 6 (inclusive).";
        if (a.nns < 0 or a.nns > 4) return "nns must be between 0 and 4 (inclusive).";
        if (a.qual < 1 or a.qual > 2) return "qual must be 1 or 2.";
        if (a.etype < 0 or a.etype > 1) return "etype must be 0 or 1.";
        if (a.pscrn < 0 or a.pscrn > 4) return "pscrn must be between 0 and 4 (inclusive).";
        if (a.dh) {
            for (0..num_planes) |p| {
                if (!process[p]) return "all planes must be processed when dh=True.";
            }
            if (height > std.math.maxInt(i32) / 2) return "frame too large.";
        } else {
            for (0..num_planes) |p| {
                if (!process[p]) continue;
                const ph = if (p == 0) height else height >> sub_h;
                if ((ph & 1) != 0) return "plane's height must be mod 2 when dh=False.";
            }
        }
        return null;
    }

    /// Nets whose softmax weights have high-magnitude near-tied logits requiring >16-bit
    /// precision: `nsize=2, nns=4` (72.0 dB / 641 LSB u16), `nsize=3, nns=4, qual=2`
    /// (69.6 dB / 810 LSB u16), `nsize=6, nns=4, qual=2` (76.6 dB / 349 LSB u16), plus
    /// borderline `nsize=3, nns=2, qual=2` (87.2 dB / 112 LSB u16). Gate them to exact FP32
    /// at `create()` so every INT16 net stays <= 40 LSB / >= 88 dB in 16-bit.
    pub fn int16Allowed(nsize: u3, nns_sel: u3, qual: u2) bool {
        if (nns_sel == 4) {
            if (nsize == 2) return false;
            if ((nsize == 3 or nsize == 6) and qual >= 2) return false;
        }
        if (nns_sel == 2 and nsize == 3 and qual >= 2) return false;
        return true;
    }

    pub fn init(a: Args, is_float: bool, bits: u32, raw_weights: []const u8) error{ InvalidWeights, OutOfMemory }!Data {
        const peak_u: u32 = if (is_float) 0 else (@as(u32, 1) << @intCast(bits)) - 1;
        const peak_f: f32 = @floatFromInt(peak_u);
        const pixel_half: f64 = if (is_float) 0.5 else @as(f64, @floatFromInt(peak_u)) / 2.0;

        const nsize: u3 = @intCast(a.nsize);
        const nns_sel: u3 = @intCast(a.nns);
        const qual: u2 = @intCast(a.qual);
        const etype: u1 = @intCast(a.etype);
        const pscrn: u3 = @intCast(a.pscrn);
        const use_int16 = a.int16_predictor and int16Allowed(nsize, nns_sel, qual);

        const pw = try weights.packWeights(raw_weights, .{
            .nsize = nsize,
            .nns_sel = nns_sel,
            .qual = qual,
            .etype = etype,
            .pscrn = pscrn,
            .pixel_half = pixel_half,
            .int16_predictor = use_int16,
            .vec_lanes = V,
        });

        return .{
            .field = @intCast(a.field),
            .dh = a.dh,
            .nsize = nsize,
            .nns_sel = nns_sel,
            .qual = qual,
            .etype = etype,
            .pscrn = pscrn,
            .int16_predictor = use_int16,
            .peak_f = peak_f,
            .pw = pw,
        };
    }

    pub fn deinit(self: *const Data) void {
        self.pw.deinit();
    }

    pub fn xdim(self: *const Data) usize {
        return weights.xdim_table[self.nsize];
    }

    pub fn ydim(self: *const Data) usize {
        return weights.ydim_table[self.nsize];
    }

    pub fn nns(self: *const Data) usize {
        return weights.nns_table[self.nns_sel];
    }

    pub fn fs(self: *const Data) usize {
        return self.xdim() * self.ydim();
    }
};

/// Per-thread / per-request reusable scratch (heap-allocated so `processPlane`
/// has zero large stack frames and zero Windows `__chkstk_ms` probes).
pub const Scratch = struct {
    pad_stride: usize = 0,
    pad_f32: []align(64) f32 = &.{},
    active_xs: []align(64) u32 = &.{},
    // Batch queue storage (kept inside Scratch instead of on stack).
    x_grp: [V][288]f32 align(64) = undefined,
    grp_mu: [V]f32 align(64) = @splat(0.0),
    grp_inv: [V]f32 align(64) = @splat(0.0),
    x_panel: [288][3]F32V align(64) = undefined,
    // Neuron-major INT16-HQ buffers (zero transpose).
    x_px_i16: [NM_BATCH][144]u32 align(64) = undefined,
    x_tmp_u: [288]f32 align(64) = undefined,
    x_inv_sc: [NM_BATCH]f32 align(64) = @splat(0.0),
    vsum_nm: [NM_BATCH]F32V align(64) = undefined,
    wsum_nm: [NM_BATCH]F32V align(64) = undefined,
    res_nm: [NM_BATCH]f32 align(64) = @splat(0.0),
    means: [Q_CAP]f32 align(64) = @splat(0.0),
    sds: [Q_CAP]f32 align(64) = @splat(0.0),
    dst_ptrs: [Q_CAP]*anyopaque = undefined,
    count: usize = 0,
};

pub fn allocScratch(w: usize) error{OutOfMemory}!*Scratch {
    // Extra 4*V headroom guarantees `deinterleave4`'s lookahead load at the
    // end of a row never reads past `pad_f32` (especially for V=16 AVX-512).
    const pad_stride = std.mem.alignForward(usize, w + margin_h * 2 + 4 * V, 16);
    const s = try allocator.create(Scratch);
    s.* = .{ .pad_stride = pad_stride };
    errdefer freeScratch(s);
    s.pad_f32 = try allocator.alignedAlloc(f32, .@"64", 6 * pad_stride);
    s.active_xs = try allocator.alignedAlloc(u32, .@"64", w + 16);
    return s;
}

pub fn freeScratch(s: *Scratch) void {
    allocator.free(s.pad_f32);
    allocator.free(s.active_xs);
    allocator.destroy(s);
}

// ---------------------------------------------------------------------------
// Deterministic FP32 math & sample I/O
// ---------------------------------------------------------------------------

inline fn clampF32(x: f32, lo: f32, hi: f32) f32 {
    return @min(@max(x, lo), hi);
}

inline fn elliottScalar(x: f32) f32 {
    return x / (1.0 + @abs(x));
}

/// Degree-5 Chebyshev-economized minimax `exp2(x)` on `[-0.5, 0.5]` (< 1 ULP).
/// Deterministic across Intel/AMD and AVX2/AVX-512.
inline fn exp2Poly5V(x_in: F32V) F32V {
    const clamp_log2: F32V = @splat(@floatCast(80.0 * std.math.log2e));
    const x = @min(@max(x_in, -clamp_log2), clamp_log2);
    const n_f = simd.roundNearestEvenV(V, x);
    const f = x - n_f;
    const n_i: I32V = @intFromFloat(n_f);
    const exp_bits: I32V = (n_i +% @as(I32V, @splat(127))) << @splat(23);
    const pow2_n: F32V = @bitCast(exp_bits);

    var p: F32V = @splat(1.33335581e-3);
    p = simd.madd(F32V, p, f, @splat(9.6758923e-3));
    p = simd.madd(F32V, p, f, @splat(5.55041087e-2));
    p = simd.madd(F32V, p, f, @splat(2.4022109e-1));
    p = simd.madd(F32V, p, f, @splat(6.93147181e-1));
    p = simd.madd(F32V, p, f, @splat(1.00000008));
    return pow2_n * p;
}

inline fn cubic4(v0: f32, v1: f32, v2: f32, v3: f32) f32 {
    return simd.madd(f32, -3.0 / 32.0, v0 + v3, (19.0 / 32.0) * (v1 + v2));
}

inline fn cubic4V(v0: F32V, v1: F32V, v2: F32V, v3: F32V) F32V {
    const c_out: F32V = @splat(-3.0 / 32.0);
    const c_in: F32V = @splat(19.0 / 32.0);
    return simd.madd(F32V, c_out, v0 + v3, c_in * (v1 + v2));
}

inline fn loadSample(comptime T: type, ptr: [*]const T, idx: usize) f32 {
    return switch (T) {
        u8, u16 => @floatFromInt(ptr[idx]),
        f16 => @floatCast(ptr[idx]),
        f32 => ptr[idx],
        else => @compileError("unsupported sample type"),
    };
}

inline fn storeSample(comptime T: type, ptr: [*]T, idx: usize, val: f32, peak_f: f32) void {
    switch (T) {
        u8, u16 => {
            const q: u32 = @intFromFloat(simd.roundNearestEven(clampF32(val, 0.0, peak_f)));
            ptr[idx] = @truncate(q);
        },
        f16 => ptr[idx] = @floatCast(val),
        f32 => ptr[idx] = val,
        else => @compileError("unsupported sample type"),
    }
}

inline fn storeVec(comptime T: type, ptr: [*]T, idx: usize, v: F32V, peak_f: f32) void {
    switch (T) {
        u8, u16 => {
            const zero: F32V = @splat(0.0);
            const pv: F32V = @splat(peak_f);
            const cl = @min(@max(v, zero), pv);
            const qi: I32V = simd.cvtRoundI32(V, cl);
            const qu: U32V = @bitCast(qi);
            const qt: @Vector(V, T) = @truncate(qu);
            ptr[idx..][0..V].* = qt;
        },
        f16 => {
            const o: @Vector(V, f16) = @floatCast(v);
            ptr[idx..][0..V].* = o;
        },
        f32 => ptr[idx..][0..V].* = v,
        else => @compileError("unsupported sample type"),
    }
}

fn fillPaddedRowF32(comptime T: type, src_row: [*]const T, dst_pad: [*]f32, w: usize, pad_stride: usize) void {
    var x: usize = 0;
    while (x + V <= w) : (x += V) {
        const s: @Vector(V, T) = src_row[x..][0..V].*;
        const vf: F32V = switch (T) {
            u8, u16 => @floatFromInt(s),
            f16 => @floatCast(s),
            f32 => s,
            else => @compileError("unsupported sample type"),
        };
        dst_pad[margin_h + x ..][0..V].* = vf;
    }
    while (x < w) : (x += 1) {
        dst_pad[margin_h + x] = loadSample(T, src_row, x);
    }
    const left_v = dst_pad[margin_h];
    const right_v = dst_pad[margin_h + w - 1];
    @memset(dst_pad[0..margin_h], left_v);
    @memset(dst_pad[margin_h + w .. pad_stride], right_v);
}

// ---------------------------------------------------------------------------
// Prescreeners (`pscrn == 1` old, `pscrn == 2..4` wide SIMD FP32)
// ---------------------------------------------------------------------------

noinline fn prescreenOldRow(
    comptime T: type,
    rows4: [4][*]const f32,
    dst_row: [*]T,
    active_xs: [*]u32,
    w: usize,
    ps: *const weights.PrescreenerOld,
    peak_f: f32,
) usize {
    var cnt: usize = 0;
    const ones: F32V = @splat(1.0);
    const MaskInt = @Int(.unsigned, V);
    var x: usize = 0;

    // Vectorize across V consecutive pixels (identical FMA order & IEEE `/` to the scalar tail).
    while (x + V <= w) : (x += V) {
        const c0 = margin_h + x - 5;
        var st: [8]F32V = undefined;
        {
            var a0: F32V = @splat(0.0);
            var a1: F32V = @splat(0.0);
            var a2: F32V = @splat(0.0);
            var a3: F32V = @splat(0.0);
            inline for (0..4) |dr| {
                const rp = rows4[dr] + c0;
                inline for (0..12) |dc| {
                    const tap = dr * 12 + dc;
                    const xv: F32V = rp[dc..][0..V].*;
                    a0 = simd.madd(F32V, @splat(ps.kernel_l0[0][tap]), xv, a0);
                    a1 = simd.madd(F32V, @splat(ps.kernel_l0[1][tap]), xv, a1);
                    a2 = simd.madd(F32V, @splat(ps.kernel_l0[2][tap]), xv, a2);
                    a3 = simd.madd(F32V, @splat(ps.kernel_l0[3][tap]), xv, a3);
                }
            }
            a0 += @splat(ps.bias_l0[0]);
            a1 += @splat(ps.bias_l0[1]);
            a2 += @splat(ps.bias_l0[2]);
            a3 += @splat(ps.bias_l0[3]);
            st[0] = a0;
            st[1] = a1 / (ones + @abs(a1));
            st[2] = a2 / (ones + @abs(a2));
            st[3] = a3 / (ones + @abs(a3));
        }
        for (0..4) |n| {
            var acc: F32V = @splat(0.0);
            inline for (0..4) |k| {
                acc = simd.madd(F32V, @splat(ps.kernel_l1[n][k]), st[k], acc);
            }
            const v = acc + @as(F32V, @splat(ps.bias_l1[n]));
            st[4 + n] = v / (ones + @abs(v));
        }
        var l2: [4]F32V = undefined;
        for (0..4) |n| {
            var acc: F32V = @splat(0.0);
            inline for (0..8) |k| {
                acc = simd.madd(F32V, @splat(ps.kernel_l2[n][k]), st[k], acc);
            }
            l2[n] = acc + @as(F32V, @splat(ps.bias_l2[n]));
        }

        const cx = margin_h + x;
        const cval = cubic4V(
            rows4[0][cx..][0..V].*,
            rows4[1][cx..][0..V].*,
            rows4[2][cx..][0..V].*,
            rows4[3][cx..][0..V].*,
        );
        storeVec(T, dst_row, x, cval, peak_f);

        const active: @Vector(V, bool) = @max(l2[2], l2[3]) > @max(l2[0], l2[1]);
        var fm: u32 = @as(MaskInt, @bitCast(active));
        while (fm != 0) {
            const b: u32 = @ctz(fm);
            active_xs[cnt] = @intCast(x + b);
            cnt += 1;
            fm &= fm - 1;
        }
    }

    while (x < w) : (x += 1) {
        const c0 = margin_h + x - 5;
        var st: [8]f32 = undefined;
        for (0..4) |n| {
            var acc: f32 = 0.0;
            for (0..4) |dr| {
                const rp = rows4[dr] + c0;
                for (0..12) |dc| acc = simd.madd(f32, ps.kernel_l0[n][dr * 12 + dc], rp[dc], acc);
            }
            const v = acc + ps.bias_l0[n];
            st[n] = if (n == 0) v else elliottScalar(v);
        }
        for (0..4) |n| {
            var acc: f32 = 0.0;
            for (0..4) |k| acc = simd.madd(f32, ps.kernel_l1[n][k], st[k], acc);
            st[4 + n] = elliottScalar(acc + ps.bias_l1[n]);
        }
        var l2: [4]f32 = undefined;
        for (0..4) |n| {
            var acc: f32 = 0.0;
            for (0..8) |k| acc = simd.madd(f32, ps.kernel_l2[n][k], st[k], acc);
            l2[n] = acc + ps.bias_l2[n];
        }
        if (@max(l2[2], l2[3]) > @max(l2[0], l2[1])) {
            active_xs[cnt] = @intCast(x);
            cnt += 1;
        } else {
            const cx = margin_h + x;
            storeSample(T, dst_row, x, cubic4(rows4[0][cx], rows4[1][cx], rows4[2][cx], rows4[3][cx]), peak_f);
        }
    }
    return cnt;
}

inline fn deinterleave4(rp: [*]const f32) [4]F32V {
    const v0: F32V = rp[0 * V ..][0..V].*;
    const v1: F32V = rp[1 * V ..][0..V].*;
    const v2: F32V = rp[2 * V ..][0..V].*;
    const v3: F32V = rp[3 * V ..][0..V].*;
    const e0 = simd.evenLanesF32(V, v0, v1);
    const o0 = simd.oddLanesF32(V, v0, v1);
    const e1 = simd.evenLanesF32(V, v2, v3);
    const o1 = simd.oddLanesF32(V, v2, v3);
    return .{
        simd.evenLanesF32(V, e0, e1),
        simd.evenLanesF32(V, o0, o1),
        simd.oddLanesF32(V, e0, e1),
        simd.oddLanesF32(V, o0, o1),
    };
}

const slide_masks: [4][V]i32 = blk: {
    var out: [4][V]i32 = undefined;
    for (0..4) |shift| {
        for (0..V) |i| {
            if (i + shift < V) {
                out[shift][i] = @intCast(i + shift);
            } else {
                out[shift][i] = -@as(i32, @intCast((i + shift - V) + 1));
            }
        }
    }
    break :blk out;
};

inline fn slideVec(a: F32V, b: F32V, comptime shift: comptime_int) F32V {
    if (shift == 0) return a;
    return @shuffle(f32, a, b, slide_masks[shift]);
}

/// Wide SIMD FP32 prescreener (`4*V` pixels/iter: 32 AVX2, 64 AVX-512, 16 SSE2/NEON).
/// Exact IEEE `/` for Elliott + bitmask `@ctz` active extraction.
noinline fn prescreenNewRowWide(
    comptime T: type,
    rows4: [4][*]const f32,
    dst_row: [*]T,
    active_xs: [*]u32,
    w: usize,
    ps: *const weights.PrescreenerNew,
    peak_f: f32,
) usize {
    @setEvalBranchQuota(64000);
    var cnt: usize = 0;
    const step_px: comptime_int = 4 * V;
    const ones: F32V = @splat(1.0);
    const zero: F32V = @splat(0.0);
    const MaskInt = @Int(.unsigned, V);
    var x: usize = 0;

    if (w >= step_px) {
        var cur_p: [4][4]F32V = undefined;
        inline for (0..4) |dr| {
            cur_p[dr] = deinterleave4(rows4[dr] + (margin_h - 6));
        }

        while (x + step_px <= w) : (x += step_px) {
            const c0 = margin_h + x - 6;
            var a0: F32V = @splat(0.0);
            var a1: F32V = @splat(0.0);
            var a2: F32V = @splat(0.0);
            var a3: F32V = @splat(0.0);

            inline for (0..4) |dr| {
                const next_p = deinterleave4(rows4[dr] + c0 + step_px);
                inline for (0..4) |g| {
                    inline for (0..4) |ph| {
                        const tap = dr * 16 + g * 4 + ph;
                        const xv = slideVec(cur_p[dr][ph], next_p[ph], g);
                        a0 = simd.madd(F32V, @splat(ps.kernel_l0[0][tap]), xv, a0);
                        a1 = simd.madd(F32V, @splat(ps.kernel_l0[1][tap]), xv, a1);
                        a2 = simd.madd(F32V, @splat(ps.kernel_l0[2][tap]), xv, a2);
                        a3 = simd.madd(F32V, @splat(ps.kernel_l0[3][tap]), xv, a3);
                    }
                }
                cur_p[dr] = next_p;
            }

            a0 += @splat(ps.bias_l0[0]);
            a1 += @splat(ps.bias_l0[1]);
            a2 += @splat(ps.bias_l0[2]);
            a3 += @splat(ps.bias_l0[3]);
            const st0 = a0 / (ones + @abs(a0));
            const st1 = a1 / (ones + @abs(a1));
            const st2 = a2 / (ones + @abs(a2));
            const st3 = a3 / (ones + @abs(a3));

            var fail_masks: [4]u32 = undefined;
            inline for (0..4) |n| {
                var o: F32V = @splat(0.0);
                o = simd.madd(F32V, @splat(ps.kernel_l1[n][0]), st0, o);
                o = simd.madd(F32V, @splat(ps.kernel_l1[n][1]), st1, o);
                o = simd.madd(F32V, @splat(ps.kernel_l1[n][2]), st2, o);
                o = simd.madd(F32V, @splat(ps.kernel_l1[n][3]), st3, o);
                const pass: @Vector(V, bool) = (o + @as(F32V, @splat(ps.bias_l1[n]))) > zero;
                const fail_bits: MaskInt = ~@as(MaskInt, @bitCast(pass));
                fail_masks[n] = fail_bits;
            }

            // Branchless vectorized cubic fallback for all pixels in the chunk.
            inline for (0..4) |chunk| {
                const cx = margin_h + x + chunk * V;
                const cval = cubic4V(
                    rows4[0][cx..][0..V].*,
                    rows4[1][cx..][0..V].*,
                    rows4[2][cx..][0..V].*,
                    rows4[3][cx..][0..V].*,
                );
                storeVec(T, dst_row, x + chunk * V, cval, peak_f);
            }

            if ((fail_masks[0] | fail_masks[1] | fail_masks[2] | fail_masks[3]) != 0) {
                inline for (0..4) |n| {
                    var fm = fail_masks[n];
                    while (fm != 0) {
                        const b: u32 = @ctz(fm);
                        active_xs[cnt] = @intCast(x + @as(usize, b) * 4 + n);
                        cnt += 1;
                        fm &= fm - 1;
                    }
                }
            }
        }
    }

    // Tail (< 4*V pixels) — identical FMA + IEEE div order.
    while (x < w) : (x += 4) {
        const c0 = margin_h + x - 6;
        var st: [4]f32 = undefined;
        for (0..4) |n| {
            var acc: f32 = 0.0;
            for (0..4) |dr| {
                const rp = rows4[dr] + c0;
                for (0..16) |dc| acc = simd.madd(f32, ps.kernel_l0[n][dr * 16 + dc], rp[dc], acc);
            }
            st[n] = elliottScalar(acc + ps.bias_l0[n]);
        }
        for (0..4) |n| {
            if (x + n >= w) break;
            var acc: f32 = 0.0;
            for (0..4) |k| acc = simd.madd(f32, ps.kernel_l1[n][k], st[k], acc);
            if (!(acc + ps.bias_l1[n] > 0.0)) {
                active_xs[cnt] = @intCast(x + n);
                cnt += 1;
            } else {
                const cx = margin_h + x + n;
                storeSample(T, dst_row, x + n, cubic4(rows4[0][cx], rows4[1][cx], rows4[2][cx], rows4[3][cx]), peak_f);
            }
        }
    }
    return cnt;
}

// ---------------------------------------------------------------------------
// Single-pass anchor-centered window extraction (tier-invariant!)
// ---------------------------------------------------------------------------

const AnchorStats = struct {
    mean: f32,
    sd: f32,
    inv_std: f32,
    m_u: f32,
    max_abs_xn: f32 = 0.0,
};

inline fn extractAnchorWindowFixed(
    comptime xdim: usize,
    comptime ydim: usize,
    comptime track_mm: bool,
    rows_y: []const [*]const f32,
    x: usize,
    out_u: [*]f32,
) AnchorStats {
    const col0 = margin_h + x - (xdim / 2 - 1);
    const fs = xdim * ydim;
    const inv_fs: f32 = 1.0 / @as(f32, @floatFromInt(fs));
    const anchor = rows_y[0][col0];
    const anchor_v: @Vector(8, f32) = @splat(anchor);

    var s1_v: @Vector(8, f32) = @splat(0.0);
    var s2_v: @Vector(8, f32) = @splat(0.0);
    var mn_v: @Vector(8, f32) = @splat(0.0);
    var mx_v: @Vector(8, f32) = @splat(0.0);
    inline for (0..ydim) |dr| {
        const rp = rows_y[dr] + col0;
        comptime var dc: usize = 0;
        inline while (dc < xdim) : (dc += 8) {
            const v: @Vector(8, f32) = rp[dc..][0..8].*;
            const u = v - anchor_v;
            out_u[dr * xdim + dc ..][0..8].* = u;
            s1_v += u;
            s2_v = simd.madd(@Vector(8, f32), u, u, s2_v);
            if (comptime track_mm) {
                mn_v = @min(mn_v, u);
                mx_v = @max(mx_v, u);
            }
        }
    }
    const s1a: [8]f32 = s1_v;
    const s2a: [8]f32 = s2_v;
    const s1 = ((s1a[0] + s1a[4]) + (s1a[1] + s1a[5])) + ((s1a[2] + s1a[6]) + (s1a[3] + s1a[7]));
    const s2 = ((s2a[0] + s2a[4]) + (s2a[1] + s2a[5])) + ((s2a[2] + s2a[6]) + (s2a[3] + s2a[7]));

    const m_u = s1 * inv_fs;
    const mean = anchor + m_u;
    const variance = @max(simd.madd(f32, -m_u, m_u, s2 * inv_fs), 0.0);
    var sd: f32 = 0.0;
    var inv_std: f32 = 0.0;
    var max_abs_xn: f32 = 0.0;
    if (variance >= 1.1920929e-7) {
        sd = @sqrt(variance);
        inv_std = 1.0 / sd;
        if (comptime track_mm) {
            const mn = @reduce(.Min, mn_v);
            const mx = @reduce(.Max, mx_v);
            max_abs_xn = @max(@abs(mx - m_u), @abs(mn - m_u)) * inv_std;
        }
    }
    return .{ .mean = mean, .sd = sd, .inv_std = inv_std, .m_u = m_u, .max_abs_xn = max_abs_xn };
}

inline fn extractAnchorWindow(
    comptime track_mm: bool,
    rows_y: []const [*]const f32,
    x: usize,
    xdim: usize,
    ydim: usize,
    out_u: [*]f32,
) AnchorStats {
    if (xdim == 16 and ydim == 6) {
        return extractAnchorWindowFixed(16, 6, track_mm, rows_y, x, out_u);
    }
    if (xdim == 32 and ydim == 4) {
        return extractAnchorWindowFixed(32, 4, track_mm, rows_y, x, out_u);
    }
    const col0 = margin_h + x - (xdim / 2 - 1);
    const fs = xdim * ydim;
    const inv_fs: f32 = 1.0 / @as(f32, @floatFromInt(fs));
    const anchor = rows_y[0][col0];
    const anchor_v: @Vector(8, f32) = @splat(anchor);

    var s1_v: @Vector(8, f32) = @splat(0.0);
    var s2_v: @Vector(8, f32) = @splat(0.0);
    var mn_v: @Vector(8, f32) = @splat(0.0);
    var mx_v: @Vector(8, f32) = @splat(0.0);
    var k: usize = 0;
    for (0..ydim) |dr| {
        const rp = rows_y[dr] + col0;
        var dc: usize = 0;
        while (dc < xdim) : (dc += 8) {
            const v: @Vector(8, f32) = rp[dc..][0..8].*;
            const u = v - anchor_v;
            out_u[k..][0..8].* = u;
            s1_v += u;
            s2_v = simd.madd(@Vector(8, f32), u, u, s2_v);
            if (comptime track_mm) {
                mn_v = @min(mn_v, u);
                mx_v = @max(mx_v, u);
            }
            k += 8;
        }
    }
    const s1a: [8]f32 = s1_v;
    const s2a: [8]f32 = s2_v;
    const s1 = ((s1a[0] + s1a[4]) + (s1a[1] + s1a[5])) + ((s1a[2] + s1a[6]) + (s1a[3] + s1a[7]));
    const s2 = ((s2a[0] + s2a[4]) + (s2a[1] + s2a[5])) + ((s2a[2] + s2a[6]) + (s2a[3] + s2a[7]));

    const m_u = s1 * inv_fs;
    const mean = anchor + m_u;
    const variance = @max(simd.madd(f32, -m_u, m_u, s2 * inv_fs), 0.0);
    var sd: f32 = 0.0;
    var inv_std: f32 = 0.0;
    var max_abs_xn: f32 = 0.0;
    if (variance >= 1.1920929e-7) {
        sd = @sqrt(variance);
        inv_std = 1.0 / sd;
        if (comptime track_mm) {
            const mn = @reduce(.Min, mn_v);
            const mx = @reduce(.Max, mx_v);
            max_abs_xn = @max(@abs(mx - m_u), @abs(mn - m_u)) * inv_std;
        }
    }
    return .{ .mean = mean, .sd = sd, .inv_std = inv_std, .m_u = m_u, .max_abs_xn = max_abs_xn };
}

// ---------------------------------------------------------------------------
// Pixel-major FP32 GEMM (`MR=4 x NR=3*V`) + fused zero-stack epilogue
// ---------------------------------------------------------------------------

inline fn epilogueStepVec(
    sm_v: F32V,
    el_v: F32V,
    sm_b: f32,
    el_b: f32,
    vsum: *F32V,
    wsum: *F32V,
) void {
    const ones: F32V = @splat(1.0);
    const s = sm_v + @as(F32V, @splat(sm_b));
    const e = el_v + @as(F32V, @splat(el_b));
    const w = exp2Poly5V(s);
    const ell = e / (ones + @abs(e));
    vsum.* = simd.madd(F32V, w, ell, vsum.*);
    wsum.* += w;
}

inline fn finalizeBlendVec(vsum: F32V, wsum: F32V, mean_v: F32V, sd_v: F32V) F32V {
    const ones: F32V = @splat(1.0);
    const mask = wsum > @as(F32V, @splat(1e-10));
    const safe_w = @select(f32, mask, wsum, ones);
    const blend = simd.madd(F32V, (@as(F32V, @splat(5.0)) * vsum) / safe_w, sd_v, mean_v);
    return @select(f32, mask, blend, mean_v);
}

noinline fn epilogueBlock4x3(
    sm_blk: *const [4][3]F32V,
    el_blk: *const [4][3]F32V,
    b_sm: [*]const f32,
    b_el: [*]const f32,
    vsum: *[3]F32V,
    wsum: *[3]F32V,
) void {
    var vs0 = vsum[0];
    var ws0 = wsum[0];
    var vs1 = vsum[1];
    var ws1 = wsum[1];
    var vs2 = vsum[2];
    var ws2 = wsum[2];
    for (0..4) |u| {
        const sb = b_sm[u];
        const eb = b_el[u];
        epilogueStepVec(sm_blk[u][0], el_blk[u][0], sb, eb, &vs0, &ws0);
        epilogueStepVec(sm_blk[u][1], el_blk[u][1], sb, eb, &vs1, &ws1);
        epilogueStepVec(sm_blk[u][2], el_blk[u][2], sb, eb, &vs2, &ws2);
    }
    vsum[0] = vs0;
    wsum[0] = ws0;
    vsum[1] = vs1;
    wsum[1] = ws1;
    vsum[2] = vs2;
    wsum[2] = ws2;
}

noinline fn predictGemmF32P24x4(
    x_panel: [*]const [3]F32V,
    mean_v: [3]F32V,
    sd_v: [3]F32V,
    d: *const Data,
    out_res: *[3]F32V,
) void {
    const nns = d.nns();
    const total_n = 2 * nns;
    const fs = d.fs();
    const qual: usize = d.qual;
    const n_blk4_half = nns / 4;

    var res: [3]F32V align(64) = @splat(@splat(0.0));
    var blk: [2][4][3]F32V align(64) = undefined;
    var vsum: [3]F32V align(64) = undefined;
    var wsum: [3]F32V align(64) = undefined;

    for (0..qual) |q| {
        const wq = d.pw.w_m4_f32[q * total_n * fs ..];
        const bq = d.pw.bias_f32[q * total_n ..];
        vsum = @splat(@splat(0.0));
        wsum = @splat(@splat(0.0));

        for (0..n_blk4_half) |nb| {
            // Single loop body for both softmax (phase=0) and elliott (phase=1):
            // zero live outer YMMs -> zero register spills on AVX2.
            for (0..2) |phase| {
                const wb = wq.ptr + (nb * 2 + phase) * fs * 4;
                var c00: F32V = @splat(0.0);
                var c01: F32V = @splat(0.0);
                var c02: F32V = @splat(0.0);
                var c10: F32V = @splat(0.0);
                var c11: F32V = @splat(0.0);
                var c12: F32V = @splat(0.0);
                var c20: F32V = @splat(0.0);
                var c21: F32V = @splat(0.0);
                var c22: F32V = @splat(0.0);
                var c30: F32V = @splat(0.0);
                var c31: F32V = @splat(0.0);
                var c32: F32V = @splat(0.0);

                var k: usize = 0;
                while (k < fs) : (k += 2) {
                    inline for (0..2) |u| {
                        const ku = k + u;
                        const x0 = x_panel[ku][0];
                        const x1 = x_panel[ku][1];
                        const x2 = x_panel[ku][2];
                        const wp = wb + ku * 4;
                        const w0: F32V = @splat(wp[0]);
                        c00 = simd.madd(F32V, w0, x0, c00);
                        c01 = simd.madd(F32V, w0, x1, c01);
                        c02 = simd.madd(F32V, w0, x2, c02);
                        const w1: F32V = @splat(wp[1]);
                        c10 = simd.madd(F32V, w1, x0, c10);
                        c11 = simd.madd(F32V, w1, x1, c11);
                        c12 = simd.madd(F32V, w1, x2, c12);
                        const w2: F32V = @splat(wp[2]);
                        c20 = simd.madd(F32V, w2, x0, c20);
                        c21 = simd.madd(F32V, w2, x1, c21);
                        c22 = simd.madd(F32V, w2, x2, c22);
                        const w3: F32V = @splat(wp[3]);
                        c30 = simd.madd(F32V, w3, x0, c30);
                        c31 = simd.madd(F32V, w3, x1, c31);
                        c32 = simd.madd(F32V, w3, x2, c32);
                    }
                }
                blk[phase] = .{
                    .{ c00, c01, c02 },
                    .{ c10, c11, c12 },
                    .{ c20, c21, c22 },
                    .{ c30, c31, c32 },
                };
            }
            const n0 = nb * 4;
            epilogueBlock4x3(&blk[0], &blk[1], bq.ptr + n0, bq.ptr + nns + n0, &vsum, &wsum);
        }
        res[0] += finalizeBlendVec(vsum[0], wsum[0], mean_v[0], sd_v[0]);
        res[1] += finalizeBlendVec(vsum[1], wsum[1], mean_v[1], sd_v[1]);
        res[2] += finalizeBlendVec(vsum[2], wsum[2], mean_v[2], sd_v[2]);
    }
    const inv_q: F32V = @splat(1.0 / @as(f32, @floatFromInt(qual)));
    out_res[0] = res[0] * inv_q;
    out_res[1] = res[1] * inv_q;
    out_res[2] = res[2] * inv_q;
}

/// Transpose `scratch.x_grp[0..V][0..fs]` with fused `(u - m_u) * inv_std` into `x_panel[0..fs][grp]`.
inline fn commitGroup(s: *Scratch, grp: usize, fs: usize) void {
    var k: usize = 0;
    while (k < fs) : (k += V) {
        var rows: [V]F32V = undefined;
        inline for (0..V) |p| {
            const uv: F32V = s.x_grp[p][k..][0..V].*;
            rows[p] = (uv - @as(F32V, @splat(s.grp_mu[p]))) * @as(F32V, @splat(s.grp_inv[p]));
        }
        const cols = simd.transposeF32Reg(V, rows);
        inline for (0..V) |u| s.x_panel[k + u][grp] = cols[u];
    }
}

// ---------------------------------------------------------------------------
// Neuron-major INT16-HQ GEMM (`8W x 1P`, `B = 64`, overflow-proof 14-bit)
// ---------------------------------------------------------------------------

noinline fn epilogueNM(
    comptime cv: comptime_int,
    sm_v: *const [cv]F32V,
    el_v: *const [cv]F32V,
    b_sm: [*]const f32,
    b_el: [*]const f32,
    vsum: *F32V,
    wsum: *F32V,
) void {
    const ones: F32V = @splat(1.0);
    var vs0 = vsum.*;
    var ws0 = wsum.*;
    var vs1: F32V = @splat(0.0);
    var ws1: F32V = @splat(0.0);
    inline for (0..cv) |c| {
        const sb: F32V = b_sm[c * V ..][0..V].*;
        const eb: F32V = b_el[c * V ..][0..V].*;
        const s = sm_v[c] + sb;
        const e = el_v[c] + eb;
        const w = exp2Poly5V(s);
        const ell = e / (ones + @abs(e));
        if (comptime (c & 1) == 0) {
            vs0 = simd.madd(F32V, w, ell, vs0);
            ws0 += w;
        } else {
            vs1 = simd.madd(F32V, w, ell, vs1);
            ws1 += w;
        }
    }
    vsum.* = vs0 + vs1;
    wsum.* = ws0 + ws1;
}

noinline fn runNMChunkI16(
    comptime cv: comptime_int,
    wb: [*]const I16V,
    fs_half: usize,
    x_px: [*]const [144]u32,
    x_inv_sc: [*]const f32,
    n_px: usize,
    sc_sm: [*]const f32,
    sc_el: [*]const f32,
    b_sm: [*]const f32,
    b_el: [*]const f32,
    vsum_nm: [*]F32V,
    wsum_nm: [*]F32V,
) void {
    var sm_out: [cv]F32V align(64) = undefined;
    var el_out: [cv]F32V align(64) = undefined;

    for (0..n_px) |p| {
        const xp = &x_px[p];
        var sm_acc: [cv]I32V = @splat(@splat(0));
        var el_acc: [cv]I32V = @splat(@splat(0));

        var kp: usize = 0;
        while (kp < fs_half) : (kp += 2) {
            const wp = wb + kp * (2 * cv);
            inline for (0..2) |u| {
                const xb: I16V = @bitCast(@as(U32V, @splat(xp[kp + u])));
                inline for (0..cv) |c| sm_acc[c] = simd.maddwdMemAcc(V, u * 2 * cv + c, sm_acc[c], xb, wp);
                inline for (0..cv) |c| el_acc[c] = simd.maddwdMemAcc(V, u * 2 * cv + cv + c, el_acc[c], xb, wp);
            }
        }
        const xinv: F32V = @splat(x_inv_sc[p]);
        inline for (0..cv) |c| {
            const s_sm: F32V = sc_sm[c * V ..][0..V].*;
            const s_el: F32V = sc_el[c * V ..][0..V].*;
            sm_out[c] = @as(F32V, @floatFromInt(sm_acc[c])) * (s_sm * xinv);
            el_out[c] = @as(F32V, @floatFromInt(el_acc[c])) * (s_el * xinv);
        }
        epilogueNM(cv, &sm_out, &el_out, b_sm, b_el, &vsum_nm[p], &wsum_nm[p]);
    }
}

noinline fn predictI16NM8(s: *Scratch, d: *const Data, n_px: usize) void {
    const nns = d.nns();
    const total_n = 2 * nns;
    const fs = d.fs();
    const fs_half = fs / 2;
    const qual: usize = d.qual;
    std.debug.assert(n_px <= NM_BATCH);
    std.debug.assert(nns % V == 0 and fs % V == 0 and (fs_half & 1) == 0);
    std.debug.assert(d.pw.w_nm8_i16.len == qual * total_n * fs);
    const nvh = nns / V;
    const w_all: [*]const I16V = @ptrCast(@alignCast(d.pw.w_nm8_i16.ptr));

    for (0..n_px) |p| s.res_nm[p] = 0.0;

    for (0..qual) |q| {
        const wq = w_all + q * 2 * nvh * fs_half;
        const scq = d.pw.w_scale_hq.ptr + q * total_n;
        const bq = d.pw.bias_f32.ptr + q * total_n;

        for (0..n_px) |p| {
            s.vsum_nm[p] = @splat(0.0);
            s.wsum_nm[p] = @splat(0.0);
        }

        var w_off: usize = 0;
        var v0: usize = 0;
        while (v0 < nvh) {
            const rem = nvh - v0;
            if (rem >= 4) {
                runNMChunkI16(4, wq + w_off, fs_half, &s.x_px_i16, &s.x_inv_sc, n_px, scq + v0 * V, scq + nns + v0 * V, bq + v0 * V, bq + nns + v0 * V, &s.vsum_nm, &s.wsum_nm);
                w_off += fs_half * 8;
                v0 += 4;
            } else if (rem >= 2) {
                runNMChunkI16(2, wq + w_off, fs_half, &s.x_px_i16, &s.x_inv_sc, n_px, scq + v0 * V, scq + nns + v0 * V, bq + v0 * V, bq + nns + v0 * V, &s.vsum_nm, &s.wsum_nm);
                w_off += fs_half * 4;
                v0 += 2;
            } else {
                runNMChunkI16(1, wq + w_off, fs_half, &s.x_px_i16, &s.x_inv_sc, n_px, scq + v0 * V, scq + nns + v0 * V, bq + v0 * V, bq + nns + v0 * V, &s.vsum_nm, &s.wsum_nm);
                w_off += fs_half * 2;
                v0 += 1;
            }
        }

        for (0..n_px) |p| {
            const ws = @reduce(.Add, s.wsum_nm[p]);
            const vs = @reduce(.Add, s.vsum_nm[p]);
            const blend = if (ws > 1e-10) simd.madd(f32, (5.0 * vs) / ws, s.sds[p], s.means[p]) else s.means[p];
            s.res_nm[p] += blend;
        }
    }
    const inv_q: f32 = 1.0 / @as(f32, @floatFromInt(qual));
    for (0..n_px) |p| s.res_nm[p] *= inv_q;
}

inline fn pushPixelNM(
    comptime T: type,
    s: *Scratch,
    rows_y: []const [*]const f32,
    x: usize,
    xdim: usize,
    ydim: usize,
    dst_ptr: *T,
) bool {
    const p = s.count;
    std.debug.assert(p < NM_BATCH);
    const fs = xdim * ydim;
    const st = extractAnchorWindow(true, rows_y, x, xdim, ydim, &s.x_tmp_u);
    s.means[p] = st.mean;
    s.sds[p] = st.sd;
    s.dst_ptrs[p] = @ptrCast(dst_ptr);
    var sc_f: f32 = 0.0;
    // When sd > 0, max(|x_norm|) >= RMS(x_norm) == 1, so this guards flat (sd == 0) and non-finite windows.
    if (st.max_abs_xn > 1e-6 and std.math.isFinite(st.max_abs_xn)) {
        sc_f = st.inv_std * (16383.0 / st.max_abs_xn);
        s.x_inv_sc[p] = st.max_abs_xn / 16383.0;
    } else {
        s.x_inv_sc[p] = 0.0;
    }
    const mu_v: F32V = @splat(st.m_u);
    const sc_v: F32V = @splat(sc_f);
    const lo_v: F32V = @splat(-16383.0);
    const hi_v: F32V = @splat(16383.0);
    const dst_i16: [*]i16 = @ptrCast(&s.x_px_i16[p]);
    var k: usize = 0;
    while (k < fs) : (k += V) {
        const uv: F32V = s.x_tmp_u[k..][0..V].*;
        const q: I32V = simd.cvtRoundI32(V, @min(@max((uv - mu_v) * sc_v, lo_v), hi_v));
        const q16: @Vector(V, i16) = @truncate(q);
        dst_i16[k..][0..V].* = q16;
    }
    s.count = p + 1;
    return s.count == NM_BATCH;
}

fn flushBatchNM(comptime T: type, s: *Scratch, d: *const Data) void {
    if (s.count == 0) return;
    predictI16NM8(s, d, s.count);
    for (0..s.count) |p| {
        const dst_ptr: *T = @ptrCast(@alignCast(s.dst_ptrs[p]));
        storeSample(T, @ptrCast(dst_ptr), 0, s.res_nm[p], d.peak_f);
    }
    s.count = 0;
}

inline fn pushPixel(
    comptime T: type,
    s: *Scratch,
    rows_y: []const [*]const f32,
    x: usize,
    xdim: usize,
    ydim: usize,
    dst_ptr: *T,
) bool {
    const p = s.count;
    const lane = p % V;
    const grp = p / V;
    const st = extractAnchorWindow(false, rows_y, x, xdim, ydim, &s.x_grp[lane]);
    s.grp_mu[lane] = st.m_u;
    s.grp_inv[lane] = st.inv_std;
    s.means[p] = st.mean;
    s.sds[p] = st.sd;
    s.dst_ptrs[p] = @ptrCast(dst_ptr);
    s.count = p + 1;
    if (lane + 1 == V) {
        commitGroup(s, grp, xdim * ydim);
    }
    return s.count == P_BATCH;
}

fn flushBatch(comptime T: type, s: *Scratch, d: *const Data) void {
    if (s.count == 0) return;
    const fs = d.fs();
    const rem = s.count % V;
    if (rem != 0) {
        const grp = s.count / V;
        for (rem..V) |p| {
            @memset(s.x_grp[p][0..fs], 0.0);
            s.grp_mu[p] = 0.0;
            s.grp_inv[p] = 0.0;
        }
        commitGroup(s, grp, fs);
    }
    const done_groups = (s.count + V - 1) / V;
    for (done_groups..3) |g| {
        for (0..fs) |k| s.x_panel[k][g] = @splat(0.0);
    }
    const mean_v: [3]F32V = .{
        s.means[0 * V ..][0..V].*,
        s.means[1 * V ..][0..V].*,
        s.means[2 * V ..][0..V].*,
    };
    const sd_v: [3]F32V = .{
        s.sds[0 * V ..][0..V].*,
        s.sds[1 * V ..][0..V].*,
        s.sds[2 * V ..][0..V].*,
    };
    var out_v: [3]F32V = undefined;
    predictGemmF32P24x4(&s.x_panel, mean_v, sd_v, d, &out_v);
    const flat: *const [P_BATCH]f32 = @ptrCast(&out_v);
    for (0..s.count) |p| {
        const dst_ptr: *T = @ptrCast(@alignCast(s.dst_ptrs[p]));
        storeSample(T, @ptrCast(dst_ptr), 0, flat[p], d.peak_f);
    }
    s.count = 0;
}

// ---------------------------------------------------------------------------
// Full plane runner
// ---------------------------------------------------------------------------

/// Interpolate one plane (`parity == 0` keeps even rows and interpolates odd;
/// `parity == 1` keeps odd rows and interpolates even).
pub fn processPlane(
    comptime T: type,
    d: *const Data,
    scratch: *Scratch,
    src: [*]const T,
    src_stride: usize,
    dst: [*]T,
    dst_stride: usize,
    w: usize,
    h_out: usize,
    parity: u1,
) void {
    const rows = h_out / 2;
    if (w == 0 or rows == 0) return;

    const parity_u: usize = parity;
    const fp: i32 = 1 - @as(i32, parity);
    const ydim = d.ydim();
    const xdim = d.xdim();
    const row_off: usize = if (ydim == 6) 0 else 1;
    const pad_stride = scratch.pad_stride;

    const src_field_stride = if (d.dh) src_stride else src_stride * 2;
    const src_field_base = if (d.dh) src else src + parity_u * src_stride;

    // 1. Copy kept field rows verbatim.
    for (0..rows) |r| {
        const srow = src_field_base + r * src_field_stride;
        const drow = dst + (r * 2 + parity_u) * dst_stride;
        @memcpy(drow[0..w], srow[0..w]);
    }

    var ring_valid_f: [6]i32 = @splat(-1000);
    scratch.count = 0;

    for (0..rows) |r| {
        // 2. Refresh only the newly entering slot(s) of the 6-row ring buffer.
        var rows6_f32: [6][*]const f32 = undefined;
        for (0..6) |k| {
            const pad_i = r + k;
            const slot = pad_i % 6;
            const f_raw: i32 = @as(i32, @intCast(pad_i)) - (@as(i32, margin_v) - fp);
            const f: i32 = @min(@max(f_raw, 0), @as(i32, @intCast(rows)) - 1);
            const dst_f = scratch.pad_f32.ptr + slot * pad_stride;
            if (ring_valid_f[slot] != f) {
                const srow = src_field_base + @as(usize, @intCast(f)) * src_field_stride;
                fillPaddedRowF32(T, srow, dst_f, w, pad_stride);
                ring_valid_f[slot] = f;
            }
            rows6_f32[k] = dst_f;
        }

        const dst_interp = dst + (r * 2 + (1 - parity_u)) * dst_stride;
        const rows4_f32: [4][*]const f32 = .{ rows6_f32[1], rows6_f32[2], rows6_f32[3], rows6_f32[4] };
        const rows_pred = rows6_f32[row_off..][0..ydim];

        // 3. Prescreen.
        const active_cnt: usize = if (d.pscrn == 0)
            w
        else if (d.pscrn == 1)
            prescreenOldRow(T, rows4_f32, dst_interp, scratch.active_xs.ptr, w, &d.pw.ps_old, d.peak_f)
        else
            prescreenNewRowWide(T, rows4_f32, dst_interp, scratch.active_xs.ptr, w, &d.pw.ps_new, d.peak_f);

        // 4. Predict active pixels.
        if (d.int16_predictor) {
            for (0..active_cnt) |ai| {
                const x: usize = if (d.pscrn == 0) ai else scratch.active_xs[ai];
                if (pushPixelNM(T, scratch, rows_pred, x, xdim, ydim, &dst_interp[x])) {
                    flushBatchNM(T, scratch, d);
                }
            }
        } else {
            for (0..active_cnt) |ai| {
                const x: usize = if (d.pscrn == 0) ai else scratch.active_xs[ai];
                if (pushPixel(T, scratch, rows_pred, x, xdim, ydim, &dst_interp[x])) {
                    flushBatch(T, scratch, d);
                }
            }
        }
    }

    if (d.int16_predictor) {
        flushBatchNM(T, scratch, d);
    } else {
        flushBatch(T, scratch, d);
    }
}
