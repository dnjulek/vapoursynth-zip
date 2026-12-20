//! Shared SPIR-V math & color helpers for `vszip.SSIMULACRA2`.
//!
//! All `inline fn`s are single-exit structured `if / else` so Zig 0.17's
//! SPIR-V backend avoids `OpSelect` CFG-structurizer state machines.

const std = @import("std");
const gpu = @import("gpu");
const bda = gpu.bda;
const intr = gpu.intr;
const io = gpu.io;
const sh = @import("shared").ssimulacra2;

/// libjxl exact 9-tap FIR matching `CreateRecursiveGaussian(1.5)` to 4e-15.
pub const blur_k = [9]f32{
    0.009414367377758026123046875,
    0.036011114716529846191406250,
    0.109335370361804962158203125,
    0.212928593158721923828125000,
    0.264621108770370483398437500,
    0.212928593158721923828125000,
    0.109335370361804962158203125,
    0.036011114716529846191406250,
    0.009414367377758026123046875,
};

pub const k_d0: f32 = 0.0037930734;
pub const k_d1: f32 = 0.15595420054924863; // cbrt(k_d0)

pub const k_m00: f32 = 0.30;
pub const k_m01: f32 = 1.0 - 0.078 - 0.30;
pub const k_m02: f32 = 0.078;

pub const k_m10: f32 = 0.23;
pub const k_m11: f32 = 1.0 - 0.078 - 0.23;
pub const k_m12: f32 = 0.078;

pub const k_m20: f32 = 0.24342269;
pub const k_m21: f32 = 0.20476745;
pub const k_m22: f32 = 1.0 - 0.24342269 - 0.20476745;

/// Encoded `[0, 1]` sRGB -> linear light, matching libjxl `TF_SRGB::DisplayFromEncoded`.
pub inline fn srgbToLinear(v_in: f32) f32 {
    const x = @min(@max(v_in, 0.0), 1.0);
    var yp: f32 = 8.210152774e-01;
    yp = intr.fma(yp, x, 7.961564959e-01);
    yp = intr.fma(yp, x, 1.624820318e-01);
    yp = intr.fma(yp, x, 1.043637593e-02);
    yp = intr.fma(yp, x, 2.200248328e-04);

    var yq: f32 = 6.521209011e-03;
    yq = intr.fma(yq, x, -5.512498495e-02);
    yq = intr.fma(yq, x, 4.987528350e-01);
    yq = intr.fma(yq, x, 1.076976492e+00);
    yq = intr.fma(yq, x, 2.631846970e-01);

    return if (x > 0.04045) yp / yq else x * (1.0 / 12.92);
}

/// Fast `~1 ULP` cube root for non-negative `x >= 0`: `exp2(log2(x)/3)` + 1 Newton step.
pub inline fn cbrtPos(x_in: f32) f32 {
    const x = @max(x_in, 0.0);
    var out: f32 = 0.0;
    if (x > 0.0) {
        const y0 = intr.exp2(intr.log2(x) * (1.0 / 3.0));
        out = intr.fma(2.0, y0, x / (y0 * y0)) * (1.0 / 3.0);
    }
    return out;
}

/// Linear RGB -> XYB Plane 1 (Y) only (`2` cbrts, skips `oz` completely).
pub inline fn linRgbToXybY(r: f32, g: f32, b: f32) f32 {
    const ox = intr.fma(k_m00, r, intr.fma(k_m01, g, intr.fma(k_m02, b, k_d0)));
    const oy = intr.fma(k_m10, r, intr.fma(k_m11, g, intr.fma(k_m12, b, k_d0)));
    const cx = cbrtPos(ox) - k_d1;
    const cy = cbrtPos(oy) - k_d1;
    return 0.5 * (cx + cy) + 0.01;
}

/// Linear RGB -> XYB all 3 planes `(X, Y, B)`.
pub inline fn linRgbToXyb3(r: f32, g: f32, b: f32) [3]f32 {
    const ox = intr.fma(k_m00, r, intr.fma(k_m01, g, intr.fma(k_m02, b, k_d0)));
    const oy = intr.fma(k_m10, r, intr.fma(k_m11, g, intr.fma(k_m12, b, k_d0)));
    const oz = intr.fma(k_m20, r, intr.fma(k_m21, g, intr.fma(k_m22, b, k_d0)));
    const cx = cbrtPos(ox) - k_d1;
    const cy = cbrtPos(oy) - k_d1;
    const cz = cbrtPos(oz) - k_d1;
    const xv = 0.5 * (cx - cy);
    const yv = 0.5 * (cx + cy);
    return .{
        intr.fma(xv, 14.0, 0.42),
        yv + 0.01,
        (cz - yv) + 0.55,
    };
}

/// Linear RGB -> single XYB plane `p` (`0 = X`, `1 = Y`, `2 = B`), avoiding `cbrt(oz)` for X and Y.
pub inline fn linRgbToXybPlane(comptime p: u32, r: f32, g: f32, b: f32) f32 {
    const ox = intr.fma(k_m00, r, intr.fma(k_m01, g, intr.fma(k_m02, b, k_d0)));
    const oy = intr.fma(k_m10, r, intr.fma(k_m11, g, intr.fma(k_m12, b, k_d0)));
    const cx = cbrtPos(ox) - k_d1;
    const cy = cbrtPos(oy) - k_d1;
    if (comptime p == 0) {
        return intr.fma(0.5 * (cx - cy), 14.0, 0.42);
    } else if (comptime p == 1) {
        return 0.5 * (cx + cy) + 0.01;
    } else {
        const oz = intr.fma(k_m20, r, intr.fma(k_m21, g, intr.fma(k_m22, b, k_d0)));
        const cz = cbrtPos(oz) - k_d1;
        return (cz - 0.5 * (cx + cy)) + 0.55;
    }
}

/// Linear RGB -> single XYB plane `p` (`0 = X`, `1 = Y`, `2 = B`), runtime plane index
/// (avoids 3x code duplication of `blurReduceFromSmem` in `scale_step`).
pub inline fn linRgbToXybPlaneRuntime(p: u32, r: f32, g: f32, b: f32) f32 {
    const ox = intr.fma(k_m00, r, intr.fma(k_m01, g, intr.fma(k_m02, b, k_d0)));
    const oy = intr.fma(k_m10, r, intr.fma(k_m11, g, intr.fma(k_m12, b, k_d0)));
    const cx = cbrtPos(ox) - k_d1;
    const cy = cbrtPos(oy) - k_d1;
    var out: f32 = 0.0;
    if (p == 0) {
        out = intr.fma(0.5 * (cx - cy), 14.0, 0.42);
    } else if (p == 1) {
        out = 0.5 * (cx + cy) + 0.01;
    } else {
        const oz = intr.fma(k_m20, r, intr.fma(k_m21, g, intr.fma(k_m22, b, k_d0)));
        const cz = cbrtPos(oz) - k_d1;
        out = (cz - 0.5 * (cx + cy)) + 0.55;
    }
    return out;
}

/// zimg repeated-edge mirror (`-1 -> 0`, `n -> n - 1`), clamped to `[0, n - 1]`.
pub inline fn mirrorZimg(j: i32, n: i32) u32 {
    const last = n - 1;
    var m = j;
    if (m < 0) {
        m = -m - 1;
    } else if (m > last) {
        m = 2 * last + 1 - m;
    }
    if (m < 0) m = 0;
    if (m > last) m = last;
    return @bitCast(m);
}

/// Exact 4-tap Catmull-Rom (Bicubic b=0, c=0.5) weights for `u = pos - floor(pos) in [0, 1)`.
/// Partition of unity: weights sum identically to `1.0` with zero branches or divisions.
pub inline fn catmullRomWeights(u: f32) [4]f32 {
    const u_sq = u * u;
    return .{
        u * intr.fma(u, intr.fma(-0.5, u, 1.0), -0.5),
        intr.fma(u_sq, intr.fma(1.5, u, -2.5), 1.0),
        u * intr.fma(u, intr.fma(-1.5, u, 2.0), 0.5),
        u_sq * intr.fma(0.5, u, -0.5),
    };
}

/// Sample one normalized pixel from a chroma plane at `(cx, cy)` (already mirrored).
inline fn loadNorm(comptime fmt: sh.SampleFormat, addr: u64, idx: u32, mul: f32, add: f32) f32 {
    const raw = io.loadSample(fmt, addr, idx);
    return if (comptime fmt == .f32 or fmt == .f16) raw else intr.fma(raw, mul, add);
}

/// Horizontally 4-tap Catmull-Rom filtered chroma sample on row `cy` for luma column `x`.
inline fn sampleChromaH(
    comptime fmt: sh.SampleFormat,
    addr: u64,
    cy: u32,
    stride: u32,
    cw: i32,
    base_x: i32,
    wx: [4]f32,
    c_mul: f32,
    c_add: f32,
) f32 {
    const row = cy * stride;
    const x0 = mirrorZimg(base_x + 0, cw);
    const x1 = mirrorZimg(base_x + 1, cw);
    const x2 = mirrorZimg(base_x + 2, cw);
    const x3 = mirrorZimg(base_x + 3, cw);
    var acc = wx[0] * loadNorm(fmt, addr, row + x0, c_mul, c_add);
    acc = intr.fma(wx[1], loadNorm(fmt, addr, row + x1, c_mul, c_add), acc);
    acc = intr.fma(wx[2], loadNorm(fmt, addr, row + x2, c_mul, c_add), acc);
    acc = intr.fma(wx[3], loadNorm(fmt, addr, row + x3, c_mul, c_add), acc);
    return acc;
}

/// Load pixel `(x, y)` (clamped in-bounds by caller) from native RGB or YUV and return linear RGB.
pub inline fn loadLinearRgb(
    comptime kind: sh.InputKind,
    comptime fmt: sh.SampleFormat,
    src0: u64,
    src1: u64,
    src2: u64,
    x: u32,
    y: u32,
    w: u32,
    h: u32,
    stride0: u32,
    stride1: u32,
    y_mul: f32,
    y_add: f32,
    c_mul: f32,
    c_add: f32,
    cr_r: f32,
    cb_g: f32,
    cr_g: f32,
    cb_b: f32,
    hshift: f32,
    vshift: f32,
    is_srgb: bool,
) [3]f32 {
    var r: f32 = 0.0;
    var g: f32 = 0.0;
    var b: f32 = 0.0;

    if (comptime kind == .rgb) {
        const idx = y * stride0 + x;
        r = loadNorm(fmt, src0, idx, y_mul, 0.0);
        g = loadNorm(fmt, src1, idx, y_mul, 0.0);
        b = loadNorm(fmt, src2, idx, y_mul, 0.0);
    } else {
        const yv = loadNorm(fmt, src0, y * stride0 + x, y_mul, y_add);
        var uv: f32 = 0.0;
        var vv: f32 = 0.0;

        if (comptime kind == .yuv444) {
            const idx = y * stride1 + x;
            uv = loadNorm(fmt, src1, idx, c_mul, c_add);
            vv = loadNorm(fmt, src2, idx, c_mul, c_add);
        } else if (comptime kind == .yuv422) {
            const cw: i32 = @bitCast(w >> 1);
            const pos_x = intr.fma(@as(f32, @floatFromInt(x)), 0.5, -0.25 + hshift);
            const fl_x = @floor(pos_x);
            const base_x: i32 = @as(i32, @intFromFloat(fl_x)) - 1;
            const wx = catmullRomWeights(pos_x - fl_x);
            uv = sampleChromaH(fmt, src1, y, stride1, cw, base_x, wx, c_mul, c_add);
            vv = sampleChromaH(fmt, src2, y, stride1, cw, base_x, wx, c_mul, c_add);
        } else if (comptime kind == .yuv440) {
            const ch: i32 = @bitCast(h >> 1);
            const pos_y = intr.fma(@as(f32, @floatFromInt(y)), 0.5, -0.25 + vshift);
            const fl_y = @floor(pos_y);
            const base_y: i32 = @as(i32, @intFromFloat(fl_y)) - 1;
            const wy = catmullRomWeights(pos_y - fl_y);
            const y0 = mirrorZimg(base_y + 0, ch);
            const y1 = mirrorZimg(base_y + 1, ch);
            const y2 = mirrorZimg(base_y + 2, ch);
            const y3 = mirrorZimg(base_y + 3, ch);
            uv = wy[0] * loadNorm(fmt, src1, y0 * stride1 + x, c_mul, c_add);
            uv = intr.fma(wy[1], loadNorm(fmt, src1, y1 * stride1 + x, c_mul, c_add), uv);
            uv = intr.fma(wy[2], loadNorm(fmt, src1, y2 * stride1 + x, c_mul, c_add), uv);
            uv = intr.fma(wy[3], loadNorm(fmt, src1, y3 * stride1 + x, c_mul, c_add), uv);
            vv = wy[0] * loadNorm(fmt, src2, y0 * stride1 + x, c_mul, c_add);
            vv = intr.fma(wy[1], loadNorm(fmt, src2, y1 * stride1 + x, c_mul, c_add), vv);
            vv = intr.fma(wy[2], loadNorm(fmt, src2, y2 * stride1 + x, c_mul, c_add), vv);
            vv = intr.fma(wy[3], loadNorm(fmt, src2, y3 * stride1 + x, c_mul, c_add), vv);
        } else {
            // yuv420: separable 4x4 Catmull-Rom
            const cw: i32 = @bitCast(w >> 1);
            const ch: i32 = @bitCast(h >> 1);
            const pos_x = intr.fma(@as(f32, @floatFromInt(x)), 0.5, -0.25 + hshift);
            const fl_x = @floor(pos_x);
            const base_x: i32 = @as(i32, @intFromFloat(fl_x)) - 1;
            const wx = catmullRomWeights(pos_x - fl_x);

            const pos_y = intr.fma(@as(f32, @floatFromInt(y)), 0.5, -0.25 + vshift);
            const fl_y = @floor(pos_y);
            const base_y: i32 = @as(i32, @intFromFloat(fl_y)) - 1;
            const wy = catmullRomWeights(pos_y - fl_y);

            const y0 = mirrorZimg(base_y + 0, ch);
            const y1 = mirrorZimg(base_y + 1, ch);
            const y2 = mirrorZimg(base_y + 2, ch);
            const y3 = mirrorZimg(base_y + 3, ch);

            uv = wy[0] * sampleChromaH(fmt, src1, y0, stride1, cw, base_x, wx, c_mul, c_add);
            uv = intr.fma(wy[1], sampleChromaH(fmt, src1, y1, stride1, cw, base_x, wx, c_mul, c_add), uv);
            uv = intr.fma(wy[2], sampleChromaH(fmt, src1, y2, stride1, cw, base_x, wx, c_mul, c_add), uv);
            uv = intr.fma(wy[3], sampleChromaH(fmt, src1, y3, stride1, cw, base_x, wx, c_mul, c_add), uv);

            vv = wy[0] * sampleChromaH(fmt, src2, y0, stride1, cw, base_x, wx, c_mul, c_add);
            vv = intr.fma(wy[1], sampleChromaH(fmt, src2, y1, stride1, cw, base_x, wx, c_mul, c_add), vv);
            vv = intr.fma(wy[2], sampleChromaH(fmt, src2, y2, stride1, cw, base_x, wx, c_mul, c_add), vv);
            vv = intr.fma(wy[3], sampleChromaH(fmt, src2, y3, stride1, cw, base_x, wx, c_mul, c_add), vv);
        }

        r = intr.fma(cr_r, vv, yv);
        g = intr.fma(cr_g, vv, intr.fma(cb_g, uv, yv));
        b = intr.fma(cb_b, uv, yv);
    }

    if (is_srgb) {
        r = srgbToLinear(r);
        g = srgbToLinear(g);
        b = srgbToLinear(b);
    }
    return .{ r, g, b };
}

/// Fused 2-phase 9x9 blur + SSIM/Edge evaluation + subgroup/WG reduction on a 32x32 tile
/// whose `40x40` zero-padded `(a, b)` halos are already populated in `smem[smem_a_off..]`
/// and `smem[smem_b_off..]`. Writes 6 f32 partial sums to `partials_addr + wg_idx * 6`.
pub inline fn blurReduceFromSmem(
    comptime smem: anytype,
    lx: u32,
    ly: u32,
    gx0: u32,
    gy0: u32,
    w: u32,
    h: u32,
    do_ssim: bool,
    do_edge: bool,
    partials_addr: u64,
    wg_idx: u32,
) void {
    const tid = ly * sh.blk_x + lx;
    const hw = sh.halo_w; // 40
    const vw = sh.vblur_w; // 41

    // Phase 1: 9-tap vertical blur of `a` -> smem_v0 and `b` -> smem_v1 (32 * 40 = 1280 jobs).
    // Pass A: columns 0..31 (4 consecutive rows per thread via 12-tap rolling loads, 3x fewer LDS reads).
    const ry0 = ly * 4;
    {
        var va0: f32 = 0.0;
        var va1: f32 = 0.0;
        var va2: f32 = 0.0;
        var va3: f32 = 0.0;
        var vb0: f32 = 0.0;
        var vb1: f32 = 0.0;
        var vb2: f32 = 0.0;
        var vb3: f32 = 0.0;
        inline for (0..12) |t| {
            const idx = (ry0 + @as(u32, t)) * hw + lx;
            const a = smem[sh.smem_a_off + idx];
            const b = smem[sh.smem_b_off + idx];
            if (comptime t < 9) {
                va0 = intr.fma(blur_k[t], a, va0);
                vb0 = intr.fma(blur_k[t], b, vb0);
            }
            if (comptime t >= 1 and t < 10) {
                va1 = intr.fma(blur_k[t - 1], a, va1);
                vb1 = intr.fma(blur_k[t - 1], b, vb1);
            }
            if (comptime t >= 2 and t < 11) {
                va2 = intr.fma(blur_k[t - 2], a, va2);
                vb2 = intr.fma(blur_k[t - 2], b, vb2);
            }
            if (comptime t >= 3) {
                va3 = intr.fma(blur_k[t - 3], a, va3);
                vb3 = intr.fma(blur_k[t - 3], b, vb3);
            }
        }
        smem[sh.smem_v0_off + (ry0 + 0) * vw + lx] = va0;
        smem[sh.smem_v1_off + (ry0 + 0) * vw + lx] = vb0;
        smem[sh.smem_v0_off + (ry0 + 1) * vw + lx] = va1;
        smem[sh.smem_v1_off + (ry0 + 1) * vw + lx] = vb1;
        smem[sh.smem_v0_off + (ry0 + 2) * vw + lx] = va2;
        smem[sh.smem_v1_off + (ry0 + 2) * vw + lx] = vb2;
        smem[sh.smem_v0_off + (ry0 + 3) * vw + lx] = va3;
        smem[sh.smem_v1_off + (ry0 + 3) * vw + lx] = vb3;
    }
    // Pass B: remaining 8 columns 32..39 x 32 rows = 256 jobs (1/thread).
    const bx = 32 + (tid & 7);
    const by = tid >> 3;
    {
        var va: f32 = 0.0;
        var vb: f32 = 0.0;
        inline for (0..9) |k| {
            const kw = blur_k[k];
            const idx = (by + @as(u32, k)) * hw + bx;
            va = intr.fma(kw, smem[sh.smem_a_off + idx], va);
            vb = intr.fma(kw, smem[sh.smem_b_off + idx], vb);
        }
        smem[sh.smem_v0_off + by * vw + bx] = va;
        smem[sh.smem_v1_off + by * vw + bx] = vb;
    }

    intr.workgroupBarrier();

    // Horizontal blur of mu1/mu2: 32 rows x 8 groups of 4 consecutive cols = 256 threads.
    // 12-tap rolling loads cut horizontal LDS reads 3x with 0 bank conflicts via vw = 41.
    const hy_row = tid >> 3; // 0..31
    const hx0 = (tid & 7) * 4; // 0, 4, ..., 28
    const vbase = hy_row * vw + hx0;
    const in_y = (gy0 + hy_row) < h;

    var mu1_0: f32 = 0.0;
    var mu1_1: f32 = 0.0;
    var mu1_2: f32 = 0.0;
    var mu1_3: f32 = 0.0;
    var mu2_0: f32 = 0.0;
    var mu2_1: f32 = 0.0;
    var mu2_2: f32 = 0.0;
    var mu2_3: f32 = 0.0;

    inline for (0..12) |t| {
        const v0 = smem[sh.smem_v0_off + vbase + @as(u32, t)];
        const v1 = smem[sh.smem_v1_off + vbase + @as(u32, t)];
        if (comptime t < 9) {
            mu1_0 = intr.fma(blur_k[t], v0, mu1_0);
            mu2_0 = intr.fma(blur_k[t], v1, mu2_0);
        }
        if (comptime t >= 1 and t < 10) {
            mu1_1 = intr.fma(blur_k[t - 1], v0, mu1_1);
            mu2_1 = intr.fma(blur_k[t - 1], v1, mu2_1);
        }
        if (comptime t >= 2 and t < 11) {
            mu1_2 = intr.fma(blur_k[t - 2], v0, mu1_2);
            mu2_2 = intr.fma(blur_k[t - 2], v1, mu2_2);
        }
        if (comptime t >= 3) {
            mu1_3 = intr.fma(blur_k[t - 3], v0, mu1_3);
            mu2_3 = intr.fma(blur_k[t - 3], v1, mu2_3);
        }
    }

    var art1: f32 = 0.0;
    var art4: f32 = 0.0;
    var det1: f32 = 0.0;
    var det4: f32 = 0.0;

    if (do_edge and in_y) {
        const crow = (hy_row + sh.blur_rad) * hw + (hx0 + sh.blur_rad);
        inline for (0..4) |c| {
            if ((gx0 + hx0 + @as(u32, c)) < w) {
                const m1 = switch (c) {
                    0 => mu1_0,
                    1 => mu1_1,
                    2 => mu1_2,
                    else => mu1_3,
                };
                const m2 = switch (c) {
                    0 => mu2_0,
                    1 => mu2_1,
                    2 => mu2_2,
                    else => mu2_3,
                };
                const av = smem[sh.smem_a_off + crow + @as(u32, c)];
                const bv = smem[sh.smem_b_off + crow + @as(u32, c)];
                const n1 = @abs(av - m1);
                const n2 = @abs(bv - m2);
                const e = (n2 - n1) / (1.0 + n1);
                const a_v = @max(e, 0.0);
                const d_v = @max(-e, 0.0);
                art1 += a_v;
                const a2 = a_v * a_v;
                art4 += a2 * a2;
                det1 += d_v;
                const d2 = d_v * d_v;
                det4 += d2 * d2;
            }
        }
    }

    var ssim1: f32 = 0.0;
    var ssim4: f32 = 0.0;

    if (do_ssim) {
        intr.workgroupBarrier();

        // Phase 2: 9-tap vertical blur of `a*b` -> smem_v0 and `(a-b)^2` -> smem_v1.
        // Pass A: columns 0..31 (12-tap rolling loads; computes a*b and (a-b)^2 once per input tap).
        {
            var vp0: f32 = 0.0;
            var vp1: f32 = 0.0;
            var vp2: f32 = 0.0;
            var vp3: f32 = 0.0;
            var vd0: f32 = 0.0;
            var vd1: f32 = 0.0;
            var vd2: f32 = 0.0;
            var vd3: f32 = 0.0;
            inline for (0..12) |t| {
                const idx = (ry0 + @as(u32, t)) * hw + lx;
                const av = smem[sh.smem_a_off + idx];
                const bv = smem[sh.smem_b_off + idx];
                const prod = av * bv;
                const diff = av - bv;
                const dsq = diff * diff;
                if (comptime t < 9) {
                    vp0 = intr.fma(blur_k[t], prod, vp0);
                    vd0 = intr.fma(blur_k[t], dsq, vd0);
                }
                if (comptime t >= 1 and t < 10) {
                    vp1 = intr.fma(blur_k[t - 1], prod, vp1);
                    vd1 = intr.fma(blur_k[t - 1], dsq, vd1);
                }
                if (comptime t >= 2 and t < 11) {
                    vp2 = intr.fma(blur_k[t - 2], prod, vp2);
                    vd2 = intr.fma(blur_k[t - 2], dsq, vd2);
                }
                if (comptime t >= 3) {
                    vp3 = intr.fma(blur_k[t - 3], prod, vp3);
                    vd3 = intr.fma(blur_k[t - 3], dsq, vd3);
                }
            }
            smem[sh.smem_v0_off + (ry0 + 0) * vw + lx] = vp0;
            smem[sh.smem_v1_off + (ry0 + 0) * vw + lx] = vd0;
            smem[sh.smem_v0_off + (ry0 + 1) * vw + lx] = vp1;
            smem[sh.smem_v1_off + (ry0 + 1) * vw + lx] = vd1;
            smem[sh.smem_v0_off + (ry0 + 2) * vw + lx] = vp2;
            smem[sh.smem_v1_off + (ry0 + 2) * vw + lx] = vd2;
            smem[sh.smem_v0_off + (ry0 + 3) * vw + lx] = vp3;
            smem[sh.smem_v1_off + (ry0 + 3) * vw + lx] = vd3;
        }
        // Pass B: remaining 8 columns 32..39 x 32 rows.
        {
            var vp: f32 = 0.0;
            var vd: f32 = 0.0;
            inline for (0..9) |k| {
                const kw = blur_k[k];
                const idx = (by + @as(u32, k)) * hw + bx;
                const av = smem[sh.smem_a_off + idx];
                const bv = smem[sh.smem_b_off + idx];
                const diff = av - bv;
                vp = intr.fma(kw, av * bv, vp);
                vd = intr.fma(kw, diff * diff, vd);
            }
            smem[sh.smem_v0_off + by * vw + bx] = vp;
            smem[sh.smem_v1_off + by * vw + bx] = vd;
        }

        intr.workgroupBarrier();

        // Phase 2 horizontal blur: 12-tap rolling loads for 4 consecutive cols of `hy_row`.
        var s12_0: f32 = 0.0;
        var s12_1: f32 = 0.0;
        var s12_2: f32 = 0.0;
        var s12_3: f32 = 0.0;
        var d2_0: f32 = 0.0;
        var d2_1: f32 = 0.0;
        var d2_2: f32 = 0.0;
        var d2_3: f32 = 0.0;
        inline for (0..12) |t| {
            const v0 = smem[sh.smem_v0_off + vbase + @as(u32, t)];
            const v1 = smem[sh.smem_v1_off + vbase + @as(u32, t)];
            if (comptime t < 9) {
                s12_0 = intr.fma(blur_k[t], v0, s12_0);
                d2_0 = intr.fma(blur_k[t], v1, d2_0);
            }
            if (comptime t >= 1 and t < 10) {
                s12_1 = intr.fma(blur_k[t - 1], v0, s12_1);
                d2_1 = intr.fma(blur_k[t - 1], v1, d2_1);
            }
            if (comptime t >= 2 and t < 11) {
                s12_2 = intr.fma(blur_k[t - 2], v0, s12_2);
                d2_2 = intr.fma(blur_k[t - 2], v1, d2_2);
            }
            if (comptime t >= 3) {
                s12_3 = intr.fma(blur_k[t - 3], v0, s12_3);
                d2_3 = intr.fma(blur_k[t - 3], v1, d2_3);
            }
        }

        if (in_y) {
            inline for (0..4) |c| {
                if ((gx0 + hx0 + @as(u32, c)) < w) {
                    const m1 = switch (c) {
                        0 => mu1_0,
                        1 => mu1_1,
                        2 => mu1_2,
                        else => mu1_3,
                    };
                    const m2 = switch (c) {
                        0 => mu2_0,
                        1 => mu2_1,
                        2 => mu2_2,
                        else => mu2_3,
                    };
                    const s12 = switch (c) {
                        0 => s12_0,
                        1 => s12_1,
                        2 => s12_2,
                        else => s12_3,
                    };
                    const d2 = switch (c) {
                        0 => d2_0,
                        1 => d2_1,
                        2 => d2_2,
                        else => d2_3,
                    };
                    const m_diff = m1 - m2;
                    const m_diff2 = m_diff * m_diff;
                    const num_s = intr.fma(s12 - m1 * m2, 2.0, 0.0009);
                    const d_var = d2 - m_diff2;
                    const denom_s = d_var + num_s;
                    const d1 = @max(intr.fma(m_diff2, num_s, d_var) / denom_s, 0.0);
                    ssim1 += d1;
                    const q2 = d1 * d1;
                    ssim4 += q2 * q2;
                }
            }
        }
    }

    // Workgroup reduction across 256 threads (8 warps of 32 lanes; subgroupSize == 32 on NVIDIA and AMD wave32).
    const s0 = intr.subgroupAddF32(ssim1);
    const s1 = intr.subgroupAddF32(ssim4);
    const s2 = intr.subgroupAddF32(art1);
    const s3 = intr.subgroupAddF32(art4);
    const s4 = intr.subgroupAddF32(det1);
    const s5 = intr.subgroupAddF32(det4);

    intr.workgroupBarrier();

    // Reuse smem_v0[0..48] (8 warps x 6 moments) for inter-warp reduction.
    const sg_id = tid >> 5;
    const lane = tid & 31;
    if (lane == 0) {
        smem[sh.smem_v0_off + 0 * 8 + sg_id] = s0;
        smem[sh.smem_v0_off + 1 * 8 + sg_id] = s1;
        smem[sh.smem_v0_off + 2 * 8 + sg_id] = s2;
        smem[sh.smem_v0_off + 3 * 8 + sg_id] = s3;
        smem[sh.smem_v0_off + 4 * 8 + sg_id] = s4;
        smem[sh.smem_v0_off + 5 * 8 + sg_id] = s5;
    }

    intr.workgroupBarrier();

    if (tid < 6) {
        const base = sh.smem_v0_off + tid * 8;
        const tot = ((smem[base + 0] + smem[base + 1]) + (smem[base + 2] + smem[base + 3])) +
            ((smem[base + 4] + smem[base + 5]) + (smem[base + 6] + smem[base + 7]));
        (bda.Ptr(f32){ .addr = partials_addr }).store(wg_idx * 6 + tid, tot);
    }
}
