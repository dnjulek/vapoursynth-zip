//! Zig SPIR-V compute kernels for Resample (Vulkan).
//!
//! Exports 16 entry points from one 0-smem SPIR-V module:
//! - `resample_prep_{u8,u16,f16,f32}` (`32x8`, `COLS=4` -> `128x8` tile): optional linearize + sigmoidize pre-pass.
//! - `resample_pass_v_{u8,u16,f16,f32}` (`32x8`, `COLS=4` -> `128x8` tile): direct 1D vertical pass with `loadQuad`/`storeQuad`.
//! - `resample_pass_h_{u8,u16,f16,f32}` (`32x8`, `ROWS=4` -> `32x32` tile): direct 1D horizontal pass amortizing `lut2d` 4x.
//! - `resample_polar_{u8,u16,f16,f32}` (`32x8`): 2D polar EWA pass + antiring + tail.

const std = @import("std");
const spirv = std.spirv;
const gpu = @import("gpu");
const bda = gpu.bda;
const intr = gpu.intr;
const sh = @import("shared").resample;

pub const panic = std.debug.no_panic;

const pc = @extern(*addrspace(.push_constant) const sh.Push, .{
    .name = "pc",
});

inline fn invPeak(comptime fmt: sh.SampleFormat) f32 {
    return switch (fmt) {
        .u8 => 1.0 / 255.0,
        .u16 => 1.0 / 65535.0,
        .f16, .f32 => 1.0,
    };
}

inline fn loadRaw(comptime fmt: sh.SampleFormat, base: u64, idx: u32) f32 {
    return switch (fmt) {
        .u8 => @floatFromInt((bda.Ptr(u8){ .addr = base }).load(idx)),
        .u16 => @floatFromInt((bda.Ptr(u16){ .addr = base }).load(idx)),
        .f16 => intr.unpackHalf((bda.Ptr(u16){ .addr = base }).load(idx)),
        .f32 => (bda.Ptr(f32){ .addr = base }).load(idx),
    };
}

inline fn loadNorm(comptime fmt: sh.SampleFormat, base: u64, idx: u32) f32 {
    return switch (fmt) {
        .u8 => @as(f32, @floatFromInt((bda.Ptr(u8){ .addr = base }).load(idx))) * (1.0 / 255.0),
        .u16 => @as(f32, @floatFromInt((bda.Ptr(u16){ .addr = base }).load(idx))) * (1.0 / 65535.0),
        .f16 => intr.unpackHalf((bda.Ptr(u16){ .addr = base }).load(idx)),
        .f32 => (bda.Ptr(f32){ .addr = base }).load(idx),
    };
}

inline fn loadQuadRaw(comptime fmt: sh.SampleFormat, base: u64, qidx: u32) [4]f32 {
    return switch (fmt) {
        .u8 => blk: {
            const p = (bda.Ptr(u32){ .addr = base }).load(qidx);
            break :blk .{
                @floatFromInt(p & 0xFF),
                @floatFromInt((p >> 8) & 0xFF),
                @floatFromInt((p >> 16) & 0xFF),
                @floatFromInt(p >> 24),
            };
        },
        .u16 => blk: {
            const v = (bda.Ptr(@Vector(2, u32)){ .addr = base }).load(qidx);
            const lo = v[0];
            const hi = v[1];
            break :blk .{
                @floatFromInt(lo & 0xFFFF),
                @floatFromInt(lo >> 16),
                @floatFromInt(hi & 0xFFFF),
                @floatFromInt(hi >> 16),
            };
        },
        .f16 => blk: {
            const v = (bda.Ptr(@Vector(2, u32)){ .addr = base }).load(qidx);
            const lo = intr.unpackHalf2(v[0]);
            const hi = intr.unpackHalf2(v[1]);
            break :blk .{ lo[0], lo[1], hi[0], hi[1] };
        },
        .f32 => blk: {
            const v = (bda.Ptr(@Vector(4, f32)){ .addr = base }).load(qidx);
            break :blk .{ v[0], v[1], v[2], v[3] };
        },
    };
}

inline fn unormStore8(x: f32) u8 {
    const k: u32 = @intFromFloat(@min(@max(x, 0.0), 1.0) * 4096.0);
    return @truncate((k * 255 + 2047) >> 12);
}

inline fn storeNorm(comptime fmt: sh.SampleFormat, base: u64, idx: u32, val: f32) void {
    switch (fmt) {
        .u8 => (bda.Ptr(u8){ .addr = base }).store(idx, unormStore8(val)),
        .u16 => (bda.Ptr(u16){ .addr = base }).store(idx, intr.unormStore16(val)),
        .f16 => (bda.Ptr(u16){ .addr = base }).store(idx, intr.f32ToF16Rtz(val)),
        .f32 => (bda.Ptr(f32){ .addr = base }).store(idx, val),
    }
}

inline fn storeQuadNorm(comptime fmt: sh.SampleFormat, base: u64, qidx: u32, v0: f32, v1: f32, v2: f32, v3: f32) void {
    switch (fmt) {
        .u8 => {
            const b0: u32 = unormStore8(v0);
            const b1: u32 = unormStore8(v1);
            const b2: u32 = unormStore8(v2);
            const b3: u32 = unormStore8(v3);
            (bda.Ptr(u32){ .addr = base }).store(qidx, b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
        },
        .u16 => {
            const b0: u32 = intr.unormStore16(v0);
            const b1: u32 = intr.unormStore16(v1);
            const b2: u32 = intr.unormStore16(v2);
            const b3: u32 = intr.unormStore16(v3);
            (bda.Ptr(@Vector(2, u32)){ .addr = base }).store(qidx, .{ b0 | (b1 << 16), b2 | (b3 << 16) });
        },
        .f16 => {
            const b0: u32 = intr.f32ToF16Rtz(v0);
            const b1: u32 = intr.f32ToF16Rtz(v1);
            const b2: u32 = intr.f32ToF16Rtz(v2);
            const b3: u32 = intr.f32ToF16Rtz(v3);
            (bda.Ptr(@Vector(2, u32)){ .addr = base }).store(qidx, .{ b0 | (b1 << 16), b2 | (b3 << 16) });
        },
        .f32 => {
            (bda.Ptr(@Vector(4, f32)){ .addr = base }).store(qidx, .{ v0, v1, v2, v3 });
        },
    }
}

inline fn mix(a: f32, b: f32, t: f32) f32 {
    return a + (b - a) * t;
}

inline fn qfrac(a: f32) f32 {
    // FX8 == 2: NVIDIA 8-bit fixed-point subtexel interpolation rounding.
    return @floor(a * 256.0 + 0.5) * (1.0 / 256.0);
}

inline fn clampI32ToU32(v: i32, limit_m1: i32) u32 {
    const c: i32 = @min(@max(v, 0), limit_m1);
    return @bitCast(c);
}

/// Vectorized `LDG.128` 2D LUT lookup (2 `LDG.128` loads instead of 12 scalar `LDG.32` loads).
inline fn lut2d(lut_addr: u64, col: u32, fcoord: f32, lutw: u32) @Vector(4, f32) {
    const fpos = @min(@max(fcoord, 0.0), 1.0) * 255.0;
    const fbase = @floor(fpos);
    const fr = fpos - fbase;
    const r0: u32 = @intFromFloat(fbase);
    const r1: u32 = @min(r0 + 1, 255);
    const lp = bda.Ptr(@Vector(4, f32)){ .addr = lut_addr };
    const v0 = lp.load(r0 * lutw + col);
    const v1 = lp.load(r1 * lutw + col);
    return v0 + (v1 - v0) * @as(@Vector(4, f32), @splat(fr));
}

inline fn wsAt(ws: @Vector(4, f32), i: u32) f32 {
    return if (i == 0) ws[0] else if (i == 1) ws[1] else if (i == 2) ws[2] else ws[3];
}

inline fn plLinearize(v_in: f32, trc: u32, lin_scale_out: u32, tp: bda.Ptr(f32)) f32 {
    var v = if (trc != 17) @max(v_in, 0.0) else v_in;
    if (trc == 2) {
        v = if (v > 0.04045) intr.powrSafe((v + 0.055) / 1.055, 2.4) else v * tp.load(0);
    } else if (trc == 1) {
        v = tp.load(0) * intr.powrSafe(v + tp.load(1), 2.4);
    } else if (trc == 0 or (trc >= 4 and trc <= 9)) {
        v = intr.powrSafe(v, tp.load(0));
    } else if (trc == 10) {
        v = if (v > 0.03125) intr.powrSafe(v, 1.8) else v * tp.load(0);
    } else if (trc == 11) {
        v = tp.load(0) * intr.powrSafe(v, 2.6);
    } else if (trc == 12) {
        v = intr.powrSafe(v, tp.load(0));
        v = @max(v - tp.load(1), 0.0) / (tp.load(2) - tp.load(3) * v);
        v = intr.powrSafe(v, tp.load(4));
        v *= tp.load(5);
    } else if (trc == 13) {
        v = tp.load(0) * v + tp.load(1);
        v = if (v > 0.5) intr.exp((v - tp.load(2)) * tp.load(3)) + tp.load(4) else 4.0 * v * v;
        v *= 1.0 / 12.0;
        const ym1 = tp.load(6);
        const base_l = @max(tp.load(7) * v, 0.0);
        const factor = if (ym1 == 0.0) @as(f32, 1.0) else intr.powrSafe(base_l, ym1);
        v *= tp.load(5) * factor;
    } else if (trc == 14) {
        v = if (v >= 0.181) intr.pow(10.0, (v - tp.load(0)) * tp.load(1)) - tp.load(2) else (v - 0.125) * tp.load(3);
    } else if (trc == 15) {
        v = intr.pow(10.0, (v - tp.load(0)) * tp.load(1)) - tp.load(2);
    } else if (trc == 16) {
        v = if (v >= tp.load(5))
            (intr.pow(10.0, (v - tp.load(0)) * tp.load(1)) - tp.load(2)) * tp.load(4)
        else
            (v - tp.load(5)) * tp.load(6);
    } else if (trc == 17) {
        v *= tp.load(0);
    }
    if (lin_scale_out != 0) {
        v = tp.load(13) * v + tp.load(14);
    }
    return v;
}

inline fn plDelinearize(v_in: f32, trc: u32, delin_scale: u32, tp: bda.Ptr(f32)) f32 {
    var v = v_in;
    if (delin_scale != 0) {
        v = tp.load(15) * v + tp.load(16);
    }
    if (trc != 17) v = @max(v, 0.0);
    if (trc == 2) {
        v = if (v >= 0.0031308) 1.055 * intr.powrSafe(v, tp.load(1)) - 0.055 else v * 12.92;
    } else if (trc == 1) {
        v = intr.powrSafe(tp.load(2) * v, tp.load(3)) - tp.load(1);
    } else if (trc == 0 or (trc >= 4 and trc <= 9)) {
        v = intr.powrSafe(v, tp.load(1));
    } else if (trc == 10) {
        v = if (v >= 0.001953) intr.powrSafe(v, tp.load(1)) else v * 16.0;
    } else if (trc == 11) {
        v = intr.powrSafe(v * tp.load(1), tp.load(2));
    } else if (trc == 12) {
        v *= tp.load(6);
        v = intr.powrSafe(v, tp.load(7));
        v = (tp.load(1) + tp.load(2) * v) / (1.0 + tp.load(3) * v);
        v = intr.powrSafe(v, tp.load(8));
    } else if (trc == 13) {
        v *= tp.load(8);
        v *= 12.0 * intr.pow(@max(1e-6, tp.load(7) * v), tp.load(9));
        v = if (v > 1.0) tp.load(10) * intr.log(v - tp.load(4)) + tp.load(2) else 0.5 * @sqrt(v);
        v = tp.load(11) * v + tp.load(12);
    } else if (trc == 14) {
        v = if (v >= 0.01) tp.load(4) * intr.log(v + tp.load(2)) + tp.load(0) else 5.6 * v + 0.125;
    } else if (trc == 15) {
        v = tp.load(3) * intr.log(v + tp.load(2)) + tp.load(0);
    } else if (trc == 16) {
        v = if (v >= 0.0) tp.load(3) * intr.log(tp.load(7) * v + tp.load(2)) + tp.load(0) else tp.load(8) * v + tp.load(5);
    } else if (trc == 17) {
        v *= tp.load(1);
    }
    return v;
}

inline fn plSigmoidize(v_in: f32, tp: bda.Ptr(f32)) f32 {
    const v = @min(@max(v_in, 0.0), 1.0);
    const sig = v * tp.load(18) + tp.load(17);
    return (intr.log(sig / (1.0 - sig)) - tp.load(22)) * tp.load(20);
}

inline fn plUnsigmoidize(v_in: f32, tp: bda.Ptr(f32)) f32 {
    const v = @min(@max(v_in, 0.0), 1.0);
    return (1.0 / (1.0 + intr.exp(-(v * tp.load(19) + tp.load(22)))) - tp.load(23)) * tp.load(21);
}

inline fn rsTail(v_in: f32, linearize: u32, trc: u32, delin_scale: u32, sigmoid: u32) f32 {
    var v = v_in;
    if (sigmoid != 0) {
        const tp = bda.Ptr(f32){ .addr = pc.trc_params };
        v = plUnsigmoidize(v, tp);
    }
    if (linearize != 0) {
        const tp = bda.Ptr(f32){ .addr = pc.trc_params };
        v = plDelinearize(v, trc, delin_scale, tp);
    }
    return v;
}

fn PrepKernel(comptime fmt: sh.SampleFormat) type {
    return struct {
        fn entry() callconv(.{ .spirv_kernel = .{ .x = sh.sep_blk_x, .y = sh.sep_blk_y, .z = 1 } }) void {
            const linearize = spirv.specConst(u32, 0, sh.SpecId.linearize);
            const trc = spirv.specConst(u32, 1, sh.SpecId.trc);
            const lin_scale_out = spirv.specConst(u32, 0, sh.SpecId.lin_scale_out);
            const sigmoid = spirv.specConst(u32, 0, sh.SpecId.sigmoid);

            const qx = spirv.global_invocation_id[0];
            const gy = spirv.global_invocation_id[1] + pc.y_off;
            const sw_u: u32 = @bitCast(pc.sw);
            const sh_u: u32 = @bitCast(pc.sh);
            const x0: u32 = qx << 2;
            if (x0 >= sw_u or gy >= sh_u) return;

            const sstride_u: u32 = @bitCast(pc.sstride);
            const dstride_u: u32 = @bitCast(pc.dstride);
            const tp = bda.Ptr(f32){ .addr = pc.trc_params };
            const inv_p: f32 = invPeak(fmt);

            if (x0 + 4 <= sw_u and (sstride_u & 3) == 0 and (dstride_u & 3) == 0) {
                const raw = loadQuadRaw(fmt, pc.src, gy * (sstride_u >> 2) + qx);
                var v0 = raw[0] * inv_p;
                var v1 = raw[1] * inv_p;
                var v2 = raw[2] * inv_p;
                var v3 = raw[3] * inv_p;
                if (linearize != 0) {
                    v0 = plLinearize(v0, trc, lin_scale_out, tp);
                    v1 = plLinearize(v1, trc, lin_scale_out, tp);
                    v2 = plLinearize(v2, trc, lin_scale_out, tp);
                    v3 = plLinearize(v3, trc, lin_scale_out, tp);
                }
                if (sigmoid != 0) {
                    v0 = plSigmoidize(v0, tp);
                    v1 = plSigmoidize(v1, tp);
                    v2 = plSigmoidize(v2, tp);
                    v3 = plSigmoidize(v3, tp);
                }
                storeQuadNorm(fmt, pc.dst, gy * (dstride_u >> 2) + qx, v0, v1, v2, v3);
            } else {
                const srow: u32 = gy * sstride_u + x0;
                const drow: u32 = gy * dstride_u + x0;
                inline for (0..4) |k| {
                    const gx: u32 = x0 + @as(u32, k);
                    if (gx < sw_u) {
                        var v = loadNorm(fmt, pc.src, srow + @as(u32, k));
                        if (linearize != 0) v = plLinearize(v, trc, lin_scale_out, tp);
                        if (sigmoid != 0) v = plSigmoidize(v, tp);
                        storeNorm(fmt, pc.dst, drow + @as(u32, k), v);
                    }
                }
            }
        }
    };
}

fn PassVKernel(comptime fmt: sh.SampleFormat) type {
    return struct {
        fn entry() callconv(.{ .spirv_kernel = .{ .x = sh.sep_blk_x, .y = sh.sep_blk_y, .z = 1 } }) void {
            const use_linear = spirv.specConst(u32, 0, sh.SpecId.use_linear);
            const use_ar = spirv.specConst(u32, 0, sh.SpecId.use_ar);
            const nv = spirv.specConst(u32, 6, sh.SpecId.bound_or_n);

            const qx = spirv.global_invocation_id[0];
            const gy = spirv.global_invocation_id[1] + pc.y_off;
            const sw_u: u32 = @bitCast(pc.sw);
            const dh_u: u32 = @bitCast(pc.dh);
            const x0: u32 = qx << 2;
            if (x0 >= sw_u or gy >= dh_u) return;

            const sstride_u: u32 = @bitCast(pc.sstride);
            const dstride_u: u32 = @bitCast(pc.dstride);
            const sh_m1: i32 = pc.sh - 1;

            // Vertical coordinate is identical across all 4 columns and all 32 lanes in the warp.
            const posy = mix(pc.ny0, pc.ny1, (@as(f32, @floatFromInt(gy)) + 0.5) * pc.osy);
            const py_exact = posy * @as(f32, @floatFromInt(pc.sh)) - 0.5;
            const fbase_y = @floor(py_exact);
            const fcoord = py_exact - fbase_y;
            const half_m1: u32 = nv / 2 - 1;
            const half_0: u32 = nv / 2;
            const base_iy: i32 = @as(i32, @intFromFloat(fbase_y)) - @as(i32, @intCast(half_m1));
            const inside_y: bool = (base_iy >= 0) and (base_iy + @as(i32, @intCast(nv)) <= pc.sh);

            const step: u32 = if (use_linear != 0) 2 else 1;
            const inv_p: f32 = invPeak(fmt);

            if (x0 + 4 <= sw_u and (sstride_u & 3) == 0 and (dstride_u & 3) == 0) {
                const sstride_q: u32 = sstride_u >> 2;
                var ws: @Vector(4, f32) = @splat(0.0);
                var wsum: f32 = 0.0;
                var ca0: f32 = 0.0;
                var ca1: f32 = 0.0;
                var ca2: f32 = 0.0;
                var ca3: f32 = 0.0;
                var lo0: f32 = 1e9;
                var lo1: f32 = 1e9;
                var lo2: f32 = 1e9;
                var lo3: f32 = 1e9;
                var hi0: f32 = 0.0;
                var hi1: f32 = 0.0;
                var hi2: f32 = 0.0;
                var hi3: f32 = 0.0;

                var n: u32 = 0;
                if (use_linear == 0 and inside_y) {
                    const y_start: u32 = @bitCast(base_iy);
                    var qidx: u32 = y_start * sstride_q + qx;
                    while (n + 4 <= nv) : (n += 4) {
                        ws = lut2d(pc.lut, n >> 2, fcoord, pc.lutw);
                        const c0 = loadQuadRaw(fmt, pc.src, qidx);
                        const c1 = loadQuadRaw(fmt, pc.src, qidx + sstride_q);
                        const c2 = loadQuadRaw(fmt, pc.src, qidx + sstride_q * 2);
                        const c3 = loadQuadRaw(fmt, pc.src, qidx + sstride_q * 3);
                        qidx += sstride_q * 4;
                        const cs = [4][4]f32{ c0, c1, c2, c3 };
                        inline for (0..4) |k| {
                            const c = cs[k];
                            if (use_ar != 0) {
                                const tap = n + @as(u32, k);
                                if (tap == half_m1 or tap == half_0) {
                                    lo0 = @min(lo0, c[0]);
                                    lo1 = @min(lo1, c[1]);
                                    lo2 = @min(lo2, c[2]);
                                    lo3 = @min(lo3, c[3]);
                                    hi0 = @max(hi0, c[0]);
                                    hi1 = @max(hi1, c[1]);
                                    hi2 = @max(hi2, c[2]);
                                    hi3 = @max(hi3, c[3]);
                                }
                            }
                            const w = ws[k];
                            ca0 += w * c[0];
                            ca1 += w * c[1];
                            ca2 += w * c[2];
                            ca3 += w * c[3];
                            wsum += w;
                        }
                    }
                    if (n < nv) {
                        ws = lut2d(pc.lut, n >> 2, fcoord, pc.lutw);
                        var k: u32 = 0;
                        if (n + 2 <= nv) {
                            const c0 = loadQuadRaw(fmt, pc.src, qidx);
                            const c1 = loadQuadRaw(fmt, pc.src, qidx + sstride_q);
                            qidx += sstride_q * 2;
                            const cs2 = [2][4]f32{ c0, c1 };
                            inline for (0..2) |j| {
                                const c = cs2[j];
                                if (use_ar != 0) {
                                    const tap = n + @as(u32, j);
                                    if (tap == half_m1 or tap == half_0) {
                                        lo0 = @min(lo0, c[0]);
                                        lo1 = @min(lo1, c[1]);
                                        lo2 = @min(lo2, c[2]);
                                        lo3 = @min(lo3, c[3]);
                                        hi0 = @max(hi0, c[0]);
                                        hi1 = @max(hi1, c[1]);
                                        hi2 = @max(hi2, c[2]);
                                        hi3 = @max(hi3, c[3]);
                                    }
                                }
                                const w = ws[j];
                                ca0 += w * c[0];
                                ca1 += w * c[1];
                                ca2 += w * c[2];
                                ca3 += w * c[3];
                                wsum += w;
                            }
                            n += 2;
                            k = 2;
                        }
                        if (n < nv) {
                            const c = loadQuadRaw(fmt, pc.src, qidx);
                            if (use_ar != 0) {
                                if (n == half_m1 or n == half_0) {
                                    lo0 = @min(lo0, c[0]);
                                    lo1 = @min(lo1, c[1]);
                                    lo2 = @min(lo2, c[2]);
                                    lo3 = @min(lo3, c[3]);
                                    hi0 = @max(hi0, c[0]);
                                    hi1 = @max(hi1, c[1]);
                                    hi2 = @max(hi2, c[2]);
                                    hi3 = @max(hi3, c[3]);
                                }
                            }
                            const w = if (k == 0) ws[0] else ws[2];
                            ca0 += w * c[0];
                            ca1 += w * c[1];
                            ca2 += w * c[2];
                            ca3 += w * c[3];
                            wsum += w;
                        }
                    }
                } else {
                    while (n < nv) : (n += step) {
                        if ((n & 3) == 0) ws = lut2d(pc.lut, n >> 2, fcoord, pc.lutw);
                        const yi: i32 = base_iy + @as(i32, @intCast(n));
                        const y0: u32 = clampI32ToU32(yi, sh_m1);
                        var c = loadQuadRaw(fmt, pc.src, y0 * sstride_q + qx);
                        if (use_linear != 0) {
                            const ay = qfrac(wsAt(ws, (n & 3) + 1));
                            const y1: u32 = clampI32ToU32(yi + 1, sh_m1);
                            const c1 = loadQuadRaw(fmt, pc.src, y1 * sstride_q + qx);
                            c[0] = mix(c[0], c1[0], ay);
                            c[1] = mix(c[1], c1[1], ay);
                            c[2] = mix(c[2], c1[2], ay);
                            c[3] = mix(c[3], c1[3], ay);
                        }
                        if (use_ar != 0) {
                            if (n == half_m1 or n == half_0) {
                                lo0 = @min(lo0, c[0]);
                                lo1 = @min(lo1, c[1]);
                                lo2 = @min(lo2, c[2]);
                                lo3 = @min(lo3, c[3]);
                                hi0 = @max(hi0, c[0]);
                                hi1 = @max(hi1, c[1]);
                                hi2 = @max(hi2, c[2]);
                                hi3 = @max(hi3, c[3]);
                            }
                        }
                        const w = wsAt(ws, n & 3);
                        ca0 += w * c[0];
                        ca1 += w * c[1];
                        ca2 += w * c[2];
                        ca3 += w * c[3];
                        wsum += w;
                    }
                }

                const inv_w: f32 = inv_p / wsum;
                ca0 *= inv_w;
                ca1 *= inv_w;
                ca2 *= inv_w;
                ca3 *= inv_w;
                if (use_ar != 0) {
                    ca0 = mix(ca0, @min(@max(ca0, lo0 * inv_p), hi0 * inv_p), pc.antiring);
                    ca1 = mix(ca1, @min(@max(ca1, lo1 * inv_p), hi1 * inv_p), pc.antiring);
                    ca2 = mix(ca2, @min(@max(ca2, lo2 * inv_p), hi2 * inv_p), pc.antiring);
                    ca3 = mix(ca3, @min(@max(ca3, lo3 * inv_p), hi3 * inv_p), pc.antiring);
                }
                storeQuadNorm(fmt, pc.dst, gy * (dstride_u >> 2) + qx, ca0, ca1, ca2, ca3);
            } else {
                // Scalar tail for odd widths (`x0 + 4 > sw`).
                inline for (0..4) |k| {
                    const gx: u32 = x0 + @as(u32, k);
                    if (gx < sw_u) {
                        var ws: @Vector(4, f32) = @splat(0.0);
                        var wsum: f32 = 0.0;
                        var ca: f32 = 0.0;
                        var lo: f32 = 1e9;
                        var hi: f32 = 0.0;
                        var n: u32 = 0;
                        while (n < nv) : (n += step) {
                            if ((n & 3) == 0) ws = lut2d(pc.lut, n >> 2, fcoord, pc.lutw);
                            const yi: i32 = base_iy + @as(i32, @intCast(n));
                            const y0: u32 = clampI32ToU32(yi, sh_m1);
                            var c = loadRaw(fmt, pc.src, y0 * sstride_u + gx);
                            if (use_linear != 0) {
                                const ay = qfrac(wsAt(ws, (n & 3) + 1));
                                const y1: u32 = clampI32ToU32(yi + 1, sh_m1);
                                const c1 = loadRaw(fmt, pc.src, y1 * sstride_u + gx);
                                c = mix(c, c1, ay);
                            }
                            if (use_ar != 0) {
                                if (n == half_m1 or n == half_0) {
                                    lo = @min(lo, c);
                                    hi = @max(hi, c);
                                }
                            }
                            const w = wsAt(ws, n & 3);
                            ca += w * c;
                            wsum += w;
                        }
                        ca *= inv_p / wsum;
                        if (use_ar != 0) {
                            ca = mix(ca, @min(@max(ca, lo * inv_p), hi * inv_p), pc.antiring);
                        }
                        storeNorm(fmt, pc.dst, gy * dstride_u + gx, ca);
                    }
                }
            }
        }
    };
}

fn PassHKernel(comptime fmt: sh.SampleFormat) type {
    return struct {
        fn entry() callconv(.{ .spirv_kernel = .{ .x = sh.sep_blk_x, .y = sh.sep_blk_y, .z = 1 } }) void {
            const linearize = spirv.specConst(u32, 0, sh.SpecId.linearize);
            const trc = spirv.specConst(u32, 1, sh.SpecId.trc);
            const delin_scale = spirv.specConst(u32, 0, sh.SpecId.delin_scale);
            const sigmoid = spirv.specConst(u32, 0, sh.SpecId.sigmoid);
            const use_linear = spirv.specConst(u32, 0, sh.SpecId.use_linear);
            const use_ar = spirv.specConst(u32, 0, sh.SpecId.use_ar);
            const nh = spirv.specConst(u32, 6, sh.SpecId.bound_or_n);

            const gx = spirv.global_invocation_id[0];
            const gy0 = spirv.global_invocation_id[1] * sh.sep_h_rows + pc.y_off;
            const dw_u: u32 = @bitCast(pc.dw);
            const dh_u: u32 = @bitCast(pc.dh);
            if (gx >= dw_u or gy0 >= dh_u) return;

            const sstride_u: u32 = @bitCast(pc.sstride);
            const dstride_u: u32 = @bitCast(pc.dstride);
            const sw_m1: i32 = pc.sw - 1;

            // Horizontal coordinate & LUT weights are identical across all 4 vertical rows `gy0..gy0+3`.
            const posx = mix(pc.nx0, pc.nx1, (@as(f32, @floatFromInt(gx)) + 0.5) * pc.osx);
            const px_exact = posx * @as(f32, @floatFromInt(pc.sw)) - 0.5;
            const fbase_x = @floor(px_exact);
            const fcoord = px_exact - fbase_x;
            const half_m1: u32 = nh / 2 - 1;
            const half_0: u32 = nh / 2;
            const base_ix: i32 = @as(i32, @intFromFloat(fbase_x)) - @as(i32, @intCast(half_m1));
            const inside_x: bool = (base_ix >= 0) and (base_ix + @as(i32, @intCast(nh)) <= pc.sw);

            const step: u32 = if (use_linear != 0) 2 else 1;
            const inv_p: f32 = invPeak(fmt);

            const y0 = gy0;
            const y1 = @min(gy0 + 1, dh_u - 1);
            const y2 = @min(gy0 + 2, dh_u - 1);
            const y3 = @min(gy0 + 3, dh_u - 1);
            const r0: u32 = y0 * sstride_u;
            const r1: u32 = y1 * sstride_u;
            const r2: u32 = y2 * sstride_u;
            const r3: u32 = y3 * sstride_u;

            var ws: @Vector(4, f32) = @splat(0.0);
            var wsum: f32 = 0.0;
            var ca0: f32 = 0.0;
            var ca1: f32 = 0.0;
            var ca2: f32 = 0.0;
            var ca3: f32 = 0.0;
            var lo0: f32 = 1e9;
            var lo1: f32 = 1e9;
            var lo2: f32 = 1e9;
            var lo3: f32 = 1e9;
            var hi0: f32 = 0.0;
            var hi1: f32 = 0.0;
            var hi2: f32 = 0.0;
            var hi3: f32 = 0.0;

            var n: u32 = 0;
            if (use_linear == 0 and inside_x) {
                var sx: u32 = @bitCast(base_ix);
                while (n + 4 <= nh) : (n += 4) {
                    ws = lut2d(pc.lut, n >> 2, fcoord, pc.lutw);
                    inline for (0..2) |half| {
                        const off0: u32 = sx + @as(u32, half * 2);
                        const off1: u32 = sx + @as(u32, half * 2 + 1);
                        const a0 = loadRaw(fmt, pc.src, r0 + off0);
                        const a1 = loadRaw(fmt, pc.src, r1 + off0);
                        const a2 = loadRaw(fmt, pc.src, r2 + off0);
                        const a3 = loadRaw(fmt, pc.src, r3 + off0);
                        const b0 = loadRaw(fmt, pc.src, r0 + off1);
                        const b1 = loadRaw(fmt, pc.src, r1 + off1);
                        const b2 = loadRaw(fmt, pc.src, r2 + off1);
                        const b3 = loadRaw(fmt, pc.src, r3 + off1);
                        const k0 = half * 2;
                        const k1 = half * 2 + 1;
                        if (use_ar != 0) {
                            const tap0 = n + @as(u32, k0);
                            if (tap0 == half_m1 or tap0 == half_0) {
                                lo0 = @min(lo0, a0);
                                lo1 = @min(lo1, a1);
                                lo2 = @min(lo2, a2);
                                lo3 = @min(lo3, a3);
                                hi0 = @max(hi0, a0);
                                hi1 = @max(hi1, a1);
                                hi2 = @max(hi2, a2);
                                hi3 = @max(hi3, a3);
                            }
                            const tap1 = n + @as(u32, k1);
                            if (tap1 == half_m1 or tap1 == half_0) {
                                lo0 = @min(lo0, b0);
                                lo1 = @min(lo1, b1);
                                lo2 = @min(lo2, b2);
                                lo3 = @min(lo3, b3);
                                hi0 = @max(hi0, b0);
                                hi1 = @max(hi1, b1);
                                hi2 = @max(hi2, b2);
                                hi3 = @max(hi3, b3);
                            }
                        }
                        const w0 = ws[k0];
                        ca0 += w0 * a0;
                        ca1 += w0 * a1;
                        ca2 += w0 * a2;
                        ca3 += w0 * a3;
                        wsum += w0;
                        const w1 = ws[k1];
                        ca0 += w1 * b0;
                        ca1 += w1 * b1;
                        ca2 += w1 * b2;
                        ca3 += w1 * b3;
                        wsum += w1;
                    }
                    sx += 4;
                }
                if (n < nh) {
                    ws = lut2d(pc.lut, n >> 2, fcoord, pc.lutw);
                    var k: u32 = 0;
                    if (n + 2 <= nh) {
                        inline for (0..2) |j| {
                            const off: u32 = sx + @as(u32, j);
                            const c0 = loadRaw(fmt, pc.src, r0 + off);
                            const c1 = loadRaw(fmt, pc.src, r1 + off);
                            const c2 = loadRaw(fmt, pc.src, r2 + off);
                            const c3 = loadRaw(fmt, pc.src, r3 + off);
                            if (use_ar != 0) {
                                const tap = n + @as(u32, j);
                                if (tap == half_m1 or tap == half_0) {
                                    lo0 = @min(lo0, c0);
                                    lo1 = @min(lo1, c1);
                                    lo2 = @min(lo2, c2);
                                    lo3 = @min(lo3, c3);
                                    hi0 = @max(hi0, c0);
                                    hi1 = @max(hi1, c1);
                                    hi2 = @max(hi2, c2);
                                    hi3 = @max(hi3, c3);
                                }
                            }
                            const w = ws[j];
                            ca0 += w * c0;
                            ca1 += w * c1;
                            ca2 += w * c2;
                            ca3 += w * c3;
                            wsum += w;
                        }
                        sx += 2;
                        n += 2;
                        k = 2;
                    }
                    if (n < nh) {
                        const c0 = loadRaw(fmt, pc.src, r0 + sx);
                        const c1 = loadRaw(fmt, pc.src, r1 + sx);
                        const c2 = loadRaw(fmt, pc.src, r2 + sx);
                        const c3 = loadRaw(fmt, pc.src, r3 + sx);
                        if (use_ar != 0) {
                            if (n == half_m1 or n == half_0) {
                                lo0 = @min(lo0, c0);
                                lo1 = @min(lo1, c1);
                                lo2 = @min(lo2, c2);
                                lo3 = @min(lo3, c3);
                                hi0 = @max(hi0, c0);
                                hi1 = @max(hi1, c1);
                                hi2 = @max(hi2, c2);
                                hi3 = @max(hi3, c3);
                            }
                        }
                        const w = if (k == 0) ws[0] else ws[2];
                        ca0 += w * c0;
                        ca1 += w * c1;
                        ca2 += w * c2;
                        ca3 += w * c3;
                        wsum += w;
                    }
                }
            } else {
                while (n < nh) : (n += step) {
                    if ((n & 3) == 0) ws = lut2d(pc.lut, n >> 2, fcoord, pc.lutw);
                    const xi: i32 = base_ix + @as(i32, @intCast(n));
                    const x0: u32 = clampI32ToU32(xi, sw_m1);
                    var c0 = loadRaw(fmt, pc.src, r0 + x0);
                    var c1 = loadRaw(fmt, pc.src, r1 + x0);
                    var c2 = loadRaw(fmt, pc.src, r2 + x0);
                    var c3 = loadRaw(fmt, pc.src, r3 + x0);
                    if (use_linear != 0) {
                        const ax = qfrac(wsAt(ws, (n & 3) + 1));
                        const x1: u32 = clampI32ToU32(xi + 1, sw_m1);
                        c0 = mix(c0, loadRaw(fmt, pc.src, r0 + x1), ax);
                        c1 = mix(c1, loadRaw(fmt, pc.src, r1 + x1), ax);
                        c2 = mix(c2, loadRaw(fmt, pc.src, r2 + x1), ax);
                        c3 = mix(c3, loadRaw(fmt, pc.src, r3 + x1), ax);
                    }
                    if (use_ar != 0) {
                        if (n == half_m1 or n == half_0) {
                            lo0 = @min(lo0, c0);
                            lo1 = @min(lo1, c1);
                            lo2 = @min(lo2, c2);
                            lo3 = @min(lo3, c3);
                            hi0 = @max(hi0, c0);
                            hi1 = @max(hi1, c1);
                            hi2 = @max(hi2, c2);
                            hi3 = @max(hi3, c3);
                        }
                    }
                    const w = wsAt(ws, n & 3);
                    ca0 += w * c0;
                    ca1 += w * c1;
                    ca2 += w * c2;
                    ca3 += w * c3;
                    wsum += w;
                }
            }

            const inv_w: f32 = inv_p / wsum;
            ca0 *= inv_w;
            ca1 *= inv_w;
            ca2 *= inv_w;
            ca3 *= inv_w;
            if (use_ar != 0) {
                ca0 = mix(ca0, @min(@max(ca0, lo0 * inv_p), hi0 * inv_p), pc.antiring);
                ca1 = mix(ca1, @min(@max(ca1, lo1 * inv_p), hi1 * inv_p), pc.antiring);
                ca2 = mix(ca2, @min(@max(ca2, lo2 * inv_p), hi2 * inv_p), pc.antiring);
                ca3 = mix(ca3, @min(@max(ca3, lo3 * inv_p), hi3 * inv_p), pc.antiring);
            }
            ca0 = rsTail(ca0, linearize, trc, delin_scale, sigmoid);
            storeNorm(fmt, pc.dst, gy0 * dstride_u + gx, ca0);
            if (gy0 + 1 < dh_u) {
                ca1 = rsTail(ca1, linearize, trc, delin_scale, sigmoid);
                storeNorm(fmt, pc.dst, (gy0 + 1) * dstride_u + gx, ca1);
            }
            if (gy0 + 2 < dh_u) {
                ca2 = rsTail(ca2, linearize, trc, delin_scale, sigmoid);
                storeNorm(fmt, pc.dst, (gy0 + 2) * dstride_u + gx, ca2);
            }
            if (gy0 + 3 < dh_u) {
                ca3 = rsTail(ca3, linearize, trc, delin_scale, sigmoid);
                storeNorm(fmt, pc.dst, (gy0 + 3) * dstride_u + gx, ca3);
            }
        }
    };
}

fn PolarKernel(comptime fmt: sh.SampleFormat) type {
    return struct {
        fn entry() callconv(.{ .spirv_kernel = .{ .x = sh.polar_blk_x, .y = sh.polar_blk_y, .z = 1 } }) void {
            const linearize = spirv.specConst(u32, 0, sh.SpecId.linearize);
            const trc = spirv.specConst(u32, 1, sh.SpecId.trc);
            const delin_scale = spirv.specConst(u32, 0, sh.SpecId.delin_scale);
            const sigmoid = spirv.specConst(u32, 0, sh.SpecId.sigmoid);
            const use_ar = spirv.specConst(u32, 0, sh.SpecId.use_ar);
            const bound_u = spirv.specConst(u32, 4, sh.SpecId.bound_or_n);

            const gx = spirv.global_invocation_id[0];
            const gy = spirv.global_invocation_id[1] + pc.y_off;
            const dw_u: u32 = @bitCast(pc.dw);
            const dh_u: u32 = @bitCast(pc.dh);
            if (gx >= dw_u or gy >= dh_u) return;

            const sstride_u: u32 = @bitCast(pc.sstride);
            const dstride_u: u32 = @bitCast(pc.dstride);
            const bound: i32 = @bitCast(bound_u);
            const sw_m1: i32 = pc.sw - 1;
            const sh_m1: i32 = pc.sh - 1;

            const posx = mix(pc.nx0, pc.nx1, (@as(f32, @floatFromInt(gx)) + 0.5) * pc.osx);
            const posy = mix(pc.ny0, pc.ny1, (@as(f32, @floatFromInt(gy)) + 0.5) * pc.osy);
            const px_exact = posx * @as(f32, @floatFromInt(pc.sw)) - 0.5;
            const py_exact = posy * @as(f32, @floatFromInt(pc.sh)) - 0.5;
            const fbase_x = @floor(px_exact);
            const fbase_y = @floor(py_exact);
            const fcx = px_exact - fbase_x;
            const fcy = py_exact - fbase_y;
            const base_ix: i32 = @intFromFloat(fbase_x);
            const base_iy: i32 = @intFromFloat(fbase_y);

            const lp = bda.Ptr(@Vector(2, f32)){ .addr = pc.lut };
            const row_ptr = bda.Ptr(@Vector(2, i32)){ .addr = pc.lut + (@as(u64, pc.lutw) << 2) };
            const pradius_sq = pc.pradius_sq;
            const inv_pradius_sq_scale = pc.inv_pradius_255;
            const parradius_sq = pc.parradius_sq;

            var color: f32 = 0.0;
            var wsum: f32 = 0.0;
            var ar_x: f32 = 0.0;
            var ar_y: f32 = 0.0;
            var wwsum_x: f32 = 0.0;
            var wwsum_y: f32 = 0.0;

            var r_idx: u32 = 0;
            var yy: i32 = 1 - bound;
            while (yy <= bound) : ({
                yy += 1;
                r_idx += 1;
            }) {
                const rb = row_ptr.load(r_idx);
                const x_lo: i32 = rb[0];
                const x_hi: i32 = rb[1];
                const dy = @as(f32, @floatFromInt(yy)) - fcy;
                const dy2 = dy * dy;
                const sy: u32 = clampI32ToU32(base_iy + yy, sh_m1);
                const srow: u32 = sy * sstride_u;

                var dx: f32 = @as(f32, @floatFromInt(x_lo)) - fcx;
                var xx: i32 = x_lo;
                while (xx <= x_hi) : ({
                    xx += 1;
                    dx += 1.0;
                }) {
                    const d2 = dx * dx + dy2;
                    if (d2 < pradius_sq) {
                        const fpos = @sqrt(d2) * inv_pradius_sq_scale;
                        const fbase = @floor(fpos);
                        const idx0: u32 = @intFromFloat(fbase);
                        const wv = lp.load(idx0);
                        const w = @mulAdd(f32, wv[1], fpos - fbase, wv[0]);
                        const sx: u32 = clampI32ToU32(base_ix + xx, sw_m1);
                        const c = loadNorm(fmt, pc.src, srow + sx);
                        wsum += w;
                        color += w * c;
                        if (use_ar != 0) {
                            if (d2 <= parradius_sq) {
                                const cc_x = 1.0 - c;
                                const cc_y = c;
                                var ww_x = cc_x + 0.10;
                                var ww_y = cc_y + 0.10;
                                inline for (0..5) |_| {
                                    ww_x = ww_x * ww_x;
                                    ww_y = ww_y * ww_y;
                                }
                                ww_x *= w;
                                ww_y *= w;
                                ar_x += ww_x * cc_x;
                                ar_y += ww_y * cc_y;
                                wwsum_x += ww_x;
                                wwsum_y += ww_y;
                            }
                        }
                    }
                }
            }

            color = (1.0 / wsum) * color;
            if (use_ar != 0) {
                const wwv_x = 1.0 - (ar_x / wwsum_x);
                const wwv_y = ar_y / wwsum_y;
                var wcl = @min(@max(color, wwv_x), wwv_y);
                if (wwv_x > wwv_y) wcl = 0.5 * wwv_x + 0.5 * wwv_y;
                color = mix(color, wcl, pc.antiring);
            }
            color = rsTail(color, linearize, trc, delin_scale, sigmoid);
            storeNorm(fmt, pc.dst, gy * dstride_u + gx, color);
        }
    };
}

comptime {
    for (std.meta.tags(sh.SampleFormat)) |fmt| {
        @export(&PrepKernel(fmt).entry, .{ .name = sh.entryName(.prep, fmt) });
        @export(&PassVKernel(fmt).entry, .{ .name = sh.entryName(.pass_v, fmt) });
        @export(&PassHKernel(fmt).entry, .{ .name = sh.entryName(.pass_h, fmt) });
        @export(&PolarKernel(fmt).entry, .{ .name = sh.entryName(.polar, fmt) });
    }
}
