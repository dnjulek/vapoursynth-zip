//! Dedicated `16 KiB`-smem 2D polar EWA SPIR-V compute module for Resample (Vulkan).
//!
//! Kept in its own SPIR-V module so `resample.zig` (`prep`/`pass_v`/`pass_h`/`polar_global`)
//! stays at `0 B` static Workgroup smem (preserving Ampere's full 128 KiB L1 cache).
//!
//! Exports `resample_polar_smem_{u8,u16,f16,f32}` (`16x16` = 256 threads/WG, `16,384 B` smem):
//! - Cooperatively caches the `256`-entry `vec2<f32>(w0, w1-w0)` polar LUT (1 `LDG.64`/thread)
//!   + normalized `f32` source tile once per WG (odd `tile_stride` avoids smem bank conflicts).
//! - Uses host-precomputed circular disk row bounds `[x_lo, x_hi]` (`0` `dmin` `@sqrt`s),
//!   `d2 >= pradius_sq` early-out before `@sqrt(d2)`, and `inv_pradius_255` (`0` `OpFDiv`s).
//! - Rational phase-sharing (`px_stride`, `py_stride` spec consts in `{0, 12, 16}`):
//!   when `16 * src_eff / dst` or `12 * src_eff / dst` is an exact integer (covers ALL standard
//!   video ratios: `1080p<->1440p/2160p/720p`, `720p<->1080p`, `1440p<->1080p`, `900p<->1080p`),
//!   2 or 4 output pixels share the exact same subpixel phase `(fcx, fcy)` and reuse every
//!   `@sqrt(d2)`, LUT lookup, `wsum`, and loop iteration (4x fewer XU + LUT ops!).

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

extern var smem_lut: [sh.polar_lut_entries]@Vector(2, f32) addrspace(.shared);
extern var smem_src: [sh.polar_smem_max_src]f32 addrspace(.shared);

inline fn loadNorm(comptime fmt: sh.SampleFormat, base: u64, idx: u32) f32 {
    return switch (fmt) {
        .u8 => @as(f32, @floatFromInt((bda.Ptr(u8){ .addr = base }).load(idx))) * (1.0 / 255.0),
        .u16 => @as(f32, @floatFromInt((bda.Ptr(u16){ .addr = base }).load(idx))) * (1.0 / 65535.0),
        .f16 => intr.unpackHalf((bda.Ptr(u16){ .addr = base }).load(idx)),
        .f32 => (bda.Ptr(f32){ .addr = base }).load(idx),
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

inline fn mix(a: f32, b: f32, t: f32) f32 {
    return a + (b - a) * t;
}

inline fn clampI32ToU32(v: i32, limit_m1: i32) u32 {
    const c: i32 = @min(@max(v, 0), limit_m1);
    return @bitCast(c);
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

inline fn accumAr(c: f32, w: f32, ar_x: *f32, ar_y: *f32, wwsum_x: *f32, wwsum_y: *f32) void {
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
    ar_x.* += ww_x * cc_x;
    ar_y.* += ww_y * cc_y;
    wwsum_x.* += ww_x;
    wwsum_y.* += ww_y;
}

inline fn finishPixel(
    color_sum: f32,
    inv_wsum: f32,
    ar_x: f32,
    ar_y: f32,
    wwsum_x: f32,
    wwsum_y: f32,
    use_ar: u32,
    linearize: u32,
    trc: u32,
    delin_scale: u32,
    sigmoid: u32,
) f32 {
    var color = inv_wsum * color_sum;
    if (use_ar != 0) {
        const wwv_x = 1.0 - (ar_x / wwsum_x);
        const wwv_y = ar_y / wwsum_y;
        var wcl = @min(@max(color, wwv_x), wwv_y);
        if (wwv_x > wwv_y) wcl = 0.5 * wwv_x + 0.5 * wwv_y;
        color = mix(color, wcl, pc.antiring);
    }
    return rsTail(color, linearize, trc, delin_scale, sigmoid);
}

fn PolarSmemKernel(comptime fmt: sh.SampleFormat) type {
    return struct {
        fn entry() callconv(.{ .spirv_kernel = .{ .x = sh.polar_sm_blk_x, .y = sh.polar_sm_blk_y, .z = 1 } }) void {
            const linearize = spirv.specConst(u32, 0, sh.SpecId.linearize);
            const trc = spirv.specConst(u32, 1, sh.SpecId.trc);
            const delin_scale = spirv.specConst(u32, 0, sh.SpecId.delin_scale);
            const sigmoid = spirv.specConst(u32, 0, sh.SpecId.sigmoid);
            const use_ar = spirv.specConst(u32, 0, sh.SpecId.use_ar);
            const bound_u = spirv.specConst(u32, 4, sh.SpecId.bound_or_n);
            const px_stride = spirv.specConst(u32, 0, sh.SpecId.px_stride);
            const py_stride = spirv.specConst(u32, 0, sh.SpecId.py_stride);

            const pair_x = (px_stride != 0);
            const pair_y = (py_stride != 0);
            const tx_cnt: u32 = if (px_stride == 12) 12 else 16;
            const ty_cnt: u32 = if (py_stride == 12) 12 else 16;
            const out_w: u32 = if (pair_x) px_stride * 2 else 16;
            const out_h: u32 = if (pair_y) py_stride * 2 else 16;

            const lx: u32 = spirv.local_invocation_id[0];
            const ly: u32 = spirv.local_invocation_id[1];
            const dw_u: u32 = @bitCast(pc.dw);
            const dh_u: u32 = @bitCast(pc.dh);
            const sstride_u: u32 = @bitCast(pc.sstride);
            const dstride_u: u32 = @bitCast(pc.dstride);
            const bound: i32 = @bitCast(bound_u);
            const sw_f: f32 = @floatFromInt(pc.sw);
            const sh_f: f32 = @floatFromInt(pc.sh);
            const sw_m1: i32 = pc.sw - 1;
            const sh_m1: i32 = pc.sh - 1;

            // 1. Cooperatively load 256-entry vec2<f32>(w0, w1-w0) LUT (1 LDG.64 per thread) + source tile.
            const tid: u32 = ly * 16 + lx;
            const lp = bda.Ptr(@Vector(2, f32)){ .addr = pc.lut };
            smem_lut[tid] = lp.load(tid);

            const wg_x0: u32 = spirv.workgroup_id[0] * out_w;
            const wg_y0: u32 = spirv.workgroup_id[1] * out_h + pc.y_off;
            const wg_x0_hi: u32 = @min(wg_x0 + tx_cnt - 1, dw_u - 1);
            const wg_y0_hi: u32 = @min(wg_y0 + ty_cnt - 1, dh_u - 1);
            const extra_sx: i32 = if (pair_x and (wg_x0 + px_stride < dw_u)) @as(i32, @bitCast(pc.delta_sx)) else 0;
            const extra_sy: i32 = if (pair_y and (wg_y0 + py_stride < dh_u)) @as(i32, @bitCast(pc.delta_sy)) else 0;

            const sx_min: i32 = @as(i32, @intFromFloat(@floor(mix(pc.nx0, pc.nx1, (@as(f32, @floatFromInt(wg_x0)) + 0.5) * pc.osx) * sw_f - 0.5))) + (1 - bound);
            const sx_max: i32 = @as(i32, @intFromFloat(@floor(mix(pc.nx0, pc.nx1, (@as(f32, @floatFromInt(wg_x0_hi)) + 0.5) * pc.osx) * sw_f - 0.5))) + bound + extra_sx;
            const sy_min: i32 = @as(i32, @intFromFloat(@floor(mix(pc.ny0, pc.ny1, (@as(f32, @floatFromInt(wg_y0)) + 0.5) * pc.osy) * sh_f - 0.5))) + (1 - bound);
            const sy_max: i32 = @as(i32, @intFromFloat(@floor(mix(pc.ny0, pc.ny1, (@as(f32, @floatFromInt(wg_y0_hi)) + 0.5) * pc.osy) * sh_f - 0.5))) + bound + extra_sy;

            const tile_w: u32 = @bitCast(sx_max - sx_min + 1);
            const tile_stride: u32 = tile_w | 1; // Odd stride eliminates smem_src bank conflicts across ly rows.
            const tile_h: u32 = @bitCast(sy_max - sy_min + 1);

            var ry: u32 = ly;
            while (ry < tile_h) : (ry += 16) {
                const sy: u32 = clampI32ToU32(sy_min + @as(i32, @bitCast(ry)), sh_m1);
                const srow: u32 = sy * sstride_u;
                const drow: u32 = ry * tile_stride;
                var rx: u32 = lx;
                while (rx < tile_w) : (rx += 16) {
                    const sx: u32 = clampI32ToU32(sx_min + @as(i32, @bitCast(rx)), sw_m1);
                    smem_src[drow + rx] = loadNorm(fmt, pc.src, srow + sx);
                }
            }
            intr.workgroupBarrier();

            // Densely pack active threads when tx_cnt == 12 so trailing warps exit at warp granularity.
            var ox: u32 = lx;
            var oy: u32 = ly;
            var in_tile: bool = true;
            if (px_stride == 12) {
                in_tile = tid < 12 * ty_cnt;
                oy = tid / 12;
                ox = tid - oy * 12;
            } else if (py_stride == 12) {
                in_tile = ly < 12;
            }

            const gx0: u32 = wg_x0 + ox;
            const gy0: u32 = wg_y0 + oy;
            if (in_tile and gx0 < dw_u and gy0 < dh_u) {
                const pair_xy = pair_x and pair_y;
                const gx1: u32 = gx0 + px_stride;
                const gy1: u32 = gy0 + py_stride;
                const valid_x1 = pair_x and (gx1 < dw_u);
                const valid_y1 = pair_y and (gy1 < dh_u);
                const dx_off: u32 = if (valid_x1) pc.delta_sx else 0;
                const dy_off: u32 = if (valid_y1) pc.delta_sy * tile_stride else 0;

                const posx = mix(pc.nx0, pc.nx1, (@as(f32, @floatFromInt(gx0)) + 0.5) * pc.osx);
                const posy = mix(pc.ny0, pc.ny1, (@as(f32, @floatFromInt(gy0)) + 0.5) * pc.osy);
                const px_exact = posx * sw_f - 0.5;
                const py_exact = posy * sh_f - 0.5;
                const fbase_x = @floor(px_exact);
                const fbase_y = @floor(py_exact);
                const fcx = px_exact - fbase_x;
                const fcy = py_exact - fbase_y;
                const loc_x: i32 = @as(i32, @intFromFloat(fbase_x)) - sx_min;
                const loc_y: i32 = @as(i32, @intFromFloat(fbase_y)) - sy_min;

                const row_ptr = bda.Ptr(@Vector(2, i32)){ .addr = pc.lut + (@as(u64, pc.lutw) << 2) };
                const pradius_sq = pc.pradius_sq;
                const inv_pradius_255 = pc.inv_pradius_255;
                const parradius_sq = pc.parradius_sq;

                var wsum: f32 = 0.0;
                var color00: f32 = 0.0;
                var color01: f32 = 0.0;
                var color10: f32 = 0.0;
                var color11: f32 = 0.0;

                var ar_x00: f32 = 0.0;
                var ar_y00: f32 = 0.0;
                var wwsum_x00: f32 = 0.0;
                var wwsum_y00: f32 = 0.0;

                var ar_x01: f32 = 0.0;
                var ar_y01: f32 = 0.0;
                var wwsum_x01: f32 = 0.0;
                var wwsum_y01: f32 = 0.0;

                var ar_x10: f32 = 0.0;
                var ar_y10: f32 = 0.0;
                var wwsum_x10: f32 = 0.0;
                var wwsum_y10: f32 = 0.0;

                var ar_x11: f32 = 0.0;
                var ar_y11: f32 = 0.0;
                var wwsum_x11: f32 = 0.0;
                var wwsum_y11: f32 = 0.0;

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
                    const sm_row: u32 = @as(u32, @bitCast(loc_y + yy)) * tile_stride;

                    var dx: f32 = @as(f32, @floatFromInt(x_lo)) - fcx;
                    var sx_off: u32 = sm_row + @as(u32, @bitCast(loc_x + x_lo));
                    var xx: i32 = x_lo;
                    while (xx <= x_hi) : ({
                        xx += 1;
                        dx += 1.0;
                        sx_off += 1;
                    }) {
                        const d2 = dx * dx + dy2;
                        if (d2 < pradius_sq) {
                            const fpos = @sqrt(d2) * inv_pradius_255;
                            const fbase = @floor(fpos);
                            const idx0: u32 = @intFromFloat(fbase);
                            const wv = smem_lut[idx0];
                            const w = @mulAdd(f32, wv[1], fpos - fbase, wv[0]);
                            wsum += w;

                            const c00 = smem_src[sx_off];
                            color00 += w * c00;
                            const c01 = if (pair_x) smem_src[sx_off + dx_off] else 0.0;
                            if (pair_x) color01 += w * c01;
                            const c10 = if (pair_y) smem_src[sx_off + dy_off] else 0.0;
                            if (pair_y) color10 += w * c10;
                            const c11 = if (pair_xy) smem_src[sx_off + dy_off + dx_off] else 0.0;
                            if (pair_xy) color11 += w * c11;

                            if (use_ar != 0) {
                                if (d2 <= parradius_sq) {
                                    accumAr(c00, w, &ar_x00, &ar_y00, &wwsum_x00, &wwsum_y00);
                                    if (pair_x) accumAr(c01, w, &ar_x01, &ar_y01, &wwsum_x01, &wwsum_y01);
                                    if (pair_y) accumAr(c10, w, &ar_x10, &ar_y10, &wwsum_x10, &wwsum_y10);
                                    if (pair_xy) accumAr(c11, w, &ar_x11, &ar_y11, &wwsum_x11, &wwsum_y11);
                                }
                            }
                        }
                    }
                }

                const inv_w = 1.0 / wsum;
                const out00 = finishPixel(color00, inv_w, ar_x00, ar_y00, wwsum_x00, wwsum_y00, use_ar, linearize, trc, delin_scale, sigmoid);
                storeNorm(fmt, pc.dst, gy0 * dstride_u + gx0, out00);
                if (valid_x1) {
                    const out01 = finishPixel(color01, inv_w, ar_x01, ar_y01, wwsum_x01, wwsum_y01, use_ar, linearize, trc, delin_scale, sigmoid);
                    storeNorm(fmt, pc.dst, gy0 * dstride_u + gx1, out01);
                }
                if (valid_y1) {
                    const out10 = finishPixel(color10, inv_w, ar_x10, ar_y10, wwsum_x10, wwsum_y10, use_ar, linearize, trc, delin_scale, sigmoid);
                    storeNorm(fmt, pc.dst, gy1 * dstride_u + gx0, out10);
                }
                if (valid_x1 and valid_y1) {
                    const out11 = finishPixel(color11, inv_w, ar_x11, ar_y11, wwsum_x11, wwsum_y11, use_ar, linearize, trc, delin_scale, sigmoid);
                    storeNorm(fmt, pc.dst, gy1 * dstride_u + gx1, out11);
                }
            }
        }
    };
}

comptime {
    for (std.meta.tags(sh.SampleFormat)) |fmt| {
        @export(&PolarSmemKernel(fmt).entry, .{ .name = sh.entryName(.polar_smem, fmt) });
    }
}
