//! Zig SPIR-V compute kernels for DebandPlacebo (libplacebo radial debanding + dithering).
//!
//! Exports 8 entry points from one SPIR-V module:
//! - `deband_plane_{u8,u16,f16,f32}`: single plane per dispatch.
//! - `deband_fused_{u8,u16,f16,f32}`: 2 or 3 same-dimension planes via `workgroup_id[2]`.
//!
//! Parity-critical details (libplacebo `pl_shader_deband` + `pl_shader_dither`):
//! - UNORM load multiplies by `1.0/255.0` or `1.0/65535.0` (NOT divide).
//! - UNORM store uses NVIDIA (n+4)-bit fixed-point RTZ + half-down rescale (32-bit exact).
//! - f16 store uses RTZ (`f32ToF16Rtz`), matching `r16f` render-target store.
//! - Trig uses GLSL.std.450 `Sin`/`Cos` (SFU on NVIDIA), dither pins GLSL.std.450 `Fma`.

const std = @import("std");
const spirv = std.spirv;
const gpu = @import("gpu");
const bda = gpu.bda;
const intr = gpu.intr;
const sh = @import("shared").deband;

pub const panic = std.debug.no_panic;

const common = @import("deband_common.zig");
const two_pi = common.two_pi;
const inv_u32 = common.inv_u32;
const pc = common.pc;
const loadNorm = common.loadNorm;
const storeNorm = common.storeNorm;
const storeQuadNorm = common.storeQuadNorm;
const pcg3d = common.pcg3d;
const iterBound = common.iterBound;

inline fn loadQuadNorm(comptime fmt: sh.SampleFormat, base: u64, stride: u32, y: u32, quad_x: u32) [4]f32 {
    const qidx = y * (stride >> 2) + quad_x;
    return switch (fmt) {
        .u8 => blk: {
            const p = (bda.Ptr(u32){ .addr = base }).load(qidx);
            break :blk .{
                @as(f32, @floatFromInt(p & 0xFF)) * (1.0 / 255.0),
                @as(f32, @floatFromInt((p >> 8) & 0xFF)) * (1.0 / 255.0),
                @as(f32, @floatFromInt((p >> 16) & 0xFF)) * (1.0 / 255.0),
                @as(f32, @floatFromInt(p >> 24)) * (1.0 / 255.0),
            };
        },
        .u16 => blk: {
            const p = (bda.Ptr(u64){ .addr = base }).load(qidx);
            break :blk .{
                @as(f32, @floatFromInt(@as(u32, @truncate(p & 0xFFFF)))) * (1.0 / 65535.0),
                @as(f32, @floatFromInt(@as(u32, @truncate((p >> 16) & 0xFFFF)))) * (1.0 / 65535.0),
                @as(f32, @floatFromInt(@as(u32, @truncate((p >> 32) & 0xFFFF)))) * (1.0 / 65535.0),
                @as(f32, @floatFromInt(@as(u32, @truncate(p >> 48)))) * (1.0 / 65535.0),
            };
        },
        .f16 => blk: {
            const p = (bda.Ptr(u64){ .addr = base }).load(qidx);
            break :blk .{
                intr.unpackHalf(@truncate(p)),
                intr.unpackHalf(@truncate(p >> 16)),
                intr.unpackHalf(@truncate(p >> 32)),
                intr.unpackHalf(@truncate(p >> 48)),
            };
        },
        .f32 => blk: {
            const v = (bda.Ptr(@Vector(4, f32)){ .addr = base }).load(qidx);
            break :blk .{ v[0], v[1], v[2], v[3] };
        },
    };
}

inline fn ditherBias(gx: u32, gy: u32, dmode: u32) f32 {
    if (dmode == 0 or dmode == 1) {
        const dlut = bda.Ptr(f32){ .addr = pc.dlut };
        return dlut.load(((gy & 63) << 6) | (gx & 63));
    } else if (dmode == 2) {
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
        return @as(f32, @floatFromInt(b)) * (1.0 / 256.0);
    } else {
        const ws = pcg3d(.{ gx, gy, 0 });
        return @as(f32, @floatFromInt(ws[0])) * inv_u32;
    }
}

inline fn ditherQuant8(res: f32, gx: u32, gy: u32, dmode: u32) u8 {
    const bias = ditherBias(gx, gy, dmode);
    const r = if (@abs(res) < 1e-5) @as(f32, 0.0) else res;
    // BIT-EXACT: pinned fma(255.0, r, bias).
    const q = @floor(intr.fma(255.0, r, bias));
    const qi: u32 = @intFromFloat(@min(@max(q, 0.0), 255.0));
    return @truncate(qi);
}

inline fn debandPair(
    comptime fmt: sh.SampleFormat,
    comptime dx_base: u32,
    row_base: common.PcgRowBase,
    src: u64,
    w: u32,
    h: u32,
    stride: u32,
    x0: u32,
    gy: u32,
    init0: f32,
    init1: f32,
    iters: u32,
    grain_on: u32,
    wg_interior: bool,
) [2]f32 {
    var res0 = init0;
    var res1 = init1;
    var state0: [3]u32 = undefined;
    var state1: [3]u32 = undefined;
    const threshold = pc.threshold;
    const thresh_div3 = pc.thresh_div3;
    const radius = pc.radius;

    if (iters == 1) {
        const px0_f = @as(f32, @floatFromInt(x0)) + 0.5;
        const px1_f = px0_f + 1.0;
        const py_f = @as(f32, @floatFromInt(gy)) + 0.5;
        if (wg_interior) {
            state0 = common.pcg3dFirst(row_base, dx_base);
            const dist0 = (@as(f32, @floatFromInt(state0[0])) * inv_u32) * radius;
            const th0 = (@as(f32, @floatFromInt(state0[1])) * inv_u32) * two_pi;
            const dx0 = dist0 * intr.cos(th0);
            const dy0 = dist0 * intr.sin(th0);
            const xp0: u32 = @intFromFloat(px0_f + dx0);
            const xn0: u32 = @intFromFloat(px0_f - dx0);
            const yp0: u32 = @as(u32, @intFromFloat(py_f + dy0)) * stride;
            const yn0: u32 = @as(u32, @intFromFloat(py_f - dy0)) * stride;

            const a0 = loadNorm(fmt, src, yp0 + xp0);
            const a1 = loadNorm(fmt, src, yp0 + xn0);
            const a2 = loadNorm(fmt, src, yn0 + xn0);
            const a3 = loadNorm(fmt, src, yn0 + xp0);

            state1 = common.pcg3dFirst(row_base, dx_base + 1);
            const dist1 = (@as(f32, @floatFromInt(state1[0])) * inv_u32) * radius;
            const th1 = (@as(f32, @floatFromInt(state1[1])) * inv_u32) * two_pi;
            const dx1 = dist1 * intr.cos(th1);
            const dy1 = dist1 * intr.sin(th1);
            const xp1: u32 = @intFromFloat(px1_f + dx1);
            const xn1: u32 = @intFromFloat(px1_f - dx1);
            const yp1: u32 = @as(u32, @intFromFloat(py_f + dy1)) * stride;
            const yn1: u32 = @as(u32, @intFromFloat(py_f - dy1)) * stride;

            const b0 = loadNorm(fmt, src, yp1 + xp1);
            const b1 = loadNorm(fmt, src, yp1 + xn1);
            const b2 = loadNorm(fmt, src, yn1 + xn1);
            const b3 = loadNorm(fmt, src, yn1 + xp1);

            var avg0: f32 = 0.0;
            avg0 += a0;
            avg0 += a1;
            avg0 += a2;
            avg0 += a3;
            avg0 *= 0.25;
            res0 = if (@abs(res0 - avg0) > threshold) res0 else avg0;

            var avg1: f32 = 0.0;
            avg1 += b0;
            avg1 += b1;
            avg1 += b2;
            avg1 += b3;
            avg1 *= 0.25;
            res1 = if (@abs(res1 - avg1) > threshold) res1 else avg1;
        } else {
            const max_x_f: f32 = @floatFromInt(w - 1);
            const max_y_f: f32 = @floatFromInt(h - 1);

            state0 = common.pcg3dFirst(row_base, dx_base);
            const dist0 = (@as(f32, @floatFromInt(state0[0])) * inv_u32) * radius;
            const th0 = (@as(f32, @floatFromInt(state0[1])) * inv_u32) * two_pi;
            const dx0 = dist0 * intr.cos(th0);
            const dy0 = dist0 * intr.sin(th0);
            const xp0: u32 = @intFromFloat(@min(@max(@floor(px0_f + dx0), 0.0), max_x_f));
            const xn0: u32 = @intFromFloat(@min(@max(@floor(px0_f - dx0), 0.0), max_x_f));
            const yp0: u32 = @as(u32, @intFromFloat(@min(@max(@floor(py_f + dy0), 0.0), max_y_f))) * stride;
            const yn0: u32 = @as(u32, @intFromFloat(@min(@max(@floor(py_f - dy0), 0.0), max_y_f))) * stride;

            const a0 = loadNorm(fmt, src, yp0 + xp0);
            const a1 = loadNorm(fmt, src, yp0 + xn0);
            const a2 = loadNorm(fmt, src, yn0 + xn0);
            const a3 = loadNorm(fmt, src, yn0 + xp0);

            state1 = common.pcg3dFirst(row_base, dx_base + 1);
            const dist1 = (@as(f32, @floatFromInt(state1[0])) * inv_u32) * radius;
            const th1 = (@as(f32, @floatFromInt(state1[1])) * inv_u32) * two_pi;
            const dx1 = dist1 * intr.cos(th1);
            const dy1 = dist1 * intr.sin(th1);
            const xp1: u32 = @intFromFloat(@min(@max(@floor(px1_f + dx1), 0.0), max_x_f));
            const xn1: u32 = @intFromFloat(@min(@max(@floor(px1_f - dx1), 0.0), max_x_f));
            const yp1: u32 = @as(u32, @intFromFloat(@min(@max(@floor(py_f + dy1), 0.0), max_y_f))) * stride;
            const yn1: u32 = @as(u32, @intFromFloat(@min(@max(@floor(py_f - dy1), 0.0), max_y_f))) * stride;

            const b0 = loadNorm(fmt, src, yp1 + xp1);
            const b1 = loadNorm(fmt, src, yp1 + xn1);
            const b2 = loadNorm(fmt, src, yn1 + xn1);
            const b3 = loadNorm(fmt, src, yn1 + xp1);

            var avg0: f32 = 0.0;
            avg0 += a0;
            avg0 += a1;
            avg0 += a2;
            avg0 += a3;
            avg0 *= 0.25;
            res0 = if (@abs(res0 - avg0) > threshold) res0 else avg0;

            var avg1: f32 = 0.0;
            avg1 += b0;
            avg1 += b1;
            avg1 += b2;
            avg1 += b3;
            avg1 *= 0.25;
            res1 = if (@abs(res1 - avg1) > threshold) res1 else avg1;
        }
    } else if (iters > 0) {
        const px0_f = @as(f32, @floatFromInt(x0)) + 0.5;
        const px1_f = px0_f + 1.0;
        const py_f = @as(f32, @floatFromInt(gy)) + 0.5;
        if (wg_interior) {
            var i: u32 = 1;
            while (i <= iters) : (i += 1) {
                const fi: f32 = @floatFromInt(i);
                const rad_i = fi * radius;
                const bound = iterBound(threshold, thresh_div3, i, fi);

                state0 = if (i == 1) common.pcg3dFirst(row_base, dx_base) else pcg3d(state0);
                const dist0 = (@as(f32, @floatFromInt(state0[0])) * inv_u32) * rad_i;
                const th0 = (@as(f32, @floatFromInt(state0[1])) * inv_u32) * two_pi;
                const dx0 = dist0 * intr.cos(th0);
                const dy0 = dist0 * intr.sin(th0);
                const xp0: u32 = @intFromFloat(px0_f + dx0);
                const xn0: u32 = @intFromFloat(px0_f - dx0);
                const yp0: u32 = @as(u32, @intFromFloat(py_f + dy0)) * stride;
                const yn0: u32 = @as(u32, @intFromFloat(py_f - dy0)) * stride;

                const a0 = loadNorm(fmt, src, yp0 + xp0);
                const a1 = loadNorm(fmt, src, yp0 + xn0);
                const a2 = loadNorm(fmt, src, yn0 + xn0);
                const a3 = loadNorm(fmt, src, yn0 + xp0);

                state1 = if (i == 1) common.pcg3dFirst(row_base, dx_base + 1) else pcg3d(state1);
                const dist1 = (@as(f32, @floatFromInt(state1[0])) * inv_u32) * rad_i;
                const th1 = (@as(f32, @floatFromInt(state1[1])) * inv_u32) * two_pi;
                const dx1 = dist1 * intr.cos(th1);
                const dy1 = dist1 * intr.sin(th1);
                const xp1: u32 = @intFromFloat(px1_f + dx1);
                const xn1: u32 = @intFromFloat(px1_f - dx1);
                const yp1: u32 = @as(u32, @intFromFloat(py_f + dy1)) * stride;
                const yn1: u32 = @as(u32, @intFromFloat(py_f - dy1)) * stride;

                const b0 = loadNorm(fmt, src, yp1 + xp1);
                const b1 = loadNorm(fmt, src, yp1 + xn1);
                const b2 = loadNorm(fmt, src, yn1 + xn1);
                const b3 = loadNorm(fmt, src, yn1 + xp1);

                var avg0: f32 = 0.0;
                avg0 += a0;
                avg0 += a1;
                avg0 += a2;
                avg0 += a3;
                avg0 *= 0.25;
                res0 = if (@abs(res0 - avg0) > bound) res0 else avg0;

                var avg1: f32 = 0.0;
                avg1 += b0;
                avg1 += b1;
                avg1 += b2;
                avg1 += b3;
                avg1 *= 0.25;
                res1 = if (@abs(res1 - avg1) > bound) res1 else avg1;
            }
        } else {
            const max_x_f: f32 = @floatFromInt(w - 1);
            const max_y_f: f32 = @floatFromInt(h - 1);
            var i: u32 = 1;
            while (i <= iters) : (i += 1) {
                const fi: f32 = @floatFromInt(i);
                const rad_i = fi * radius;
                const bound = iterBound(threshold, thresh_div3, i, fi);

                state0 = if (i == 1) common.pcg3dFirst(row_base, dx_base) else pcg3d(state0);
                const dist0 = (@as(f32, @floatFromInt(state0[0])) * inv_u32) * rad_i;
                const th0 = (@as(f32, @floatFromInt(state0[1])) * inv_u32) * two_pi;
                const dx0 = dist0 * intr.cos(th0);
                const dy0 = dist0 * intr.sin(th0);
                const xp0: u32 = @intFromFloat(@min(@max(@floor(px0_f + dx0), 0.0), max_x_f));
                const xn0: u32 = @intFromFloat(@min(@max(@floor(px0_f - dx0), 0.0), max_x_f));
                const yp0: u32 = @as(u32, @intFromFloat(@min(@max(@floor(py_f + dy0), 0.0), max_y_f))) * stride;
                const yn0: u32 = @as(u32, @intFromFloat(@min(@max(@floor(py_f - dy0), 0.0), max_y_f))) * stride;

                const a0 = loadNorm(fmt, src, yp0 + xp0);
                const a1 = loadNorm(fmt, src, yp0 + xn0);
                const a2 = loadNorm(fmt, src, yn0 + xn0);
                const a3 = loadNorm(fmt, src, yn0 + xp0);

                state1 = if (i == 1) common.pcg3dFirst(row_base, dx_base + 1) else pcg3d(state1);
                const dist1 = (@as(f32, @floatFromInt(state1[0])) * inv_u32) * rad_i;
                const th1 = (@as(f32, @floatFromInt(state1[1])) * inv_u32) * two_pi;
                const dx1 = dist1 * intr.cos(th1);
                const dy1 = dist1 * intr.sin(th1);
                const xp1: u32 = @intFromFloat(@min(@max(@floor(px1_f + dx1), 0.0), max_x_f));
                const xn1: u32 = @intFromFloat(@min(@max(@floor(px1_f - dx1), 0.0), max_x_f));
                const yp1: u32 = @as(u32, @intFromFloat(@min(@max(@floor(py_f + dy1), 0.0), max_y_f))) * stride;
                const yn1: u32 = @as(u32, @intFromFloat(@min(@max(@floor(py_f - dy1), 0.0), max_y_f))) * stride;

                const b0 = loadNorm(fmt, src, yp1 + xp1);
                const b1 = loadNorm(fmt, src, yp1 + xn1);
                const b2 = loadNorm(fmt, src, yn1 + xn1);
                const b3 = loadNorm(fmt, src, yn1 + xp1);

                var avg0: f32 = 0.0;
                avg0 += a0;
                avg0 += a1;
                avg0 += a2;
                avg0 += a3;
                avg0 *= 0.25;
                res0 = if (@abs(res0 - avg0) > bound) res0 else avg0;

                var avg1: f32 = 0.0;
                avg1 += b0;
                avg1 += b1;
                avg1 += b2;
                avg1 += b3;
                avg1 *= 0.25;
                res1 = if (@abs(res1 - avg1) > bound) res1 else avg1;
            }
        }
    }

    if (grain_on != 0) {
        state0 = if (iters == 0) common.pcg3dFirst(row_base, dx_base) else pcg3d(state0);
        const g0 = @as(f32, @floatFromInt(state0[0])) * inv_u32;
        res0 += @min(@abs(res0), pc.grain) * (g0 - 0.5);

        state1 = if (iters == 0) common.pcg3dFirst(row_base, dx_base + 1) else pcg3d(state1);
        const g1 = @as(f32, @floatFromInt(state1[0])) * inv_u32;
        res1 += @min(@abs(res1), pc.grain) * (g1 - 0.5);
    }
    return .{ res0, res1 };
}

inline fn debandSingle(
    comptime fmt: sh.SampleFormat,
    src: u64,
    w: u32,
    h: u32,
    stride: u32,
    gx: u32,
    gy: u32,
    zseed: u32,
    iters: u32,
    grain_on: u32,
) f32 {
    var state = [3]u32{ gx, gy, zseed };
    var res = loadNorm(fmt, src, gy * stride + gx);
    if (iters > 0) {
        const px_f = @as(f32, @floatFromInt(gx)) + 0.5;
        const py_f = @as(f32, @floatFromInt(gy)) + 0.5;
        const max_x_f: f32 = @floatFromInt(w - 1);
        const max_y_f: f32 = @floatFromInt(h - 1);
        const threshold = pc.threshold;
        const thresh_div3 = pc.thresh_div3;
        const radius = pc.radius;
        var i: u32 = 1;
        while (i <= iters) : (i += 1) {
            state = pcg3d(state);
            const fi: f32 = @floatFromInt(i);
            const dist = (@as(f32, @floatFromInt(state[0])) * inv_u32) * (fi * radius);
            const th = (@as(f32, @floatFromInt(state[1])) * inv_u32) * two_pi;
            const dx = dist * intr.cos(th);
            const dy = dist * intr.sin(th);
            const xp: u32 = @intFromFloat(@min(@max(@floor(px_f + dx), 0.0), max_x_f));
            const xn: u32 = @intFromFloat(@min(@max(@floor(px_f - dx), 0.0), max_x_f));
            const yp: u32 = @as(u32, @intFromFloat(@min(@max(@floor(py_f + dy), 0.0), max_y_f))) * stride;
            const yn: u32 = @as(u32, @intFromFloat(@min(@max(@floor(py_f - dy), 0.0), max_y_f))) * stride;

            var avg: f32 = 0.0;
            avg += loadNorm(fmt, src, yp + xp);
            avg += loadNorm(fmt, src, yp + xn);
            avg += loadNorm(fmt, src, yn + xn);
            avg += loadNorm(fmt, src, yn + xp);
            avg *= 0.25;

            res = if (@abs(res - avg) > iterBound(threshold, thresh_div3, i, fi)) res else avg;
        }
    }
    if (grain_on != 0) {
        state = pcg3d(state);
        const g0 = @as(f32, @floatFromInt(state[0])) * inv_u32;
        res += @min(@abs(res), pc.grain) * (g0 - 0.5);
    }
    return res;
}

inline fn dbBodyDispatch(
    comptime fmt: sh.SampleFormat,
    src: u64,
    dst: u64,
    zseed: u32,
    apply_dither: bool,
) void {
    const iters = spirv.specConst(u32, 1, sh.SpecId.iterations);
    const grain_on = spirv.specConst(u32, 1, sh.SpecId.grain_on);
    const dither_on = spirv.specConst(u32, 0, sh.SpecId.dither_on);
    const dmode = spirv.specConst(u32, 0, sh.SpecId.dmode);

    const quad_x = spirv.global_invocation_id[0];
    const gy = spirv.global_invocation_id[1];
    const w = pc.width;
    const h = pc.height;
    const stride = pc.stride;
    const x0 = quad_x << 2;
    if (x0 >= w or gy >= h) return;

    const wg_x0 = spirv.workgroup_id[0] * sh.tile_x;
    const wg_y0 = spirv.workgroup_id[1] * sh.blk_y;
    const margin = @as(f32, @floatFromInt(iters)) * pc.radius + 2.0;
    const wg_interior = (@as(f32, @floatFromInt(wg_x0)) >= margin) and
        (@as(f32, @floatFromInt(wg_x0 + sh.tile_x)) + margin <= @as(f32, @floatFromInt(w))) and
        (@as(f32, @floatFromInt(wg_y0)) >= margin) and
        (@as(f32, @floatFromInt(wg_y0 + sh.blk_y)) + margin <= @as(f32, @floatFromInt(h)));

    if ((x0 + 4 <= w) and ((stride & 3) == 0)) {
        const init = loadQuadNorm(fmt, src, stride, gy, quad_x);
        const row_base = common.pcg3dRowBase(x0, gy, zseed);
        const p01 = debandPair(fmt, 0, row_base, src, w, h, stride, x0, gy, init[0], init[1], iters, grain_on, wg_interior);
        const p23 = debandPair(fmt, 2, row_base, src, w, h, stride, x0 + 2, gy, init[2], init[3], iters, grain_on, wg_interior);

        if (comptime fmt == .u8) {
            if (dither_on != 0 and apply_dither) {
                var q0: u32 = undefined;
                var q1: u32 = undefined;
                var q2: u32 = undefined;
                var q3: u32 = undefined;
                if (dmode == 0 or dmode == 1) {
                    const dlut_v4 = bda.Ptr(@Vector(4, f32)){ .addr = pc.dlut };
                    const bv = dlut_v4.load((((gy & 63) << 6) | (x0 & 63)) >> 2);
                    const r0 = if (@abs(p01[0]) < 1e-5) @as(f32, 0.0) else p01[0];
                    const r1 = if (@abs(p01[1]) < 1e-5) @as(f32, 0.0) else p01[1];
                    const r2 = if (@abs(p23[0]) < 1e-5) @as(f32, 0.0) else p23[0];
                    const r3 = if (@abs(p23[1]) < 1e-5) @as(f32, 0.0) else p23[1];
                    q0 = @intFromFloat(@min(@max(@floor(intr.fma(255.0, r0, bv[0])), 0.0), 255.0));
                    q1 = @intFromFloat(@min(@max(@floor(intr.fma(255.0, r1, bv[1])), 0.0), 255.0));
                    q2 = @intFromFloat(@min(@max(@floor(intr.fma(255.0, r2, bv[2])), 0.0), 255.0));
                    q3 = @intFromFloat(@min(@max(@floor(intr.fma(255.0, r3, bv[3])), 0.0), 255.0));
                } else {
                    q0 = ditherQuant8(p01[0], x0 + 0, gy, dmode);
                    q1 = ditherQuant8(p01[1], x0 + 1, gy, dmode);
                    q2 = ditherQuant8(p23[0], x0 + 2, gy, dmode);
                    q3 = ditherQuant8(p23[1], x0 + 3, gy, dmode);
                }
                (bda.Ptr(u32){ .addr = dst }).store(gy * (stride >> 2) + quad_x, q0 | (q1 << 8) | (q2 << 16) | (q3 << 24));
                return;
            }
        }
        storeQuadNorm(fmt, dst, stride, gy, quad_x, p01[0], p01[1], p23[0], p23[1]);
    } else {
        var c: u32 = 0;
        while (c < 4) : (c += 1) {
            const x = x0 + c;
            if (x < w) {
                const res = debandSingle(fmt, src, w, h, stride, x, gy, zseed, iters, grain_on);
                if (comptime fmt == .u8) {
                    if (dither_on != 0 and apply_dither) {
                        (bda.Ptr(u8){ .addr = dst }).store(gy * stride + x, ditherQuant8(res, x, gy, dmode));
                    } else {
                        storeNorm(fmt, dst, gy * stride + x, res);
                    }
                } else {
                    storeNorm(fmt, dst, gy * stride + x, res);
                }
            }
        }
    }
}

fn PlaneKernel(comptime fmt: sh.SampleFormat) type {
    return struct {
        fn entry() callconv(.{ .spirv_kernel = .{ .x = sh.blk_x, .y = sh.blk_y, .z = 1 } }) void {
            dbBodyDispatch(fmt, pc.src0, pc.dst0, pc.zbase, pc.dither_z0 != 0);
        }
    };
}

fn FusedKernel(comptime fmt: sh.SampleFormat) type {
    return struct {
        fn entry() callconv(.{ .spirv_kernel = .{ .x = sh.blk_x, .y = sh.blk_y, .z = 1 } }) void {
            const lz = spirv.workgroup_id[2];
            const src = if (lz == 0) pc.src0 else if (lz == 1) pc.src1 else pc.src2;
            const dst = if (lz == 0) pc.dst0 else if (lz == 1) pc.dst1 else pc.dst2;
            const z = lz + pc.z_off;
            const zseed = (pc.zbase + z) & 0xFF;
            dbBodyDispatch(fmt, src, dst, zseed, (z == 0) and (pc.dither_z0 != 0));
        }
    };
}

comptime {
    for (std.meta.tags(sh.SampleFormat)) |fmt| {
        @export(&PlaneKernel(fmt).entry, .{ .name = sh.entryName(.plane, fmt) });
        @export(&FusedKernel(fmt).entry, .{ .name = sh.entryName(.fused, fmt) });
    }
}
