//! Shared implementation for `deband_lds.zig` (`f32`, 16 KiB LDS) and `deband_lds_u16.zig`
//! (`u16`/`f16`, 8 KiB LDS). No exports: each wrapper module declares its own `tile` array so
//! `VK_LAYER_KHRONOS_validation` never sums `f32` + `u16` shared memory into one module.
//!
//! Each `8x32`-thread workgroup (`32x32` output pixels, 4 per thread) cooperatively stages an
//! exact power-of-two `64x64` (`lds_halo = 16`) edge-clamped tile using a wave32-uniform 2D fill:
//! - `(fx, fy) = (tid & 31, tid >> 5)`: `fy` is uniform across all 32 lanes of a wave, so every
//!   row offset `gy * stride` executes on the scalar ALU (`s_mul_i32`), with zero `/66` or `*66`.
//! - Interior tiles (`ox >= 0`, `oy >= 0`, in-bounds, even stride) issue 8 batched 2-pixel loads
//!   (`u32` for `u16`/`f16`, `u64` for `f32`) per thread before writing LDS.
//! - Phase 2 indexes `tile[(ly << 6) | lx]` (1 shift+or, zero integer multiplies).

const std = @import("std");
const spirv = std.spirv;
const gpu = @import("gpu");
const bda = gpu.bda;
const intr = gpu.intr;
const sh = @import("shared").deband;
const common = @import("deband_common.zig");

const pc = common.pc;
const inv_u32 = common.inv_u32;
const two_pi = common.two_pi;
const halo_i: i32 = @intCast(sh.lds_halo);

pub fn MakeLds(comptime TileT: type, comptime tile: *addrspace(.shared) [sh.lds_floats]TileT) type {
    return struct {
        inline fn fillTile(comptime fmt: sh.SampleFormat, src: u64, w: u32, h: u32, stride: u32, ox: i32, oy: i32, tid: u32) void {
            const fx: u32 = tid & 31;
            const fy: u32 = tid >> 5;
            const interior: bool = (ox >= 0) and (oy >= 0) and
                (@as(u32, @bitCast(ox)) + sh.lds_w <= w) and
                (@as(u32, @bitCast(oy)) + sh.lds_h <= h) and
                ((stride & 1) == 0);

            if (interior) {
                const half_stride: u32 = stride >> 1;
                const row_step: u32 = half_stride << 3;
                const ox_pair: u32 = @as(u32, @bitCast(ox)) >> 1;
                const oy_u: u32 = @bitCast(oy);
                const base_off: u32 = (oy_u + fy) * half_stride + (ox_pair + fx);
                const base_lds: u32 = (fy << 6) | (fx << 1);

                if (comptime TileT == u16) {
                    const p = bda.Ptr(u32){ .addr = src };
                    const v0 = p.load(base_off + 0 * row_step);
                    const v1 = p.load(base_off + 1 * row_step);
                    const v2 = p.load(base_off + 2 * row_step);
                    const v3 = p.load(base_off + 3 * row_step);
                    const v4 = p.load(base_off + 4 * row_step);
                    const v5 = p.load(base_off + 5 * row_step);
                    const v6 = p.load(base_off + 6 * row_step);
                    const v7 = p.load(base_off + 7 * row_step);
                    const vals = [8]u32{ v0, v1, v2, v3, v4, v5, v6, v7 };
                    inline for (0..8) |r| {
                        const dst_idx: u32 = base_lds + @as(u32, r) * 512;
                        tile.*[dst_idx] = @truncate(vals[r]);
                        tile.*[dst_idx + 1] = @truncate(vals[r] >> 16);
                    }
                } else {
                    const p = bda.Ptr(u64){ .addr = src };
                    const v0 = p.load(base_off + 0 * row_step);
                    const v1 = p.load(base_off + 1 * row_step);
                    const v2 = p.load(base_off + 2 * row_step);
                    const v3 = p.load(base_off + 3 * row_step);
                    const v4 = p.load(base_off + 4 * row_step);
                    const v5 = p.load(base_off + 5 * row_step);
                    const v6 = p.load(base_off + 6 * row_step);
                    const v7 = p.load(base_off + 7 * row_step);
                    const vals = [8]u64{ v0, v1, v2, v3, v4, v5, v6, v7 };
                    inline for (0..8) |r| {
                        const dst_idx: u32 = base_lds + @as(u32, r) * 512;
                        tile.*[dst_idx] = @bitCast(@as(u32, @truncate(vals[r])));
                        tile.*[dst_idx + 1] = @bitCast(@as(u32, @truncate(vals[r] >> 32)));
                    }
                }
            } else {
                const max_x: i32 = @bitCast(w - 1);
                const max_y: i32 = @bitCast(h - 1);
                const gx0: u32 = @bitCast(@min(@max(ox + @as(i32, @bitCast(fx)), 0), max_x));
                const gx1: u32 = @bitCast(@min(@max(ox + @as(i32, @bitCast(fx + 32)), 0), max_x));
                const p = bda.Ptr(TileT){ .addr = src };

                var a_vals: [8]TileT = undefined;
                var b_vals: [8]TileT = undefined;
                inline for (0..8) |r| {
                    const gy_u: u32 = @bitCast(@min(@max(oy + @as(i32, @bitCast(fy + @as(u32, r) * 8)), 0), max_y));
                    const row_off: u32 = gy_u * stride;
                    a_vals[r] = p.load(row_off + gx0);
                    b_vals[r] = p.load(row_off + gx1);
                }
                inline for (0..8) |r| {
                    const row_base: u32 = (fy + @as(u32, r) * 8) << 6;
                    tile.*[row_base | fx] = a_vals[r];
                    tile.*[row_base | (fx + 32)] = b_vals[r];
                }
            }
            _ = fmt;
        }

        inline fn decodeCell(comptime fmt: sh.SampleFormat, raw: TileT) f32 {
            return switch (fmt) {
                .u16 => @as(f32, @floatFromInt(raw)) * (1.0 / 65535.0),
                .f16 => intr.unpackHalf(raw),
                .f32 => raw,
                .u8 => unreachable,
            };
        }

        inline fn floorI(x: f32) i32 {
            return @intFromFloat(@floor(x));
        }

        inline fn debandPx(
            comptime fmt: sh.SampleFormat,
            comptime dx_lane: u32,
            row_base: common.PcgRowBase,
            gx: u32,
            gy: u32,
            center_idx: u32,
            ox: i32,
            oy: i32,
            iters: u32,
            grain_on: u32,
        ) f32 {
            var res = decodeCell(fmt, tile.*[center_idx]);
            var state: [3]u32 = undefined;
            if (iters == 1) {
                const px_f = @as(f32, @floatFromInt(gx)) + 0.5;
                const py_f = @as(f32, @floatFromInt(gy)) + 0.5;
                state = common.pcg3dFirst(row_base, dx_lane);
                const dist = (@as(f32, @floatFromInt(state[0])) * inv_u32) * pc.radius;
                const th = (@as(f32, @floatFromInt(state[1])) * inv_u32) * two_pi;
                const dx = dist * intr.cos(th);
                const dy = dist * intr.sin(th);
                const lxp: u32 = @as(u32, @bitCast(floorI(px_f + dx) - ox)) & (sh.lds_w - 1);
                const lxn: u32 = @as(u32, @bitCast(floorI(px_f - dx) - ox)) & (sh.lds_w - 1);
                const ryp: u32 = (@as(u32, @bitCast(floorI(py_f + dy) - oy)) & (sh.lds_h - 1)) << 6;
                const ryn: u32 = (@as(u32, @bitCast(floorI(py_f - dy) - oy)) & (sh.lds_h - 1)) << 6;

                var avg: f32 = 0.0;
                avg += decodeCell(fmt, tile.*[ryp | lxp]);
                avg += decodeCell(fmt, tile.*[ryp | lxn]);
                avg += decodeCell(fmt, tile.*[ryn | lxn]);
                avg += decodeCell(fmt, tile.*[ryn | lxp]);
                avg *= 0.25;

                res = if (@abs(res - avg) > pc.threshold) res else avg;
            } else if (iters > 0) {
                const px_f = @as(f32, @floatFromInt(gx)) + 0.5;
                const py_f = @as(f32, @floatFromInt(gy)) + 0.5;
                const threshold = pc.threshold;
                const thresh_div3 = pc.thresh_div3;
                const radius = pc.radius;
                var i: u32 = 1;
                while (i <= iters) : (i += 1) {
                    state = if (i == 1) common.pcg3dFirst(row_base, dx_lane) else common.pcg3d(state);
                    const fi: f32 = @floatFromInt(i);
                    const dist = (@as(f32, @floatFromInt(state[0])) * inv_u32) * (fi * radius);
                    const th = (@as(f32, @floatFromInt(state[1])) * inv_u32) * two_pi;
                    const dx = dist * intr.cos(th);
                    const dy = dist * intr.sin(th);
                    const lxp: u32 = @as(u32, @bitCast(floorI(px_f + dx) - ox)) & (sh.lds_w - 1);
                    const lxn: u32 = @as(u32, @bitCast(floorI(px_f - dx) - ox)) & (sh.lds_w - 1);
                    const ryp: u32 = (@as(u32, @bitCast(floorI(py_f + dy) - oy)) & (sh.lds_h - 1)) << 6;
                    const ryn: u32 = (@as(u32, @bitCast(floorI(py_f - dy) - oy)) & (sh.lds_h - 1)) << 6;

                    var avg: f32 = 0.0;
                    avg += decodeCell(fmt, tile.*[ryp | lxp]);
                    avg += decodeCell(fmt, tile.*[ryp | lxn]);
                    avg += decodeCell(fmt, tile.*[ryn | lxn]);
                    avg += decodeCell(fmt, tile.*[ryn | lxp]);
                    avg *= 0.25;

                    res = if (@abs(res - avg) > common.iterBound(threshold, thresh_div3, i, fi)) res else avg;
                }
            }
            if (grain_on != 0) {
                state = if (iters == 0) common.pcg3dFirst(row_base, dx_lane) else common.pcg3d(state);
                const g0 = @as(f32, @floatFromInt(state[0])) * inv_u32;
                res += @min(@abs(res), pc.grain) * (g0 - 0.5);
            }
            return res;
        }

        pub inline fn body(comptime fmt: sh.SampleFormat, src: u64, dst: u64, zseed: u32) void {
            const iters = spirv.specConst(u32, 1, sh.SpecId.iterations);
            const grain_on = spirv.specConst(u32, 1, sh.SpecId.grain_on);

            const w = pc.width;
            const h = pc.height;
            const stride = pc.stride;
            const lx = spirv.local_invocation_id[0];
            const ly = spirv.local_invocation_id[1];
            const tid = ly * sh.lds_blk_x + lx;
            const x0 = spirv.workgroup_id[0] * sh.lds_tile_w;
            const y0 = spirv.workgroup_id[1] * sh.lds_tile_h;
            const ox = @as(i32, @bitCast(x0)) - halo_i;
            const oy = @as(i32, @bitCast(y0)) - halo_i;

            fillTile(fmt, src, w, h, stride, ox, oy, tid);
            intr.workgroupBarrier();

            const gy = y0 + ly;
            const gx0 = x0 + lx * sh.cols;
            if (gy >= h or gx0 >= w) return;
            const row_base = common.pcg3dRowBase(gx0, gy, zseed);
            const c_base: u32 = ((ly + sh.lds_halo) << 6) | (lx * sh.cols + sh.lds_halo);
            const r0 = debandPx(fmt, 0, row_base, gx0 + 0, gy, c_base + 0, ox, oy, iters, grain_on);
            const r1 = debandPx(fmt, 1, row_base, gx0 + 1, gy, c_base + 1, ox, oy, iters, grain_on);
            const r2 = debandPx(fmt, 2, row_base, gx0 + 2, gy, c_base + 2, ox, oy, iters, grain_on);
            const r3 = debandPx(fmt, 3, row_base, gx0 + 3, gy, c_base + 3, ox, oy, iters, grain_on);

            if ((gx0 + 4 <= w) and ((stride & 3) == 0)) {
                common.storeQuadNorm(fmt, dst, stride, gy, gx0 >> 2, r0, r1, r2, r3);
            } else {
                const row = gy * stride;
                common.storeNorm(fmt, dst, row + gx0, r0);
                if (gx0 + 1 < w) common.storeNorm(fmt, dst, row + gx0 + 1, r1);
                if (gx0 + 2 < w) common.storeNorm(fmt, dst, row + gx0 + 2, r2);
                if (gx0 + 3 < w) common.storeNorm(fmt, dst, row + gx0 + 3, r3);
            }
        }

        pub fn PlaneKernel(comptime fmt: sh.SampleFormat) type {
            return struct {
                pub fn entry() callconv(.{ .spirv_kernel = .{ .x = sh.lds_blk_x, .y = sh.lds_blk_y, .z = 1 } }) void {
                    body(fmt, pc.src0, pc.dst0, pc.zbase);
                }
            };
        }

        pub fn FusedKernel(comptime fmt: sh.SampleFormat) type {
            return struct {
                pub fn entry() callconv(.{ .spirv_kernel = .{ .x = sh.lds_blk_x, .y = sh.lds_blk_y, .z = 1 } }) void {
                    const lz = spirv.workgroup_id[2];
                    const src = if (lz == 0) pc.src0 else if (lz == 1) pc.src1 else pc.src2;
                    const dst = if (lz == 0) pc.dst0 else if (lz == 1) pc.dst1 else pc.dst2;
                    const zseed = (pc.zbase + lz + pc.z_off) & 0xFF;
                    body(fmt, src, dst, zseed);
                }
            };
        }
    };
}
