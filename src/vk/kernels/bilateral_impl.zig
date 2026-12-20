//! Shared implementation of Bilateral Zig SPIR-V compute kernels.
//!
//! Imported by per-tier entry modules (`bilateral_{sm8k,sm16k,sm24k,sm32k,sm48k,global}.zig`)
//! so each `VkShaderModule` declares only its own Workgroup shared-memory array (satisfying
//! Vulkan `VUID-RuntimeSpirv-Workgroup-06530` cleanly on every device).
//!
//! Optimizations:
//! - `16x16` (256-thread) workgroups double warp occupancy on `sm16k`–`sm48k` and hit 100% max
//!   hardware occupancy (48 warps/SM) on `sm8k`, with half the live accumulator registers (`~24`).
//! - Strided `COLS=2` (`x0 = lx, x1 = lx + 16`) delivers coalesced stores and 0 bank conflicts
//!   whenever `smem_w % 32 == 16`.
//! - Precomputed L1-cached `SmTap` / `GlobalTap` tables encode the σ-scaled multi-ring
//!   importance-weighted circular disk (`+1.0/+2.0/+3.0` folded into `sp_term` for zero extra ALU).
//! - Raw `u8`/`u16` scaling folds `1/peak^2` into `sigma_color_scaled` on the host, eliminating
//!   per-sample normalization on every load and denormalization on every store.

const std = @import("std");
const spirv = std.spirv;
const gpu = @import("gpu");
const bda = gpu.bda;
const intr = gpu.intr;
const sh = @import("shared").bilateral;

const pc = @extern(*addrspace(.push_constant) const sh.Push, .{
    .name = "pc",
});

inline fn loadRaw(comptime fmt: sh.SampleFormat, base: u64, idx: u32) f32 {
    return switch (fmt) {
        .u8 => @floatFromInt((bda.Ptr(u8){ .addr = base }).load(idx)),
        .u16 => @floatFromInt((bda.Ptr(u16){ .addr = base }).load(idx)),
        .f16 => intr.unpackHalf((bda.Ptr(u16){ .addr = base }).load(idx)),
        .f32 => (bda.Ptr(f32){ .addr = base }).load(idx),
    };
}

inline fn storeRaw(comptime fmt: sh.SampleFormat, base: u64, idx: u32, val: f32) void {
    switch (fmt) {
        .u8 => {
            const clamped = @min(@max(val, 0.0), 255.0);
            const q: u32 = @intFromFloat(intr.roundHalfUpNonNeg(clamped));
            (bda.Ptr(u8){ .addr = base }).store(idx, @truncate(q));
        },
        .u16 => {
            const clamped = @min(@max(val, 0.0), 65535.0);
            const q: u32 = @intFromFloat(intr.roundHalfUpNonNeg(clamped));
            (bda.Ptr(u16){ .addr = base }).store(idx, @truncate(q));
        },
        .f16 => (bda.Ptr(u16){ .addr = base }).store(idx, intr.f32ToF16Rte(val)),
        .f32 => (bda.Ptr(f32){ .addr = base }).store(idx, val),
    }
}

pub fn SmKernel(comptime fmt: sh.SampleFormat, comptime buf: anytype) type {
    return struct {
        inline fn accum2(
            comptime has_ref_rt: bool,
            ref_off: u32,
            base: u32,
            off: u32,
            sp_term: f32,
            sc_scale: f32,
            c0: f32,
            c1: f32,
            num0: *f32,
            den0: *f32,
            num1: *f32,
            den1: *f32,
        ) void {
            const idx0 = base + off;
            const idx1 = idx0 + sh.blk_x;
            const g0 = buf[ref_off + idx0];
            const g1 = buf[ref_off + idx1];
            const d0 = g0 - c0;
            const d1 = g1 - c1;
            const w0 = intr.exp2(intr.fma(d0 * d0, sc_scale, sp_term));
            const w1 = intr.exp2(intr.fma(d1 * d1, sc_scale, sp_term));
            if (has_ref_rt) {
                num0.* = intr.fma(w0, buf[idx0], num0.*);
                den0.* += w0;
                num1.* = intr.fma(w1, buf[idx1], num1.*);
                den1.* += w1;
            } else {
                num0.* = intr.fma(w0, g0, num0.*);
                den0.* += w0;
                num1.* = intr.fma(w1, g1, num1.*);
                den1.* += w1;
            }
        }

        inline fn accum1(
            comptime has_ref_rt: bool,
            ref_off: u32,
            base: u32,
            off: u32,
            sp_term: f32,
            sc_scale: f32,
            c0: f32,
            num0: *f32,
            den0: *f32,
        ) void {
            const idx0 = base + off;
            const g0 = buf[ref_off + idx0];
            const d0 = g0 - c0;
            const w0 = intr.exp2(intr.fma(d0 * d0, sc_scale, sp_term));
            if (has_ref_rt) {
                num0.* = intr.fma(w0, buf[idx0], num0.*);
                den0.* += w0;
            } else {
                num0.* = intr.fma(w0, g0, num0.*);
                den0.* += w0;
            }
        }

        pub fn entry() callconv(.{ .spirv_kernel = .{ .x = sh.blk_x, .y = sh.blk_y, .z = 1 } }) void {
            const rad = spirv.specConst(u32, 9, sh.SpecId.radius);
            const has_ref = spirv.specConst(u32, 0, sh.SpecId.has_ref);
            const smem_w = spirv.specConst(u32, 50, sh.SpecId.smem_w);
            const cols = spirv.specConst(u32, 2, sh.SpecId.cols);

            const lx = spirv.local_invocation_id[0];
            const ly = spirv.local_invocation_id[1];
            const tile_x = cols * sh.blk_x;
            const bx0: i32 = @bitCast(spirv.workgroup_id[0] * tile_x);
            const by0: i32 = @bitCast(spirv.workgroup_id[1] * sh.blk_y);
            const wi: i32 = @bitCast(pc.width);
            const hi: i32 = @bitCast(pc.height);
            const radi: i32 = @bitCast(rad);

            const sh_h = 2 * rad + sh.blk_y;
            const sw_w = 2 * rad + tile_x;

            // Cooperative load of src tile + +-rad clamp-to-edge halo (256 threads).
            var cy_l: u32 = ly;
            while (cy_l < sh_h) : (cy_l += sh.blk_y) {
                const sy: u32 = @intCast(@min(@max(by0 - radi + @as(i32, @bitCast(cy_l)), 0), hi - 1));
                const row_off = sy * pc.src_stride;
                var cx_l: u32 = lx;
                while (cx_l < sw_w) : (cx_l += sh.blk_x) {
                    const sx: u32 = @intCast(@min(@max(bx0 - radi + @as(i32, @bitCast(cx_l)), 0), wi - 1));
                    buf[cy_l * smem_w + cx_l] = loadRaw(fmt, pc.src, row_off + sx);
                }
            }

            const ref_off: u32 = if (has_ref != 0) sh_h * smem_w else 0;
            if (has_ref != 0) {
                var cy_r: u32 = ly;
                while (cy_r < sh_h) : (cy_r += sh.blk_y) {
                    const sy: u32 = @intCast(@min(@max(by0 - radi + @as(i32, @bitCast(cy_r)), 0), hi - 1));
                    const row_off = sy * pc.ref_stride;
                    var cx_r: u32 = lx;
                    while (cx_r < sw_w) : (cx_r += sh.blk_x) {
                        const sx: u32 = @intCast(@min(@max(bx0 - radi + @as(i32, @bitCast(cx_r)), 0), wi - 1));
                        buf[ref_off + cy_r * smem_w + cx_r] = loadRaw(fmt, pc.ref, row_off + sx);
                    }
                }
            }

            intr.workgroupBarrier();

            const y0 = spirv.workgroup_id[1] * sh.blk_y + ly;
            const sc_scale = pc.sigma_color_scaled;
            const n_taps = pc.n_taps;
            const tap_u32 = bda.Ptr(u32){ .addr = pc.taps };
            const tap_f32 = bda.Ptr(f32){ .addr = pc.taps };
            const base = ly * smem_w + lx;

            if (cols == 2) {
                const x0 = spirv.workgroup_id[0] * tile_x + lx;
                const x1 = x0 + sh.blk_x;
                if (x0 >= pc.width or y0 >= pc.height) return;

                const crow = ref_off + (rad + ly) * smem_w + rad + lx;
                const c0 = buf[crow];
                const c1 = buf[crow + sh.blk_x];

                var num0: f32 = 0.0;
                var den0: f32 = 0.0;
                var num1: f32 = 0.0;
                var den1: f32 = 0.0;

                var ti: u32 = 0;
                if (has_ref != 0) {
                    while (ti + 4 <= n_taps) : (ti += 4) {
                        inline for (0..4) |k| {
                            const idx = (ti + @as(u32, k)) * 2;
                            accum2(true, ref_off, base, tap_u32.load(idx), tap_f32.load(idx + 1), sc_scale, c0, c1, &num0, &den0, &num1, &den1);
                        }
                    }
                    while (ti < n_taps) : (ti += 1) {
                        const idx = ti * 2;
                        accum2(true, ref_off, base, tap_u32.load(idx), tap_f32.load(idx + 1), sc_scale, c0, c1, &num0, &den0, &num1, &den1);
                    }
                } else {
                    while (ti + 4 <= n_taps) : (ti += 4) {
                        inline for (0..4) |k| {
                            const idx = (ti + @as(u32, k)) * 2;
                            accum2(false, ref_off, base, tap_u32.load(idx), tap_f32.load(idx + 1), sc_scale, c0, c1, &num0, &den0, &num1, &den1);
                        }
                    }
                    while (ti < n_taps) : (ti += 1) {
                        const idx = ti * 2;
                        accum2(false, ref_off, base, tap_u32.load(idx), tap_f32.load(idx + 1), sc_scale, c0, c1, &num0, &den0, &num1, &den1);
                    }
                }

                const out_row = y0 * pc.dst_stride;
                storeRaw(fmt, pc.dst, out_row + x0, num0 / den0);
                if (x1 < pc.width) {
                    storeRaw(fmt, pc.dst, out_row + x1, num1 / den1);
                }
            } else {
                const x0 = spirv.workgroup_id[0] * sh.blk_x + lx;
                if (x0 >= pc.width or y0 >= pc.height) return;

                const c0 = buf[ref_off + (rad + ly) * smem_w + rad + lx];
                var num0: f32 = 0.0;
                var den0: f32 = 0.0;

                var ti: u32 = 0;
                if (has_ref != 0) {
                    while (ti + 4 <= n_taps) : (ti += 4) {
                        inline for (0..4) |k| {
                            const idx = (ti + @as(u32, k)) * 2;
                            accum1(true, ref_off, base, tap_u32.load(idx), tap_f32.load(idx + 1), sc_scale, c0, &num0, &den0);
                        }
                    }
                    while (ti < n_taps) : (ti += 1) {
                        const idx = ti * 2;
                        accum1(true, ref_off, base, tap_u32.load(idx), tap_f32.load(idx + 1), sc_scale, c0, &num0, &den0);
                    }
                } else {
                    while (ti + 4 <= n_taps) : (ti += 4) {
                        inline for (0..4) |k| {
                            const idx = (ti + @as(u32, k)) * 2;
                            accum1(false, ref_off, base, tap_u32.load(idx), tap_f32.load(idx + 1), sc_scale, c0, &num0, &den0);
                        }
                    }
                    while (ti < n_taps) : (ti += 1) {
                        const idx = ti * 2;
                        accum1(false, ref_off, base, tap_u32.load(idx), tap_f32.load(idx + 1), sc_scale, c0, &num0, &den0);
                    }
                }

                storeRaw(fmt, pc.dst, y0 * pc.dst_stride + x0, num0 / den0);
            }
        }
    };
}

pub fn GlobalKernel(comptime fmt: sh.SampleFormat) type {
    return struct {
        inline fn unpackDx(packed_dxy: u32) i32 {
            return (@as(i32, @bitCast(packed_dxy)) << 16) >> 16;
        }

        inline fn unpackDy(packed_dxy: u32) i32 {
            return @as(i32, @bitCast(packed_dxy)) >> 16;
        }

        pub fn entry() callconv(.{ .spirv_kernel = .{ .x = sh.blk_x, .y = sh.blk_y, .z = 1 } }) void {
            const rad = spirv.specConst(u32, 9, sh.SpecId.radius);
            const has_ref = spirv.specConst(u32, 0, sh.SpecId.has_ref);

            const lx = spirv.local_invocation_id[0];
            const ly = spirv.local_invocation_id[1];
            const x0 = spirv.workgroup_id[0] * (2 * sh.blk_x) + lx;
            const x1 = x0 + sh.blk_x;
            const y0 = spirv.workgroup_id[1] * sh.blk_y + ly;
            if (x0 >= pc.width or y0 >= pc.height) return;

            const has_x1 = x1 < pc.width;
            const guide = if (has_ref != 0) pc.ref else pc.src;
            const g_stride = if (has_ref != 0) pc.ref_stride else pc.src_stride;
            const sc_scale = pc.sigma_color_scaled;
            const wi: i32 = @bitCast(pc.width);
            const hi: i32 = @bitCast(pc.height);
            const x0i: i32 = @bitCast(x0);
            const x1i: i32 = @bitCast(if (has_x1) x1 else pc.width - 1);
            const y0i: i32 = @bitCast(y0);

            const c0 = loadRaw(fmt, guide, y0 * g_stride + x0);
            const c1 = if (has_x1) loadRaw(fmt, guide, y0 * g_stride + x1) else c0;

            var num0: f32 = 0.0;
            var den0: f32 = 0.0;
            var num1: f32 = 0.0;
            var den1: f32 = 0.0;

            if (pc.n_taps != 0) {
                const tap_u32 = bda.Ptr(u32){ .addr = pc.taps };
                const tap_f32 = bda.Ptr(f32){ .addr = pc.taps };
                const n_taps = pc.n_taps;
                const interior = has_x1 and x0 >= rad and (x1 + rad) < pc.width and y0 >= rad and (y0 + rad) < pc.height;

                if (interior) {
                    var ti: u32 = 0;
                    while (ti < n_taps) : (ti += 1) {
                        const packed_dxy = tap_u32.load(ti * 2);
                        const sp_term = tap_f32.load(ti * 2 + 1);
                        const gx0: u32 = @bitCast(x0i + unpackDx(packed_dxy));
                        const gy: u32 = @bitCast(y0i + unpackDy(packed_dxy));
                        const g_row = gy * g_stride;
                        const g0 = loadRaw(fmt, guide, g_row + gx0);
                        const g1 = loadRaw(fmt, guide, g_row + gx0 + sh.blk_x);
                        const d0 = g0 - c0;
                        const d1 = g1 - c1;
                        const w0 = intr.exp2(intr.fma(d0 * d0, sc_scale, sp_term));
                        const w1 = intr.exp2(intr.fma(d1 * d1, sc_scale, sp_term));
                        if (has_ref != 0) {
                            const s_row = gy * pc.src_stride;
                            num0 = intr.fma(w0, loadRaw(fmt, pc.src, s_row + gx0), num0);
                            den0 += w0;
                            num1 = intr.fma(w1, loadRaw(fmt, pc.src, s_row + gx0 + sh.blk_x), num1);
                            den1 += w1;
                        } else {
                            num0 = intr.fma(w0, g0, num0);
                            den0 += w0;
                            num1 = intr.fma(w1, g1, num1);
                            den1 += w1;
                        }
                    }
                } else {
                    var ti: u32 = 0;
                    while (ti < n_taps) : (ti += 1) {
                        const packed_dxy = tap_u32.load(ti * 2);
                        const sp_term = tap_f32.load(ti * 2 + 1);
                        const dx = unpackDx(packed_dxy);
                        const dy = unpackDy(packed_dxy);
                        const gy: u32 = @intCast(@min(@max(y0i + dy, 0), hi - 1));
                        const gx0: u32 = @intCast(@min(@max(x0i + dx, 0), wi - 1));
                        const gx1: u32 = @intCast(@min(@max(x1i + dx, 0), wi - 1));
                        const g_row = gy * g_stride;
                        const g0 = loadRaw(fmt, guide, g_row + gx0);
                        const g1 = loadRaw(fmt, guide, g_row + gx1);
                        const d0 = g0 - c0;
                        const d1 = g1 - c1;
                        const w0 = intr.exp2(intr.fma(d0 * d0, sc_scale, sp_term));
                        const w1 = intr.exp2(intr.fma(d1 * d1, sc_scale, sp_term));
                        if (has_ref != 0) {
                            const s_row = gy * pc.src_stride;
                            num0 = intr.fma(w0, loadRaw(fmt, pc.src, s_row + gx0), num0);
                            den0 += w0;
                            num1 = intr.fma(w1, loadRaw(fmt, pc.src, s_row + gx1), num1);
                            den1 += w1;
                        } else {
                            num0 = intr.fma(w0, g0, num0);
                            den0 += w0;
                            num1 = intr.fma(w1, g1, num1);
                            den1 += w1;
                        }
                    }
                }
            } else {
                // Procedural fallback for broad extreme radii (`rad > 128`) with exact repeated-edge clamping
                // via the precomputed 1D reverse cumulative spatial Gaussian sum table `edge_tbl[0..rad+1]`.
                const edge_tbl = bda.Ptr(f32){ .addr = pc.taps };
                const sp_scale = pc.sigma_spatial_scaled;
                const cy_min: u32 = if (y0 > rad) y0 - rad else 0;
                const cy_max: u32 = @min(y0 + rad, pc.height - 1);
                const cx_min0: u32 = if (x0 > rad) x0 - rad else 0;
                const cx_max0: u32 = @min(x0 + rad, pc.width - 1);
                const single_y: bool = pc.height == 1;
                const single_x: bool = pc.width == 1;
                const single_w: f32 = if (single_y or single_x) 1.0 + 2.0 * edge_tbl.load(1) else 0.0;
                var cy: u32 = cy_min;
                while (cy <= cy_max) : (cy += 1) {
                    const dy: i32 = y0i - @as(i32, @bitCast(cy));
                    const dy2 = dy * dy;
                    const ay: u32 = if (cy > y0) cy - y0 else y0 - cy;
                    const edge_y: bool = (cy == 0) or (cy == pc.height - 1);
                    const wy: f32 = if (single_y) single_w else if (edge_y) edge_tbl.load(ay) else intr.exp2(@as(f32, @floatFromInt(dy2)) * sp_scale);
                    const g_row = cy * g_stride;
                    const s_row = cy * pc.src_stride;
                    var cx: u32 = cx_min0;
                    while (cx <= cx_max0) : (cx += 1) {
                        const dx: i32 = x0i - @as(i32, @bitCast(cx));
                        const g0 = loadRaw(fmt, guide, g_row + cx);
                        const d0 = g0 - c0;
                        const edge_x: bool = (cx == 0) or (cx == pc.width - 1);
                        const w0: f32 = if (edge_y or edge_x) blk: {
                            const ax: u32 = if (cx > x0) cx - x0 else x0 - cx;
                            const wx: f32 = if (single_x) single_w else if (edge_x) edge_tbl.load(ax) else intr.exp2(@as(f32, @floatFromInt(dx * dx)) * sp_scale);
                            break :blk (wy * wx) * intr.exp2((d0 * d0) * sc_scale);
                        } else blk: {
                            const sp_term = @as(f32, @floatFromInt(dy2 + dx * dx)) * sp_scale;
                            break :blk intr.exp2(intr.fma(d0 * d0, sc_scale, sp_term));
                        };
                        const v0 = if (has_ref != 0) loadRaw(fmt, pc.src, s_row + cx) else g0;
                        num0 = intr.fma(w0, v0, num0);
                        den0 += w0;
                    }
                }
                if (has_x1) {
                    const cx_min1: u32 = if (x1 > rad) x1 - rad else 0;
                    const cx_max1: u32 = @min(x1 + rad, pc.width - 1);
                    cy = cy_min;
                    while (cy <= cy_max) : (cy += 1) {
                        const dy: i32 = y0i - @as(i32, @bitCast(cy));
                        const dy2 = dy * dy;
                        const ay: u32 = if (cy > y0) cy - y0 else y0 - cy;
                        const edge_y: bool = (cy == 0) or (cy == pc.height - 1);
                        const wy: f32 = if (single_y) single_w else if (edge_y) edge_tbl.load(ay) else intr.exp2(@as(f32, @floatFromInt(dy2)) * sp_scale);
                        const g_row = cy * g_stride;
                        const s_row = cy * pc.src_stride;
                        var cx: u32 = cx_min1;
                        while (cx <= cx_max1) : (cx += 1) {
                            const dx: i32 = x1i - @as(i32, @bitCast(cx));
                            const g1 = loadRaw(fmt, guide, g_row + cx);
                            const d1 = g1 - c1;
                            const edge_x: bool = (cx == 0) or (cx == pc.width - 1);
                            const w1: f32 = if (edge_y or edge_x) blk: {
                                const ax: u32 = if (cx > x1) cx - x1 else x1 - cx;
                                const wx: f32 = if (single_x) single_w else if (edge_x) edge_tbl.load(ax) else intr.exp2(@as(f32, @floatFromInt(dx * dx)) * sp_scale);
                                break :blk (wy * wx) * intr.exp2((d1 * d1) * sc_scale);
                            } else blk: {
                                const sp_term = @as(f32, @floatFromInt(dy2 + dx * dx)) * sp_scale;
                                break :blk intr.exp2(intr.fma(d1 * d1, sc_scale, sp_term));
                            };
                            const v1 = if (has_ref != 0) loadRaw(fmt, pc.src, s_row + cx) else g1;
                            num1 = intr.fma(w1, v1, num1);
                            den1 += w1;
                        }
                    }
                }
            }

            const out_row = y0 * pc.dst_stride;
            storeRaw(fmt, pc.dst, out_row + x0, num0 / den0);
            if (has_x1) {
                storeRaw(fmt, pc.dst, out_row + x1, num1 / den1);
            }
        }
    };
}
