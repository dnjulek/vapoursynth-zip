//! Comptime-parameterized `nlmFused` SPIR-V kernel implementation for `NLMeans`.
//!
//! Instantiated once per shared-memory/tile tier (`nlmeans_fused_{32x8_16k,32x8_24k,32x8_48k,16x8_24k}.zig`).
//! Computes patch distance, sliding horizontal/vertical box-sums, weights, symmetric +q/-q accumulation,
//! and final output store in a single launch with zero intermediate weight VRAM traffic.
//!
//! Layout, barrier & direct-read optimizations:
//! - Each thread `(lx, ly)` owns `FVRT` contiguous rows `ly * FVRT + 0..FVRT-1`.
//! - Temporal passes (`qz != 0`, `fixed_tile == true`) compute vertical box-sums directly into thread
//!   registers (`w_reg`) with 100% active threads, zero weight `smem` traffic, a single unified 2-pass
//!   loop (halving SASS size), and only 2 barriers per region (4 per temporal offset vs 7 previously).
//! - Spatial passes (`qz == 0`) alias `wr` directly onto `smem[0..]` (over dead `dist`), so `smem`
//!   only needs `dist + hsum` (fitting `a<=4, s<=4` in 15 KiB and `a<=8, s<=8` in 22 KiB).
//! - Direct GPU plane reads (`direct_mode == 1`: push-const 1c `d<=1, !has_ref`, zero FrameScratch;
//!   `direct_mode == 2`: `SrcEntry` BDA table for all `d`, all `chans` 1/2/3, and `rclip`) eliminate
//!   `nlm_pad_decode` dispatches and multi-plane `f32` `u1` scratch VRAM across all fused cases.

const std = @import("std");
const spirv = std.spirv;
const gpu = @import("gpu");
const bda = gpu.bda;
const intr = gpu.intr;
const io = gpu.io;
const sh = @import("shared").nlmeans;
const common = @import("nlmeans_common.zig");

pub fn MakeTier(comptime tier: sh.FusedTier, comptime smem: anytype) type {
    return struct {
        const FBLK_X: u32 = tier.blk_x;
        const FBLK_Y: u32 = tier.blk_y;
        const FVRT: u32 = tier.vrt;
        const FTH: u32 = tier.fth();
        const FNT: u32 = tier.fnt();

        const pc = @extern(*addrspace(.push_constant) const sh.FusedPush, .{
            .name = "pc",
        });

        // Single-exit structured helpers (no early `return`s inside loops so Zig 0.17's SPIR-V
        // CFG structurizer does not emit `OpSelect` state-machine cascades).
        inline fn loadDirectRaw(src_fmt: u32, addr: u64, idx: u32) f32 {
            return if (src_fmt == 0)
                io.loadSample(.u8, addr, idx)
            else if (src_fmt == 1)
                io.loadSample(.u16, addr, idx)
            else if (src_fmt == 2)
                io.loadSample(.f16, addr, idx)
            else
                io.loadSample(.f32, addr, idx);
        }

        inline fn storeDirectRaw(src_fmt: u32, addr: u64, idx: u32, val: f32) void {
            if (src_fmt == 0) {
                io.storeSample(.u8, addr, idx, val);
            } else if (src_fmt == 1) {
                io.storeSample(.u16, addr, idx, val);
            } else if (src_fmt == 2) {
                io.storeSample(.f16, addr, idx, val);
            } else {
                io.storeSample(.f32, addr, idx, val);
            }
        }

        inline fn loadDirectDiff(src_fmt: u32, a_addr: u64, a_idx: u32, b_addr: u64, b_idx: u32) f32 {
            var res: f32 = undefined;
            if (src_fmt == 0) {
                const va: i32 = io.u8ToI32((bda.Ptr(u8){ .addr = a_addr }).load(a_idx));
                const vb: i32 = io.u8ToI32((bda.Ptr(u8){ .addr = b_addr }).load(b_idx));
                res = @floatFromInt(va - vb);
            } else if (src_fmt == 1) {
                const va: i32 = io.u16ToI32((bda.Ptr(u16){ .addr = a_addr }).load(a_idx));
                const vb: i32 = io.u16ToI32((bda.Ptr(u16){ .addr = b_addr }).load(b_idx));
                res = @floatFromInt(va - vb);
            } else if (src_fmt == 2) {
                res = io.loadSample(.f16, a_addr, a_idx) - io.loadSample(.f16, b_addr, b_idx);
            } else {
                res = io.loadSample(.f32, a_addr, a_idx) - io.loadSample(.f32, b_addr, b_idx);
            }
            return res;
        }

        inline fn directPushAddr(t: i32) u64 {
            return if (t == 0) pc.u1w_addr else if (t == 1) pc.u1_addr else pc.out1_addr;
        }

        inline fn directPushStride(t: i32) u32 {
            return if (t == 0) pc.pstride else if (t == 1) pc.ph else pc.pad;
        }

        inline fn loadTblAddr(tbl_addr: u64, slot: u32) u64 {
            return (bda.Ptr(u64){ .addr = tbl_addr }).load(slot * 2);
        }

        inline fn loadTblStride(tbl_addr: u64, slot: u32) u32 {
            return (bda.Ptr(u32){ .addr = tbl_addr }).load(slot * 4 + 2);
        }

        inline fn directPlaneAddr(direct_mode: u32, tbl_addr: u64, nlm_chans: u32, t: i32, comptime c: u32) u64 {
            return if (direct_mode == 1)
                directPushAddr(t)
            else
                loadTblAddr(tbl_addr, @as(u32, @bitCast(t)) * nlm_chans + c);
        }

        inline fn directPlaneStride(direct_mode: u32, tbl_addr: u64, nlm_chans: u32, t: i32, comptime c: u32) u32 {
            return if (direct_mode == 1)
                directPushStride(t)
            else
                loadTblStride(tbl_addr, @as(u32, @bitCast(t)) * nlm_chans + c);
        }

        inline fn inv6Peak(src_fmt: u32) f32 {
            return if (src_fmt == 0)
                1.0 / (6.0 * 255.0)
            else if (src_fmt == 1)
                1.0 / (6.0 * 65535.0)
            else
                1.0 / 6.0;
        }

        inline fn loadDirectDistInterior(
            direct_mode: u32,
            src_fmt: u32,
            nlm_ref: u32,
            nlm_chans: u32,
            t: i32,
            tq: i32,
            a0: u64,
            b0: u64,
            a_idx: u32,
            b_idx: u32,
        ) f32 {
            var res: f32 = undefined;
            if (nlm_ref == 0) {
                // Host folds factor 3.0 into `h2_inv_norm`.
                const d0 = loadDirectDiff(src_fmt, a0, a_idx, b0, b_idx);
                res = d0 * d0;
            } else if (nlm_ref == 1) {
                // Host folds factor 1.5 into `h2_inv_norm`.
                const d0 = loadDirectDiff(src_fmt, a0, a_idx, b0, b_idx);
                const a1 = directPlaneAddr(direct_mode, pc.u1w_addr, nlm_chans, t, 1);
                const b1 = directPlaneAddr(direct_mode, pc.u1w_addr, nlm_chans, tq, 1);
                const d1 = loadDirectDiff(src_fmt, a1, a_idx, b1, b_idx);
                res = intr.fma(d1, d1, d0 * d0);
            } else if (nlm_ref == 2) {
                const d0 = loadDirectDiff(src_fmt, a0, a_idx, b0, b_idx);
                const a1 = directPlaneAddr(direct_mode, pc.u1w_addr, nlm_chans, t, 1);
                const b1 = directPlaneAddr(direct_mode, pc.u1w_addr, nlm_chans, tq, 1);
                const d1 = loadDirectDiff(src_fmt, a1, a_idx, b1, b_idx);
                const acc01 = intr.fma(d1, d1, d0 * d0);
                const a2 = directPlaneAddr(direct_mode, pc.u1w_addr, nlm_chans, t, 2);
                const b2 = directPlaneAddr(direct_mode, pc.u1w_addr, nlm_chans, tq, 2);
                const d2 = loadDirectDiff(src_fmt, a2, a_idx, b2, b_idx);
                res = intr.fma(d2, d2, acc01);
            } else {
                const ar = loadDirectRaw(src_fmt, a0, a_idx);
                const br = loadDirectRaw(src_fmt, b0, b_idx);
                const dr = ar - br;
                const m_red = (ar + br) * inv6Peak(src_fmt);
                var acc = (2.0 / 3.0 + m_red) * (dr * dr);
                const a1 = directPlaneAddr(direct_mode, pc.u1w_addr, nlm_chans, t, 1);
                const b1 = directPlaneAddr(direct_mode, pc.u1w_addr, nlm_chans, tq, 1);
                const dg = loadDirectDiff(src_fmt, a1, a_idx, b1, b_idx);
                acc = intr.fma(4.0 / 3.0, dg * dg, acc);
                const a2 = directPlaneAddr(direct_mode, pc.u1w_addr, nlm_chans, t, 2);
                const b2 = directPlaneAddr(direct_mode, pc.u1w_addr, nlm_chans, tq, 2);
                const db = loadDirectDiff(src_fmt, a2, a_idx, b2, b_idx);
                res = intr.fma(1.0 - m_red, db * db, acc);
            }
            return res;
        }

        /// Steps 1 & 2: cooperative pixel distance load into `smem[0..dist_sz)` -> barrier ->
        /// sliding horizontal box-sum into `smem[off_hsum..)` -> barrier.
        inline fn nlmLoadAndHsum(
            comptime fixed_tile: bool,
            direct_mode: u32,
            src_fmt: u32,
            u1w: bda.Ptr(f32),
            nlm_s: u32,
            nlm_ref: u32,
            nlm_chans: u32,
            fa: u32,
            fdw: u32,
            fhsw: u32,
            off_hsum: u32,
            t: i32,
            qz: i32,
            qx: i32,
            qy: i32,
            ox: i32,
            oy: i32,
            rw_in: u32,
            rh_in: u32,
            lx: u32,
            ly: u32,
            lid: u32,
        ) void {
            const rw: u32 = if (fixed_tile) FBLK_X else rw_in;
            const rh: u32 = if (fixed_tile) FTH else rh_in;
            const two_s: u32 = 2 * nlm_s;
            const s_i: i32 = @bitCast(nlm_s);
            const dw: u32 = rw + two_s;
            const dh: u32 = rh + two_s;
            const w_i: i32 = @bitCast(pc.w);
            const h_i: i32 = @bitCast(pc.h);
            const pad_i: i32 = @bitCast(pc.pad);

            // 1. Cooperative pixel distance load (2D wave-uniform rows: zero UDIV, scalar row*stride,
            //    coalesced cache lines, and 5-row batched loads for the common 1c s=4 interior path).
            if (direct_mode != 0) {
                const tq: i32 = t + qz;
                const a0: u64 = directPlaneAddr(direct_mode, pc.u1w_addr, nlm_chans, t, 0);
                const ast: u32 = directPlaneStride(direct_mode, pc.u1w_addr, nlm_chans, t, 0);
                const b0: u64 = directPlaneAddr(direct_mode, pc.u1w_addr, nlm_chans, tq, 0);
                const bst: u32 = directPlaneStride(direct_mode, pc.u1w_addr, nlm_chans, tq, 0);

                const x0: i32 = ox - s_i;
                const y0: i32 = oy - s_i;
                const x1: i32 = x0 + @as(i32, @bitCast(dw));
                const y1: i32 = y0 + @as(i32, @bitCast(dh));
                const interior: bool = x0 >= 0 and x1 <= w_i and y0 >= 0 and y1 <= h_i and
                    (x0 + qx) >= 0 and (x1 + qx) <= w_i and (y0 + qy) >= 0 and (y1 + qy) <= h_i;

                if (interior) {
                    const x0_u: u32 = @bitCast(x0);
                    const y0_u: u32 = @bitCast(y0);
                    const xb_u: u32 = @bitCast(x0 + qx);
                    const yb_u: u32 = @bitCast(y0 + qy);
                    if (nlm_ref == 0 and nlm_s == 4 and FBLK_X == 32 and FBLK_Y == 8 and FTH == 32) {
                        // `dh = rh + 8 >= 40` and `dw = rw + 8 >= 40`: first 5 rows (`ly + 0..32`) and
                        // first 32 columns (`lx`) are unconditional; batch 5 pairs in flight before LDS stores.
                        const ya0: u32 = y0_u + ly;
                        const yb0: u32 = yb_u + ly;
                        const xa0: u32 = x0_u + lx;
                        const xb0: u32 = xb_u + lx;
                        const d0 = loadDirectDistInterior(direct_mode, src_fmt, 0, nlm_chans, t, tq, a0, b0, (ya0 + 0) * ast + xa0, (yb0 + 0) * bst + xb0);
                        const d1 = loadDirectDistInterior(direct_mode, src_fmt, 0, nlm_chans, t, tq, a0, b0, (ya0 + 8) * ast + xa0, (yb0 + 8) * bst + xb0);
                        const d2 = loadDirectDistInterior(direct_mode, src_fmt, 0, nlm_chans, t, tq, a0, b0, (ya0 + 16) * ast + xa0, (yb0 + 16) * bst + xb0);
                        const d3 = loadDirectDistInterior(direct_mode, src_fmt, 0, nlm_chans, t, tq, a0, b0, (ya0 + 24) * ast + xa0, (yb0 + 24) * bst + xb0);
                        const d4 = loadDirectDistInterior(direct_mode, src_fmt, 0, nlm_chans, t, tq, a0, b0, (ya0 + 32) * ast + xa0, (yb0 + 32) * bst + xb0);
                        if (fixed_tile) {
                            // `dw = 40, dh = 40`: pack the 8 overflow columns (`32..39`) 4 rows per wave
                            // (`hx = lx & 7, hy = lx >> 3`) so rows `0..31` run at 100% thread utilization
                            // (1 batched load pair + 1 64-thread tail pair = 6.25 pairs/thread total).
                            const hx: u32 = lx & 7;
                            const hy: u32 = lx >> 3;
                            const ry_o: u32 = ly * 4 + hy;
                            const cx_o: u32 = FBLK_X + hx;
                            const d5 = loadDirectDistInterior(direct_mode, src_fmt, 0, nlm_chans, t, tq, a0, b0, (y0_u + ry_o) * ast + (x0_u + cx_o), (yb_u + ry_o) * bst + (xb_u + cx_o));
                            smem.*[(ly + 0) * fdw + lx] = d0;
                            smem.*[(ly + 8) * fdw + lx] = d1;
                            smem.*[(ly + 16) * fdw + lx] = d2;
                            smem.*[(ly + 24) * fdw + lx] = d3;
                            smem.*[(ly + 32) * fdw + lx] = d4;
                            smem.*[ry_o * fdw + cx_o] = d5;
                            if (lid < 64) {
                                const ry_t: u32 = 32 + (lid >> 3);
                                const cx_t: u32 = FBLK_X + (lid & 7);
                                smem.*[ry_t * fdw + cx_t] = loadDirectDistInterior(direct_mode, src_fmt, 0, nlm_chans, t, tq, a0, b0, (y0_u + ry_t) * ast + (x0_u + cx_t), (yb_u + ry_t) * bst + (xb_u + cx_t));
                            }
                        } else {
                            smem.*[(ly + 0) * fdw + lx] = d0;
                            smem.*[(ly + 8) * fdw + lx] = d1;
                            smem.*[(ly + 16) * fdw + lx] = d2;
                            smem.*[(ly + 24) * fdw + lx] = d3;
                            smem.*[(ly + 32) * fdw + lx] = d4;
                            if (fa <= 8) {
                                // `dw - 32 = |qx| + 8 <= 16`: pack 2 rows per wave (`hx = lx & 15, hy = lx >> 4`)
                                // for 2x higher warp utilization (3 load pairs instead of 5).
                                const hx: u32 = lx & 15;
                                const hy: u32 = lx >> 4;
                                const cx_o: u32 = FBLK_X + hx;
                                if (cx_o < dw) {
                                    const ry_o: u32 = ly * 2 + hy;
                                    const xah: u32 = x0_u + cx_o;
                                    const xbh: u32 = xb_u + cx_o;
                                    const e0 = loadDirectDistInterior(direct_mode, src_fmt, 0, nlm_chans, t, tq, a0, b0, (y0_u + ry_o) * ast + xah, (yb_u + ry_o) * bst + xbh);
                                    const e1 = loadDirectDistInterior(direct_mode, src_fmt, 0, nlm_chans, t, tq, a0, b0, (y0_u + ry_o + 16) * ast + xah, (yb_u + ry_o + 16) * bst + xbh);
                                    smem.*[ry_o * fdw + cx_o] = e0;
                                    smem.*[(ry_o + 16) * fdw + cx_o] = e1;
                                    if (ry_o + 32 < 40) {
                                        smem.*[(ry_o + 32) * fdw + cx_o] = loadDirectDistInterior(direct_mode, src_fmt, 0, nlm_chans, t, tq, a0, b0, (y0_u + ry_o + 32) * ast + xah, (yb_u + ry_o + 32) * bst + xbh);
                                    }
                                }
                            } else {
                                var cx_hi: u32 = lx + FBLK_X;
                                while (cx_hi < dw) : (cx_hi += FBLK_X) {
                                    const xah: u32 = x0_u + cx_hi;
                                    const xbh: u32 = xb_u + cx_hi;
                                    const e0 = loadDirectDistInterior(direct_mode, src_fmt, 0, nlm_chans, t, tq, a0, b0, (ya0 + 0) * ast + xah, (yb0 + 0) * bst + xbh);
                                    const e1 = loadDirectDistInterior(direct_mode, src_fmt, 0, nlm_chans, t, tq, a0, b0, (ya0 + 8) * ast + xah, (yb0 + 8) * bst + xbh);
                                    const e2 = loadDirectDistInterior(direct_mode, src_fmt, 0, nlm_chans, t, tq, a0, b0, (ya0 + 16) * ast + xah, (yb0 + 16) * bst + xbh);
                                    const e3 = loadDirectDistInterior(direct_mode, src_fmt, 0, nlm_chans, t, tq, a0, b0, (ya0 + 24) * ast + xah, (yb0 + 24) * bst + xbh);
                                    const e4 = loadDirectDistInterior(direct_mode, src_fmt, 0, nlm_chans, t, tq, a0, b0, (ya0 + 32) * ast + xah, (yb0 + 32) * bst + xbh);
                                    smem.*[(ly + 0) * fdw + cx_hi] = e0;
                                    smem.*[(ly + 8) * fdw + cx_hi] = e1;
                                    smem.*[(ly + 16) * fdw + cx_hi] = e2;
                                    smem.*[(ly + 24) * fdw + cx_hi] = e3;
                                    smem.*[(ly + 32) * fdw + cx_hi] = e4;
                                }
                            }
                            var ry: u32 = ly + 40;
                            while (ry < dh) : (ry += FBLK_Y) {
                                const ra: u32 = (y0_u + ry) * ast;
                                const rb: u32 = (yb_u + ry) * bst;
                                const sb: u32 = ry * fdw;
                                var cx: u32 = lx;
                                while (cx < dw) : (cx += FBLK_X) {
                                    smem.*[sb + cx] = loadDirectDistInterior(direct_mode, src_fmt, 0, nlm_chans, t, tq, a0, b0, ra + (x0_u + cx), rb + (xb_u + cx));
                                }
                            }
                        }
                    } else {
                        var ry: u32 = ly;
                        while (ry < dh) : (ry += FBLK_Y) {
                            const ra: u32 = (y0_u + ry) * ast;
                            const rb: u32 = (yb_u + ry) * bst;
                            const sb: u32 = ry * fdw;
                            var cx: u32 = lx;
                            while (cx < dw) : (cx += FBLK_X) {
                                smem.*[sb + cx] = loadDirectDistInterior(direct_mode, src_fmt, nlm_ref, nlm_chans, t, tq, a0, b0, ra + (x0_u + cx), rb + (xb_u + cx));
                            }
                        }
                    }
                } else {
                    var ry: u32 = ly;
                    while (ry < dh) : (ry += FBLK_Y) {
                        const yy: i32 = y0 + @as(i32, @bitCast(ry));
                        const y_in: bool = yy >= 0 and yy < h_i;
                        const yq: i32 = yy + qy;
                        const yq_in: bool = yq >= 0 and yq < h_i;
                        const ra: u32 = @as(u32, @bitCast(yy)) * ast;
                        const rb: u32 = @as(u32, @bitCast(yq)) * bst;
                        const sb: u32 = ry * fdw;
                        var cx: u32 = lx;
                        while (cx < dw) : (cx += FBLK_X) {
                            const xx: i32 = x0 + @as(i32, @bitCast(cx));
                            var dval: f32 = 0.0;
                            if (y_in and xx >= 0 and xx < w_i) {
                                const a_idx: u32 = ra + @as(u32, @bitCast(xx));
                                const xq: i32 = xx + qx;
                                const q_in: bool = yq_in and xq >= 0 and xq < w_i;
                                const b_idx: u32 = rb + @as(u32, @bitCast(xq));

                                const va0 = loadDirectRaw(src_fmt, a0, a_idx);
                                const vb0: f32 = if (q_in) loadDirectRaw(src_fmt, b0, b_idx) else 0.0;
                                const d0 = va0 - vb0;
                                if (nlm_ref == 0) {
                                    dval = d0 * d0;
                                } else if (nlm_ref == 1) {
                                    const a1 = directPlaneAddr(direct_mode, pc.u1w_addr, nlm_chans, t, 1);
                                    const b1 = directPlaneAddr(direct_mode, pc.u1w_addr, nlm_chans, tq, 1);
                                    const va1 = loadDirectRaw(src_fmt, a1, a_idx);
                                    const vb1: f32 = if (q_in) loadDirectRaw(src_fmt, b1, b_idx) else 0.0;
                                    const d1 = va1 - vb1;
                                    dval = intr.fma(d1, d1, d0 * d0);
                                } else if (nlm_ref == 2) {
                                    const a1 = directPlaneAddr(direct_mode, pc.u1w_addr, nlm_chans, t, 1);
                                    const b1 = directPlaneAddr(direct_mode, pc.u1w_addr, nlm_chans, tq, 1);
                                    const va1 = loadDirectRaw(src_fmt, a1, a_idx);
                                    const vb1: f32 = if (q_in) loadDirectRaw(src_fmt, b1, b_idx) else 0.0;
                                    const d1 = va1 - vb1;
                                    const a2 = directPlaneAddr(direct_mode, pc.u1w_addr, nlm_chans, t, 2);
                                    const b2 = directPlaneAddr(direct_mode, pc.u1w_addr, nlm_chans, tq, 2);
                                    const va2 = loadDirectRaw(src_fmt, a2, a_idx);
                                    const vb2: f32 = if (q_in) loadDirectRaw(src_fmt, b2, b_idx) else 0.0;
                                    const d2 = va2 - vb2;
                                    dval = intr.fma(d2, d2, intr.fma(d1, d1, d0 * d0));
                                } else {
                                    const m_red = (va0 + vb0) * inv6Peak(src_fmt);
                                    var acc = (2.0 / 3.0 + m_red) * (d0 * d0);
                                    const a1 = directPlaneAddr(direct_mode, pc.u1w_addr, nlm_chans, t, 1);
                                    const b1 = directPlaneAddr(direct_mode, pc.u1w_addr, nlm_chans, tq, 1);
                                    const va1 = loadDirectRaw(src_fmt, a1, a_idx);
                                    const vb1: f32 = if (q_in) loadDirectRaw(src_fmt, b1, b_idx) else 0.0;
                                    const dg = va1 - vb1;
                                    acc = intr.fma(4.0 / 3.0, dg * dg, acc);
                                    const a2 = directPlaneAddr(direct_mode, pc.u1w_addr, nlm_chans, t, 2);
                                    const b2 = directPlaneAddr(direct_mode, pc.u1w_addr, nlm_chans, tq, 2);
                                    const va2 = loadDirectRaw(src_fmt, a2, a_idx);
                                    const vb2: f32 = if (q_in) loadDirectRaw(src_fmt, b2, b_idx) else 0.0;
                                    const db = va2 - vb2;
                                    dval = intr.fma(1.0 - m_red, db * db, acc);
                                }
                            }
                            smem.*[sb + cx] = dval;
                        }
                    }
                }
            } else {
                var ry: u32 = ly;
                while (ry < dh) : (ry += FBLK_Y) {
                    const yy: i32 = oy - s_i + @as(i32, @bitCast(ry));
                    const sb: u32 = ry * fdw;
                    var cx: u32 = lx;
                    while (cx < dw) : (cx += FBLK_X) {
                        const xx: i32 = ox - s_i + @as(i32, @bitCast(cx));
                        const dval: f32 = if (xx >= 0 and xx < w_i and yy >= 0 and yy < h_i)
                            common.pixDist(u1w, pc.u1_layer, pc.u1_plane, pc.pstride, pad_i, nlm_ref, t, qz, xx, yy, qx, qy)
                        else
                            0.0;
                        smem.*[sb + cx] = dval;
                    }
                }
            }
            intr.workgroupBarrier();

            // 2. Sliding horizontal box-sum (8 contiguous cols per thread, zero runtime UDIV for a <= 8).
            {
                const cx_chunks: u32 = if (fixed_tile) (FBLK_X >> 3) else ((rw + 7) >> 3);
                const n_hc: u32 = dh * cx_chunks;
                if (lid < n_hc) {
                    var ry: u32 = undefined;
                    var cc: u32 = undefined;
                    var sr: u32 = undefined;
                    var sc: u32 = undefined;
                    if (fixed_tile) {
                        ry = lid / (FBLK_X >> 3);
                        cc = lid - ry * (FBLK_X >> 3);
                        sr = FNT / (FBLK_X >> 3);
                        sc = 0;
                    } else if (FBLK_X == 32 and fa <= 8) {
                        // `rw = 32 + |qx| <= 40`, so `cx_chunks` is strictly 4 (`qx == 0`) or 5.
                        if (cx_chunks == 4) {
                            ry = lid >> 2;
                            cc = lid & 3;
                            sr = FNT >> 2;
                            sc = 0;
                        } else {
                            ry = lid / 5;
                            cc = lid - ry * 5;
                            sr = FNT / 5;
                            sc = FNT - sr * 5;
                        }
                    } else {
                        ry = lid / cx_chunks;
                        cc = lid - ry * cx_chunks;
                        sr = FNT / cx_chunks;
                        sc = FNT - sr * cx_chunks;
                    }
                    var i: u32 = lid;
                    while (i < n_hc) : (i += FNT) {
                        const cx0: u32 = cc << 3;
                        const d_base: u32 = ry * fdw + cx0;
                        const h_base: u32 = off_hsum + ry * fhsw + cx0;
                        if (nlm_s == 0) {
                            if (fixed_tile) {
                                inline for (0..8) |c| {
                                    smem.*[h_base + @as(u32, c)] = smem.*[d_base + @as(u32, c)];
                                }
                            } else {
                                const lim: u32 = @min(8, rw - cx0);
                                var c: u32 = 0;
                                while (c < lim) : (c += 1) {
                                    smem.*[h_base + c] = smem.*[d_base + c];
                                }
                            }
                        } else if (nlm_s == 4) {
                            var sh_acc: f32 = 0.0;
                            inline for (0..9) |k| {
                                sh_acc += smem.*[d_base + @as(u32, k)];
                            }
                            smem.*[h_base] = sh_acc;
                            if (fixed_tile) {
                                inline for (1..8) |c| {
                                    sh_acc += smem.*[d_base + @as(u32, c + 8)] - smem.*[d_base + @as(u32, c - 1)];
                                    smem.*[h_base + @as(u32, c)] = sh_acc;
                                }
                            } else {
                                const lim: u32 = @min(8, rw - cx0);
                                var c: u32 = 1;
                                while (c < lim) : (c += 1) {
                                    sh_acc += smem.*[d_base + c + 8] - smem.*[d_base + c - 1];
                                    smem.*[h_base + c] = sh_acc;
                                }
                            }
                        } else {
                            var sh_acc: f32 = 0.0;
                            var k: u32 = 0;
                            while (k <= two_s) : (k += 1) {
                                sh_acc += smem.*[d_base + k];
                            }
                            smem.*[h_base] = sh_acc;
                            const lim: u32 = if (fixed_tile) 8 else @min(8, rw - cx0);
                            var c: u32 = 1;
                            while (c < lim) : (c += 1) {
                                sh_acc += smem.*[d_base + c + two_s] - smem.*[d_base + c - 1];
                                smem.*[h_base + c] = sh_acc;
                            }
                        }
                        ry += sr;
                        cc += sc;
                        if (cc >= cx_chunks) {
                            cc -= cx_chunks;
                            ry += 1;
                        }
                    }
                }
            }
            intr.workgroupBarrier();
        }

        /// Temporal region (`fixed_tile == true`, `rw == FBLK_X`, `rh == FTH`):
        /// 100%-active vertical box-sum (`FVRT` contiguous rows per thread) returning weights
        /// directly in registers — zero weight smem traffic, zero trailing barrier.
        inline fn nlmRegionDirectReg(
            direct_mode: u32,
            src_fmt: u32,
            u1w: bda.Ptr(f32),
            nlm_s: u32,
            nlm_ref: u32,
            nlm_chans: u32,
            wmode: u32,
            fa: u32,
            fdw: u32,
            fhsw: u32,
            off_hsum: u32,
            t: i32,
            qz: i32,
            qx: i32,
            qy: i32,
            ox: i32,
            oy: i32,
            lx: u32,
            ly: u32,
            lid: u32,
        ) [FVRT]f32 {
            nlmLoadAndHsum(true, direct_mode, src_fmt, u1w, nlm_s, nlm_ref, nlm_chans, fa, fdw, fhsw, off_hsum, t, qz, qx, qy, ox, oy, FBLK_X, FTH, lx, ly, lid);

            const two_s: u32 = 2 * nlm_s;
            const ry0: u32 = ly * FVRT;
            var w_out: [FVRT]f32 = undefined;

            if (nlm_s == 0) {
                inline for (0..FVRT) |ri| {
                    const sum = smem.*[off_hsum + (ry0 + @as(u32, @intCast(ri))) * fhsw + lx];
                    w_out[ri] = common.weightFromSum(sum, pc.h2_inv_norm, wmode);
                }
            } else if (nlm_s == 4) {
                var sum: f32 = 0.0;
                inline for (0..9) |k| {
                    sum += smem.*[off_hsum + (ry0 + @as(u32, k)) * fhsw + lx];
                }
                w_out[0] = common.weightFromSum(sum, pc.h2_inv_norm, wmode);
                inline for (1..FVRT) |ri| {
                    const r_u: u32 = @intCast(ri);
                    sum += smem.*[off_hsum + (ry0 + r_u + 8) * fhsw + lx] -
                        smem.*[off_hsum + (ry0 + r_u - 1) * fhsw + lx];
                    w_out[ri] = common.weightFromSum(sum, pc.h2_inv_norm, wmode);
                }
            } else {
                var sum: f32 = 0.0;
                var k: u32 = 0;
                while (k <= two_s) : (k += 1) {
                    sum += smem.*[off_hsum + (ry0 + k) * fhsw + lx];
                }
                w_out[0] = common.weightFromSum(sum, pc.h2_inv_norm, wmode);
                inline for (1..FVRT) |ri| {
                    const r_u: u32 = @intCast(ri);
                    sum += smem.*[off_hsum + (ry0 + r_u + two_s) * fhsw + lx] -
                        smem.*[off_hsum + (ry0 + r_u - 1) * fhsw + lx];
                    w_out[ri] = common.weightFromSum(sum, pc.h2_inv_norm, wmode);
                }
            }
            return w_out;
        }

        inline fn nlmVertChunk(
            nlm_s: u32,
            wmode: u32,
            fhsw: u32,
            off_hsum: u32,
            wstride: u32,
            rh: u32,
            rc: u32,
            cx: u32,
        ) void {
            const two_s: u32 = 2 * nlm_s;
            const ry0: u32 = rc << 3;
            const lim: u32 = @min(8, rh - ry0);
            if (nlm_s == 0) {
                var r: u32 = 0;
                while (r < lim) : (r += 1) {
                    const sum = smem.*[off_hsum + (ry0 + r) * fhsw + cx];
                    smem.*[(ry0 + r) * wstride + cx] = common.weightFromSum(sum, pc.h2_inv_norm, wmode);
                }
            } else if (nlm_s == 4) {
                var sum: f32 = 0.0;
                inline for (0..9) |k| {
                    sum += smem.*[off_hsum + (ry0 + @as(u32, k)) * fhsw + cx];
                }
                smem.*[ry0 * wstride + cx] = common.weightFromSum(sum, pc.h2_inv_norm, wmode);
                if (lim == 8) {
                    inline for (1..8) |r| {
                        const r_u: u32 = @intCast(r);
                        sum += smem.*[off_hsum + (ry0 + r_u + 8) * fhsw + cx] -
                            smem.*[off_hsum + (ry0 + r_u - 1) * fhsw + cx];
                        smem.*[(ry0 + r_u) * wstride + cx] = common.weightFromSum(sum, pc.h2_inv_norm, wmode);
                    }
                } else {
                    var r: u32 = 1;
                    while (r < lim) : (r += 1) {
                        sum += smem.*[off_hsum + (ry0 + r + 8) * fhsw + cx] -
                            smem.*[off_hsum + (ry0 + r - 1) * fhsw + cx];
                        smem.*[(ry0 + r) * wstride + cx] = common.weightFromSum(sum, pc.h2_inv_norm, wmode);
                    }
                }
            } else {
                var sum: f32 = 0.0;
                var k: u32 = 0;
                while (k <= two_s) : (k += 1) {
                    sum += smem.*[off_hsum + (ry0 + k) * fhsw + cx];
                }
                var r: u32 = 0;
                while (r < lim) : (r += 1) {
                    if (r > 0) {
                        sum += smem.*[off_hsum + (ry0 + r + two_s) * fhsw + cx] -
                            smem.*[off_hsum + (ry0 + r - 1) * fhsw + cx];
                    }
                    smem.*[(ry0 + r) * wstride + cx] = common.weightFromSum(sum, pc.h2_inv_norm, wmode);
                }
            }
        }

        /// Spatial region (`qz == 0`, `rw = FBLK_X + |qx|`, `rh = FTH + |qy|`):
        /// writes `wr` directly into `smem[0..]` (aliased over dead `dist`) -> barrier.
        inline fn nlmRegionSpatial(
            direct_mode: u32,
            src_fmt: u32,
            u1w: bda.Ptr(f32),
            nlm_s: u32,
            nlm_ref: u32,
            nlm_chans: u32,
            wmode: u32,
            fa: u32,
            fdw: u32,
            fhsw: u32,
            off_hsum: u32,
            t: i32,
            qx: i32,
            qy: i32,
            ox: i32,
            oy: i32,
            rw: u32,
            rh: u32,
            lx: u32,
            ly: u32,
            lid: u32,
            wstride: u32,
        ) void {
            nlmLoadAndHsum(false, direct_mode, src_fmt, u1w, nlm_s, nlm_ref, nlm_chans, fa, fdw, fhsw, off_hsum, t, 0, qx, qy, ox, oy, rw, rh, lx, ly, lid);

            const ry_chunks: u32 = (rh + 7) >> 3;
            if (FBLK_X == 32 and FBLK_Y == 8 and FTH == 32 and fa <= 4) {
                // `ry_chunks <= 5` and `rw - 32 <= 4`: waves `0..ry_chunks-1` handle cols `0..31`
                // bank-conflict-free with wave-uniform `rc` & `lim`; wave `ry_chunks` handles all
                // `<= 20` overflow cols in parallel with zero UDIV.
                if (ly < ry_chunks) {
                    nlmVertChunk(nlm_s, wmode, fhsw, off_hsum, wstride, rh, ly, lx);
                } else if (ly == ry_chunks) {
                    const ov_rc: u32 = lx >> 2;
                    const ov_sub: u32 = lx & 3;
                    if (ov_rc < ry_chunks and ov_sub < rw - FBLK_X) {
                        nlmVertChunk(nlm_s, wmode, fhsw, off_hsum, wstride, rh, ov_rc, FBLK_X + ov_sub);
                    }
                }
            } else {
                var rc: u32 = ly;
                while (rc < ry_chunks) : (rc += FBLK_Y) {
                    var cx: u32 = lx;
                    while (cx < rw) : (cx += FBLK_X) {
                        nlmVertChunk(nlm_s, wmode, fhsw, off_hsum, wstride, rh, rc, cx);
                    }
                }
            }
            intr.workgroupBarrier();
        }

        pub fn entry() callconv(.{ .spirv_kernel = .{ .x = FBLK_X, .y = FBLK_Y, .z = 1 } }) void {
            @setEvalBranchQuota(20000);
            const nlm_s = spirv.specConst(u32, 4, sh.SpecId.nlm_s);
            const nlm_d = spirv.specConst(u32, 1, sh.SpecId.nlm_d);
            const nlm_ref = spirv.specConst(u32, 0, sh.SpecId.nlm_ref);
            const nlm_chans = spirv.specConst(u32, 1, sh.SpecId.nlm_chans);
            const wmode = spirv.specConst(u32, 0, sh.SpecId.wmode);
            const fdw = spirv.specConst(u32, 43, sh.SpecId.fdw);
            const fhsw = spirv.specConst(u32, 35, sh.SpecId.fhsw);
            const frw = spirv.specConst(u32, 34, sh.SpecId.frw);
            const off_hsum = spirv.specConst(u32, 1806, sh.SpecId.off_hsum);
            const direct_mode = spirv.specConst(u32, 0, sh.SpecId.direct_mode);
            const src_fmt = spirv.specConst(u32, 0, sh.SpecId.src_fmt);
            const fa = spirv.specConst(u32, 2, sh.SpecId.fa);
            const fa_i: i32 = @bitCast(fa);

            const lx: u32 = spirv.local_invocation_id[0];
            const ly: u32 = spirv.local_invocation_id[1];
            const lid: u32 = ly * FBLK_X + lx;
            const gx0: i32 = @bitCast(spirv.workgroup_id[0] * FBLK_X);
            const gy0: i32 = @bitCast(spirv.workgroup_id[1] * FTH);
            const x_u: u32 = spirv.workgroup_id[0] * FBLK_X + lx;
            const x_i: i32 = @bitCast(x_u);
            const y_base: u32 = spirv.workgroup_id[1] * FTH + ly * FVRT;
            const w_i: i32 = @bitCast(pc.w);
            const h_i: i32 = @bitCast(pc.h);
            const pad_i: i32 = @bitCast(pc.pad);
            const d_i: i32 = @bitCast(nlm_d);
            const tile_interior: bool = gx0 >= fa_i and gx0 + @as(i32, FBLK_X) + fa_i <= w_i and
                gy0 >= fa_i and gy0 + @as(i32, FTH) + fa_i <= h_i;

            const u1w = bda.Ptr(f32){ .addr = pc.u1w_addr };
            const u1p = bda.Ptr(f32){ .addr = pc.u1_addr };
            const aq = bda.Ptr(i32){ .addr = pc.aq_addr };

            var acc0: [FVRT]f32 = @splat(0.0);
            var acc1: [FVRT]f32 = @splat(0.0);
            var acc2: [FVRT]f32 = @splat(0.0);
            var accw: [FVRT]f32 = @splat(0.0);
            var u5v: [FVRT]f32 = @splat(@as(f32, 0x1p-23));

            var b: u32 = 0;
            while (b < pc.q_cnt) : (b += 1) {
                const rrow: u32 = (pc.q_base + b) * 8;
                const qx: i32 = aq.load(rrow + 0);
                const qy: i32 = aq.load(rrow + 1);
                const qz: i32 = aq.load(rrow + 2);
                // Importance weight of a pruned-ring candidate (`2.0` stands in for its dropped checkerboard
                // neighbour, `1.0` in the dense core). `u5v` (centre weight) keeps the raw per-candidate max.
                const imp: f32 = @bitCast(aq.load(rrow + 5));

                if (nlm_d > 0 and qz != 0) {
                    // For `d == 1`, `qz` in `aq_list` is always `-1`; folding it eliminates every
                    // layer address/stride branch on both passes.
                    const qz_eff: i32 = if (nlm_d == 1) -1 else qz;
                    inline for (0..2) |pass| {
                        const t_reg: i32 = if (pass == 0) d_i else d_i - qz_eff;
                        const ox_reg: i32 = if (pass == 0) gx0 else gx0 - qx;
                        const oy_reg: i32 = if (pass == 0) gy0 else gy0 - qy;
                        const w_reg = nlmRegionDirectReg(direct_mode, src_fmt, u1w, nlm_s, nlm_ref, nlm_chans, wmode, fa, fdw, fhsw, off_hsum, t_reg, qz_eff, qx, qy, ox_reg, oy_reg, lx, ly, lid);

                        if (x_u < pc.w) {
                            const acc_t: i32 = if (pass == 0) d_i + qz_eff else d_i - qz_eff;
                            const dx: i32 = if (pass == 0) qx else -qx;
                            const dy: i32 = if (pass == 0) qy else -qy;
                            if (direct_mode != 0) {
                                const p0: u64 = directPlaneAddr(direct_mode, pc.u1_addr, nlm_chans, acc_t, 0);
                                const st: u32 = directPlaneStride(direct_mode, pc.u1_addr, nlm_chans, acc_t, 0);
                                const p1: u64 = if (nlm_chans >= 2) directPlaneAddr(direct_mode, pc.u1_addr, nlm_chans, acc_t, 1) else 0;
                                const p2: u64 = if (nlm_chans >= 3) directPlaneAddr(direct_mode, pc.u1_addr, nlm_chans, acc_t, 2) else 0;

                                if (tile_interior) {
                                    const xs_u: u32 = @bitCast(x_i + dx);
                                    inline for (0..FVRT) |ri| {
                                        const y_i: i32 = @bitCast(y_base + @as(u32, @intCast(ri)));
                                        const s_idx: u32 = @as(u32, @bitCast(y_i + dy)) * st + xs_u;
                                        u5v[ri] = @max(w_reg[ri], u5v[ri]);
                                        const wv = w_reg[ri] * imp;
                                        acc0[ri] = intr.fma(wv, loadDirectRaw(src_fmt, p0, s_idx), acc0[ri]);
                                        if (nlm_chans >= 2) acc1[ri] = intr.fma(wv, loadDirectRaw(src_fmt, p1, s_idx), acc1[ri]);
                                        if (nlm_chans >= 3) acc2[ri] = intr.fma(wv, loadDirectRaw(src_fmt, p2, s_idx), acc2[ri]);
                                        accw[ri] += wv;
                                    }
                                } else {
                                    const xs: i32 = x_i + dx;
                                    const x_in: bool = xs >= 0 and xs < w_i;
                                    inline for (0..FVRT) |ri| {
                                        const y_u: u32 = y_base + @as(u32, @intCast(ri));
                                        if (y_u < pc.h) {
                                            const y_i: i32 = @bitCast(y_u);
                                            const ys: i32 = y_i + dy;
                                            const in_s: bool = x_in and ys >= 0 and ys < h_i;
                                            if (pass == 0 or in_s) {
                                                u5v[ri] = @max(w_reg[ri], u5v[ri]);
                                                const wv = w_reg[ri] * imp;
                                                accw[ri] += wv;
                                                if (in_s) {
                                                    const s_idx: u32 = @as(u32, @bitCast(ys)) * st + @as(u32, @bitCast(xs));
                                                    acc0[ri] = intr.fma(wv, loadDirectRaw(src_fmt, p0, s_idx), acc0[ri]);
                                                    if (nlm_chans >= 2) acc1[ri] = intr.fma(wv, loadDirectRaw(src_fmt, p1, s_idx), acc1[ri]);
                                                    if (nlm_chans >= 3) acc2[ri] = intr.fma(wv, loadDirectRaw(src_fmt, p2, s_idx), acc2[ri]);
                                                }
                                            }
                                        }
                                    }
                                }
                            } else {
                                const acc_layer: u32 = @as(u32, @bitCast(acc_t)) * pc.u1_layer;
                                const xs: i32 = x_i + dx;
                                const x_in: bool = xs >= 0 and xs < w_i;
                                const cx_s: u32 = @bitCast(xs + pad_i);
                                inline for (0..FVRT) |ri| {
                                    const y_u: u32 = y_base + @as(u32, @intCast(ri));
                                    if (y_u < pc.h) {
                                        const y_i: i32 = @bitCast(y_u);
                                        const ys: i32 = y_i + dy;
                                        if (pass == 0 or (x_in and ys >= 0 and ys < h_i)) {
                                            u5v[ri] = @max(w_reg[ri], u5v[ri]);
                                            const wv = w_reg[ri] * imp;
                                            const idx: u32 = acc_layer + @as(u32, @bitCast(ys + pad_i)) * pc.pstride + cx_s;
                                            acc0[ri] = intr.fma(wv, u1p.load(idx), acc0[ri]);
                                            if (nlm_chans >= 2) acc1[ri] = intr.fma(wv, u1p.load(pc.u1_plane + idx), acc1[ri]);
                                            if (nlm_chans >= 3) acc2[ri] = intr.fma(wv, u1p.load(2 * pc.u1_plane + idx), acc2[ri]);
                                            accw[ri] += wv;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    // No trailing barrier needed: `dist` (`smem[0..dist_sz)`) was last read before Pass 1 Step 2's barrier.
                } else {
                    // Spatial pair (`qz == 0`): one shared weight region aliased at `smem[0..]`.
                    const ox: i32 = gx0 + @min(@as(i32, 0), -qx);
                    const oy: i32 = gy0 + @min(@as(i32, 0), -qy);
                    const aqx: u32 = @bitCast(common.absI32(qx));
                    const aqy: u32 = @bitCast(common.absI32(qy));
                    nlmRegionSpatial(direct_mode, src_fmt, u1w, nlm_s, nlm_ref, nlm_chans, wmode, fa, fdw, fhsw, off_hsum, d_i, qx, qy, ox, oy, FBLK_X + aqx, FTH + aqy, lx, ly, lid, frw);

                    if (x_u < pc.w) {
                        if (direct_mode != 0) {
                            const c0: u64 = directPlaneAddr(direct_mode, pc.u1_addr, nlm_chans, d_i, 0);
                            const st: u32 = directPlaneStride(direct_mode, pc.u1_addr, nlm_chans, d_i, 0);
                            const c1: u64 = if (nlm_chans >= 2) directPlaneAddr(direct_mode, pc.u1_addr, nlm_chans, d_i, 1) else 0;
                            const c2: u64 = if (nlm_chans >= 3) directPlaneAddr(direct_mode, pc.u1_addr, nlm_chans, d_i, 2) else 0;

                            if (tile_interior) {
                                const xp_u: u32 = @bitCast(x_i + qx);
                                const xm_u: u32 = @bitCast(x_i - qx);
                                const wx_c: u32 = @bitCast(x_i - ox);
                                const wx_m: u32 = @bitCast(x_i - qx - ox);
                                inline for (0..FVRT) |ri| {
                                    const y_i: i32 = @bitCast(y_base + @as(u32, @intCast(ri)));
                                    const p_idx: u32 = @as(u32, @bitCast(y_i + qy)) * st + xp_u;
                                    const m_idx: u32 = @as(u32, @bitCast(y_i - qy)) * st + xm_u;
                                    const w_c0 = smem.*[@as(u32, @bitCast(y_i - oy)) * frw + wx_c];
                                    const w_mq0 = smem.*[@as(u32, @bitCast(y_i - qy - oy)) * frw + wx_m];
                                    u5v[ri] = @max(w_c0, @max(w_mq0, u5v[ri]));
                                    const w_c = w_c0 * imp;
                                    const w_mq = w_mq0 * imp;
                                    acc0[ri] = intr.fma(w_mq, loadDirectRaw(src_fmt, c0, m_idx), intr.fma(w_c, loadDirectRaw(src_fmt, c0, p_idx), acc0[ri]));
                                    if (nlm_chans >= 2) {
                                        acc1[ri] = intr.fma(w_mq, loadDirectRaw(src_fmt, c1, m_idx), intr.fma(w_c, loadDirectRaw(src_fmt, c1, p_idx), acc1[ri]));
                                    }
                                    if (nlm_chans >= 3) {
                                        acc2[ri] = intr.fma(w_mq, loadDirectRaw(src_fmt, c2, m_idx), intr.fma(w_c, loadDirectRaw(src_fmt, c2, p_idx), acc2[ri]));
                                    }
                                    accw[ri] += (w_c + w_mq);
                                }
                            } else {
                                const xp: i32 = x_i + qx;
                                const xm: i32 = x_i - qx;
                                const xp_in: bool = xp >= 0 and xp < w_i;
                                const xm_in: bool = xm >= 0 and xm < w_i;
                                const wx_c: u32 = @bitCast(x_i - ox);
                                inline for (0..FVRT) |ri| {
                                    const y_u: u32 = y_base + @as(u32, @intCast(ri));
                                    if (y_u < pc.h) {
                                        const y_i: i32 = @bitCast(y_u);
                                        const w_c0 = smem.*[@as(u32, @bitCast(y_i - oy)) * frw + wx_c];
                                        const ym: i32 = y_i - qy;
                                        const in_m: bool = xm_in and ym >= 0 and ym < h_i;
                                        const w_mq0: f32 = if (in_m)
                                            smem.*[@as(u32, @bitCast(ym - oy)) * frw + @as(u32, @bitCast(xm - ox))]
                                        else
                                            0.0;
                                        u5v[ri] = @max(w_c0, @max(w_mq0, u5v[ri]));
                                        const w_c = w_c0 * imp;
                                        const w_mq = w_mq0 * imp;
                                        accw[ri] += (w_c + w_mq);
                                        const yp: i32 = y_i + qy;
                                        if (xp_in and yp >= 0 and yp < h_i) {
                                            const p_idx: u32 = @as(u32, @bitCast(yp)) * st + @as(u32, @bitCast(xp));
                                            acc0[ri] = intr.fma(w_c, loadDirectRaw(src_fmt, c0, p_idx), acc0[ri]);
                                            if (nlm_chans >= 2) acc1[ri] = intr.fma(w_c, loadDirectRaw(src_fmt, c1, p_idx), acc1[ri]);
                                            if (nlm_chans >= 3) acc2[ri] = intr.fma(w_c, loadDirectRaw(src_fmt, c2, p_idx), acc2[ri]);
                                        }
                                        if (in_m) {
                                            const m_idx: u32 = @as(u32, @bitCast(ym)) * st + @as(u32, @bitCast(xm));
                                            acc0[ri] = intr.fma(w_mq, loadDirectRaw(src_fmt, c0, m_idx), acc0[ri]);
                                            if (nlm_chans >= 2) acc1[ri] = intr.fma(w_mq, loadDirectRaw(src_fmt, c1, m_idx), acc1[ri]);
                                            if (nlm_chans >= 3) acc2[ri] = intr.fma(w_mq, loadDirectRaw(src_fmt, c2, m_idx), acc2[ri]);
                                        }
                                    }
                                }
                            }
                        } else {
                            const c_layer: u32 = @as(u32, @bitCast(d_i)) * pc.u1_layer;
                            const xm: i32 = x_i - qx;
                            const xm_in: bool = xm >= 0 and xm < w_i;
                            const wx_c: u32 = @bitCast(x_i - ox);
                            const cx_p: u32 = @bitCast(x_i + pad_i + qx);
                            const cx_m: u32 = @bitCast(xm + pad_i);
                            inline for (0..FVRT) |ri| {
                                const y_u: u32 = y_base + @as(u32, @intCast(ri));
                                if (y_u < pc.h) {
                                    const y_i: i32 = @bitCast(y_u);
                                    const w_c0 = smem.*[@as(u32, @bitCast(y_i - oy)) * frw + wx_c];
                                    const ym: i32 = y_i - qy;
                                    const w_mq0: f32 = if (xm_in and ym >= 0 and ym < h_i)
                                        smem.*[@as(u32, @bitCast(ym - oy)) * frw + @as(u32, @bitCast(xm - ox))]
                                    else
                                        0.0;
                                    u5v[ri] = @max(w_c0, @max(w_mq0, u5v[ri]));
                                    const w_c = w_c0 * imp;
                                    const w_mq = w_mq0 * imp;
                                    const pq: u32 = c_layer + @as(u32, @bitCast(y_i + pad_i + qy)) * pc.pstride + cx_p;
                                    const mq: u32 = c_layer + @as(u32, @bitCast(ym + pad_i)) * pc.pstride + cx_m;
                                    acc0[ri] = intr.fma(w_mq, u1p.load(mq), intr.fma(w_c, u1p.load(pq), acc0[ri]));
                                    if (nlm_chans >= 2) {
                                        acc1[ri] = intr.fma(w_mq, u1p.load(pc.u1_plane + mq), intr.fma(w_c, u1p.load(pc.u1_plane + pq), acc1[ri]));
                                    }
                                    if (nlm_chans >= 3) {
                                        acc2[ri] = intr.fma(w_mq, u1p.load(2 * pc.u1_plane + mq), intr.fma(w_c, u1p.load(2 * pc.u1_plane + pq), acc2[ri]));
                                    }
                                    accw[ri] += (w_c + w_mq);
                                }
                            }
                        }
                    }
                    if (b + 1 < pc.q_cnt) intr.workgroupBarrier();
                }
            }

            if (x_u >= pc.w) return;
            if (direct_mode != 0) {
                const c0: u64 = directPlaneAddr(direct_mode, pc.u1_addr, nlm_chans, d_i, 0);
                const st: u32 = directPlaneStride(direct_mode, pc.u1_addr, nlm_chans, d_i, 0);
                const c1: u64 = if (nlm_chans >= 2) directPlaneAddr(direct_mode, pc.u1_addr, nlm_chans, d_i, 1) else 0;
                const c2: u64 = if (nlm_chans >= 3) directPlaneAddr(direct_mode, pc.u1_addr, nlm_chans, d_i, 2) else 0;

                inline for (0..FVRT) |ri| {
                    const y_u: u32 = y_base + @as(u32, @intCast(ri));
                    if (y_u < pc.h) {
                        const og: u32 = y_u * pc.out_stride + x_u;
                        const c_idx: u32 = y_u * st + x_u;
                        const m: f32 = pc.wref * u5v[ri];
                        const den: f32 = m + accw[ri];
                        const inv_den: f32 = 1.0 / den;
                        const v0 = intr.fma(loadDirectRaw(src_fmt, c0, c_idx), m, acc0[ri]) * inv_den;
                        storeDirectRaw(src_fmt, pc.out0_addr, og, v0);
                        if (nlm_chans >= 2) {
                            const v1 = intr.fma(loadDirectRaw(src_fmt, c1, c_idx), m, acc1[ri]) * inv_den;
                            storeDirectRaw(src_fmt, pc.out1_addr, og, v1);
                        }
                        if (nlm_chans >= 3) {
                            const v2 = intr.fma(loadDirectRaw(src_fmt, c2, c_idx), m, acc2[ri]) * inv_den;
                            storeDirectRaw(src_fmt, pc.out2_addr, og, v2);
                        }
                    }
                }
            } else {
                inline for (0..FVRT) |ri| {
                    const y_u: u32 = y_base + @as(u32, @intCast(ri));
                    if (y_u < pc.h) {
                        const og: u32 = y_u * pc.out_stride + x_u;
                        const m: f32 = pc.wref * u5v[ri];
                        const uc: u32 = nlm_d * pc.u1_layer + (y_u + pc.pad) * pc.pstride + (x_u + pc.pad);
                        const den: f32 = m + accw[ri];
                        const inv_den: f32 = 1.0 / den;
                        const v0 = intr.fma(u1p.load(uc), m, acc0[ri]) * inv_den;
                        common.storeDynamic(pc.fmt, pc.out0_addr, og, v0);
                        if (nlm_chans >= 2) {
                            const v1 = intr.fma(u1p.load(pc.u1_plane + uc), m, acc1[ri]) * inv_den;
                            common.storeDynamic(pc.fmt, pc.out1_addr, og, v1);
                        }
                        if (nlm_chans >= 3) {
                            const v2 = intr.fma(u1p.load(2 * pc.u1_plane + uc), m, acc2[ri]) * inv_den;
                            common.storeDynamic(pc.fmt, pc.out2_addr, og, v2);
                        }
                    }
                }
            }
        }
    };
}
