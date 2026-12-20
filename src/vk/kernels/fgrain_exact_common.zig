//! Shared FGrain bit-exact tile kernel (`mode=1` `exact_body`).
//!
//! Parameterized by `max_words` (`12` for `sm32k` <= 32 KiB -> 2 blocks/SM when `n_eff <= 384`,
//! `25` for `sm48k` <= 48 KiB -> 1 single chunk for default `num_iterations = 800`) and `big_mode`:
//! - `0`: bucketed small-grain path (`nbuck > 1`, `cand_r < 0.45`, 1 pixel per candidate)
//! - `1`: unbucketed `cand_r < 1.0` path (`nbuck == 1`, warp-uniform `s_xy[l]` broadcast, at most 2x2
//!        pixels with subgroupAny skip on the rare 2nd x/y pixel, 32-wide `s_h` hit queue -> `commitBit`)
//! - `2`: general unbucketed `cand_r >= 1.0` path (`nbuck == 1`, arbitrary `(px0..px1, py0..py1)`)

const std = @import("std");
const spirv = std.spirv;
const gpu = @import("gpu");
const bda = gpu.bda;
const intr = gpu.intr;
const common = @import("fgrain_common.zig");
const sh = @import("shared").fgrain;

inline fn seenCell(ix: i32, iy: i32, xgs: f32, ygs: f32, r: f32, inv_r: f32, ag: f32, thr: f32) bool {
    const x_start: i32 = @intFromFloat(inv_r * (xgs - r));
    const x_end: i32 = @intFromFloat(@ceil(inv_r * (xgs + r)));
    const y_start: i32 = @intFromFloat(inv_r * (ygs - r));
    const y_end: i32 = @intFromFloat(@ceil(inv_r * (ygs + r)));
    var ok = false;
    if (ix >= x_start and ix <= x_end and iy >= y_start and iy <= y_end) {
        const cxf = @as(f32, @floatFromInt(ix)) * ag;
        const ddx = @max(@max(cxf - xgs, xgs - (cxf + ag)), 0.0);
        const ddx2 = ddx * ddx;
        if (ddx2 < thr) {
            const cyf = @as(f32, @floatFromInt(iy)) * ag;
            const ddy = @max(@max(cyf - ygs, ygs - (cyf + ag)), 0.0);
            ok = intr.fma(ddy, ddy, ddx2) < thr;
        }
    }
    return ok;
}

pub fn ExactKernel(
    comptime big_mode: u32,
    comptime s_bits: anytype,
    comptime s_qx: *addrspace(.shared) [sh.exact_warps * sh.exact_q]f32,
    comptime s_qy: *addrspace(.shared) [sh.exact_warps * sh.exact_q]f32,
    comptime s_qixy: *addrspace(.shared) [sh.exact_warps * sh.exact_q]u32,
    comptime s_h: *addrspace(.shared) [sh.exact_warps * sh.exact_hq]u32,
    comptime s_xy: anytype,
    comptime pc: *addrspace(.push_constant) const sh.PushExact,
) type {
    return struct {
        inline fn commitBit(
            gix: i32,
            giy: i32,
            k: u32,
            px: i32,
            py: i32,
            tx0: i32,
            ty0: i32,
            sigma: f32,
            r: f32,
            inv_r: f32,
            ag: f32,
            thr: f32,
        ) void {
            const o = s_xy[k];
            const xgs = intr.fma(o[0], sigma, @as(f32, @floatFromInt(px)));
            const ygs = intr.fma(o[1], sigma, @as(f32, @floatFromInt(py)));
            if (seenCell(gix, giy, xgs, ygs, r, inv_r, ag, thr)) {
                const pix: u32 = @bitCast((py - ty0) * @as(i32, sh.exact_tile) + (px - tx0));
                const word_idx = (k >> 5) * sh.exact_npx + pix;
                const bit_mask: u32 = @as(u32, 1) << @truncate(k & 31);
                _ = intr.atomicOrSharedU32(&s_bits[word_idx], bit_mask);
            }
        }

        inline fn pushHit(
            hit: bool,
            k: u32,
            pix: u32,
            lane: u32,
            lane_mask: u32,
            q_base: u32,
            hq_base: u32,
            hn: *u32,
            tx0: i32,
            ty0: i32,
            cx0: i32,
            cy0: i32,
            sigma: f32,
            r: f32,
            inv_r: f32,
            ag: f32,
            thr: f32,
        ) void {
            const mask = intr.subgroupBallotU32(hit);
            if (hit) {
                const pos = hn.* + intr.popCount(mask & lane_mask);
                s_h[hq_base + pos] = (k << 16) | (lane << 8) | pix;
            }
            hn.* += intr.popCount(mask);
            if (hn.* >= 32) {
                intr.subgroupBarrier();
                hn.* -= 32;
                const packed_h = s_h[hq_base + hn.* + lane];
                const hk = packed_h >> 16;
                const hg = (packed_h >> 8) & 0xFF;
                const hpix = packed_h & 0xFF;
                const packed_ixy = s_qixy[q_base + hg];
                commitBit(
                    cx0 + @as(i32, @bitCast(packed_ixy & 0xFFFF)),
                    cy0 + @as(i32, @bitCast(packed_ixy >> 16)),
                    hk,
                    tx0 + @as(i32, @bitCast(hpix & (sh.exact_tile - 1))),
                    ty0 + @as(i32, @bitCast(hpix >> 4)),
                    tx0,
                    ty0,
                    sigma,
                    r,
                    inv_r,
                    ag,
                    thr,
                );
                intr.subgroupBarrier();
            }
        }

        inline fn drainHits(
            hn: u32,
            lane: u32,
            q_base: u32,
            hq_base: u32,
            tx0: i32,
            ty0: i32,
            cx0: i32,
            cy0: i32,
            sigma: f32,
            r: f32,
            inv_r: f32,
            ag: f32,
            thr: f32,
        ) void {
            if (hn > 0) {
                intr.subgroupBarrier();
                if (lane < hn) {
                    const packed_h = s_h[hq_base + lane];
                    const hk = packed_h >> 16;
                    const hg = (packed_h >> 8) & 0xFF;
                    const hpix = packed_h & 0xFF;
                    const packed_ixy = s_qixy[q_base + hg];
                    commitBit(
                        cx0 + @as(i32, @bitCast(packed_ixy & 0xFFFF)),
                        cy0 + @as(i32, @bitCast(packed_ixy >> 16)),
                        hk,
                        tx0 + @as(i32, @bitCast(hpix & (sh.exact_tile - 1))),
                        ty0 + @as(i32, @bitCast(hpix >> 4)),
                        tx0,
                        ty0,
                        sigma,
                        r,
                        inv_r,
                        ag,
                        thr,
                    );
                }
            }
        }

        inline fn processQueue(
            n: u32,
            cn: u32,
            lane: u32,
            lane_mask: u32,
            q_base: u32,
            hq_base: u32,
            cstart_off: u32,
            cidx_off: u32,
            lstart_ptr: bda.Ptr(@Vector(2, u32)),
            lidx32_ptr: bda.Ptr(u32),
            tx0: i32,
            ty0: i32,
            tx1: i32,
            ty1: i32,
            cx0: i32,
            cy0: i32,
            r: f32,
            r2: f32,
            thr: f32,
            inv_r: f32,
            ag: f32,
            sigma: f32,
            nbuck: i32,
        ) void {
            const has = lane < n;
            var gx: f32 = 0.0;
            var gy: f32 = 0.0;
            var l: u32 = 0;
            var l_end: u32 = 0;
            if (has) {
                const slot = q_base + lane;
                gx = s_qx[slot];
                gy = s_qy[slot];
                if (comptime big_mode != 0) {
                    l = 0;
                    l_end = cn;
                } else {
                    const fx = gx - @floor(gx);
                    const fy = gy - @floor(gy);
                    const nbf: f32 = @floatFromInt(nbuck);
                    const bx: i32 = @min(@as(i32, @intFromFloat(@floor(fx * nbf))), nbuck - 1);
                    const by: i32 = @min(@as(i32, @intFromFloat(@floor(fy * nbf))), nbuck - 1);
                    const b: u32 = @bitCast(by * nbuck + bx);
                    const se = lstart_ptr.load(cstart_off + b);
                    l = se[0];
                    l_end = se[1];
                }
            }

            if (comptime big_mode != 0) {
                while (l < l_end) : (l += 1) {
                    const k: u32 = l;
                    const o = s_xy[k];
                    const ox = o[0];
                    const oy = o[1];
                    const cx = gx - sigma * ox;
                    const cy = gy - sigma * oy;
                    const px0: i32 = @max(@as(i32, @intFromFloat(@ceil(cx - pc.cand_r))), tx0);
                    const px1: i32 = @min(@as(i32, @intFromFloat(@floor(cx + pc.cand_r))), tx1);
                    const py0: i32 = @max(@as(i32, @intFromFloat(@ceil(cy - pc.cand_r))), ty0);
                    const py1: i32 = @min(@as(i32, @intFromFloat(@floor(cy + pc.cand_r))), ty1);
                    var py: i32 = py0;
                    while (py <= py1) : (py += 1) {
                        var px: i32 = px0;
                        while (px <= px1) : (px += 1) {
                            const xgs = intr.fma(ox, sigma, @as(f32, @floatFromInt(px)));
                            const ygs = intr.fma(oy, sigma, @as(f32, @floatFromInt(py)));
                            const dx = gx - xgs;
                            const dy = gy - ygs;
                            if (intr.fma(dx, dx, dy * dy) < r2) {
                                const pix: u32 = @bitCast((py - ty0) * @as(i32, sh.exact_tile) + (px - tx0));
                                const word_idx = (k >> 5) * sh.exact_npx + pix;
                                const bit_mask: u32 = @as(u32, 1) << @truncate(k & 31);
                                if ((s_bits[word_idx] & bit_mask) == 0) {
                                    const packed_ixy = s_qixy[q_base + lane];
                                    const gix = cx0 + @as(i32, @bitCast(packed_ixy & 0xFFFF));
                                    const giy = cy0 + @as(i32, @bitCast(packed_ixy >> 16));
                                    if (seenCell(gix, giy, xgs, ygs, r, inv_r, ag, thr)) {
                                        _ = intr.atomicOrSharedU32(&s_bits[word_idx], bit_mask);
                                    }
                                }
                            }
                        }
                    }
                }
            } else {
                const tx0_f: f32 = @floatFromInt(tx0);
                const ty0_f: f32 = @floatFromInt(ty0);
                const tx1_f: f32 = @floatFromInt(tx1);
                const ty1_f: f32 = @floatFromInt(ty1);
                const cidx32_ptr = lidx32_ptr.offsetBytes(cidx_off << 1);
                var hn: u32 = 0;
                while (intr.subgroupAny(l < l_end)) {
                    var hit0 = false;
                    var hit1 = false;
                    var k0: u32 = 0;
                    var k1: u32 = 0;
                    var pix0: u32 = 0;
                    var pix1: u32 = 0;

                    if (l < l_end) {
                        const packed_k = cidx32_ptr.load(l >> 1);
                        k0 = packed_k & 0xFFFF;
                        const o0 = s_xy[k0];
                        const ox0 = o0[0];
                        const oy0 = o0[1];
                        const px0_f = intr.roundEven(intr.fma(-sigma, ox0, gx));
                        const py0_f = intr.roundEven(intr.fma(-sigma, oy0, gy));
                        if (px0_f >= tx0_f and px0_f <= tx1_f and py0_f >= ty0_f and py0_f <= ty1_f) {
                            const dx0 = gx - intr.fma(ox0, sigma, px0_f);
                            const dy0 = gy - intr.fma(oy0, sigma, py0_f);
                            if (intr.fma(dx0, dx0, dy0 * dy0) < r2) {
                                const px_rel: u32 = @intFromFloat(px0_f - tx0_f);
                                const py_rel: u32 = @intFromFloat(py0_f - ty0_f);
                                const pix = (py_rel << 4) | px_rel;
                                const word_idx = (k0 >> 5) * sh.exact_npx + pix;
                                const bit_mask: u32 = @as(u32, 1) << @truncate(k0 & 31);
                                if ((s_bits[word_idx] & bit_mask) == 0) {
                                    pix0 = pix;
                                    hit0 = true;
                                }
                            }
                        }

                        if (l + 1 < l_end) {
                            k1 = packed_k >> 16;
                            const o1 = s_xy[k1];
                            const ox1 = o1[0];
                            const oy1 = o1[1];
                            const px1_f = intr.roundEven(intr.fma(-sigma, ox1, gx));
                            const py1_f = intr.roundEven(intr.fma(-sigma, oy1, gy));
                            if (px1_f >= tx0_f and px1_f <= tx1_f and py1_f >= ty0_f and py1_f <= ty1_f) {
                                const dx1 = gx - intr.fma(ox1, sigma, px1_f);
                                const dy1 = gy - intr.fma(oy1, sigma, py1_f);
                                if (intr.fma(dx1, dx1, dy1 * dy1) < r2) {
                                    const px_rel: u32 = @intFromFloat(px1_f - tx0_f);
                                    const py_rel: u32 = @intFromFloat(py1_f - ty0_f);
                                    const pix = (py_rel << 4) | px_rel;
                                    const word_idx = (k1 >> 5) * sh.exact_npx + pix;
                                    const bit_mask: u32 = @as(u32, 1) << @truncate(k1 & 31);
                                    if ((s_bits[word_idx] & bit_mask) == 0) {
                                        pix1 = pix;
                                        hit1 = true;
                                    }
                                }
                            }
                        }
                    }
                    l += 2;

                    pushHit(hit0, k0, pix0, lane, lane_mask, q_base, hq_base, &hn, tx0, ty0, cx0, cy0, sigma, r, inv_r, ag, thr);
                    pushHit(hit1, k1, pix1, lane, lane_mask, q_base, hq_base, &hn, tx0, ty0, cx0, cy0, sigma, r, inv_r, ag, thr);
                }
                drainHits(hn, lane, q_base, hq_base, tx0, ty0, cx0, cy0, sigma, r, inv_r, ag, thr);
            }
            intr.subgroupBarrier();
        }

        pub fn entry() callconv(.{ .spirv_kernel = .{ .x = sh.exact_threads, .y = 1, .z = 1 } }) void {
            const tid = spirv.local_invocation_id[0];
            const lane = tid & 31;
            const warp = tid >> 5;
            const q_base = warp * sh.exact_q;
            const hq_base = warp * sh.exact_hq;

            const tx0: i32 = @bitCast(spirv.workgroup_id[0] * sh.exact_tile);
            const ty0: i32 = @bitCast(spirv.workgroup_id[1] * sh.exact_tile);
            const tx1: i32 = @min(tx0 + @as(i32, sh.exact_tile), pc.width) - 1;
            const ty1: i32 = @min(ty0 + @as(i32, sh.exact_tile), pc.height) - 1;

            const inv_r = pc.inv_r;
            const ag = pc.ag;
            const r = pc.r;
            const r2 = r * r;
            const thr = r2 * 1.0001;
            const sigma = pc.sigma;
            const cand_r = pc.cand_r;

            const cx0: i32 = @as(i32, @intFromFloat(@floor((@as(f32, @floatFromInt(tx0)) - pc.reach_x - cand_r) * inv_r))) - 1;
            const cx1: i32 = @as(i32, @intFromFloat(@ceil((@as(f32, @floatFromInt(tx1)) + pc.reach_x + cand_r) * inv_r))) + 1;
            const cy0: i32 = @as(i32, @intFromFloat(@floor((@as(f32, @floatFromInt(ty0)) - pc.reach_y - cand_r) * inv_r))) - 1;
            const cy1: i32 = @as(i32, @intFromFloat(@ceil((@as(f32, @floatFromInt(ty1)) + pc.reach_y + cand_r) * inv_r))) + 1;
            const ncx: u32 = @bitCast(cx1 - cx0 + 1);
            const ncy: u32 = @bitCast(cy1 - cy0 + 1);
            const ncells: u32 = ncx * ncy;

            const src_ptr = bda.Ptr(f32){ .addr = pc.src };
            const dst_ptr = bda.Ptr(f32){ .addr = pc.dst };
            const lam_ptr = bda.Ptr(f32){ .addr = pc.lambda };
            const exp_ptr = bda.Ptr(f32){ .addr = pc.exp_lambda };
            const offs_ptr = bda.Ptr(@Vector(2, f32)){ .addr = pc.offs };
            const lstart_ptr = bda.Ptr(@Vector(2, u32)){ .addr = pc.lstart };
            const lidx32_ptr = bda.Ptr(u32){ .addr = pc.lidx };
            const stride_u: u32 = @bitCast(pc.stride);
            const lane_mask: u32 = (@as(u32, 1) << @truncate(lane)) -% 1;

            var pixel_val: u32 = 0;
            const n_eff: u32 = @bitCast(pc.n_eff);
            const chunk: u32 = @bitCast(pc.chunk);
            const list_len: u32 = @bitCast(pc.list_len);
            const nbuck_u: u32 = @bitCast(pc.nbuck);
            const n_chunks: u32 = (n_eff + chunk - 1) / chunk;

            var c: u32 = 0;
            while (c < n_chunks) : (c += 1) {
                const cn: u32 = @min(chunk, n_eff - c * chunk);
                const cw: u32 = (cn + 31) >> 5;
                var zi: u32 = tid;
                while (zi < cw * sh.exact_npx) : (zi += sh.exact_threads) {
                    s_bits[zi] = 0;
                }
                var oi: u32 = tid;
                while (oi < cn) : (oi += sh.exact_threads) {
                    s_xy[oi] = offs_ptr.load(c * chunk + oi);
                }
                const cstart_off = c * (nbuck_u * nbuck_u);
                const cidx_off = c * list_len;
                intr.workgroupBarrier();

                var qn: u32 = 0;
                const ci0: u32 = warp * 32 + lane;
                var cell_ry: u32 = if (comptime big_mode == 0) ci0 / ncx else 0;
                var cell_rx: u32 = if (comptime big_mode == 0) ci0 - cell_ry * ncx else 0;
                const step_ry: u32 = if (comptime big_mode == 0) sh.exact_threads / ncx else 0;
                const step_rx: u32 = if (comptime big_mode == 0) sh.exact_threads - step_ry * ncx else 0;
                var base_cell: u32 = warp * 32;
                while (base_cell < ncells) : (base_cell += sh.exact_threads) {
                    const ci = base_cell + lane;
                    var n: i32 = 0;
                    var packed_rel: u32 = 0;
                    var ccx: f32 = 0.0;
                    var ccy: f32 = 0.0;
                    var p: common.NoisePrng = .{ .state = 1 };
                    if (ci < ncells) {
                        var rx_cur: u32 = undefined;
                        var ry_cur: u32 = undefined;
                        if (comptime big_mode == 0) {
                            rx_cur = cell_rx;
                            ry_cur = cell_ry;
                            cell_ry += step_ry;
                            cell_rx += step_rx;
                            if (cell_rx >= ncx) {
                                cell_rx -= ncx;
                                cell_ry += 1;
                            }
                        } else {
                            ry_cur = ci / ncx;
                            rx_cur = ci - ry_cur * ncx;
                        }
                        packed_rel = (ry_cur << 16) | rx_cur;
                        const iy = cy0 + @as(i32, @bitCast(ry_cur));
                        const ix = cx0 + @as(i32, @bitCast(rx_cur));
                        ccx = ag * @as(f32, @floatFromInt(ix));
                        ccy = ag * @as(f32, @floatFromInt(iy));
                        p = common.NoisePrng.init(common.cellSeed(ix, iy, pc.seed));
                        const px = common.clampRoundCoord(ccx, pc.width);
                        const py = common.clampRoundCoord(ccy, pc.height);
                        const idx = common.sampleIndex(src_ptr.load(py * stride_u + px));
                        n = common.randPoissonLazy(&p, lam_ptr, exp_ptr, idx);
                    }
                    while (intr.subgroupAny(n > 0)) {
                        const has = n > 0;
                        var gx: f32 = 0.0;
                        var gy: f32 = 0.0;
                        if (has) {
                            gx = intr.fma(p.uniform01(), ag, ccx);
                            gy = intr.fma(p.uniform01(), ag, ccy);
                            n -= 1;
                        }
                        const mask = intr.subgroupBallotU32(has);
                        if (has) {
                            const pos = q_base + qn + intr.popCount(mask & lane_mask);
                            s_qx[pos] = gx;
                            s_qy[pos] = gy;
                            s_qixy[pos] = packed_rel;
                        }
                        qn += intr.popCount(mask);
                        if (qn >= 32) {
                            intr.subgroupBarrier();
                            qn -= 32;
                            processQueue(
                                32,
                                cn,
                                lane,
                                lane_mask,
                                q_base + qn,
                                hq_base,
                                cstart_off,
                                cidx_off,
                                lstart_ptr,
                                lidx32_ptr,
                                tx0,
                                ty0,
                                tx1,
                                ty1,
                                cx0,
                                cy0,
                                r,
                                r2,
                                thr,
                                inv_r,
                                ag,
                                sigma,
                                pc.nbuck,
                            );
                        }
                    }
                }
                if (qn > 0) {
                    intr.subgroupBarrier();
                    processQueue(
                        qn,
                        cn,
                        lane,
                        lane_mask,
                        q_base,
                        hq_base,
                        cstart_off,
                        cidx_off,
                        lstart_ptr,
                        lidx32_ptr,
                        tx0,
                        ty0,
                        tx1,
                        ty1,
                        cx0,
                        cy0,
                        r,
                        r2,
                        thr,
                        inv_r,
                        ag,
                        sigma,
                        pc.nbuck,
                    );
                }
                intr.workgroupBarrier();

                if (tid < sh.exact_npx) {
                    var w: u32 = 0;
                    while (w < cw) : (w += 1) {
                        pixel_val += intr.popCount(s_bits[w * sh.exact_npx + tid]);
                    }
                }
                intr.workgroupBarrier();
            }

            const total_val = pixel_val * @as(u32, @bitCast(pc.mult));
            const ox: i32 = tx0 + @as(i32, @bitCast(tid & (sh.exact_tile - 1)));
            const oy: i32 = ty0 + @as(i32, @bitCast(tid / sh.exact_tile));
            if (tid < sh.exact_npx and ox < pc.width and oy < pc.height) {
                const ou: u32 = @bitCast(ox);
                const ov: u32 = @bitCast(oy);
                dst_ptr.store(ov * stride_u + ou, @as(f32, @floatFromInt(total_val)) / @as(f32, @floatFromInt(pc.num_iterations)));
            }
        }
    };
}
