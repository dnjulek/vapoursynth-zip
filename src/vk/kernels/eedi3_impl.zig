//! Comptime-parameterized `interp` / `interp_hp` SPIR-V kernel implementation for `EEDI3` / `EEDI3H`.
//!
//! Instantiated once per shared-memory tier (`eedi3_interp_{m20,m40}.zig`, `eedi3_interp_hp_{m20,m40}.zig`).
//! Preserves the exact connection cost summation order, K=2 fused DP tie-break chain, and local-staged
//! backtrack of eedi3 for bit-exactness.

const std = @import("std");
const spirv = std.spirv;
const gpu = @import("gpu");
const bda = gpu.bda;
const intr = gpu.intr;
const io = gpu.io;
const sh = @import("shared").eedi3;

const FLTMAX9: f32 = 3.0e38;

inline fn absI32(x: i32) i32 {
    return if (x < 0) -x else x;
}

inline fn loadF(base: bda.Ptr(f32), row_off: u32, idx: i32) f32 {
    const idx_u: u32 = @bitCast(idx);
    return base.load(row_off +% idx_u);
}

const HpColVals = struct {
    v0p: f32,
    v0m: f32,
    v1p: f32,
    v1m: f32,
    g0p: f32,
    g0m: f32,
    vp: f32,
    vm: f32,
};

const NhColVals = struct {
    wp1: f32,
    wp0: f32,
    wp2: f32,
    wm1: f32,
    wm0: f32,
    wm2: f32,
    vp: f32,
    vm: f32,
};

inline fn connCost(
    comptime cn: comptime_int,
    srcpad: bda.Ptr(f32),
    e3p: u32,
    e1p: u32,
    e1n: u32,
    e3n: u32,
    x: i32,
    u: i32,
    pad: i32,
    alpha: f32,
    beta: f32,
    one_minus_ab: f32,
) f32 {
    const two_u = 2 * u;
    const xp = x + pad;
    var sw: f32 = 0.0;
    inline for (0..(2 * cn + 1)) |ki| {
        const k: i32 = @as(i32, @intCast(ki)) - cn;
        const a0 = xp + u + k;
        const b0 = a0 - two_u;
        const a1 = xp + k;
        const b1 = a1 - two_u;
        const a2 = xp + two_u + k;
        const b2 = a2 - two_u;
        sw += @abs(loadF(srcpad, e3p, a0) - loadF(srcpad, e1p, b0)) + @abs(loadF(srcpad, e1p, a0) - loadF(srcpad, e1n, b0)) + @abs(loadF(srcpad, e1n, a0) - loadF(srcpad, e3n, b0));
        sw += @abs(loadF(srcpad, e3p, a1) - loadF(srcpad, e1p, b1)) + @abs(loadF(srcpad, e1p, a1) - loadF(srcpad, e1n, b1)) + @abs(loadF(srcpad, e1n, a1) - loadF(srcpad, e3n, b1));
        sw += @abs(loadF(srcpad, e3p, a2) - loadF(srcpad, e1p, b2)) + @abs(loadF(srcpad, e1p, a2) - loadF(srcpad, e1n, b2)) + @abs(loadF(srcpad, e1n, a2) - loadF(srcpad, e3n, b2));
    }
    const ip = (loadF(srcpad, e1p, xp + u) + loadF(srcpad, e1n, xp - u)) * 0.5;
    const v = @abs(loadF(srcpad, e1p, xp) - ip) + @abs(loadF(srcpad, e1n, xp) - ip);
    return alpha * sw + beta * @as(f32, @floatFromInt(absI32(u))) + one_minus_ab * v;
}

inline fn connCostHp(
    comptime cn: comptime_int,
    srcpad: bda.Ptr(f32),
    hpsrcpad: bda.Ptr(f32),
    e3p: u32,
    e1p: u32,
    e1n: u32,
    e3n: u32,
    xp: i32,
    u: i32,
    alpha3: f32,
    beta255: f32,
    one_minus_ab: f32,
) f32 {
    const uh: i32 = u >> 1;
    const odd: bool = (u & 1) != 0;
    const lo0: i32 = if (odd) (-uh - 1) else -uh;
    var s0: f32 = 0.0;
    var s1: f32 = 0.0;
    var s2: f32 = 0.0;
    inline for (0..(2 * cn + 1)) |ki| {
        const k: i32 = @as(i32, @intCast(ki)) - cn;
        const xk = xp + k;
        const hi = xp + uh + k;
        const lo = xp + lo0 + k;
        const xu = xp + u + k;
        const xmu = xp - u + k;
        s1 += @abs(loadF(srcpad, e3p, xk) - loadF(srcpad, e1p, xmu)) + @abs(loadF(srcpad, e1p, xk) - loadF(srcpad, e1n, xmu)) + @abs(loadF(srcpad, e1n, xk) - loadF(srcpad, e3n, xmu));
        s2 += @abs(loadF(srcpad, e3p, xu) - loadF(srcpad, e1p, xk)) + @abs(loadF(srcpad, e1p, xu) - loadF(srcpad, e1n, xk)) + @abs(loadF(srcpad, e1n, xu) - loadF(srcpad, e3n, xk));
        if (odd) {
            s0 += @abs(loadF(hpsrcpad, e3p, hi) - loadF(hpsrcpad, e1p, lo)) + @abs(loadF(hpsrcpad, e1p, hi) - loadF(hpsrcpad, e1n, lo)) + @abs(loadF(hpsrcpad, e1n, hi) - loadF(hpsrcpad, e3n, lo));
        } else {
            s0 += @abs(loadF(srcpad, e3p, hi) - loadF(srcpad, e1p, lo)) + @abs(loadF(srcpad, e1p, hi) - loadF(srcpad, e1n, lo)) + @abs(loadF(srcpad, e1n, hi) - loadF(srcpad, e3n, lo));
        }
    }
    const bxuh = if (odd) loadF(hpsrcpad, e1p, xp + uh) else loadF(srcpad, e1p, xp + uh);
    const cxlo = if (odd) loadF(hpsrcpad, e1n, xp + lo0) else loadF(srcpad, e1n, xp + lo0);
    const ip = (bxuh + cxlo) * 0.5;
    const v = @abs(loadF(srcpad, e1p, xp) - ip) + @abs(loadF(srcpad, e1n, xp) - ip);
    return alpha3 * (s0 + s1 + s2) + beta255 * @as(f32, @floatFromInt(absI32(u))) * 0.5 + one_minus_ab * v;
}

inline fn storeDynamic(fmt_u: u32, row_addr: u64, x: u32, val: f32) void {
    if (fmt_u == 0) {
        io.storeSample(.u8, row_addr, x, val * 255.0);
    } else if (fmt_u == 1) {
        io.storeSample(.u16, row_addr, x, val * 65535.0);
    } else if (fmt_u == 2) {
        io.storeSample(.f16, row_addr, x, val);
    } else {
        io.storeSample(.f32, row_addr, x, val);
    }
}

inline fn elemBytes(fmt_u: u32) u32 {
    return if (fmt_u == 0) 1 else if (fmt_u == 3) 4 else 2;
}

inline fn bmaskBit(bm: bda.Ptr(u32), x: u32) bool {
    const word = bm.load(x >> 5);
    const sh_amt: u5 = @truncate(x & 31);
    return ((word >> sh_amt) & 1) != 0;
}

/// Extract up to `n` bits (`1 <= n <= 32`) starting at `x0` (`x0 < w`).
inline fn bmaskBitsU32(bm: bda.Ptr(u32), nwords: u32, x0: u32, n: u32) u32 {
    const wi: u32 = x0 >> 5;
    const bit: u32 = x0 & 31;
    const w0: u32 = if (wi < nwords) bm.load(wi) else 0;
    var val: u32 = w0 >> @as(u5, @truncate(bit));
    if (bit + n > 32) {
        if (wi + 1 < nwords) {
            const w1 = bm.load(wi + 1);
            val |= w1 << @as(u5, @truncate(32 - bit));
        }
    }
    const mask: u32 = if (n >= 32) 0xFFFF_FFFF else (@as(u32, 1) << @as(u5, @truncate(n))) - 1;
    return val & mask;
}

/// True iff any bit in `[x0, x0 + len)` is set (`len >= 1`).
inline fn bmaskAnyRange(bm: bda.Ptr(u32), nwords: u32, x0: u32, len: u32) bool {
    const end_x: u32 = x0 + len - 1;
    const w_lo: u32 = x0 >> 5;
    const w_hi: u32 = @min(end_x >> 5, nwords - 1);
    const lo_mask: u32 = @as(u32, 0xFFFF_FFFF) << @as(u5, @truncate(x0 & 31));
    const hi_bit: u32 = end_x & 31;
    const hi_mask: u32 = if (hi_bit == 31) 0xFFFF_FFFF else (@as(u32, 1) << @as(u5, @truncate(hi_bit + 1))) - 1;
    var any: u32 = 0;
    var wi: u32 = w_lo;
    while (wi <= w_hi) : (wi += 1) {
        var word = bm.load(wi);
        if (wi == w_lo) word &= lo_mask;
        if (wi == w_hi) word &= hi_mask;
        any |= word;
    }
    return any != 0;
}

/// Smallest `x >= start_x` (`x < w`) with `bmask[x] == true`, or `w` if none.
inline fn findNextActive(bm: bda.Ptr(u32), nwords: u32, start_x: u32, w: u32) u32 {
    var res: u32 = w;
    if (start_x < w) {
        const start_wi: u32 = start_x >> 5;
        const lo_mask: u32 = @as(u32, 0xFFFF_FFFF) << @as(u5, @truncate(start_x & 31));
        var wi: u32 = start_wi;
        while (wi < nwords) : (wi += 1) {
            var word = bm.load(wi);
            if (wi == start_wi) word &= lo_mask;
            if (word != 0) {
                const bit_idx: u32 = @bitCast(intr.findLsb(word));
                res = @min((wi << 5) + bit_idx, w);
                wi = nwords - 1;
            }
        }
    }
    return res;
}

/// Largest `x <= max_x` (`x >= 0`) with `bmask[x] == true`, or `-1` if none.
inline fn findPrevActive(bm: bda.Ptr(u32), max_x: i32) i32 {
    var res: i32 = -1;
    if (max_x >= 0) {
        const mx_u: u32 = @bitCast(max_x);
        const start_wi: i32 = @bitCast(mx_u >> 5);
        const top_bit: u32 = mx_u & 31;
        const top_mask: u32 = if (top_bit == 31) 0xFFFF_FFFF else (@as(u32, 1) << @as(u5, @truncate(top_bit + 1))) - 1;
        var wi: i32 = start_wi;
        while (wi >= 0) : (wi -= 1) {
            var word = bm.load(@bitCast(wi));
            if (wi == start_wi) word &= top_mask;
            if (word != 0) {
                res = (wi << 5) + intr.findMsb(word);
                wi = 0;
            }
        }
    }
    return res;
}

inline fn readPbDeltaNh(pb: bda.Ptr(u8), tp_u: u32, cen_i: i32, bx_u: u32, f: i32) i32 {
    const col: u32 = @bitCast(cen_i + f);
    const byte_idx: u32 = (bx_u >> 2) * tp_u + col;
    const byte_val: u32 = pb.load(byte_idx);
    const shift: u5 = @truncate((bx_u & 3) << 1);
    const delta_u: u32 = (byte_val >> shift) & 0x3;
    return @as(i32, @bitCast(delta_u)) - 1;
}

inline fn readPbDeltaHp(pb: bda.Ptr(u8), tph_u: u32, cen_i: i32, bx_u: u32, f: i32) i32 {
    const col: u32 = @bitCast(cen_i + f);
    const byte_idx: u32 = (bx_u >> 1) * tph_u + col;
    const byte_val: u32 = pb.load(byte_idx);
    const shift: u5 = @truncate((bx_u & 1) << 2);
    const delta_u: u32 = (byte_val >> shift) & 0xF;
    return @as(i32, @bitCast(delta_u)) - 2;
}

pub fn MakeTier(
    comptime tier: sh.Tier,
    comptime smem_pc: anytype,
    comptime smem_cst: anytype,
    comptime smem_r: anytype,
) type {
    return struct {
        const LWS: u32 = tier.lws;
        const BX: u32 = tier.bx;
        const RUN: u32 = tier.run;
        const PC_SLOTS: u32 = tier.pcSlots();
        const CST_FLOATS: u32 = tier.cstFloats();
        const CACHE_COLS: u32 = tier.cacheCols();

        const pc = @extern(*addrspace(.push_constant) const sh.InterpPush, .{
            .name = "pc",
        });

        inline fn loadPc(buf: u32, idx: u32) f32 {
            return smem_pc.*[buf * PC_SLOTS + idx];
        }

        inline fn storePc(buf: u32, idx: u32, val: f32) void {
            smem_pc.*[buf * PC_SLOTS + idx] = val;
        }

        inline fn loadCst(idx: u32) f32 {
            return @bitCast(smem_cst.*[idx]);
        }

        inline fn storeCst(idx: u32, val: f32) void {
            smem_cst.*[idx] = @bitCast(val);
        }

        inline fn dpStep1(p_in: u32, p_out: u32, tid_: u32, cst_r: u32, gamma: f32) u8 {
            const cost = loadCst(cst_r + tid_);
            const left = loadPc(p_in, tid_ + 1) + gamma;
            const cent = loadPc(p_in, tid_ + 2);
            const right = loadPc(p_in, tid_ + 3) + gamma;
            var bval = cent;
            var bd: u8 = 1;
            if (left < bval) {
                bval = left;
                bd = 0;
            }
            if (right < bval) {
                bval = right;
                bd = 2;
            }
            storePc(p_out, tid_ + 2, @min(bval + cost, FLTMAX9));
            return bd;
        }

        inline fn dpStep2Comptime(
            comptime p_in: comptime_int,
            comptime p_out: comptime_int,
            tid_: u32,
            tid_l_: u32,
            tid_r_: u32,
            tp_u_: u32,
            cst_r: u32,
            gamma: f32,
        ) u8 {
            const p0 = loadPc(p_in, tid_);
            const p1 = loadPc(p_in, tid_ + 1);
            const p2 = loadPc(p_in, tid_ + 2);
            const p3 = loadPc(p_in, tid_ + 3);
            const p4 = loadPc(p_in, tid_ + 4);
            const cL = loadCst(cst_r + tid_l_);
            const cC = loadCst(cst_r + tid_);
            const cR = loadCst(cst_r + tid_r_);
            const cN = loadCst(cst_r + tp_u_ + tid_);

            const bL = @min(p1, @min(p0 + gamma, p2 + gamma));
            const qL: f32 = if (tid_ == 0) FLTMAX9 else @min(bL + cL, FLTMAX9);

            const lftC = p1 + gamma;
            const rgtC = p3 + gamma;
            var bC = p2;
            var bdC: u8 = 1;
            if (lftC < bC) {
                bC = lftC;
                bdC = 0;
            }
            if (rgtC < bC) {
                bC = rgtC;
                bdC = 2;
            }
            const qC = @min(bC + cC, FLTMAX9);

            const bR = @min(p3, @min(p2 + gamma, p4 + gamma));
            const qR: f32 = if (tid_ == tp_u_ - 1) FLTMAX9 else @min(bR + cR, FLTMAX9);

            const lftN = qL + gamma;
            const rgtN = qR + gamma;
            var bN = qC;
            var bdN: u8 = 1;
            if (lftN < bN) {
                bN = lftN;
                bdN = 0;
            }
            if (rgtN < bN) {
                bN = rgtN;
                bdN = 2;
            }
            storePc(p_out, tid_ + 2, @min(bN + cN, FLTMAX9));
            return bdC | (bdN << 2);
        }

        inline fn dpHpStep1(p_in: u32, p_out: u32, tid_: u32, cst_r: u32, g1_: f32, g2_: f32) u8 {
            const cost = loadCst(cst_r + tid_);
            const c_m2 = @min(loadPc(p_in, tid_ + 2) + g2_, FLTMAX9);
            const c_m1 = @min(loadPc(p_in, tid_ + 3) + g1_, FLTMAX9);
            const c_0 = loadPc(p_in, tid_ + 4);
            const c_p1 = @min(loadPc(p_in, tid_ + 5) + g1_, FLTMAX9);
            const c_p2 = @min(loadPc(p_in, tid_ + 6) + g2_, FLTMAX9);
            var bval = c_m2;
            var bd: u8 = 0;
            if (c_m1 < bval) {
                bval = c_m1;
                bd = 1;
            }
            if (c_0 < bval) {
                bval = c_0;
                bd = 2;
            }
            if (c_p1 < bval) {
                bval = c_p1;
                bd = 3;
            }
            if (c_p2 < bval) {
                bval = c_p2;
                bd = 4;
            }
            storePc(p_out, tid_ + 4, @min(bval + cost, FLTMAX9));
            return bd;
        }

        inline fn dpHpStep2Comptime(
            comptime p_in: comptime_int,
            comptime p_out: comptime_int,
            tid_: u32,
            tid_m2_: u32,
            tid_m1_: u32,
            tid_p1_: u32,
            tid_p2_: u32,
            tph_u_: u32,
            cst_r: u32,
            g1_: f32,
            g2_: f32,
        ) u8 {
            const p0 = loadPc(p_in, tid_ + 0);
            const p1 = loadPc(p_in, tid_ + 1);
            const p2 = loadPc(p_in, tid_ + 2);
            const p3 = loadPc(p_in, tid_ + 3);
            const p4 = loadPc(p_in, tid_ + 4);
            const p5 = loadPc(p_in, tid_ + 5);
            const p6 = loadPc(p_in, tid_ + 6);
            const p7 = loadPc(p_in, tid_ + 7);
            const p8 = loadPc(p_in, tid_ + 8);

            const c_m2_cst = loadCst(cst_r + tid_m2_);
            const c_m1_cst = loadCst(cst_r + tid_m1_);
            const c_0_cst = loadCst(cst_r + tid_);
            const c_p1_cst = loadCst(cst_r + tid_p1_);
            const c_p2_cst = loadCst(cst_r + tid_p2_);
            const cN = loadCst(cst_r + tph_u_ + tid_);

            const p1g1 = @min(p1 + g1_, FLTMAX9);
            const p2g1 = @min(p2 + g1_, FLTMAX9);
            const p3g1 = @min(p3 + g1_, FLTMAX9);
            const p4g1 = @min(p4 + g1_, FLTMAX9);
            const p5g1 = @min(p5 + g1_, FLTMAX9);
            const p6g1 = @min(p6 + g1_, FLTMAX9);
            const p7g1 = @min(p7 + g1_, FLTMAX9);

            const p0g2 = @min(p0 + g2_, FLTMAX9);
            const p1g2 = @min(p1 + g2_, FLTMAX9);
            const p2g2 = @min(p2 + g2_, FLTMAX9);
            const p3g2 = @min(p3 + g2_, FLTMAX9);
            const p4g2 = @min(p4 + g2_, FLTMAX9);
            const p5g2 = @min(p5 + g2_, FLTMAX9);
            const p6g2 = @min(p6 + g2_, FLTMAX9);
            const p7g2 = @min(p7 + g2_, FLTMAX9);
            const p8g2 = @min(p8 + g2_, FLTMAX9);

            const b_m2 = @min(@min(p0g2, p1g1), @min(p2, @min(p3g1, p4g2)));
            const q_m2: f32 = if (tid_ < 2) FLTMAX9 else @min(b_m2 + c_m2_cst, FLTMAX9);

            const b_m1 = @min(@min(p1g2, p2g1), @min(p3, @min(p4g1, p5g2)));
            const q_m1: f32 = if (tid_ < 1) FLTMAX9 else @min(b_m1 + c_m1_cst, FLTMAX9);

            var bC = p2g2;
            var bdC: u8 = 0;
            if (p3g1 < bC) {
                bC = p3g1;
                bdC = 1;
            }
            if (p4 < bC) {
                bC = p4;
                bdC = 2;
            }
            if (p5g1 < bC) {
                bC = p5g1;
                bdC = 3;
            }
            if (p6g2 < bC) {
                bC = p6g2;
                bdC = 4;
            }
            const q_0 = @min(bC + c_0_cst, FLTMAX9);

            const b_p1 = @min(@min(p3g2, p4g1), @min(p5, @min(p6g1, p7g2)));
            const q_p1: f32 = if (tid_ + 1 >= tph_u_) FLTMAX9 else @min(b_p1 + c_p1_cst, FLTMAX9);

            const b_p2 = @min(@min(p4g2, p5g1), @min(p6, @min(p7g1, p8g2)));
            const q_p2: f32 = if (tid_ + 2 >= tph_u_) FLTMAX9 else @min(b_p2 + c_p2_cst, FLTMAX9);

            const n_m2 = @min(q_m2 + g2_, FLTMAX9);
            const n_m1 = @min(q_m1 + g1_, FLTMAX9);
            const n_p1 = @min(q_p1 + g1_, FLTMAX9);
            const n_p2 = @min(q_p2 + g2_, FLTMAX9);
            var bN = n_m2;
            var bdN: u8 = 0;
            if (n_m1 < bN) {
                bN = n_m1;
                bdN = 1;
            }
            if (q_0 < bN) {
                bN = q_0;
                bdN = 2;
            }
            if (n_p1 < bN) {
                bN = n_p1;
                bdN = 3;
            }
            if (n_p2 < bN) {
                bN = n_p2;
                bdN = 4;
            }
            storePc(p_out, tid_ + 4, @min(bN + cN, FLTMAX9));
            return bdC | (bdN << 4);
        }

        /// 5-load `LDS.128` column evaluation for full-pel `costPairRun` (replaces 33 global loads, BIT-EXACT).
        inline fn nhColStepSmem(
            comptime need_v: bool,
            c_idx: i32,
            u: i32,
            two_u: i32,
        ) NhColVals {
            const vm2 = smem_r.*[@as(u32, @bitCast(c_idx - two_u))];
            const vm1 = smem_r.*[@as(u32, @bitCast(c_idx - u))];
            const v0 = smem_r.*[@as(u32, @bitCast(c_idx))];
            const vp1 = smem_r.*[@as(u32, @bitCast(c_idx + u))];
            const vp2 = smem_r.*[@as(u32, @bitCast(c_idx + two_u))];

            var v_p: f32 = 0.0;
            var v_m: f32 = 0.0;
            if (need_v) {
                const ipp = (vp1[1] + vm1[2]) * 0.5;
                v_p = @abs(v0[1] - ipp) + @abs(v0[2] - ipp);
                const ipm = (vm1[1] + vp1[2]) * 0.5;
                v_m = @abs(v0[1] - ipm) + @abs(v0[2] - ipm);
            }

            return .{
                .wp1 = @abs(vp1[0] - vm1[1]) + @abs(vp1[1] - vm1[2]) + @abs(vp1[2] - vm1[3]),
                .wp0 = @abs(v0[0] - vm2[1]) + @abs(v0[1] - vm2[2]) + @abs(v0[2] - vm2[3]),
                .wp2 = @abs(vp2[0] - v0[1]) + @abs(vp2[1] - v0[2]) + @abs(vp2[2] - v0[3]),
                .wm1 = @abs(vm1[0] - vp1[1]) + @abs(vm1[1] - vp1[2]) + @abs(vm1[2] - vp1[3]),
                .wm0 = @abs(v0[0] - vp2[1]) + @abs(v0[1] - vp2[2]) + @abs(v0[2] - vp2[3]),
                .wm2 = @abs(vm2[0] - v0[1]) + @abs(vm2[1] - v0[2]) + @abs(vm2[2] - v0[3]),
                .vp = v_p,
                .vm = v_m,
            };
        }

        inline fn costPairRun(
            comptime cn: comptime_int,
            co_base: u32,
            xsp_local: i32,
            rl: u32,
            u: i32,
            mdis_u: u32,
            tp_u: u32,
            alpha: f32,
            beta: f32,
            one_minus_ab: f32,
        ) void {
            const cw = 2 * cn + 1;
            const two_u = 2 * u;
            const u_u: u32 = @bitCast(u);
            const beta_term: f32 = beta * @as(f32, @floatFromInt(absI32(u)));
            var wp1: [cw]f32 = undefined;
            var wp0: [cw]f32 = undefined;
            var wp2: [cw]f32 = undefined;
            var wm1: [cw]f32 = undefined;
            var wm0: [cw]f32 = undefined;
            var wm2: [cw]f32 = undefined;
            var vp_win: [cn + 1]f32 = undefined;
            var vm_win: [cn + 1]f32 = undefined;

            inline for (0..cw) |ti| {
                const c = xsp_local - cn + @as(i32, @intCast(ti));
                const col = nhColStepSmem(ti >= cn, c, u, two_u);
                wp1[ti] = col.wp1;
                wp0[ti] = col.wp0;
                wp2[ti] = col.wp2;
                wm1[ti] = col.wm1;
                wm0[ti] = col.wm0;
                wm2[ti] = col.wm2;
                if (ti >= cn) {
                    vp_win[ti - cn] = col.vp;
                    vm_win[ti - cn] = col.vm;
                }
            }

            var dst_p: u32 = co_base + (mdis_u + u_u);
            var dst_m: u32 = co_base + (mdis_u - u_u);
            var t: u32 = 0;
            while (t < rl) : ({
                t += 1;
                dst_p += tp_u;
                dst_m += tp_u;
            }) {
                var swp: f32 = 0.0;
                var swm: f32 = 0.0;
                inline for (0..cw) |k| {
                    swp += wp1[k];
                    swp += wp0[k];
                    swp += wp2[k];
                    swm += wm1[k];
                    swm += wm0[k];
                    swm += wm2[k];
                }
                storeCst(dst_p, alpha * swp + beta_term + one_minus_ab * vp_win[0]);
                storeCst(dst_m, alpha * swm + beta_term + one_minus_ab * vm_win[0]);

                if (t + 1 < rl) {
                    inline for (0..(cw - 1)) |k| {
                        wp1[k] = wp1[k + 1];
                        wp0[k] = wp0[k + 1];
                        wp2[k] = wp2[k + 1];
                        wm1[k] = wm1[k + 1];
                        wm0[k] = wm0[k + 1];
                        wm2[k] = wm2[k + 1];
                    }
                    inline for (0..cn) |k| {
                        vp_win[k] = vp_win[k + 1];
                        vm_win[k] = vm_win[k + 1];
                    }
                    const c = xsp_local + @as(i32, @bitCast(t)) + 1 + cn;
                    const col = nhColStepSmem(true, c, u, two_u);
                    wp1[cw - 1] = col.wp1;
                    wp0[cw - 1] = col.wp0;
                    wp2[cw - 1] = col.wp2;
                    wm1[cw - 1] = col.wm1;
                    wm0[cw - 1] = col.wm0;
                    wm2[cw - 1] = col.wm2;
                    vp_win[cn] = col.vp;
                    vm_win[cn] = col.vm;
                }
            }
        }

        /// Sliding-window u=0 run for full-pel `runInterp` reading `smem_r` (BIT-EXACT summation order).
        inline fn costZeroRun(
            comptime cn: comptime_int,
            co_base: u32,
            xsp_local: i32,
            rl: u32,
            mdis_u: u32,
            tp_u: u32,
            alpha: f32,
            one_minus_ab: f32,
        ) void {
            const cw = 2 * cn + 1;
            var w0: [cw]f32 = undefined;
            var v_win: [cn + 1]f32 = undefined;
            inline for (0..cw) |ti| {
                const v = smem_r.*[@as(u32, @bitCast(xsp_local - cn + @as(i32, @intCast(ti))))];
                w0[ti] = @abs(v[0] - v[1]) + @abs(v[1] - v[2]) + @abs(v[2] - v[3]);
                if (ti >= cn) {
                    const ip = (v[1] + v[2]) * 0.5;
                    v_win[ti - cn] = @abs(v[1] - ip) + @abs(v[2] - ip);
                }
            }
            var dst_c: u32 = co_base + mdis_u;
            var t: u32 = 0;
            while (t < rl) : ({
                t += 1;
                dst_c += tp_u;
            }) {
                var sw: f32 = 0.0;
                inline for (0..cw) |k| {
                    sw += w0[k];
                    sw += w0[k];
                    sw += w0[k];
                }
                storeCst(dst_c, alpha * sw + one_minus_ab * v_win[0]);
                if (t + 1 < rl) {
                    inline for (0..(cw - 1)) |k| w0[k] = w0[k + 1];
                    inline for (0..cn) |k| v_win[k] = v_win[k + 1];
                    const vn = smem_r.*[@as(u32, @bitCast(xsp_local + @as(i32, @bitCast(t)) + 1 + cn))];
                    w0[cw - 1] = @abs(vn[0] - vn[1]) + @abs(vn[1] - vn[2]) + @abs(vn[2] - vn[3]);
                    const ip = (vn[1] + vn[2]) * 0.5;
                    v_win[cn] = @abs(vn[1] - ip) + @abs(vn[2] - ip);
                }
            }
        }

        /// 5-load `LDS.128` column evaluation from unified `smem_r` (`[0..CACHE_COLS)` = r,
        /// `[CACHE_COLS..2*CACHE_COLS)` = hp; `s_base` selects r vs hp with zero code duplication).
        inline fn hpColStepSmem(
            comptime need_v: bool,
            s_base: u32,
            c_idx: i32,
            u: i32,
            uh: i32,
            lo0: i32,
        ) HpColVals {
            const vm = smem_r.*[@as(u32, @bitCast(c_idx - u))];
            const v0 = smem_r.*[@as(u32, @bitCast(c_idx))];
            const vp = smem_r.*[@as(u32, @bitCast(c_idx + u))];
            const sh_v = smem_r.*[s_base + @as(u32, @bitCast(c_idx + uh))];
            const sl_v = smem_r.*[s_base + @as(u32, @bitCast(c_idx + lo0))];

            var v_p: f32 = 0.0;
            var v_m: f32 = 0.0;
            if (need_v) {
                const ip_p = (sh_v[1] + sl_v[2]) * 0.5;
                v_p = @abs(v0[1] - ip_p) + @abs(v0[2] - ip_p);
                const ip_m = (sl_v[1] + sh_v[2]) * 0.5;
                v_m = @abs(v0[1] - ip_m) + @abs(v0[2] - ip_m);
            }

            return .{
                .v0p = @abs(v0[0] - vm[1]) + @abs(v0[1] - vm[2]) + @abs(v0[2] - vm[3]),
                .v0m = @abs(v0[0] - vp[1]) + @abs(v0[1] - vp[2]) + @abs(v0[2] - vp[3]),
                .v1p = @abs(vp[0] - v0[1]) + @abs(vp[1] - v0[2]) + @abs(vp[2] - v0[3]),
                .v1m = @abs(vm[0] - v0[1]) + @abs(vm[1] - v0[2]) + @abs(vm[2] - v0[3]),
                .g0p = @abs(sh_v[0] - sl_v[1]) + @abs(sh_v[1] - sl_v[2]) + @abs(sh_v[2] - sl_v[3]),
                .g0m = @abs(sl_v[0] - sh_v[1]) + @abs(sl_v[1] - sh_v[2]) + @abs(sl_v[2] - sh_v[3]),
                .vp = v_p,
                .vm = v_m,
            };
        }

        inline fn costHpPairRun(
            comptime cn: comptime_int,
            s_base: u32,
            co_base: u32,
            xsp_local: i32,
            rl: u32,
            u: i32,
            uh: i32,
            lo0: i32,
            cen_u: u32,
            tph_u: u32,
            alpha3: f32,
            beta255: f32,
            one_minus_ab: f32,
        ) void {
            const cw = 2 * cn + 1;
            const u_u: u32 = @bitCast(u);
            const beta_term: f32 = beta255 * @as(f32, @floatFromInt(absI32(u))) * 0.5;

            var v0p: [cw]f32 = undefined;
            var v0m: [cw]f32 = undefined;
            var v1p: [cw]f32 = undefined;
            var v1m: [cw]f32 = undefined;
            var g0p: [cw]f32 = undefined;
            var g0m: [cw]f32 = undefined;
            var vp_win: [cn + 1]f32 = undefined;
            var vm_win: [cn + 1]f32 = undefined;

            inline for (0..cw) |ti| {
                const c = xsp_local - cn + @as(i32, @intCast(ti));
                const col = hpColStepSmem(ti >= cn, s_base, c, u, uh, lo0);
                v0p[ti] = col.v0p;
                v0m[ti] = col.v0m;
                v1p[ti] = col.v1p;
                v1m[ti] = col.v1m;
                g0p[ti] = col.g0p;
                g0m[ti] = col.g0m;
                if (ti >= cn) {
                    vp_win[ti - cn] = col.vp;
                    vm_win[ti - cn] = col.vm;
                }
            }

            var dst_p: u32 = co_base + (cen_u + u_u);
            var dst_m: u32 = co_base + (cen_u - u_u);
            var t: u32 = 0;
            while (t < rl) : ({
                t += 1;
                dst_p += tph_u;
                dst_m += tph_u;
            }) {
                var s0p: f32 = 0.0;
                var s1p_acc: f32 = 0.0;
                var s2p: f32 = 0.0;
                var s0m: f32 = 0.0;
                var s1m_acc: f32 = 0.0;
                var s2m: f32 = 0.0;
                inline for (0..cw) |k| {
                    s1p_acc += v0p[k];
                    s2p += v1p[k];
                    s1m_acc += v0m[k];
                    s2m += v1m[k];
                    s0p += g0p[k];
                    s0m += g0m[k];
                }
                storeCst(dst_p, alpha3 * (s0p + s1p_acc + s2p) + beta_term + one_minus_ab * vp_win[0]);
                storeCst(dst_m, alpha3 * (s0m + s1m_acc + s2m) + beta_term + one_minus_ab * vm_win[0]);

                if (t + 1 < rl) {
                    inline for (0..(cw - 1)) |k| {
                        v0p[k] = v0p[k + 1];
                        v0m[k] = v0m[k + 1];
                        v1p[k] = v1p[k + 1];
                        v1m[k] = v1m[k + 1];
                        g0p[k] = g0p[k + 1];
                        g0m[k] = g0m[k + 1];
                    }
                    inline for (0..cn) |k| {
                        vp_win[k] = vp_win[k + 1];
                        vm_win[k] = vm_win[k + 1];
                    }
                    const c = xsp_local + @as(i32, @bitCast(t)) + 1 + cn;
                    const col = hpColStepSmem(true, s_base, c, u, uh, lo0);
                    v0p[cw - 1] = col.v0p;
                    v0m[cw - 1] = col.v0m;
                    v1p[cw - 1] = col.v1p;
                    v1m[cw - 1] = col.v1m;
                    g0p[cw - 1] = col.g0p;
                    g0m[cw - 1] = col.g0m;
                    vp_win[cn] = col.vp;
                    vm_win[cn] = col.vm;
                }
            }
        }

        /// Sliding-window u=0 run reading `smem_r` (`LDS.128`, BIT-EXACT).
        inline fn costHpZeroRun(
            comptime cn: comptime_int,
            co_base: u32,
            xsp_local: i32,
            rl: u32,
            cen_u: u32,
            tph_u: u32,
            alpha3: f32,
            one_minus_ab: f32,
        ) void {
            const cw = 2 * cn + 1;
            var w0: [cw]f32 = undefined;
            var v_win: [cn + 1]f32 = undefined;
            inline for (0..cw) |ti| {
                const v = smem_r.*[@as(u32, @bitCast(xsp_local - cn + @as(i32, @intCast(ti))))];
                w0[ti] = @abs(v[0] - v[1]) + @abs(v[1] - v[2]) + @abs(v[2] - v[3]);
                if (ti >= cn) {
                    const ip = (v[1] + v[2]) * 0.5;
                    v_win[ti - cn] = @abs(v[1] - ip) + @abs(v[2] - ip);
                }
            }
            var dst_c: u32 = co_base + cen_u;
            var t: u32 = 0;
            while (t < rl) : ({
                t += 1;
                dst_c += tph_u;
            }) {
                var s0: f32 = 0.0;
                inline for (0..cw) |k| s0 += w0[k];
                storeCst(dst_c, alpha3 * ((s0 + s0) + s0) + one_minus_ab * v_win[0]);
                if (t + 1 < rl) {
                    inline for (0..(cw - 1)) |k| w0[k] = w0[k + 1];
                    inline for (0..cn) |k| v_win[k] = v_win[k + 1];
                    const vn = smem_r.*[@as(u32, @bitCast(xsp_local + @as(i32, @bitCast(t)) + 1 + cn))];
                    w0[cw - 1] = @abs(vn[0] - vn[1]) + @abs(vn[1] - vn[2]) + @abs(vn[2] - vn[3]);
                    const ip = (vn[1] + vn[2]) * 0.5;
                    v_win[cn] = @abs(vn[1] - ip) + @abs(vn[2] - ip);
                }
            }
        }

        pub inline fn runInterp(comptime cn: comptime_int, comptime use_mclip: bool) void {
            @setEvalBranchQuota(40000);
            const wg_y: u32 = spirv.workgroup_id[1];
            const tid: u32 = spirv.local_invocation_id[0];

            const mdis_u: u32 = spirv.specConst(u32, 20, 0);
            const fmt_u: u32 = spirv.specConst(u32, 1, 1);
            const defer_pb: u32 = spirv.specConst(u32, 0, 2);
            const tp_u: u32 = 2 * mdis_u + 1;
            const cen_i: i32 = @bitCast(mdis_u);
            const pad_i: i32 = @bitCast(pc.pad);
            const w: u32 = pc.w;
            const w_i: i32 = @bitCast(w);

            const order_entry: u32 = if (use_mclip)
                (bda.Ptr(u32){ .addr = pc.row_order_addr }).load(wg_y)
            else
                wg_y;
            const off: u32 = if (use_mclip) (order_entry & 0x3FFF_FFFF) else wg_y;
            const row_empty: bool = if (use_mclip) ((order_entry & 0x8000_0000) != 0) else false;
            const row_full: bool = if (use_mclip) ((order_entry & 0x4000_0000) != 0) else false;

            const rowidx = bda.Ptr(i32){ .addr = pc.rowidx_addr };
            const y3p: u32 = @bitCast(rowidx.load(off * 4 + 0));
            const y1p: u32 = @bitCast(rowidx.load(off * 4 + 1));
            const y1n: u32 = @bitCast(rowidx.load(off * 4 + 2));
            const y3n: u32 = @bitCast(rowidx.load(off * 4 + 3));
            const e3p: u32 = y3p * pc.pstride;
            const e1p: u32 = y1p * pc.pstride;
            const e1n: u32 = y1n * pc.pstride;
            const e3n: u32 = y3n * pc.pstride;

            const srcpad = bda.Ptr(f32){ .addr = pc.srcpad_addr };

            if (row_empty) {
                const dm = (bda.Ptr(u8){ .addr = pc.dmap_addr }).offsetBytes(off * pc.dmap_stride);
                const dsty = bda.Ptr(i32){ .addr = pc.dsty_addr };
                const dy: u32 = @bitCast(dsty.load(off));
                const dual: bool = (pc.flags & 4) != 0 and (off == 0 or off + 1 == spirv.num_workgroups[1]);
                const eb: u32 = elemBytes(fmt_u);
                const drow_addr = pc.dst_addr + @as(u64, (dy * pc.dst_stride) * eb);
                const drow2_addr = pc.dst2_addr + @as(u64, (dy * pc.dst2_stride) * eb);
                var x: u32 = tid;
                while (x < w) : (x += LWS) {
                    const x_i: i32 = @bitCast(x);
                    const xp = x_i + pad_i;
                    dm.store(x, 128);
                    const val: f32 = 0.5625 * (loadF(srcpad, e1p, xp) + loadF(srcpad, e1n, xp)) -
                        0.0625 * (loadF(srcpad, e3p, xp) + loadF(srcpad, e3n, xp));
                    storeDynamic(fmt_u, drow_addr, x, val);
                    if (dual) storeDynamic(fmt_u, drow2_addr, x, val);
                }
            } else {
                comptime std.debug.assert((BX & 3) == 0);
                const u_i: i32 = @as(i32, @bitCast(tid)) - @as(i32, @bitCast(mdis_u));
                const active: bool = tid < tp_u;

                if (tid < 2) {
                    storePc(0, tid, FLTMAX9);
                    storePc(1, tid, FLTMAX9);
                    storePc(0, tp_u + 2 + tid, FLTMAX9);
                    storePc(1, tp_u + 2 + tid, FLTMAX9);
                }
                intr.workgroupBarrier();

                const init_x: i32 = if (use_mclip)
                    (if (!row_full and w > 1 and !bmaskBit((bda.Ptr(u32){ .addr = pc.bmask_addr }).offsetBytes(off * ((w + 31) >> 5) * 4), 1)) 1 else 0)
                else
                    0;
                if (active) {
                    storePc(0, tid + 2, connCost(
                        cn,
                        srcpad,
                        e3p,
                        e1p,
                        e1n,
                        e3n,
                        init_x,
                        u_i,
                        pad_i,
                        pc.alpha,
                        pc.beta,
                        pc.one_minus_ab,
                    ));
                }
                intr.workgroupBarrier();

                const margin: u32 = 2 * mdis_u + cn;
                const margin_i: i32 = @bitCast(margin);

                if (!use_mclip) {
                    const nquads: u32 = @max((w + 2) >> 2, 1);
                    const pb_pitch: u32 = (nquads * tp_u + 15) & ~@as(u32, 15);
                    const pb = (bda.Ptr(u8){ .addr = pc.pbackt_addr }).offsetBytes(off * pb_pitch);
                    const tid_l: u32 = if (tid > 0) tid - 1 else 0;
                    const tid_r: u32 = if (tid + 1 < tp_u) tid + 1 else tp_u - 1;
                    var x0: u32 = 1;
                    while (x0 < w) : (x0 += BX) {
                        const bn: u32 = @min(BX, w - x0);
                        // Cooperatively stage the 4-row stencil window as `vec4<f32>` in `smem_r` (`LDS.128`).
                        {
                            const n_cols: u32 = bn + 2 * margin;
                            const base_col: i32 = @as(i32, @bitCast(x0)) + pad_i - margin_i;
                            var ci_l: u32 = tid;
                            while (ci_l < n_cols) : (ci_l += LWS) {
                                const col: i32 = base_col + @as(i32, @bitCast(ci_l));
                                smem_r.*[ci_l] = .{ loadF(srcpad, e3p, col), loadF(srcpad, e1p, col), loadF(srcpad, e1n, col), loadF(srcpad, e3n, col) };
                            }
                            intr.workgroupBarrier();
                        }

                        const nrun: u32 = (bn + RUN - 1) / RUN;
                        const npair: u32 = nrun * mdis_u;
                        var i: u32 = tid;
                        while (i < npair + nrun) : (i += LWS) {
                            if (i < npair) {
                                const r: u32 = i / mdis_u;
                                const j: u32 = 1 + (i - r * mdis_u);
                                const xsp_local: i32 = margin_i + @as(i32, @bitCast(r * RUN));
                                const rl: u32 = @min(RUN, bn - r * RUN);
                                costPairRun(
                                    cn,
                                    (r * RUN) * tp_u,
                                    xsp_local,
                                    rl,
                                    @bitCast(j),
                                    mdis_u,
                                    tp_u,
                                    pc.alpha,
                                    pc.beta,
                                    pc.one_minus_ab,
                                );
                            } else {
                                const r: u32 = i - npair;
                                const xsp_local: i32 = margin_i + @as(i32, @bitCast(r * RUN));
                                const rl: u32 = @min(RUN, bn - r * RUN);
                                costZeroRun(
                                    cn,
                                    (r * RUN) * tp_u,
                                    xsp_local,
                                    rl,
                                    mdis_u,
                                    tp_u,
                                    pc.alpha,
                                    pc.one_minus_ab,
                                );
                            }
                        }
                        intr.workgroupBarrier();

                        // K=2×2 (4 columns/iter) fused DP with comptime ping=0->1->0 (immediate LDS offsets, 0 ping muls).
                        const dpStep2 = struct {
                            inline fn run(
                                comptime p_in: comptime_int,
                                comptime p_out: comptime_int,
                                tid_: u32,
                                tid_l_: u32,
                                tid_r_: u32,
                                tp_u_: u32,
                                cst_r: u32,
                                gamma: f32,
                            ) u8 {
                                const p0 = loadPc(p_in, tid_);
                                const p1 = loadPc(p_in, tid_ + 1);
                                const p2 = loadPc(p_in, tid_ + 2);
                                const p3 = loadPc(p_in, tid_ + 3);
                                const p4 = loadPc(p_in, tid_ + 4);
                                const cL = loadCst(cst_r + tid_l_);
                                const cC = loadCst(cst_r + tid_);
                                const cR = loadCst(cst_r + tid_r_);
                                const cN = loadCst(cst_r + tp_u_ + tid_);

                                const bL = @min(p1, @min(p0 + gamma, p2 + gamma));
                                const qL: f32 = if (tid_ == 0) FLTMAX9 else @min(bL + cL, FLTMAX9);

                                const lftC = p1 + gamma;
                                const rgtC = p3 + gamma;
                                var bC = p2;
                                var bdC: u8 = 1;
                                if (lftC < bC) {
                                    bC = lftC;
                                    bdC = 0;
                                }
                                if (rgtC < bC) {
                                    bC = rgtC;
                                    bdC = 2;
                                }
                                const qC = @min(bC + cC, FLTMAX9);

                                const bR = @min(p3, @min(p2 + gamma, p4 + gamma));
                                const qR: f32 = if (tid_ == tp_u_ - 1) FLTMAX9 else @min(bR + cR, FLTMAX9);

                                const lftN = qL + gamma;
                                const rgtN = qR + gamma;
                                var bN = qC;
                                var bdN: u8 = 1;
                                if (lftN < bN) {
                                    bN = lftN;
                                    bdN = 0;
                                }
                                if (rgtN < bN) {
                                    bN = rgtN;
                                    bdN = 2;
                                }
                                storePc(p_out, tid_ + 2, @min(bN + cN, FLTMAX9));
                                return bdC | (bdN << 2);
                            }
                        }.run;

                        var dx: u32 = 0;
                        var cst_row: u32 = 0;
                        var pb_off: u32 = ((x0 - 1) >> 2) * tp_u + tid;
                        if (defer_pb != 0) {
                            var q_idx: u32 = 0;
                            const n_full_quads: u32 = bn >> 2;
                            while (q_idx < n_full_quads) : ({
                                q_idx += 1;
                                dx += 4;
                                cst_row += 4 * tp_u;
                            }) {
                                var pb_lo: u8 = 0;
                                if (active) {
                                    pb_lo = dpStep2(0, 1, tid, tid_l, tid_r, tp_u, cst_row, pc.gamma);
                                }
                                intr.workgroupBarrier();
                                if (active) {
                                    const pb_hi = dpStep2(1, 0, tid, tid_l, tid_r, tp_u, cst_row + 2 * tp_u, pc.gamma);
                                    smem_cst.*[q_idx * tp_u + tid] = @as(u32, pb_lo) | (@as(u32, pb_hi) << 4);
                                }
                                intr.workgroupBarrier();
                            }
                            if (active) {
                                var qf: u32 = 0;
                                while (qf < n_full_quads) : ({
                                    qf += 1;
                                    pb_off += tp_u;
                                }) {
                                    pb.store(pb_off, @truncate(smem_cst.*[qf * tp_u + tid]));
                                }
                            }
                        } else {
                            while (dx + 3 < bn) : ({
                                dx += 4;
                                cst_row += 4 * tp_u;
                                pb_off += tp_u;
                            }) {
                                var pb_lo: u8 = 0;
                                if (active) {
                                    pb_lo = dpStep2(0, 1, tid, tid_l, tid_r, tp_u, cst_row, pc.gamma);
                                }
                                intr.workgroupBarrier();
                                if (active) {
                                    const pb_hi = dpStep2(1, 0, tid, tid_l, tid_r, tp_u, cst_row + 2 * tp_u, pc.gamma);
                                    pb.store(pb_off, pb_lo | (pb_hi << 4));
                                }
                                intr.workgroupBarrier();
                            }
                        }

                        // Tail (< 4 leftover columns on the final tile of the row).
                        if (dx < bn) {
                            var pb_lo: u8 = 0;
                            var ping: u32 = 0;
                            if (dx + 1 < bn) {
                                if (active) {
                                    pb_lo = dpStep2(0, 1, tid, tid_l, tid_r, tp_u, cst_row, pc.gamma);
                                }
                                intr.workgroupBarrier();
                                dx += 2;
                                cst_row += 2 * tp_u;
                                ping = 1;
                            }
                            if (dx < bn) {
                                if (active) {
                                    const cost = loadCst(cst_row + tid);
                                    const pc_in: u32 = if (ping == 0) 0 else PC_SLOTS;
                                    const pc_out: u32 = if (ping == 0) PC_SLOTS else 0;
                                    const left = smem_pc.*[pc_in + tid + 1] + pc.gamma;
                                    const cent = smem_pc.*[pc_in + tid + 2];
                                    const right = smem_pc.*[pc_in + tid + 3] + pc.gamma;
                                    var bval = cent;
                                    var bd: u8 = 1;
                                    if (left < bval) {
                                        bval = left;
                                        bd = 0;
                                    }
                                    if (right < bval) {
                                        bval = right;
                                        bd = 2;
                                    }
                                    smem_pc.*[pc_out + tid + 2] = @min(bval + cost, FLTMAX9);
                                    pb.store(pb_off, if (ping == 0) bd else (pb_lo | (bd << 4)));
                                }
                                intr.workgroupBarrier();
                            } else if (ping != 0) {
                                if (active) pb.store(pb_off, pb_lo);
                            }
                        }
                    }

                    intr.workgroupStorageBarrier();
                    const dm = (bda.Ptr(u8){ .addr = pc.dmap_addr }).offsetBytes(off * pc.dmap_stride);
                    if (tid == 0) dm.store(w - 1, 128);
                    if (w >= 2) {
                        const btc_quads: u32 = 4 * BX;
                        const last_quad: u32 = (w - 2) >> 2;
                        var f: i32 = 0;
                        var k: i32 = @bitCast(last_quad / btc_quads);
                        while (k >= 0) : (k -= 1) {
                            const ku: u32 = @bitCast(k);
                            const qlo: u32 = ku * btc_quads;
                            const qhi: u32 = @min(qlo + btc_quads - 1, last_quad);
                            const nb: u32 = (qhi - qlo + 1) * tp_u;
                            const nwords_pb: u32 = (nb + 3) >> 2;
                            const pb_u32 = bda.Ptr(u32){ .addr = pb.addr + @as(u64, qlo * tp_u) };
                            var wi: u32 = tid;
                            while (wi < nwords_pb) : (wi += LWS) {
                                smem_cst.*[wi] = pb_u32.load(wi);
                            }
                            intr.workgroupBarrier();
                            if (tid == 0) {
                                const xlo_i: i32 = @bitCast(qlo * 4);
                                const xhi: u32 = @min(qhi * 4 + 3, w - 2);
                                var bx: i32 = @bitCast(xhi);
                                while (bx >= xlo_i) : (bx -= 1) {
                                    const bx_u: u32 = @bitCast(bx);
                                    const q_rel: u32 = (bx_u >> 2) - qlo;
                                    const col: u32 = @bitCast(cen_i + f);
                                    const byte_idx: u32 = q_rel * tp_u + col;
                                    const word = smem_cst.*[byte_idx >> 2];
                                    const shift: u5 = @truncate(((byte_idx & 3) << 3) + ((bx_u & 3) << 1));
                                    const delta_u: u32 = (word >> shift) & 0x3;
                                    const delta: i32 = @as(i32, @bitCast(delta_u)) - 1;
                                    f += delta;
                                    dm.store(bx_u, @truncate(@as(u32, @bitCast(f + 128))));
                                }
                            }
                            intr.workgroupBarrier();
                        }
                    }
                    intr.workgroupStorageBarrier();

                    const dsty = bda.Ptr(i32){ .addr = pc.dsty_addr };
                    const dy: u32 = @bitCast(dsty.load(off));
                    const dual: bool = (pc.flags & 4) != 0 and (off == 0 or off + 1 == spirv.num_workgroups[1]);
                    const eb: u32 = elemBytes(fmt_u);
                    const drow_addr = pc.dst_addr + @as(u64, (dy * pc.dst_stride) * eb);
                    const drow2_addr = pc.dst2_addr + @as(u64, (dy * pc.dst2_stride) * eb);

                    var x: u32 = tid;
                    while (x < w) : (x += LWS) {
                        const x_i: i32 = @bitCast(x);
                        const dir: i32 = io.u8ToI32(dm.load(x)) - 128;
                        const ad = absI32(dir);
                        const xp = x_i + pad_i;
                        const val: f32 = if (x_i >= ad * 3 and x_i + ad * 3 <= w_i - 1)
                            0.5625 * (loadF(srcpad, e1p, xp + dir) + loadF(srcpad, e1n, xp - dir)) -
                                0.0625 * (loadF(srcpad, e3p, xp + dir * 3) + loadF(srcpad, e3n, xp - dir * 3))
                        else
                            (loadF(srcpad, e1p, xp + dir) + loadF(srcpad, e1n, xp - dir)) * 0.5;
                        storeDynamic(fmt_u, drow_addr, x, val);
                        if (dual) storeDynamic(fmt_u, drow2_addr, x, val);
                    }
                } else {
                    // Masked forward pass: quad-aligned adaptive BX active windows + trimmed RUN cost +
                    // zero-spill scoped DP (pcosts normalized to buffer 0 at every quad boundary).
                    // Fully-active rows (`row_full`) bypass all bmask loads and gap walks.
                    const nwords: u32 = (w + 31) >> 5;
                    var cur_x: u32 = if (row_full) 1 else findNextActive((bda.Ptr(u32){ .addr = pc.bmask_addr }).offsetBytes(off * nwords * 4), nwords, 1, w);
                    while (cur_x < w) {
                        const x0: u32 = if (row_full) cur_x else (((cur_x - 1) & ~@as(u32, 3)) + 1);
                        const bn: u32 = if (row_full)
                            @min(BX, w - x0)
                        else blk: {
                            const bm_t = (bda.Ptr(u32){ .addr = pc.bmask_addr }).offsetBytes(off * nwords * 4);
                            const max_end: u32 = @min(x0 + BX, w);
                            const last_act: u32 = @bitCast(findPrevActive(bm_t, @as(i32, @bitCast(max_end - 1))));
                            break :blk @min(w - x0, ((last_act - x0) | 3) + 1);
                        };

                        {
                            const n_cols: u32 = bn + 2 * margin;
                            const base_col: i32 = @as(i32, @bitCast(x0)) + pad_i - margin_i;
                            var ci_l: u32 = tid;
                            while (ci_l < n_cols) : (ci_l += LWS) {
                                const col: i32 = base_col + @as(i32, @bitCast(ci_l));
                                smem_r.*[ci_l] = .{ loadF(srcpad, e3p, col), loadF(srcpad, e1p, col), loadF(srcpad, e1n, col), loadF(srcpad, e3n, col) };
                            }
                            intr.workgroupBarrier();
                        }

                        const nrun: u32 = (bn + RUN - 1) / RUN;
                        const npair: u32 = nrun * mdis_u;
                        var i: u32 = tid;
                        while (i < npair + nrun) : (i += LWS) {
                            if (i < npair) {
                                const r: u32 = i / mdis_u;
                                const j: u32 = 1 + (i - r * mdis_u);
                                const run_len: u32 = @min(RUN, bn - r * RUN);
                                const m_run: u32 = if (row_full)
                                    1
                                else
                                    bmaskBitsU32((bda.Ptr(u32){ .addr = pc.bmask_addr }).offsetBytes(off * nwords * 4), nwords, x0 + r * RUN, run_len);
                                if (m_run != 0) {
                                    const first_t: u32 = if (row_full) 0 else @bitCast(intr.findLsb(m_run));
                                    const last_t: u32 = if (row_full) (run_len - 1) else @bitCast(intr.findMsb(m_run));
                                    costPairRun(
                                        cn,
                                        (r * RUN + first_t) * tp_u,
                                        margin_i + @as(i32, @bitCast(r * RUN + first_t)),
                                        last_t - first_t + 1,
                                        @bitCast(j),
                                        mdis_u,
                                        tp_u,
                                        pc.alpha,
                                        pc.beta,
                                        pc.one_minus_ab,
                                    );
                                }
                            } else {
                                const r: u32 = i - npair;
                                const run_len: u32 = @min(RUN, bn - r * RUN);
                                const m_run: u32 = if (row_full)
                                    1
                                else
                                    bmaskBitsU32((bda.Ptr(u32){ .addr = pc.bmask_addr }).offsetBytes(off * nwords * 4), nwords, x0 + r * RUN, run_len);
                                if (m_run != 0) {
                                    const first_t: u32 = if (row_full) 0 else @bitCast(intr.findLsb(m_run));
                                    const last_t: u32 = if (row_full) (run_len - 1) else @bitCast(intr.findMsb(m_run));
                                    costZeroRun(
                                        cn,
                                        (r * RUN + first_t) * tp_u,
                                        margin_i + @as(i32, @bitCast(r * RUN + first_t)),
                                        last_t - first_t + 1,
                                        mdis_u,
                                        tp_u,
                                        pc.alpha,
                                        pc.one_minus_ab,
                                    );
                                }
                            }
                        }
                        intr.workgroupBarrier();

                        const nquads_d: u32 = @max((w + 2) >> 2, 1);
                        const pb_pitch_d: u32 = (nquads_d * tp_u + 15) & ~@as(u32, 15);
                        const pb_d = (bda.Ptr(u8){ .addr = pc.pbackt_addr }).offsetBytes(off * pb_pitch_d);
                        const bm_d = (bda.Ptr(u32){ .addr = pc.bmask_addr }).offsetBytes(off * nwords * 4);
                        const tid_l: u32 = if (tid > 0) tid - 1 else 0;
                        const tid_r: u32 = if (tid + 1 < tp_u) tid + 1 else tp_u - 1;
                        var dx: u32 = 0;
                        var cst_row: u32 = 0;
                        var pb_off: u32 = ((x0 - 1) >> 2) * tp_u + tid;
                        while (dx < bn) : ({
                            dx += 4;
                            cst_row += 4 * tp_u;
                            pb_off += tp_u;
                        }) {
                            const q_rem: u32 = @min(4, bn - dx);
                            const m4: u32 = if (row_full)
                                ((@as(u32, 1) << @as(u5, @truncate(q_rem))) - 1)
                            else
                                bmaskBitsU32(bm_d, nwords, x0 + dx, q_rem);
                            if (m4 == 0xF) {
                                var pb_lo: u8 = 0;
                                if (active) {
                                    pb_lo = dpStep2Comptime(0, 1, tid, tid_l, tid_r, tp_u, cst_row, pc.gamma);
                                }
                                intr.workgroupBarrier();
                                if (active) {
                                    const pb_hi = dpStep2Comptime(1, 0, tid, tid_l, tid_r, tp_u, cst_row + 2 * tp_u, pc.gamma);
                                    pb_d.store(pb_off, pb_lo | (pb_hi << 4));
                                }
                                intr.workgroupBarrier();
                            } else if (m4 != 0) {
                                var ping_b: u32 = 0;
                                var packed_byte: u8 = 0;
                                var sub: u32 = 0;
                                while (sub < q_rem) : (sub += 1) {
                                    if (((m4 >> @as(u5, @truncate(sub))) & 1) != 0) {
                                        const pong_b: u32 = ping_b ^ 1;
                                        if (active) {
                                            const bd = dpStep1(ping_b, pong_b, tid, cst_row + sub * tp_u, pc.gamma);
                                            packed_byte |= bd << @as(u3, @truncate(sub * 2));
                                        }
                                        intr.workgroupBarrier();
                                        ping_b = pong_b;
                                    }
                                }
                                if (active) {
                                    pb_d.store(pb_off, packed_byte);
                                    if (ping_b != 0) storePc(0, tid + 2, loadPc(1, tid + 2));
                                }
                                if (ping_b != 0) intr.workgroupBarrier();
                            }
                        }

                        cur_x = if (row_full)
                            (x0 + bn)
                        else
                            findNextActive((bda.Ptr(u32){ .addr = pc.bmask_addr }).offsetBytes(off * nwords * 4), nwords, x0 + bn, w);
                    }

                    intr.workgroupStorageBarrier();
                    const nquads: u32 = @max((w + 2) >> 2, 1);
                    const pb_pitch: u32 = (nquads * tp_u + 15) & ~@as(u32, 15);
                    const pb = (bda.Ptr(u8){ .addr = pc.pbackt_addr }).offsetBytes(off * pb_pitch);
                    const bm = (bda.Ptr(u32){ .addr = pc.bmask_addr }).offsetBytes(off * nwords * 4);
                    const dm = (bda.Ptr(u8){ .addr = pc.dmap_addr }).offsetBytes(off * pc.dmap_stride);
                    if (tid == 0) dm.store(w - 1, 128);
                    if (w >= 2) {
                        // Chunk-staged smem_cst backtrack with exact gap jumps (skipping empty chunks).
                        const btc_quads: u32 = 4 * BX;
                        const last_quad: u32 = (w - 2) >> 2;
                        var f: i32 = 0;
                        var bx_cur: i32 = @bitCast(w - 2);
                        var k: i32 = @bitCast(last_quad / btc_quads);
                        while (k >= 0) : (k -= 1) {
                            const ku: u32 = @bitCast(k);
                            const qlo: u32 = ku * btc_quads;
                            const qhi: u32 = @min(qlo + btc_quads - 1, last_quad);
                            const xlo_u: u32 = qlo * 4;
                            const xhi_u: u32 = @min(qhi * 4 + 3, w - 2);
                            const xlo_i: i32 = @bitCast(xlo_u);
                            const chunk_active: bool = row_full or bmaskAnyRange(bm, nwords, xlo_u + 1, xhi_u - xlo_u + 1);
                            if (chunk_active) {
                                const nb: u32 = (qhi - qlo + 1) * tp_u;
                                const nwords_pb: u32 = (nb + 3) >> 2;
                                const pb_u32 = bda.Ptr(u32){ .addr = pb.addr + @as(u64, qlo * tp_u) };
                                var wi: u32 = tid;
                                while (wi < nwords_pb) : (wi += LWS) {
                                    smem_cst.*[wi] = pb_u32.load(wi);
                                }
                                intr.workgroupBarrier();
                                if (tid == 0) {
                                    if (row_full) {
                                        var bx: i32 = @bitCast(xhi_u);
                                        while (bx >= xlo_i) : (bx -= 1) {
                                            const bx_u: u32 = @bitCast(bx);
                                            const q_rel: u32 = (bx_u >> 2) - qlo;
                                            const col: u32 = @bitCast(cen_i + f);
                                            const byte_idx: u32 = q_rel * tp_u + col;
                                            const word = smem_cst.*[byte_idx >> 2];
                                            const shift: u5 = @truncate(((byte_idx & 3) << 3) + ((bx_u & 3) << 1));
                                            const delta_u: u32 = (word >> shift) & 0x3;
                                            f += @as(i32, @bitCast(delta_u)) - 1;
                                            dm.store(bx_u, @truncate(@as(u32, @bitCast(f + 128))));
                                        }
                                    } else {
                                        while (bx_cur >= xlo_i) {
                                            const bx_u: u32 = @bitCast(bx_cur);
                                            if (bmaskBit(bm, bx_u + 1)) {
                                                const q_rel: u32 = (bx_u >> 2) - qlo;
                                                const col: u32 = @bitCast(cen_i + f);
                                                const byte_idx: u32 = q_rel * tp_u + col;
                                                const word = smem_cst.*[byte_idx >> 2];
                                                const shift: u5 = @truncate(((byte_idx & 3) << 3) + ((bx_u & 3) << 1));
                                                const delta_u: u32 = (word >> shift) & 0x3;
                                                f += @as(i32, @bitCast(delta_u)) - 1;
                                                if (bmaskBit(bm, bx_u)) {
                                                    dm.store(bx_u, @truncate(@as(u32, @bitCast(f + 128))));
                                                }
                                                bx_cur -= 1;
                                            } else {
                                                const prev_act: i32 = findPrevActive(bm, bx_cur);
                                                if (prev_act < 1) {
                                                    if (prev_act == 0) dm.store(0, @truncate(@as(u32, @bitCast(f + 128))));
                                                    bx_cur = -1;
                                                } else {
                                                    const pa_u: u32 = @bitCast(prev_act);
                                                    var steps: u32 = bx_u - pa_u + 1;
                                                    const src_bx: u32 = pa_u - 1;
                                                    const in_chunk: bool = src_bx >= xlo_u;
                                                    while (steps > 0) : (steps -= 1) {
                                                        const d: i32 = if (in_chunk) blk: {
                                                            const q_rel: u32 = (src_bx >> 2) - qlo;
                                                            const col: u32 = @bitCast(cen_i + f);
                                                            const byte_idx: u32 = q_rel * tp_u + col;
                                                            const word = smem_cst.*[byte_idx >> 2];
                                                            const shift: u5 = @truncate(((byte_idx & 3) << 3) + ((src_bx & 3) << 1));
                                                            break :blk @as(i32, @bitCast((word >> shift) & 0x3)) - 1;
                                                        } else readPbDeltaNh(pb, tp_u, cen_i, src_bx, f);
                                                        f += d;
                                                        if (d == 0) steps = 1;
                                                    }
                                                    dm.store(pa_u, @truncate(@as(u32, @bitCast(f + 128))));
                                                    bx_cur = prev_act - 1;
                                                }
                                            }
                                        }
                                    }
                                }
                                intr.workgroupBarrier();
                            } else {
                                if (tid == 0) {
                                    if (bx_cur >= xlo_i) {
                                        const prev_act: i32 = findPrevActive(bm, bx_cur);
                                        if (prev_act < 1) {
                                            if (prev_act == 0) dm.store(0, @truncate(@as(u32, @bitCast(f + 128))));
                                            bx_cur = -1;
                                        } else {
                                            const bx_u: u32 = @bitCast(bx_cur);
                                            const pa_u: u32 = @bitCast(prev_act);
                                            var steps: u32 = bx_u - pa_u + 1;
                                            const src_bx: u32 = pa_u - 1;
                                            while (steps > 0) : (steps -= 1) {
                                                const d = readPbDeltaNh(pb, tp_u, cen_i, src_bx, f);
                                                f += d;
                                                if (d == 0) steps = 1;
                                            }
                                            dm.store(pa_u, @truncate(@as(u32, @bitCast(f + 128))));
                                            bx_cur = prev_act - 1;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    intr.workgroupStorageBarrier();

                    const dsty = bda.Ptr(i32){ .addr = pc.dsty_addr };
                    const dy: u32 = @bitCast(dsty.load(off));
                    const dual: bool = (pc.flags & 4) != 0 and (off == 0 or off + 1 == spirv.num_workgroups[1]);
                    const eb: u32 = elemBytes(fmt_u);
                    const drow_addr = pc.dst_addr + @as(u64, (dy * pc.dst_stride) * eb);
                    const drow2_addr = pc.dst2_addr + @as(u64, (dy * pc.dst2_stride) * eb);

                    var x: u32 = tid;
                    while (x < w) : (x += LWS) {
                        const x_i: i32 = @bitCast(x);
                        const xp = x_i + pad_i;
                        var val: f32 = undefined;
                        if (!row_full and !bmaskBit(bm, x)) {
                            dm.store(x, 128);
                            val = 0.5625 * (loadF(srcpad, e1p, xp) + loadF(srcpad, e1n, xp)) -
                                0.0625 * (loadF(srcpad, e3p, xp) + loadF(srcpad, e3n, xp));
                        } else {
                            const dir: i32 = io.u8ToI32(dm.load(x)) - 128;
                            const ad = absI32(dir);
                            val = if (x_i >= ad * 3 and x_i + ad * 3 <= w_i - 1)
                                0.5625 * (loadF(srcpad, e1p, xp + dir) + loadF(srcpad, e1n, xp - dir)) -
                                    0.0625 * (loadF(srcpad, e3p, xp + dir * 3) + loadF(srcpad, e3n, xp - dir * 3))
                            else
                                (loadF(srcpad, e1p, xp + dir) + loadF(srcpad, e1n, xp - dir)) * 0.5;
                        }
                        storeDynamic(fmt_u, drow_addr, x, val);
                        if (dual) storeDynamic(fmt_u, drow2_addr, x, val);
                    }
                }
            }
        }

        pub inline fn runInterpHp(comptime cn: comptime_int, comptime use_mclip: bool) void {
            @setEvalBranchQuota(40000);
            const wg_y: u32 = spirv.workgroup_id[1];
            const tid: u32 = spirv.local_invocation_id[0];

            const mdis_u: u32 = spirv.specConst(u32, 20, 0);
            const fmt_u: u32 = spirv.specConst(u32, 1, 1);
            const defer_pb: u32 = spirv.specConst(u32, 0, 2);
            const cen_u: u32 = 2 * mdis_u;
            const cen_i: i32 = @bitCast(cen_u);
            const tph_u: u32 = 4 * mdis_u + 1;
            const pad_i: i32 = @bitCast(pc.pad);
            const w: u32 = pc.w;
            const w_i: i32 = @bitCast(w);

            const order_entry: u32 = if (use_mclip)
                (bda.Ptr(u32){ .addr = pc.row_order_addr }).load(wg_y)
            else
                wg_y;
            const off: u32 = if (use_mclip) (order_entry & 0x3FFF_FFFF) else wg_y;
            const row_empty: bool = if (use_mclip) ((order_entry & 0x8000_0000) != 0) else false;
            const row_full: bool = if (use_mclip) ((order_entry & 0x4000_0000) != 0) else false;

            const rowidx = bda.Ptr(i32){ .addr = pc.rowidx_addr };
            const y3p: u32 = @bitCast(rowidx.load(off * 4 + 0));
            const y1p: u32 = @bitCast(rowidx.load(off * 4 + 1));
            const y1n: u32 = @bitCast(rowidx.load(off * 4 + 2));
            const y3n: u32 = @bitCast(rowidx.load(off * 4 + 3));
            const e3p: u32 = y3p * pc.pstride;
            const e1p: u32 = y1p * pc.pstride;
            const e1n: u32 = y1n * pc.pstride;
            const e3n: u32 = y3n * pc.pstride;

            const srcpad = bda.Ptr(f32){ .addr = pc.srcpad_addr };
            const hpsrcpad = bda.Ptr(f32){ .addr = pc.hpsrcpad_addr };

            if (row_empty) {
                const dm = (bda.Ptr(u8){ .addr = pc.dmap_addr }).offsetBytes(off * pc.dmap_stride);
                const dsty = bda.Ptr(i32){ .addr = pc.dsty_addr };
                const dy: u32 = @bitCast(dsty.load(off));
                const dual: bool = (pc.flags & 4) != 0 and (off == 0 or off + 1 == spirv.num_workgroups[1]);
                const eb: u32 = elemBytes(fmt_u);
                const drow_addr = pc.dst_addr + @as(u64, (dy * pc.dst_stride) * eb);
                const drow2_addr = pc.dst2_addr + @as(u64, (dy * pc.dst2_stride) * eb);
                var x: u32 = tid;
                while (x < w) : (x += LWS) {
                    const x_i: i32 = @bitCast(x);
                    const xp = x_i + pad_i;
                    dm.store(x, 128);
                    const val: f32 = 0.5625 * (loadF(srcpad, e1p, xp) + loadF(srcpad, e1n, xp)) -
                        0.0625 * (loadF(srcpad, e3p, xp) + loadF(srcpad, e3n, xp));
                    storeDynamic(fmt_u, drow_addr, x, val);
                    if (dual) storeDynamic(fmt_u, drow2_addr, x, val);
                }
            } else {
                comptime std.debug.assert((BX & 3) == 0);
                const u_i: i32 = @as(i32, @bitCast(tid)) - cen_i;
                const active: bool = tid < tph_u;

                if (tid < 4) {
                    storePc(0, tid, FLTMAX9);
                    storePc(1, tid, FLTMAX9);
                    storePc(0, tph_u + 4 + tid, FLTMAX9);
                    storePc(1, tph_u + 4 + tid, FLTMAX9);
                }
                intr.workgroupBarrier();

                const init_xp: i32 = if (use_mclip)
                    (if (!row_full and w > 1 and !bmaskBit((bda.Ptr(u32){ .addr = pc.bmask_addr }).offsetBytes(off * ((w + 31) >> 5) * 4), 1)) pad_i + 1 else pad_i)
                else
                    pad_i;
                if (active) {
                    storePc(0, tid + 4, connCostHp(
                        cn,
                        srcpad,
                        hpsrcpad,
                        e3p,
                        e1p,
                        e1n,
                        e3n,
                        init_xp,
                        u_i,
                        pc.alpha,
                        pc.beta,
                        pc.one_minus_ab,
                    ));
                }
                intr.workgroupBarrier();

                const margin: u32 = 2 * mdis_u + cn;
                const margin_i: i32 = @bitCast(margin);

                if (!use_mclip) {
                    const npairs: u32 = @max(w >> 1, 1);
                    const pb_pitch: u32 = (npairs * tph_u + 15) & ~@as(u32, 15);
                    const pb = (bda.Ptr(u8){ .addr = pc.pbackt_addr }).offsetBytes(off * pb_pitch);
                    const g1 = pc.gamma * 0.5;
                    const g2 = pc.gamma;
                    const tid_m2: u32 = if (tid >= 2) tid - 2 else 0;
                    const tid_m1: u32 = if (tid >= 1) tid - 1 else 0;
                    const tid_p1: u32 = if (tid + 1 < tph_u) tid + 1 else tph_u - 1;
                    const tid_p2: u32 = if (tid + 2 < tph_u) tid + 2 else tph_u - 1;
                    var x0: u32 = 1;
                    while (x0 < w) : (x0 += BX) {
                        const bn: u32 = @min(BX, w - x0);
                        // Cooperatively stage the 4-row `r` and `hp` stencil window as `vec4<f32>` in smem (`LDS.128`).
                        {
                            const n_cols: u32 = bn + 2 * margin;
                            const base_col: i32 = @as(i32, @bitCast(x0)) + pad_i - margin_i;
                            var ci_l: u32 = tid;
                            while (ci_l < n_cols) : (ci_l += LWS) {
                                const col: i32 = base_col + @as(i32, @bitCast(ci_l));
                                smem_r.*[ci_l] = .{ loadF(srcpad, e3p, col), loadF(srcpad, e1p, col), loadF(srcpad, e1n, col), loadF(srcpad, e3n, col) };
                                smem_r.*[CACHE_COLS + ci_l] = .{ loadF(hpsrcpad, e3p, col), loadF(hpsrcpad, e1p, col), loadF(hpsrcpad, e1n, col), loadF(hpsrcpad, e3n, col) };
                            }
                            intr.workgroupBarrier();
                        }

                        const nrun: u32 = (bn + RUN - 1) / RUN;
                        const nhalf: u32 = nrun * mdis_u;
                        var i: u32 = tid;
                        while (i < 2 * nhalf + nrun) : (i += LWS) {
                            if (i < 2 * nhalf) {
                                const odd = i >= nhalf;
                                const k: u32 = if (odd) i - nhalf else i;
                                const r: u32 = k / mdis_u;
                                const j: u32 = k - r * mdis_u;
                                const xsp_local: i32 = margin_i + @as(i32, @bitCast(r * RUN));
                                const rl: u32 = @min(RUN, bn - r * RUN);
                                const u_val: i32 = @bitCast(if (odd) (2 * j + 1) else (2 * (j + 1)));
                                const uh_val: i32 = u_val >> 1;
                                const lo0_val: i32 = if (odd) (-uh_val - 1) else -uh_val;
                                const s_base: u32 = if (odd) CACHE_COLS else 0;
                                costHpPairRun(
                                    cn,
                                    s_base,
                                    (r * RUN) * tph_u,
                                    xsp_local,
                                    rl,
                                    u_val,
                                    uh_val,
                                    lo0_val,
                                    cen_u,
                                    tph_u,
                                    pc.alpha,
                                    pc.beta,
                                    pc.one_minus_ab,
                                );
                            } else {
                                const r: u32 = i - 2 * nhalf;
                                const xsp_local: i32 = margin_i + @as(i32, @bitCast(r * RUN));
                                const rl: u32 = @min(RUN, bn - r * RUN);
                                costHpZeroRun(
                                    cn,
                                    (r * RUN) * tph_u,
                                    xsp_local,
                                    rl,
                                    cen_u,
                                    tph_u,
                                    pc.alpha,
                                    pc.one_minus_ab,
                                );
                            }
                        }
                        intr.workgroupBarrier();

                        var dx: u32 = 0;
                        var cst_row: u32 = 0;
                        var pb_off: u32 = ((x0 - 1) >> 1) * tph_u + tid;
                        if (defer_pb != 0) {
                            var q_idx: u32 = 0;
                            const n_full_quads: u32 = bn >> 2;
                            while (q_idx < n_full_quads) : ({
                                q_idx += 1;
                                dx += 4;
                                cst_row += 4 * tph_u;
                            }) {
                                var b0: u8 = 0;
                                if (active) {
                                    b0 = dpHpStep2Comptime(0, 1, tid, tid_m2, tid_m1, tid_p1, tid_p2, tph_u, cst_row, g1, g2);
                                }
                                intr.workgroupBarrier();
                                if (active) {
                                    const b1 = dpHpStep2Comptime(1, 0, tid, tid_m2, tid_m1, tid_p1, tid_p2, tph_u, cst_row + 2 * tph_u, g1, g2);
                                    smem_cst.*[q_idx * tph_u + tid] = @as(u32, b0) | (@as(u32, b1) << 8);
                                }
                                intr.workgroupBarrier();
                            }
                            if (active) {
                                var qf: u32 = 0;
                                while (qf < n_full_quads) : ({
                                    qf += 1;
                                    pb_off += 2 * tph_u;
                                }) {
                                    const packed_2 = smem_cst.*[qf * tph_u + tid];
                                    pb.store(pb_off, @truncate(packed_2));
                                    pb.store(pb_off + tph_u, @truncate(packed_2 >> 8));
                                }
                            }
                            if (dx < bn) {
                                var ping_t: u32 = 0;
                                if (dx + 1 < bn) {
                                    if (active) {
                                        const b0 = dpHpStep2Comptime(0, 1, tid, tid_m2, tid_m1, tid_p1, tid_p2, tph_u, cst_row, g1, g2);
                                        pb.store(pb_off, b0);
                                    }
                                    intr.workgroupBarrier();
                                    dx += 2;
                                    cst_row += 2 * tph_u;
                                    pb_off += tph_u;
                                    ping_t = 1;
                                }
                                if (dx < bn) {
                                    if (active) {
                                        const bd = dpHpStep1(ping_t, ping_t ^ 1, tid, cst_row, g1, g2);
                                        pb.store(pb_off, bd);
                                    }
                                    intr.workgroupBarrier();
                                }
                            }
                        } else {
                            while (dx + 3 < bn) : ({
                                dx += 4;
                                cst_row += 4 * tph_u;
                                pb_off += 2 * tph_u;
                            }) {
                                if (active) {
                                    const b0 = dpHpStep2Comptime(0, 1, tid, tid_m2, tid_m1, tid_p1, tid_p2, tph_u, cst_row, g1, g2);
                                    pb.store(pb_off, b0);
                                }
                                intr.workgroupBarrier();
                                if (active) {
                                    const b1 = dpHpStep2Comptime(1, 0, tid, tid_m2, tid_m1, tid_p1, tid_p2, tph_u, cst_row + 2 * tph_u, g1, g2);
                                    pb.store(pb_off + tph_u, b1);
                                }
                                intr.workgroupBarrier();
                            }
                            if (dx < bn) {
                                var ping_t: u32 = 0;
                                if (dx + 1 < bn) {
                                    if (active) {
                                        const b0 = dpHpStep2Comptime(0, 1, tid, tid_m2, tid_m1, tid_p1, tid_p2, tph_u, cst_row, g1, g2);
                                        pb.store(pb_off, b0);
                                    }
                                    intr.workgroupBarrier();
                                    dx += 2;
                                    cst_row += 2 * tph_u;
                                    pb_off += tph_u;
                                    ping_t = 1;
                                }
                                if (dx < bn) {
                                    if (active) {
                                        const bd = dpHpStep1(ping_t, ping_t ^ 1, tid, cst_row, g1, g2);
                                        pb.store(pb_off, bd);
                                    }
                                    intr.workgroupBarrier();
                                }
                            }
                        }
                    }

                    intr.workgroupStorageBarrier();
                    const dm = (bda.Ptr(u8){ .addr = pc.dmap_addr }).offsetBytes(off * pc.dmap_stride);
                    if (tid == 0) dm.store(w - 1, 128);
                    if (w >= 2) {
                        const btc_pairs: u32 = 4 * BX;
                        const last_pair: u32 = (w - 2) >> 1;
                        var f: i32 = 0;
                        var k: i32 = @bitCast(last_pair / btc_pairs);
                        while (k >= 0) : (k -= 1) {
                            const ku: u32 = @bitCast(k);
                            const plo: u32 = ku * btc_pairs;
                            const phi: u32 = @min(plo + btc_pairs - 1, last_pair);
                            const nb: u32 = (phi - plo + 1) * tph_u;
                            const nwords_pb: u32 = (nb + 3) >> 2;
                            const pb_u32 = bda.Ptr(u32){ .addr = pb.addr + @as(u64, plo * tph_u) };
                            var wi: u32 = tid;
                            while (wi < nwords_pb) : (wi += LWS) {
                                smem_cst.*[wi] = pb_u32.load(wi);
                            }
                            intr.workgroupBarrier();
                            if (tid == 0) {
                                const xlo_i: i32 = @bitCast(plo * 2);
                                const xhi: u32 = @min(phi * 2 + 1, w - 2);
                                var bx: i32 = @bitCast(xhi);
                                while (bx >= xlo_i) : (bx -= 1) {
                                    const bx_u: u32 = @bitCast(bx);
                                    const p_rel: u32 = (bx_u >> 1) - plo;
                                    const col: u32 = @bitCast(cen_i + f);
                                    const byte_idx: u32 = p_rel * tph_u + col;
                                    const word = smem_cst.*[byte_idx >> 2];
                                    const shift: u5 = @truncate(((byte_idx & 3) << 3) + ((bx_u & 1) << 2));
                                    const delta_u: u32 = (word >> shift) & 0xF;
                                    const delta: i32 = @as(i32, @bitCast(delta_u)) - 2;
                                    f += delta;
                                    dm.store(bx_u, @truncate(@as(u32, @bitCast(f + 128))));
                                }
                            }
                            intr.workgroupBarrier();
                        }
                    }
                    intr.workgroupStorageBarrier();

                    const dsty = bda.Ptr(i32){ .addr = pc.dsty_addr };
                    const dy: u32 = @bitCast(dsty.load(off));
                    const dual: bool = (pc.flags & 4) != 0 and (off == 0 or off + 1 == spirv.num_workgroups[1]);
                    const eb: u32 = elemBytes(fmt_u);
                    const drow_addr = pc.dst_addr + @as(u64, (dy * pc.dst_stride) * eb);
                    const drow2_addr = pc.dst2_addr + @as(u64, (dy * pc.dst2_stride) * eb);

                    var x: u32 = tid;
                    while (x < w) : (x += LWS) {
                        const x_i: i32 = @bitCast(x);
                        const dir: i32 = io.u8ToI32(dm.load(x)) - 128;
                        const xp = x_i + pad_i;
                        var val: f32 = undefined;
                        if ((dir & 1) == 0) {
                            const d2: i32 = dir >> 1;
                            const ad = absI32(d2);
                            if (x_i >= ad * 3 and x_i + ad * 3 <= w_i - 1) {
                                val = 0.5625 * (loadF(srcpad, e1p, xp + d2) + loadF(srcpad, e1n, xp - d2)) -
                                    0.0625 * (loadF(srcpad, e3p, xp + 3 * d2) + loadF(srcpad, e3n, xp - 3 * d2));
                            } else {
                                val = (loadF(srcpad, e1p, xp + d2) + loadF(srcpad, e1n, xp - d2)) * 0.5;
                            }
                        } else {
                            const d20: i32 = dir >> 1;
                            const d21: i32 = (dir + 1) >> 1;
                            const d30: i32 = (dir * 3) >> 1;
                            const d31: i32 = (dir * 3 + 1) >> 1;
                            const ad = @max(absI32(d30), absI32(d31));
                            if (x_i >= ad and x_i + ad <= w_i - 1) {
                                const c0 = loadF(srcpad, e3p, xp + d30) + loadF(srcpad, e3p, xp + d31);
                                const c1 = loadF(srcpad, e1p, xp + d20) + loadF(srcpad, e1p, xp + d21);
                                const c2 = loadF(srcpad, e1n, xp - d20) + loadF(srcpad, e1n, xp - d21);
                                const c3 = loadF(srcpad, e3n, xp - d30) + loadF(srcpad, e3n, xp - d31);
                                val = 0.28125 * (c1 + c2) - 0.03125 * (c0 + c3);
                            } else {
                                val = (loadF(srcpad, e1p, xp + d20) + loadF(srcpad, e1p, xp + d21) +
                                    loadF(srcpad, e1n, xp - d20) + loadF(srcpad, e1n, xp - d21)) * 0.25;
                            }
                        }
                        storeDynamic(fmt_u, drow_addr, x, val);
                        if (dual) storeDynamic(fmt_u, drow2_addr, x, val);
                    }
                } else {
                    // Masked HP forward pass: quad-aligned adaptive BX + trimmed RUN + scoped DP
                    // (pcosts normalized to buffer 0 at every quad boundary; stays under Ampere 96-reg cliff).
                    // Fully-active rows (`row_full`) bypass all bmask loads and gap walks.
                    const nwords: u32 = (w + 31) >> 5;
                    var cur_x: u32 = if (row_full) 1 else findNextActive((bda.Ptr(u32){ .addr = pc.bmask_addr }).offsetBytes(off * nwords * 4), nwords, 1, w);
                    while (cur_x < w) {
                        const x0: u32 = if (row_full) cur_x else (((cur_x - 1) & ~@as(u32, 3)) + 1);
                        const bn: u32 = if (row_full)
                            @min(BX, w - x0)
                        else blk: {
                            const bm_t = (bda.Ptr(u32){ .addr = pc.bmask_addr }).offsetBytes(off * nwords * 4);
                            const max_end: u32 = @min(x0 + BX, w);
                            const last_act: u32 = @bitCast(findPrevActive(bm_t, @as(i32, @bitCast(max_end - 1))));
                            break :blk @min(w - x0, ((last_act - x0) | 3) + 1);
                        };

                        {
                            const n_cols: u32 = bn + 2 * margin;
                            const base_col: i32 = @as(i32, @bitCast(x0)) + pad_i - margin_i;
                            var ci_l: u32 = tid;
                            while (ci_l < n_cols) : (ci_l += LWS) {
                                const col: i32 = base_col + @as(i32, @bitCast(ci_l));
                                smem_r.*[ci_l] = .{ loadF(srcpad, e3p, col), loadF(srcpad, e1p, col), loadF(srcpad, e1n, col), loadF(srcpad, e3n, col) };
                                smem_r.*[CACHE_COLS + ci_l] = .{ loadF(hpsrcpad, e3p, col), loadF(hpsrcpad, e1p, col), loadF(hpsrcpad, e1n, col), loadF(hpsrcpad, e3n, col) };
                            }
                            intr.workgroupBarrier();
                        }

                        const nrun: u32 = (bn + RUN - 1) / RUN;
                        const nhalf: u32 = nrun * mdis_u;
                        var i: u32 = tid;
                        while (i < 2 * nhalf + nrun) : (i += LWS) {
                            if (i < 2 * nhalf) {
                                const odd = i >= nhalf;
                                const k: u32 = if (odd) i - nhalf else i;
                                const r: u32 = k / mdis_u;
                                const j: u32 = k - r * mdis_u;
                                const run_len: u32 = @min(RUN, bn - r * RUN);
                                const u_val: i32 = @bitCast(if (odd) (2 * j + 1) else (2 * (j + 1)));
                                const uh_val: i32 = u_val >> 1;
                                const lo0_val: i32 = if (odd) (-uh_val - 1) else -uh_val;
                                const s_base: u32 = if (odd) CACHE_COLS else 0;
                                const m_run: u32 = if (row_full)
                                    1
                                else
                                    bmaskBitsU32((bda.Ptr(u32){ .addr = pc.bmask_addr }).offsetBytes(off * nwords * 4), nwords, x0 + r * RUN, run_len);
                                if (m_run != 0) {
                                    const first_t: u32 = if (row_full) 0 else @bitCast(intr.findLsb(m_run));
                                    const last_t: u32 = if (row_full) (run_len - 1) else @bitCast(intr.findMsb(m_run));
                                    costHpPairRun(cn, s_base, (r * RUN + first_t) * tph_u, margin_i + @as(i32, @bitCast(r * RUN + first_t)), last_t - first_t + 1, u_val, uh_val, lo0_val, cen_u, tph_u, pc.alpha, pc.beta, pc.one_minus_ab);
                                }
                            } else {
                                const r: u32 = i - 2 * nhalf;
                                const run_len: u32 = @min(RUN, bn - r * RUN);
                                const m_run: u32 = if (row_full)
                                    1
                                else
                                    bmaskBitsU32((bda.Ptr(u32){ .addr = pc.bmask_addr }).offsetBytes(off * nwords * 4), nwords, x0 + r * RUN, run_len);
                                if (m_run != 0) {
                                    const first_t: u32 = if (row_full) 0 else @bitCast(intr.findLsb(m_run));
                                    const last_t: u32 = if (row_full) (run_len - 1) else @bitCast(intr.findMsb(m_run));
                                    costHpZeroRun(cn, (r * RUN + first_t) * tph_u, margin_i + @as(i32, @bitCast(r * RUN + first_t)), last_t - first_t + 1, cen_u, tph_u, pc.alpha, pc.one_minus_ab);
                                }
                            }
                        }
                        intr.workgroupBarrier();

                        const npairs_d: u32 = @max(w >> 1, 1);
                        const pb_pitch_d: u32 = (npairs_d * tph_u + 15) & ~@as(u32, 15);
                        const pb_d = (bda.Ptr(u8){ .addr = pc.pbackt_addr }).offsetBytes(off * pb_pitch_d);
                        const bm_d = (bda.Ptr(u32){ .addr = pc.bmask_addr }).offsetBytes(off * nwords * 4);
                        const g1 = pc.gamma * 0.5;
                        const g2 = pc.gamma;
                        const tid_m2: u32 = if (tid >= 2) tid - 2 else 0;
                        const tid_m1: u32 = if (tid >= 1) tid - 1 else 0;
                        const tid_p1: u32 = if (tid + 1 < tph_u) tid + 1 else tph_u - 1;
                        const tid_p2: u32 = if (tid + 2 < tph_u) tid + 2 else tph_u - 1;
                        var dx: u32 = 0;
                        var cst_row: u32 = 0;
                        var pb_off: u32 = ((x0 - 1) >> 1) * tph_u + tid;
                        while (dx < bn) : ({
                            dx += 4;
                            cst_row += 4 * tph_u;
                            pb_off += 2 * tph_u;
                        }) {
                            const q_rem: u32 = @min(4, bn - dx);
                            const m4: u32 = if (row_full)
                                ((@as(u32, 1) << @as(u5, @truncate(q_rem))) - 1)
                            else
                                bmaskBitsU32(bm_d, nwords, x0 + dx, q_rem);
                            if (m4 == 0xF) {
                                if (active) {
                                    const b0 = dpHpStep2Comptime(0, 1, tid, tid_m2, tid_m1, tid_p1, tid_p2, tph_u, cst_row, g1, g2);
                                    pb_d.store(pb_off, b0);
                                }
                                intr.workgroupBarrier();
                                if (active) {
                                    const b1 = dpHpStep2Comptime(1, 0, tid, tid_m2, tid_m1, tid_p1, tid_p2, tph_u, cst_row + 2 * tph_u, g1, g2);
                                    pb_d.store(pb_off + tph_u, b1);
                                }
                                intr.workgroupBarrier();
                            } else if (m4 != 0) {
                                var ping_b: u32 = 0;
                                var b_lo: u8 = 0;
                                var b_hi: u8 = 0;
                                var sub: u32 = 0;
                                while (sub < q_rem) : (sub += 1) {
                                    if (((m4 >> @as(u5, @truncate(sub))) & 1) != 0) {
                                        const pong_b: u32 = ping_b ^ 1;
                                        if (active) {
                                            const bd = dpHpStep1(ping_b, pong_b, tid, cst_row + sub * tph_u, g1, g2);
                                            const sh_b: u3 = @truncate((sub & 1) * 4);
                                            if (sub < 2) {
                                                b_lo |= bd << sh_b;
                                            } else {
                                                b_hi |= bd << sh_b;
                                            }
                                        }
                                        intr.workgroupBarrier();
                                        ping_b = pong_b;
                                    }
                                }
                                if (active) {
                                    if ((m4 & 0x3) != 0) pb_d.store(pb_off, b_lo);
                                    if ((m4 & 0xC) != 0) pb_d.store(pb_off + tph_u, b_hi);
                                    if (ping_b != 0) storePc(0, tid + 4, loadPc(1, tid + 4));
                                }
                                if (ping_b != 0) intr.workgroupBarrier();
                            }
                        }

                        cur_x = if (row_full)
                            (x0 + bn)
                        else
                            findNextActive((bda.Ptr(u32){ .addr = pc.bmask_addr }).offsetBytes(off * nwords * 4), nwords, x0 + bn, w);
                    }

                    intr.workgroupStorageBarrier();
                    const npairs: u32 = @max(w >> 1, 1);
                    const pb_pitch: u32 = (npairs * tph_u + 15) & ~@as(u32, 15);
                    const pb = (bda.Ptr(u8){ .addr = pc.pbackt_addr }).offsetBytes(off * pb_pitch);
                    const bm = (bda.Ptr(u32){ .addr = pc.bmask_addr }).offsetBytes(off * nwords * 4);
                    const dm = (bda.Ptr(u8){ .addr = pc.dmap_addr }).offsetBytes(off * pc.dmap_stride);
                    if (tid == 0) dm.store(w - 1, 128);
                    if (w >= 2) {
                        const btc_pairs: u32 = 4 * BX;
                        const last_pair: u32 = (w - 2) >> 1;
                        var f: i32 = 0;
                        var bx_cur: i32 = @bitCast(w - 2);
                        var k: i32 = @bitCast(last_pair / btc_pairs);
                        while (k >= 0) : (k -= 1) {
                            const ku: u32 = @bitCast(k);
                            const plo: u32 = ku * btc_pairs;
                            const phi: u32 = @min(plo + btc_pairs - 1, last_pair);
                            const xlo_u: u32 = plo * 2;
                            const xhi_u: u32 = @min(phi * 2 + 1, w - 2);
                            const xlo_i: i32 = @bitCast(xlo_u);
                            const chunk_active: bool = row_full or bmaskAnyRange(bm, nwords, xlo_u + 1, xhi_u - xlo_u + 1);
                            if (chunk_active) {
                                const nb: u32 = (phi - plo + 1) * tph_u;
                                const nwords_pb: u32 = (nb + 3) >> 2;
                                const pb_u32 = bda.Ptr(u32){ .addr = pb.addr + @as(u64, plo * tph_u) };
                                var wi: u32 = tid;
                                while (wi < nwords_pb) : (wi += LWS) {
                                    smem_cst.*[wi] = pb_u32.load(wi);
                                }
                                intr.workgroupBarrier();
                                if (tid == 0) {
                                    if (row_full) {
                                        var bx: i32 = @bitCast(xhi_u);
                                        while (bx >= xlo_i) : (bx -= 1) {
                                            const bx_u: u32 = @bitCast(bx);
                                            const p_rel: u32 = (bx_u >> 1) - plo;
                                            const col: u32 = @bitCast(cen_i + f);
                                            const byte_idx: u32 = p_rel * tph_u + col;
                                            const word = smem_cst.*[byte_idx >> 2];
                                            const shift: u5 = @truncate(((byte_idx & 3) << 3) + ((bx_u & 1) << 2));
                                            const delta_u: u32 = (word >> shift) & 0xF;
                                            f += @as(i32, @bitCast(delta_u)) - 2;
                                            dm.store(bx_u, @truncate(@as(u32, @bitCast(f + 128))));
                                        }
                                    } else {
                                        while (bx_cur >= xlo_i) {
                                            const bx_u: u32 = @bitCast(bx_cur);
                                            if (bmaskBit(bm, bx_u + 1)) {
                                                const p_rel: u32 = (bx_u >> 1) - plo;
                                                const col: u32 = @bitCast(cen_i + f);
                                                const byte_idx: u32 = p_rel * tph_u + col;
                                                const word = smem_cst.*[byte_idx >> 2];
                                                const shift: u5 = @truncate(((byte_idx & 3) << 3) + ((bx_u & 1) << 2));
                                                const delta_u: u32 = (word >> shift) & 0xF;
                                                f += @as(i32, @bitCast(delta_u)) - 2;
                                                if (bmaskBit(bm, bx_u)) {
                                                    dm.store(bx_u, @truncate(@as(u32, @bitCast(f + 128))));
                                                }
                                                bx_cur -= 1;
                                            } else {
                                                const prev_act: i32 = findPrevActive(bm, bx_cur);
                                                if (prev_act < 1) {
                                                    if (prev_act == 0) dm.store(0, @truncate(@as(u32, @bitCast(f + 128))));
                                                    bx_cur = -1;
                                                } else {
                                                    const pa_u: u32 = @bitCast(prev_act);
                                                    var steps: u32 = bx_u - pa_u + 1;
                                                    const src_bx: u32 = pa_u - 1;
                                                    const in_chunk: bool = src_bx >= xlo_u;
                                                    while (steps > 0) : (steps -= 1) {
                                                        const d: i32 = if (in_chunk) blk: {
                                                            const p_rel: u32 = (src_bx >> 1) - plo;
                                                            const col: u32 = @bitCast(cen_i + f);
                                                            const byte_idx: u32 = p_rel * tph_u + col;
                                                            const word = smem_cst.*[byte_idx >> 2];
                                                            const shift: u5 = @truncate(((byte_idx & 3) << 3) + ((src_bx & 1) << 2));
                                                            break :blk @as(i32, @bitCast((word >> shift) & 0xF)) - 2;
                                                        } else readPbDeltaHp(pb, tph_u, cen_i, src_bx, f);
                                                        f += d;
                                                        if (d == 0) steps = 1;
                                                    }
                                                    dm.store(pa_u, @truncate(@as(u32, @bitCast(f + 128))));
                                                    bx_cur = prev_act - 1;
                                                }
                                            }
                                        }
                                    }
                                }
                                intr.workgroupBarrier();
                            } else {
                                if (tid == 0) {
                                    if (bx_cur >= xlo_i) {
                                        const prev_act: i32 = findPrevActive(bm, bx_cur);
                                        if (prev_act < 1) {
                                            if (prev_act == 0) dm.store(0, @truncate(@as(u32, @bitCast(f + 128))));
                                            bx_cur = -1;
                                        } else {
                                            const bx_u: u32 = @bitCast(bx_cur);
                                            const pa_u: u32 = @bitCast(prev_act);
                                            var steps: u32 = bx_u - pa_u + 1;
                                            const src_bx: u32 = pa_u - 1;
                                            while (steps > 0) : (steps -= 1) {
                                                const d = readPbDeltaHp(pb, tph_u, cen_i, src_bx, f);
                                                f += d;
                                                if (d == 0) steps = 1;
                                            }
                                            dm.store(pa_u, @truncate(@as(u32, @bitCast(f + 128))));
                                            bx_cur = prev_act - 1;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    intr.workgroupStorageBarrier();

                    const dsty = bda.Ptr(i32){ .addr = pc.dsty_addr };
                    const dy: u32 = @bitCast(dsty.load(off));
                    const dual: bool = (pc.flags & 4) != 0 and (off == 0 or off + 1 == spirv.num_workgroups[1]);
                    const eb: u32 = elemBytes(fmt_u);
                    const drow_addr = pc.dst_addr + @as(u64, (dy * pc.dst_stride) * eb);
                    const drow2_addr = pc.dst2_addr + @as(u64, (dy * pc.dst2_stride) * eb);

                    var x: u32 = tid;
                    while (x < w) : (x += LWS) {
                        const x_i: i32 = @bitCast(x);
                        const xp = x_i + pad_i;
                        var val: f32 = undefined;
                        if (!row_full and !bmaskBit(bm, x)) {
                            dm.store(x, 128);
                            val = 0.5625 * (loadF(srcpad, e1p, xp) + loadF(srcpad, e1n, xp)) -
                                0.0625 * (loadF(srcpad, e3p, xp) + loadF(srcpad, e3n, xp));
                        } else {
                            const dir: i32 = io.u8ToI32(dm.load(x)) - 128;
                            if ((dir & 1) == 0) {
                                const d2: i32 = dir >> 1;
                                const ad = absI32(d2);
                                if (x_i >= ad * 3 and x_i + ad * 3 <= w_i - 1) {
                                    val = 0.5625 * (loadF(srcpad, e1p, xp + d2) + loadF(srcpad, e1n, xp - d2)) -
                                        0.0625 * (loadF(srcpad, e3p, xp + 3 * d2) + loadF(srcpad, e3n, xp - 3 * d2));
                                } else {
                                    val = (loadF(srcpad, e1p, xp + d2) + loadF(srcpad, e1n, xp - d2)) * 0.5;
                                }
                            } else {
                                const d20: i32 = dir >> 1;
                                const d21: i32 = (dir + 1) >> 1;
                                const d30: i32 = (dir * 3) >> 1;
                                const d31: i32 = (dir * 3 + 1) >> 1;
                                const ad = @max(absI32(d30), absI32(d31));
                                if (x_i >= ad and x_i + ad <= w_i - 1) {
                                    const c0 = loadF(srcpad, e3p, xp + d30) + loadF(srcpad, e3p, xp + d31);
                                    const c1 = loadF(srcpad, e1p, xp + d20) + loadF(srcpad, e1p, xp + d21);
                                    const c2 = loadF(srcpad, e1n, xp - d20) + loadF(srcpad, e1n, xp - d21);
                                    const c3 = loadF(srcpad, e3n, xp - d30) + loadF(srcpad, e3n, xp - d31);
                                    val = 0.28125 * (c1 + c2) - 0.03125 * (c0 + c3);
                                } else {
                                    val = (loadF(srcpad, e1p, xp + d20) + loadF(srcpad, e1p, xp + d21) +
                                        loadF(srcpad, e1n, xp - d20) + loadF(srcpad, e1n, xp - d21)) * 0.25;
                                }
                            }
                        }
                        storeDynamic(fmt_u, drow_addr, x, val);
                        if (dual) storeDynamic(fmt_u, drow2_addr, x, val);
                    }
                }
            }
        }
    };
}
