//! Main `BM3D` SPIR-V compute kernel (Vulkan)
//! compute kernels.
//!
//! - `64` threads/WG (`2` warps × `4` groups of `8` sub-lanes, `required_subgroup_size = 32`).
//! - `9,472` bytes aliased workgroup shared memory (`smem_cur` vec4 broadcast + `l_e`/`l_xy`/`l_s`/`ge`/`gxy`/`gz`/`sxy` -> `buffer`/`wxy`/`wz`).
//! - Horizontal `K = 4` candidate evaluation (`bmErr4`) with `LDS.128` reference loads and runtime 8-row loop
//!   (2.91x fewer global loads, 16x fewer shared loads, compact SASS).
//! - Reads temporal/reference input planes directly from VapourSynth GPU frames via `SrcEntry` table.
//! - Uses 100% deterministic hardware `i32` fixed-point `atomicAddDeviceI32` with power-of-2 `fp_scale`.
//! - All 640 mode combinations (`temporal`, `chroma`, `final`, `bm_error`, `t2d`, `t1d`) are specialized
//!   at pipeline creation via SPIR-V specialization constants.

const std = @import("std");
const spirv = std.spirv;
const gpu = @import("gpu");
const bda = gpu.bda;
const intr = gpu.intr;
const sh = @import("shared").bm3d;
const xf = @import("bm3d_transforms.zig");

pub const panic = std.debug.no_panic;

const pc = @extern(*addrspace(.push_constant) const sh.Bm3dPush, .{
    .name = "pc",
});

extern var smem: [sh.smem_u32]u32 addrspace(.shared);
extern var smem_cur: [sh.smem_cur_v4]@Vector(4, f32) addrspace(.shared);

const FLT_MAX: f32 = 3.402823466e+38;
const FLT_EPS: f32 = 1.192092896e-07;
const U32_MAX: u32 = 0xFFFF_FFFF;

inline fn loadSmemF(idx: u32) f32 {
    return @bitCast(smem[idx]);
}

inline fn storeSmemF(idx: u32, val: f32) void {
    smem[idx] = @bitCast(val);
}

inline fn extract4(v: @Vector(4, f32), comptime idx: u32) f32 {
    return switch (idx) {
        0 => asm ("%ret = OpCompositeExtract %ty %v 0"
            : [ret] "" (-> f32),
            : [ty] "t" (f32),
              [v] "" (v),
        ),
        1 => asm ("%ret = OpCompositeExtract %ty %v 1"
            : [ret] "" (-> f32),
            : [ty] "t" (f32),
              [v] "" (v),
        ),
        2 => asm ("%ret = OpCompositeExtract %ty %v 2"
            : [ret] "" (-> f32),
            : [ty] "t" (f32),
              [v] "" (v),
        ),
        3 => asm ("%ret = OpCompositeExtract %ty %v 3"
            : [ret] "" (-> f32),
            : [ty] "t" (f32),
              [v] "" (v),
        ),
        else => @compileError("extract4 idx out of range"),
    };
}

inline fn f32ToI32SatRte(x: f32) i32 {
    const r = intr.roundEven(x);
    const c = @min(@max(r, -2147483648.0), 2147483520.0);
    return @intFromFloat(c);
}

inline fn reduceSubwarp8(x_in: f32) f32 {
    var x = x_in;
    x += intr.subgroupShuffleXor(x, 1);
    x += intr.subgroupShuffleXor(x, 2);
    x += intr.subgroupShuffleXor(x, 4);
    return x;
}

inline fn zmeanSmem(cur_v4_base: u32) f32 {
    const a0 = smem_cur[cur_v4_base + 0] + smem_cur[cur_v4_base + 2];
    const a1 = smem_cur[cur_v4_base + 4] + smem_cur[cur_v4_base + 6];
    const a2 = smem_cur[cur_v4_base + 8] + smem_cur[cur_v4_base + 10];
    const a3 = smem_cur[cur_v4_base + 12] + smem_cur[cur_v4_base + 14];
    const s0 = (a0 + a1) + (a2 + a3);
    const b0 = smem_cur[cur_v4_base + 1] + smem_cur[cur_v4_base + 3];
    const b1 = smem_cur[cur_v4_base + 5] + smem_cur[cur_v4_base + 7];
    const b2 = smem_cur[cur_v4_base + 9] + smem_cur[cur_v4_base + 11];
    const b3 = smem_cur[cur_v4_base + 13] + smem_cur[cur_v4_base + 15];
    const s1 = (b0 + b1) + (b2 + b3);
    const sum = ((extract4(s0, 0) + extract4(s0, 1)) + (extract4(s0, 2) + extract4(s0, 3))) +
        ((extract4(s1, 0) + extract4(s1, 1)) + (extract4(s1, 2) + extract4(s1, 3)));
    return sum * (1.0 / 64.0);
}

inline fn zmeanLocal(p: *const [64]f32) f32 {
    var cs: [8]f32 = undefined;
    inline for (0..8) |c| {
        cs[c] = ((p[0 * 8 + c] + p[1 * 8 + c]) + (p[2 * 8 + c] + p[3 * 8 + c])) +
            ((p[4 * 8 + c] + p[5 * 8 + c]) + (p[6 * 8 + c] + p[7 * 8 + c]));
    }
    return (((cs[0] + cs[1]) + (cs[2] + cs[3])) + ((cs[4] + cs[5]) + (cs[6] + cs[7]))) * (1.0 / 64.0);
}

inline fn znormSsdSmem(cur_v4_base: u32) f32 {
    var s0: @Vector(4, f32) = @splat(0.0);
    var s1: @Vector(4, f32) = @splat(0.0);
    var i: u32 = 0;
    while (i < 8) : (i += 1) {
        const v0 = smem_cur[cur_v4_base + i * 2];
        const v1 = smem_cur[cur_v4_base + i * 2 + 1];
        s0 = intr.fma4(v0, v0, s0);
        s1 = intr.fma4(v1, v1, s1);
    }
    return ((extract4(s0, 0) + extract4(s0, 1)) + (extract4(s0, 2) + extract4(s0, 3))) +
        ((extract4(s1, 0) + extract4(s1, 1)) + (extract4(s1, 2) + extract4(s1, 3)));
}

inline fn znormSsdLocal(p: *const [64]f32) f32 {
    var cd: [8]f32 = undefined;
    inline for (0..8) |c| {
        var s0: f32 = 0.0;
        var s1: f32 = 0.0;
        inline for (0..8) |i| {
            const v = p[i * 8 + c];
            if ((i & 1) == 0) s0 += v * v else s1 += v * v;
        }
        cd[c] = s0 + s1;
    }
    return ((cd[0] + cd[1]) + (cd[2] + cd[3])) + ((cd[4] + cd[5]) + (cd[6] + cd[7]));
}

inline fn bmPre(bm_error: u32, cur_v4_base: u32) f32 {
    if (bm_error == sh.bm_err_zssd or bm_error == sh.bm_err_zsad) {
        return zmeanSmem(cur_v4_base);
    } else if (bm_error == sh.bm_err_ssd_norm) {
        return @sqrt(znormSsdSmem(cur_v4_base));
    } else {
        return 0.0;
    }
}

inline fn accumVec4(bm_error: u32, c: f32, pv: @Vector(4, f32), acc: @Vector(4, f32)) @Vector(4, f32) {
    const dv: @Vector(4, f32) = @as(@Vector(4, f32), @splat(c)) - pv;
    if (bm_error == sh.bm_err_ssd) {
        return intr.fma4(dv, dv, acc);
    } else {
        return acc + @abs(dv);
    }
}

inline fn bmErr(
    bm_error: u32,
    cur_v4_base: u32,
    center_pre: f32,
    base_ptr: bda.Ptr(f32),
    stride: u32,
    cx: u32,
    cy: u32,
) f32 {
    if (bm_error == sh.bm_err_ssd or bm_error == sh.bm_err_sad) {
        const z4: @Vector(4, f32) = @splat(0.0);
        var e0_lo: @Vector(4, f32) = z4;
        var e0_hi: @Vector(4, f32) = z4;
        var e1_lo: @Vector(4, f32) = z4;
        var e1_hi: @Vector(4, f32) = z4;
        const row_step_bytes: u64 = @as(u64, stride << 2);
        var row_addr: u64 = base_ptr.addr + @as(u64, (cy * stride + cx) << 2);
        var i: u32 = 0;
        while (i < 8) : (i += 2) {
            {
                const c0 = smem_cur[cur_v4_base + i * 2];
                const c1 = smem_cur[cur_v4_base + i * 2 + 1];
                const rp = bda.Ptr(f32){ .addr = row_addr };
                const d0 = c0 - @Vector(4, f32){ rp.load(0), rp.load(1), rp.load(2), rp.load(3) };
                const d1 = c1 - @Vector(4, f32){ rp.load(4), rp.load(5), rp.load(6), rp.load(7) };
                if (bm_error == sh.bm_err_ssd) {
                    e0_lo = intr.fma4(d0, d0, e0_lo);
                    e0_hi = intr.fma4(d1, d1, e0_hi);
                } else {
                    e0_lo += @abs(d0);
                    e0_hi += @abs(d1);
                }
                row_addr += row_step_bytes;
            }
            {
                const c0 = smem_cur[cur_v4_base + i * 2 + 2];
                const c1 = smem_cur[cur_v4_base + i * 2 + 3];
                const rp = bda.Ptr(f32){ .addr = row_addr };
                const d0 = c0 - @Vector(4, f32){ rp.load(0), rp.load(1), rp.load(2), rp.load(3) };
                const d1 = c1 - @Vector(4, f32){ rp.load(4), rp.load(5), rp.load(6), rp.load(7) };
                if (bm_error == sh.bm_err_ssd) {
                    e1_lo = intr.fma4(d0, d0, e1_lo);
                    e1_hi = intr.fma4(d1, d1, e1_hi);
                } else {
                    e1_lo += @abs(d0);
                    e1_hi += @abs(d1);
                }
                row_addr += row_step_bytes;
            }
        }
        const lo = e0_lo + e1_lo;
        const hi = e0_hi + e1_hi;
        return ((extract4(lo, 0) + extract4(lo, 1)) + (extract4(lo, 2) + extract4(lo, 3))) +
            ((extract4(hi, 0) + extract4(hi, 1)) + (extract4(hi, 2) + extract4(hi, 3)));
    } else if (bm_error == sh.bm_err_zssd) {
        var nb: [64]f32 = undefined;
        inline for (0..8) |i| {
            const row_off: u32 = (cy + @as(u32, i)) * stride + cx;
            inline for (0..8) |c| nb[i * 8 + c] = base_ptr.load(row_off + @as(u32, c));
        }
        const dm = center_pre - zmeanLocal(&nb);
        var e0_lo: @Vector(4, f32) = @splat(0.0);
        var e0_hi: @Vector(4, f32) = @splat(0.0);
        var e1_lo: @Vector(4, f32) = @splat(0.0);
        var e1_hi: @Vector(4, f32) = @splat(0.0);
        const dmv: @Vector(4, f32) = @splat(dm);
        inline for (0..8) |i| {
            const c0 = smem_cur[cur_v4_base + @as(u32, i * 2)];
            const c1 = smem_cur[cur_v4_base + @as(u32, i * 2 + 1)];
            const v0 = c0 - @Vector(4, f32){ nb[i * 8 + 0], nb[i * 8 + 1], nb[i * 8 + 2], nb[i * 8 + 3] } - dmv;
            const v1 = c1 - @Vector(4, f32){ nb[i * 8 + 4], nb[i * 8 + 5], nb[i * 8 + 6], nb[i * 8 + 7] } - dmv;
            if ((i & 1) == 0) {
                e0_lo = intr.fma4(v0, v0, e0_lo);
                e0_hi = intr.fma4(v1, v1, e0_hi);
            } else {
                e1_lo = intr.fma4(v0, v0, e1_lo);
                e1_hi = intr.fma4(v1, v1, e1_hi);
            }
        }
        const lo = e0_lo + e1_lo;
        const hi = e0_hi + e1_hi;
        return ((extract4(lo, 0) + extract4(lo, 1)) + (extract4(lo, 2) + extract4(lo, 3))) +
            ((extract4(hi, 0) + extract4(hi, 1)) + (extract4(hi, 2) + extract4(hi, 3)));
    } else if (bm_error == sh.bm_err_zsad) {
        var nb: [64]f32 = undefined;
        inline for (0..8) |i| {
            const row_off: u32 = (cy + @as(u32, i)) * stride + cx;
            inline for (0..8) |c| nb[i * 8 + c] = base_ptr.load(row_off + @as(u32, c));
        }
        const dm = center_pre - zmeanLocal(&nb);
        var e0_lo: @Vector(4, f32) = @splat(0.0);
        var e0_hi: @Vector(4, f32) = @splat(0.0);
        var e1_lo: @Vector(4, f32) = @splat(0.0);
        var e1_hi: @Vector(4, f32) = @splat(0.0);
        const dmv: @Vector(4, f32) = @splat(dm);
        inline for (0..8) |i| {
            const c0 = smem_cur[cur_v4_base + @as(u32, i * 2)];
            const c1 = smem_cur[cur_v4_base + @as(u32, i * 2 + 1)];
            const v0 = c0 - @Vector(4, f32){ nb[i * 8 + 0], nb[i * 8 + 1], nb[i * 8 + 2], nb[i * 8 + 3] } - dmv;
            const v1 = c1 - @Vector(4, f32){ nb[i * 8 + 4], nb[i * 8 + 5], nb[i * 8 + 6], nb[i * 8 + 7] } - dmv;
            if ((i & 1) == 0) {
                e0_lo += @abs(v0);
                e0_hi += @abs(v1);
            } else {
                e1_lo += @abs(v0);
                e1_hi += @abs(v1);
            }
        }
        const lo = e0_lo + e1_lo;
        const hi = e0_hi + e1_hi;
        return ((extract4(lo, 0) + extract4(lo, 1)) + (extract4(lo, 2) + extract4(lo, 3))) +
            ((extract4(hi, 0) + extract4(hi, 1)) + (extract4(hi, 2) + extract4(hi, 3)));
    } else {
        // ssd/norm
        var nb: [64]f32 = undefined;
        inline for (0..8) |i| {
            const row_off: u32 = (cy + @as(u32, i)) * stride + cx;
            inline for (0..8) |c| nb[i * 8 + c] = base_ptr.load(row_off + @as(u32, c));
        }
        const neighbor_norm = @sqrt(znormSsdLocal(&nb));
        var e0_lo: @Vector(4, f32) = @splat(0.0);
        var e0_hi: @Vector(4, f32) = @splat(0.0);
        var e1_lo: @Vector(4, f32) = @splat(0.0);
        var e1_hi: @Vector(4, f32) = @splat(0.0);
        inline for (0..8) |i| {
            const c0 = smem_cur[cur_v4_base + @as(u32, i * 2)];
            const c1 = smem_cur[cur_v4_base + @as(u32, i * 2 + 1)];
            const p0 = @Vector(4, f32){ nb[i * 8 + 0], nb[i * 8 + 1], nb[i * 8 + 2], nb[i * 8 + 3] };
            const p1 = @Vector(4, f32){ nb[i * 8 + 4], nb[i * 8 + 5], nb[i * 8 + 6], nb[i * 8 + 7] };
            if ((i & 1) == 0) {
                e0_lo = intr.fma4(c0, p0, e0_lo);
                e0_hi = intr.fma4(c1, p1, e0_hi);
            } else {
                e1_lo = intr.fma4(c0, p0, e1_lo);
                e1_hi = intr.fma4(c1, p1, e1_hi);
            }
        }
        const lo = e0_lo + e1_lo;
        const hi = e0_hi + e1_hi;
        const err = ((extract4(lo, 0) + extract4(lo, 1)) + (extract4(lo, 2) + extract4(lo, 3))) +
            ((extract4(hi, 0) + extract4(hi, 1)) + (extract4(hi, 2) + extract4(hi, 3)));
        return 2.0 - 2.0 * err / (center_pre * neighbor_norm + FLT_EPS);
    }
}

inline fn insert8XY(e: *[8]f32, xys: *[8]u32, sq: *[8]u32, err_val: f32, cxy: u32, cs: u32) void {
    if (err_val < e[7]) {
        e[7] = err_val;
        xys[7] = cxy;
        sq[7] = cs;
        inline for (0..7) |ri| {
            const k: comptime_int = 7 - ri;
            if (e[k] < e[k - 1]) {
                const te = e[k - 1];
                const tx = xys[k - 1];
                const ts = sq[k - 1];
                e[k - 1] = e[k];
                xys[k - 1] = xys[k];
                sq[k - 1] = sq[k];
                e[k] = te;
                xys[k] = tx;
                sq[k] = ts;
            }
        }
    }
}

inline fn ginsert8XYZSmem(
    ge_base: u32,
    gxy_base: u32,
    gz_base: u32,
    err_val: f32,
    cxy: u32,
    cz: u32,
) void {
    if (err_val < loadSmemF(ge_base + 7)) {
        var pos: u32 = 8;
        inline for (0..8) |ri| {
            const k: comptime_int = 7 - ri;
            if (err_val < loadSmemF(ge_base + k)) pos = k;
        }
        inline for (0..7) |ri| {
            const k: comptime_int = 7 - ri;
            if (k == pos) {
                storeSmemF(ge_base + k, err_val);
                smem[gxy_base + k] = cxy;
                smem[gz_base + k] = cz;
            } else if (k > pos) {
                smem[ge_base + k] = smem[ge_base + (k - 1)];
                smem[gxy_base + k] = smem[gxy_base + (k - 1)];
                smem[gz_base + k] = smem[gz_base + (k - 1)];
            }
        }
        if (pos == 0) {
            storeSmemF(ge_base, err_val);
            smem[gxy_base] = cxy;
            smem[gz_base] = cz;
        }
    }
}

inline fn insert2XY(e: *[8]f32, xys: *[8]u32, sq: *[8]u32, err_val: f32, cxy: u32, cs: u32) void {
    if (err_val < e[1]) {
        if (err_val < e[0]) {
            e[1] = e[0];
            xys[1] = xys[0];
            sq[1] = sq[0];
            e[0] = err_val;
            xys[0] = cxy;
            sq[0] = cs;
        } else {
            e[1] = err_val;
            xys[1] = cxy;
            sq[1] = cs;
        }
    }
}

inline fn loadRow12Raw(row_addr: u64) [12]f32 {
    const rp = bda.Ptr(f32){ .addr = row_addr };
    return .{
        rp.load(0), rp.load(1), rp.load(2),  rp.load(3),
        rp.load(4), rp.load(5), rp.load(6),  rp.load(7),
        rp.load(8), rp.load(9), rp.load(10), rp.load(11),
    };
}

inline fn accumScal(bm_error: u32, c: f32, p: f32, acc: f32) f32 {
    const d: f32 = c - p;
    if (bm_error == sh.bm_err_ssd) {
        return intr.fma(d, d, acc);
    } else {
        return acc + @abs(d);
    }
}

inline fn accumRow5(
    bm_error: u32,
    c0: @Vector(4, f32),
    c1: @Vector(4, f32),
    p: [12]f32,
    acc4: *@Vector(4, f32),
    acc_last: *f32,
) void {
    var a4 = acc4.*;
    var a1 = acc_last.*;
    const k0 = extract4(c0, 0);
    const k1 = extract4(c0, 1);
    const k2 = extract4(c0, 2);
    const k3 = extract4(c0, 3);
    const k4 = extract4(c1, 0);
    const k5 = extract4(c1, 1);
    const k6 = extract4(c1, 2);
    const k7 = extract4(c1, 3);
    a4 = accumVec4(bm_error, k0, .{ p[0], p[1], p[2], p[3] }, a4);
    a1 = accumScal(bm_error, k0, p[4], a1);
    a4 = accumVec4(bm_error, k1, .{ p[1], p[2], p[3], p[4] }, a4);
    a1 = accumScal(bm_error, k1, p[5], a1);
    a4 = accumVec4(bm_error, k2, .{ p[2], p[3], p[4], p[5] }, a4);
    a1 = accumScal(bm_error, k2, p[6], a1);
    a4 = accumVec4(bm_error, k3, .{ p[3], p[4], p[5], p[6] }, a4);
    a1 = accumScal(bm_error, k3, p[7], a1);
    a4 = accumVec4(bm_error, k4, .{ p[4], p[5], p[6], p[7] }, a4);
    a1 = accumScal(bm_error, k4, p[8], a1);
    a4 = accumVec4(bm_error, k5, .{ p[5], p[6], p[7], p[8] }, a4);
    a1 = accumScal(bm_error, k5, p[9], a1);
    a4 = accumVec4(bm_error, k6, .{ p[6], p[7], p[8], p[9] }, a4);
    a1 = accumScal(bm_error, k6, p[10], a1);
    a4 = accumVec4(bm_error, k7, .{ p[7], p[8], p[9], p[10] }, a4);
    a1 = accumScal(bm_error, k7, p[11], a1);
    acc4.* = a4;
    acc_last.* = a1;
}

/// `accumRow5` against reference-block row `r`, read straight from `smem_cur`.
inline fn accumCurRow(
    bm_error: u32,
    cur_v4_base: u32,
    r: u32,
    p: [12]f32,
    acc4: *@Vector(4, f32),
    acc_last: *f32,
) void {
    accumRow5(bm_error, smem_cur[cur_v4_base + r * 2], smem_cur[cur_v4_base + r * 2 + 1], p, acc4, acc_last);
}

/// Evaluates a 3x5 2D tile of 15 candidates `(cx + 0..4, cy + 0..2)` in 10 source rows
/// (120 LDG.32s = 8.0 loads/cand, 48 LDS.128s = 3.2/cand, 15 accum regs).
/// Source row `r` meets reference row `r - k` for candidate row `k`. Reference rows are re-read
/// from `smem_cur` (up to 3x each) instead of kept in a rolling 3-row register window (6 vec4s
/// live across the unrolled body), trading LDS traffic for registers. Measured 2026-12-11,
/// BM3Dv2 f32 1080p, window/re-read ms ratio: r0 / r1 3070 Ti
/// 1.017x / 1.024x, 2080 Ti 0.977x / 1.069x, 4090 1.000x / 1.011x, 5060 0.989x / 1.053x,
/// 5070 Ti 1.030x / 1.007x, 5090 0.988x / 0.990x.
/// Covers a full 9x9 temporal box in 6 tiles (1 single sub-warp iteration) and 19x19 spatial in 28 tiles (4 iters).
inline fn bmErr3x5(
    bm_error: u32,
    cur_v4_base: u32,
    base_ptr: bda.Ptr(f32),
    stride: u32,
    cx: u32,
    cy: u32,
    o0: *@Vector(4, f32),
    o0_4: *f32,
    o1: *@Vector(4, f32),
    o1_4: *f32,
    o2: *@Vector(4, f32),
    o2_4: *f32,
) void {
    const z4: @Vector(4, f32) = @splat(0.0);
    var a0: @Vector(4, f32) = z4;
    var a0_4: f32 = 0.0;
    var a1: @Vector(4, f32) = z4;
    var a1_4: f32 = 0.0;
    var a2: @Vector(4, f32) = z4;
    var a2_4: f32 = 0.0;
    const row_step_bytes: u64 = @as(u64, stride << 2);
    var row_addr: u64 = base_ptr.addr + @as(u64, (cy * stride + cx) << 2);

    var r: u32 = 0;
    while (r < 10) : (r += 1) {
        const p = loadRow12Raw(row_addr);
        if (r < 8) accumCurRow(bm_error, cur_v4_base, r, p, &a0, &a0_4);
        if (r >= 1 and r < 9) accumCurRow(bm_error, cur_v4_base, r - 1, p, &a1, &a1_4);
        if (r >= 2) accumCurRow(bm_error, cur_v4_base, r - 2, p, &a2, &a2_4);
        row_addr += row_step_bytes;
    }
    o0.* = a0;
    o0_4.* = a0_4;
    o1.* = a1;
    o1_4.* = a1_4;
    o2.* = a2;
    o2_4.* = a2_4;
}

inline fn insertRow5(
    comptime top2: bool,
    pe: *[8]f32,
    pxy: *[8]u32,
    ps: *[8]u32,
    acc4: @Vector(4, f32),
    acc_last: f32,
    row_i: u32,
    col_start: u32,
    skip_x: u32,
    s_base: u32,
) void {
    const y_hi: u32 = row_i << 16;
    if (top2) {
        if (skip_x == 0) insert2XY(pe, pxy, ps, extract4(acc4, 0), y_hi | col_start, s_base);
        if (skip_x <= 1) insert2XY(pe, pxy, ps, extract4(acc4, 1), y_hi | (col_start + 1), s_base + 1);
        if (skip_x <= 2) insert2XY(pe, pxy, ps, extract4(acc4, 2), y_hi | (col_start + 2), s_base + 2);
        if (skip_x <= 3) insert2XY(pe, pxy, ps, extract4(acc4, 3), y_hi | (col_start + 3), s_base + 3);
        insert2XY(pe, pxy, ps, acc_last, y_hi | (col_start + 4), s_base + 4);
    } else {
        if (skip_x == 0) insert8XY(pe, pxy, ps, extract4(acc4, 0), y_hi | col_start, s_base);
        if (skip_x <= 1) insert8XY(pe, pxy, ps, extract4(acc4, 1), y_hi | (col_start + 1), s_base + 1);
        if (skip_x <= 2) insert8XY(pe, pxy, ps, extract4(acc4, 2), y_hi | (col_start + 2), s_base + 2);
        if (skip_x <= 3) insert8XY(pe, pxy, ps, extract4(acc4, 3), y_hi | (col_start + 3), s_base + 3);
        insert8XY(pe, pxy, ps, acc_last, y_hi | (col_start + 4), s_base + 4);
    }
}

inline fn searchRect(
    temporal: u32,
    bm_error: u32,
    top2_only: bool,
    cur_v4_base: u32,
    center_pre: f32,
    src_ptr: bda.Ptr(f32),
    src_stride: u32,
    left0: u32,
    right0: u32,
    top0: u32,
    bottom0: u32,
    seq_base0: u32,
    flat_n: u32,
    flat_sr: u32,
    flat_s_area: u32,
    lxy_base: u32,
    sub_lane_id: u32,
    active: bool,
    pe: *[8]f32,
    pxy: *[8]u32,
    ps: *[8]u32,
) void {
    const rw: u32 = right0 - left0 + 1;
    const rh: u32 = bottom0 - top0 + 1;
    const multi: bool = temporal != 0 and flat_n > 1;
    if (bm_error == sh.bm_err_ssd or bm_error == sh.bm_err_sad) {
        if (rw >= 5 and rh >= 3) {
            const ntx: u32 = (rw + 4) / 5;
            const nty: u32 = (rh + 2) / 3;
            const tiles_per_rect: u32 = nty * ntx;
            const total_tiles: u32 = if (multi) flat_n * tiles_per_rect else tiles_per_rect;
            if (active and sub_lane_id < total_tiles) {
                var rect_ci: u32 = 0;
                var ty: u32 = 0;
                var tx: u32 = sub_lane_id;
                while (tx >= ntx) {
                    tx -= ntx;
                    ty += 1;
                }
                var cur_left: u32 = left0;
                var cur_top: u32 = top0;
                var cur_seq: u32 = seq_base0;
                if (multi and ty >= nty) {
                    while (ty >= nty) {
                        ty -= nty;
                        rect_ci += 1;
                    }
                    const sxy = smem[lxy_base + rect_ci];
                    cur_left = (sxy & 0xFFFF) - flat_sr;
                    cur_top = (sxy >> 16) - flat_sr;
                    cur_seq = rect_ci * flat_s_area;
                }
                var step_ty: u32 = 0;
                var step_tx: u32 = 8;
                while (step_tx >= ntx) {
                    step_tx -= ntx;
                    step_ty += 1;
                }
                var ti: u32 = sub_lane_id;
                while (ti < total_tiles) : (ti += 8) {
                    const row_off_raw: u32 = ty * 3;
                    const full_y: bool = row_off_raw + 2 < rh;
                    const row_off: u32 = if (full_y) row_off_raw else rh - 3;
                    const skip_y: u32 = if (full_y) 0 else 3 - (rh - row_off_raw);
                    const row_start: u32 = cur_top + row_off;

                    const col_off_raw: u32 = tx * 5;
                    const full_x: bool = col_off_raw + 4 < rw;
                    const col_off: u32 = if (full_x) col_off_raw else rw - 5;
                    const skip_x: u32 = if (full_x) 0 else 5 - (rw - col_off_raw);
                    const col_start: u32 = cur_left + col_off;

                    var a0: @Vector(4, f32) = undefined;
                    var a0_4: f32 = undefined;
                    var a1: @Vector(4, f32) = undefined;
                    var a1_4: f32 = undefined;
                    var a2: @Vector(4, f32) = undefined;
                    var a2_4: f32 = undefined;
                    bmErr3x5(bm_error, cur_v4_base, src_ptr, src_stride, col_start, row_start, &a0, &a0_4, &a1, &a1_4, &a2, &a2_4);

                    const s0: u32 = cur_seq + row_off * rw + col_off;
                    if (top2_only) {
                        if (skip_y == 0) insertRow5(true, pe, pxy, ps, a0, a0_4, row_start, col_start, skip_x, s0);
                        if (skip_y <= 1) insertRow5(true, pe, pxy, ps, a1, a1_4, row_start + 1, col_start, skip_x, s0 + rw);
                        insertRow5(true, pe, pxy, ps, a2, a2_4, row_start + 2, col_start, skip_x, s0 + 2 * rw);
                    } else {
                        if (skip_y == 0) insertRow5(false, pe, pxy, ps, a0, a0_4, row_start, col_start, skip_x, s0);
                        if (skip_y <= 1) insertRow5(false, pe, pxy, ps, a1, a1_4, row_start + 1, col_start, skip_x, s0 + rw);
                        insertRow5(false, pe, pxy, ps, a2, a2_4, row_start + 2, col_start, skip_x, s0 + 2 * rw);
                    }

                    ty += step_ty;
                    tx += step_tx;
                    if (tx >= ntx) {
                        tx -= ntx;
                        ty += 1;
                    }
                    if (multi and ty >= nty) {
                        var adv = false;
                        while (ty >= nty) {
                            ty -= nty;
                            rect_ci += 1;
                            adv = true;
                        }
                        if (adv and rect_ci < flat_n) {
                            const sxy = smem[lxy_base + rect_ci];
                            cur_left = (sxy & 0xFFFF) - flat_sr;
                            cur_top = (sxy >> 16) - flat_sr;
                            cur_seq = rect_ci * flat_s_area;
                        }
                    }
                }
            }
            return;
        }
    }
    const per_rect: u32 = rh * rw;
    const total: u32 = if (multi) flat_n * per_rect else per_rect;
    if (active and sub_lane_id < total) {
        var rect_ci: u32 = 0;
        var row_off: u32 = 0;
        var col_off: u32 = sub_lane_id;
        while (col_off >= rw) {
            col_off -= rw;
            row_off += 1;
        }
        var cur_left: u32 = left0;
        var cur_top: u32 = top0;
        var cur_seq: u32 = seq_base0;
        if (multi and row_off >= rh) {
            while (row_off >= rh) {
                row_off -= rh;
                rect_ci += 1;
            }
            const sxy = smem[lxy_base + rect_ci];
            cur_left = (sxy & 0xFFFF) - flat_sr;
            cur_top = (sxy >> 16) - flat_sr;
            cur_seq = rect_ci * flat_s_area;
        }
        var step_r: u32 = 0;
        var step_c: u32 = 8;
        while (step_c >= rw) {
            step_c -= rw;
            step_r += 1;
        }
        var s: u32 = sub_lane_id;
        while (s < total) : (s += 8) {
            const err_v = bmErr(bm_error, cur_v4_base, center_pre, src_ptr, src_stride, cur_left + col_off, cur_top + row_off);
            if (top2_only) {
                insert2XY(pe, pxy, ps, err_v, ((cur_top + row_off) << 16) | (cur_left + col_off), cur_seq + row_off * rw + col_off);
            } else {
                insert8XY(pe, pxy, ps, err_v, ((cur_top + row_off) << 16) | (cur_left + col_off), cur_seq + row_off * rw + col_off);
            }
            row_off += step_r;
            col_off += step_c;
            if (col_off >= rw) {
                col_off -= rw;
                row_off += 1;
            }
            if (multi and row_off >= rh) {
                while (row_off >= rh) {
                    row_off -= rh;
                    rect_ci += 1;
                }
                if (rect_ci < flat_n) {
                    const sxy = smem[lxy_base + rect_ci];
                    cur_left = (sxy & 0xFFFF) - flat_sr;
                    cur_top = (sxy >> 16) - flat_sr;
                    cur_seq = rect_ci * flat_s_area;
                }
            }
        }
    }
}

/// Register-only 8-lane butterfly merge for `is_temp and ps_num <= 2`:
/// zero `smem` round-trip (`STS`/`LDS`) and only 1 barrier instead of 4 per temporal slice.
inline fn mergeTop2Reg(
    pe: *const [8]f32,
    pxy: *const [8]u32,
    ps: *const [8]u32,
    ps_num: u32,
    slice_idx: u32,
    grp8: u32,
    sub_lane_id: u32,
) void {
    var be0: f32 = pe[0];
    var bs0: u32 = ps[0];
    var bxy0: u32 = pxy[0];
    var bl0: u32 = sub_lane_id;
    var bv0: u32 = @intFromBool(bs0 != U32_MAX);
    inline for (.{ 1, 2, 4 }) |mask| {
        const oe = intr.subgroupShuffleXor(be0, mask);
        const os = intr.subgroupShuffleXorU32(bs0, mask);
        const oxy = intr.subgroupShuffleXorU32(bxy0, mask);
        const ol = intr.subgroupShuffleXorU32(bl0, mask);
        const ov = intr.subgroupShuffleXorU32(bv0, mask);
        const take: bool = (ov != 0) and (bv0 == 0 or oe < be0 or (oe == be0 and os < bs0));
        if (take) {
            be0 = oe;
            bs0 = os;
            bxy0 = oxy;
            bl0 = ol;
            bv0 = ov;
        }
    }
    if (sub_lane_id == 0) {
        ginsert8XYZSmem(grp8 + sh.off_ge, grp8 + sh.off_gxy, grp8 + sh.off_gz, be0, bxy0, slice_idx);
        smem[grp8 + sh.off_seed_xy + 0] = bxy0;
    }
    if (ps_num == 2) {
        const use1: bool = (sub_lane_id == bl0);
        var be1: f32 = if (use1) pe[1] else pe[0];
        var bs1: u32 = if (use1) ps[1] else ps[0];
        var bxy1: u32 = if (use1) pxy[1] else pxy[0];
        var bl1: u32 = sub_lane_id;
        var bv1: u32 = @intFromBool(bs1 != U32_MAX);
        inline for (.{ 1, 2, 4 }) |mask| {
            const oe = intr.subgroupShuffleXor(be1, mask);
            const os = intr.subgroupShuffleXorU32(bs1, mask);
            const oxy = intr.subgroupShuffleXorU32(bxy1, mask);
            const ol = intr.subgroupShuffleXorU32(bl1, mask);
            const ov = intr.subgroupShuffleXorU32(bv1, mask);
            const take: bool = (ov != 0) and (bv1 == 0 or oe < be1 or (oe == be1 and os < bs1));
            if (take) {
                be1 = oe;
                bs1 = os;
                bxy1 = oxy;
                bl1 = ol;
                bv1 = ov;
            }
        }
        if (sub_lane_id == 0) {
            ginsert8XYZSmem(grp8 + sh.off_ge, grp8 + sh.off_gxy, grp8 + sh.off_gz, be1, bxy1, slice_idx);
            smem[grp8 + sh.off_seed_xy + 1] = bxy1;
        }
    }
}

/// Register-only 8-lane sub-warp parallel k-way merge of the 8 sorted 8-element per-lane lists.
/// Zero `smem` round-trip (`STS`/`LDS`): pops winners by shifting `pe/pxy/ps` in registers.
inline fn mergeGroup64Parallel(
    temporal: u32,
    is_temp: bool,
    limit: u32,
    radius: u32,
    slice_idx: u32,
    grp8: u32,
    sub_lane_id: u32,
    pe: *[8]f32,
    pxy: *[8]u32,
    ps: *[8]u32,
) void {
    var head: u32 = 0;
    var seed_xy: u32 = 0;
    var k: u32 = 0;
    while (k < limit) : (k += 1) {
        const valid: bool = head < 8;
        var be: f32 = if (valid) pe[0] else FLT_MAX;
        var bs: u32 = if (valid) ps[0] else U32_MAX;
        var bxy: u32 = if (valid) pxy[0] else 0;
        var bl: u32 = sub_lane_id;
        var bvalid: u32 = @intFromBool(valid);

        inline for (.{ 1, 2, 4 }) |mask| {
            const oe = intr.subgroupShuffleXor(be, mask);
            const os = intr.subgroupShuffleXorU32(bs, mask);
            const oxy = intr.subgroupShuffleXorU32(bxy, mask);
            const ol = intr.subgroupShuffleXorU32(bl, mask);
            const ov = intr.subgroupShuffleXorU32(bvalid, mask);
            const take_other: bool = (ov != 0) and (bvalid == 0 or oe < be or (oe == be and os < bs));
            if (take_other) {
                be = oe;
                bs = os;
                bxy = oxy;
                bl = ol;
                bvalid = ov;
            }
        }

        if (sub_lane_id == bl) {
            head += 1;
            inline for (0..7) |i| {
                pe[i] = pe[i + 1];
                pxy[i] = pxy[i + 1];
                ps[i] = ps[i + 1];
            }
            pe[7] = FLT_MAX;
            pxy[7] = 0;
            ps[7] = U32_MAX;
        }
        if (sub_lane_id == k) seed_xy = bxy;

        if (!is_temp) {
            if (sub_lane_id == k) {
                storeSmemF(grp8 + sh.off_ge + k, be);
                smem[grp8 + sh.off_gxy + k] = bxy;
                smem[grp8 + sh.off_gz + k] = radius;
                if (temporal != 0) smem[grp8 + sh.off_sxy + k] = bxy;
            }
        } else {
            if (sub_lane_id == 0) {
                ginsert8XYZSmem(grp8 + sh.off_ge, grp8 + sh.off_gxy, grp8 + sh.off_gz, be, bxy, slice_idx);
            }
        }
    }
    if (temporal != 0) {
        intr.subgroupBarrier();
        if (sub_lane_id < limit) smem[grp8 + sh.off_seed_xy + sub_lane_id] = seed_xy;
    }
}

inline fn transformPack8(
    kind: u32,
    comptime forward: bool,
    comptime stride: comptime_int,
    comptime howmany_stride: comptime_int,
    data: *[64]f32,
) void {
    inline for (0..8) |iter| {
        const base: comptime_int = iter * howmany_stride;
        var v: [8]f32 = undefined;
        inline for (0..8) |i| v[i] = data[base + i * stride];
        xf.apply(kind, forward, &v);
        inline for (0..8) |i| data[base + i * stride] = v[i];
    }
}

inline fn transposePack8(data: *[64]f32, wbase: u32, lane_id: u32) void {
    const lane_mod8: u32 = lane_id & 7;
    const lane_grp8: u32 = lane_id & ~@as(u32, 7);
    inline for (0..8) |iter| {
        const base: comptime_int = iter * 8;
        intr.subgroupBarrier();
        inline for (0..8) |i| {
            storeSmemF(wbase + @as(u32, i) * sh.smem_stride + lane_id, data[base + i]);
        }
        intr.subgroupBarrier();
        inline for (0..8) |i| {
            data[base + i] = loadSmemF(wbase + lane_mod8 * sh.smem_stride + lane_grp8 + @as(u32, i));
        }
    }
}

inline fn hardThresholding(data: *[64]f32, sigma: f32, sub_lane_id: u32) f32 {
    var ks: [4]f32 = @splat(0.0);
    inline for (0..64) |i| {
        const val = data[i];
        const thr: f32 = if (i == 0 and sub_lane_id == 0) 0.0 else sigma;
        const keep: bool = @abs(val) >= thr;
        ks[i & 3] += if (keep) 1.0 else 0.0;
        data[i] = if (keep) val * (1.0 / 4096.0) else 0.0;
    }
    const k = reduceSubwarp8((ks[0] + ks[1]) + (ks[2] + ks[3]));
    return 1.0 / k;
}

inline fn wienerFiltering(data: *[64]f32, ref: *const [64]f32, sigma: f32, sub_lane_id: u32) f32 {
    var ks: [4]f32 = @splat(0.0);
    const sig2 = sigma * sigma;
    inline for (0..64) |i| {
        const val = data[i];
        const rv = ref[i];
        const rv2 = rv * rv;
        var coeff: f32 = rv2 / (rv2 + sig2);
        if (i == 0 and sub_lane_id == 0) coeff = 1.0;
        ks[i & 3] += coeff * coeff;
        data[i] = (val * coeff) * (1.0 / 4096.0);
    }
    const k = reduceSubwarp8((ks[0] + ks[1]) + (ks[2] + ks[3]));
    return 1.0 / k;
}

inline fn collaborativeHard(
    t2d: u32,
    t1d: u32,
    data: *[64]f32,
    sigma: f32,
    wbase: u32,
    lane_id: u32,
    sub_lane_id: u32,
) f32 {
    inline for (0..2) |_| {
        transformPack8(t2d, true, 1, 8, data);
        transposePack8(data, wbase, lane_id);
    }
    transformPack8(t1d, true, 8, 1, data);

    const w = hardThresholding(data, sigma, sub_lane_id);

    inline for (0..2) |_| {
        transformPack8(t2d, false, 1, 8, data);
        transposePack8(data, wbase, lane_id);
    }
    transformPack8(t1d, false, 8, 1, data);
    return w;
}

inline fn collaborativeWiener(
    t2d: u32,
    t1d: u32,
    data: *[64]f32,
    ref: *[64]f32,
    sigma: f32,
    wbase: u32,
    lane_id: u32,
    sub_lane_id: u32,
) f32 {
    inline for (0..2) |_| {
        transformPack8(t2d, true, 1, 8, data);
        transposePack8(data, wbase, lane_id);
    }
    transformPack8(t1d, true, 8, 1, data);

    inline for (0..2) |_| {
        transformPack8(t2d, true, 1, 8, ref);
        transposePack8(ref, wbase, lane_id);
    }
    transformPack8(t1d, true, 8, 1, ref);

    const w = wienerFiltering(data, ref, sigma, sub_lane_id);

    inline for (0..2) |_| {
        transformPack8(t2d, false, 1, 8, data);
        transposePack8(data, wbase, lane_id);
    }
    transformPack8(t1d, false, 8, 1, data);
    return w;
}

inline fn loadSrcPtr(tbl_u64: bda.Ptr(u64), entry_idx: u32) bda.Ptr(f32) {
    return bda.Ptr(f32){ .addr = tbl_u64.load(entry_idx * 2) };
}

inline fn loadSrcStride(tbl_u32: bda.Ptr(u32), entry_idx: u32) u32 {
    return tbl_u32.load(entry_idx * 4 + 2);
}

pub export fn bm3d() callconv(.{ .spirv_kernel = .{ .x = sh.wg_size, .y = 1, .z = 1 } }) void {
    @setEvalBranchQuota(60000);

    const temporal: u32 = spirv.specConst(u32, 0, 0);
    const chroma: u32 = spirv.specConst(u32, 0, 1);
    const final_pass: u32 = spirv.specConst(u32, 0, 2);
    const bm_error: u32 = spirv.specConst(u32, 0, 3);
    const t2d: u32 = spirv.specConst(u32, 0, 4);
    const t1d: u32 = spirv.specConst(u32, 0, 5);

    const width: u32 = pc.width;
    const height: u32 = pc.height;
    const block_step: u32 = pc.block_step;
    const radius: u32 = if (temporal != 0) pc.radius else 0;
    const tw: u32 = 2 * radius + 1;
    const num_planes: u32 = if (chroma != 0) 3 else 1;

    const y_raw: u32 = block_step * spirv.workgroup_id[1];
    if (y_raw >= height - 8 + block_step) return;

    const tid: u32 = spirv.local_invocation_id[0];
    const warp_id: u32 = if (sh.warps == 1) 0 else tid >> 5;
    const lane_id: u32 = if (sh.warps == 1) tid else tid & 31;
    const group: u32 = lane_id >> 3;
    const sub_lane_id: u32 = lane_id & 7;

    const wbase: u32 = warp_id * sh.warp_smem_u32;
    const grp64: u32 = wbase + group * 64;
    const grp8: u32 = wbase + group * 8;
    const wxy_base: u32 = grp8 + sh.off_wxy;
    const wz_base: u32 = grp8 + sh.off_wz;
    const cur_v4_base: u32 = (warp_id * 4 + group) * sh.cur_group_v4;

    const gid: u32 = spirv.workgroup_id[0] * sh.warps + warp_id;
    const x_raw: u32 = (4 * gid + group) * block_step;
    const active: bool = x_raw < width - 8 + block_step;
    const x: u32 = @min(if (active) x_raw else 0, width - 8);
    const y: u32 = @min(y_raw, height - 8);

    const tbl_u64 = bda.Ptr(u64){ .addr = pc.src_table_addr };
    const tbl_u32 = bda.Ptr(u32){ .addr = pc.src_table_addr };

    // Load 8x8 reference patch cooperatively (coalesced into scratch `le_base`), then pack into `smem_cur` vec4s.
    const c_ptr = loadSrcPtr(tbl_u64, radius);
    const c_stride = loadSrcStride(tbl_u32, radius);
    {
        const le_base: u32 = grp64 + sh.off_le;
        const base_off: u32 = y * c_stride + x + sub_lane_id;
        inline for (0..8) |i| {
            storeSmemF(le_base + @as(u32, i * 8) + sub_lane_id, c_ptr.load(base_off + @as(u32, i) * c_stride));
        }
        intr.subgroupBarrier();
        const row_off: u32 = le_base + sub_lane_id * 8;
        smem_cur[cur_v4_base + sub_lane_id * 2] = .{
            loadSmemF(row_off + 0),
            loadSmemF(row_off + 1),
            loadSmemF(row_off + 2),
            loadSmemF(row_off + 3),
        };
        smem_cur[cur_v4_base + sub_lane_id * 2 + 1] = .{
            loadSmemF(row_off + 4),
            loadSmemF(row_off + 5),
            loadSmemF(row_off + 6),
            loadSmemF(row_off + 7),
        };
    }
    intr.subgroupBarrier();
    const center_pre: f32 = bmPre(bm_error, cur_v4_base);

    // 1 & 2. Unified spatial (step == 0) + temporal predictive (step == 1 .. 2*radius) block matching.
    // Single `searchRect` + `mergeGroup64` call site cuts temporal SASS size by ~40% and lowers reg pressure.
    {
        const total_steps: u32 = if (temporal != 0) tw else 1;
        var step: u32 = 0;
        while (step < total_steps) : (step += 1) {
            const is_temp: bool = temporal != 0 and step != 0;
            if (temporal != 0 and step == radius + 1) {
                intr.subgroupBarrier();
                smem[grp8 + sh.off_seed_xy + sub_lane_id] = smem[grp8 + sh.off_sxy + sub_lane_id];
                intr.subgroupBarrier();
            }

            const slice_idx: u32 = if (!is_temp) radius else if (step <= radius) radius - step else step;
            const s_ptr = loadSrcPtr(bda.Ptr(u64){ .addr = pc.src_table_addr }, slice_idx);
            const s_stride = loadSrcStride(bda.Ptr(u32){ .addr = pc.src_table_addr }, slice_idx);
            const n_rects: u32 = if (!is_temp) 1 else pc.ps_num;
            const sr: u32 = if (!is_temp) pc.bm_range else pc.ps_range;
            const s_area: u32 = if (!is_temp) 0 else (2 * sr + 1) * (2 * sr + 1);

            var pe: [8]f32 = @splat(FLT_MAX);
            var pxy: [8]u32 = @splat(0);
            var ps: [8]u32 = @splat(U32_MAX);

            var eff_n: u32 = n_rects;
            if (is_temp and n_rects == 2) {
                const s0 = smem[grp8 + sh.off_seed_xy + 0];
                const s1 = smem[grp8 + sh.off_seed_xy + 1];
                const x0: u32 = s0 & 0xFFFF;
                const y0: u32 = s0 >> 16;
                const x1: u32 = s1 & 0xFFFF;
                const y1: u32 = s1 >> 16;
                const dx: u32 = if (x1 >= x0) x1 - x0 else x0 - x1;
                const dy: u32 = if (y1 >= y0) y1 - y0 else y0 - y1;
                const prune_d: u32 = @min(sr, 2);
                if (dx <= prune_d and dy <= prune_d) eff_n = 1;
            }

            var all_interior: bool = false;
            if (is_temp and eff_n > 1) {
                all_interior = true;
                var chk: u32 = 0;
                while (chk < eff_n) : (chk += 1) {
                    const sxy = smem[grp8 + sh.off_seed_xy + chk];
                    const sx: u32 = sxy & 0xFFFF;
                    const sy: u32 = sxy >> 16;
                    if (sx < sr or sx + sr > width - 8 or sy < sr or sy + sr > height - 8) {
                        all_interior = false;
                    }
                }
            }

            const top2_only: bool = is_temp and pc.ps_num <= 2;
            const outer_n: u32 = if (all_interior) 1 else eff_n;
            const flat_n: u32 = if (all_interior) eff_n else 1;
            var ci: u32 = 0;
            while (ci < outer_n) : (ci += 1) {
                const cx0: u32 = if (!is_temp) x else (smem[grp8 + sh.off_seed_xy + ci] & 0xFFFF);
                const cy0: u32 = if (!is_temp) y else (smem[grp8 + sh.off_seed_xy + ci] >> 16);

                const left: u32 = if (cx0 > sr) cx0 - sr else 0;
                const right: u32 = @min(cx0 + sr, width - 8);
                const top: u32 = if (cy0 > sr) cy0 - sr else 0;
                const bottom: u32 = @min(cy0 + sr, height - 8);

                searchRect(
                    temporal,
                    bm_error,
                    top2_only,
                    cur_v4_base,
                    center_pre,
                    s_ptr,
                    s_stride,
                    left,
                    right,
                    top,
                    bottom,
                    ci * s_area,
                    flat_n,
                    sr,
                    s_area,
                    grp8 + sh.off_seed_xy,
                    sub_lane_id,
                    active,
                    &pe,
                    &pxy,
                    &ps,
                );
            }

            if (top2_only) {
                intr.subgroupBarrier();
                mergeTop2Reg(&pe, &pxy, &ps, pc.ps_num, slice_idx, grp8, sub_lane_id);
                intr.subgroupBarrier();
            } else {
                const merge_limit: u32 = if (!is_temp) 8 else pc.ps_num;
                mergeGroup64Parallel(temporal, is_temp, merge_limit, radius, slice_idx, grp8, sub_lane_id, &pe, &pxy, &ps);
                if (temporal != 0) intr.subgroupBarrier();
            }
        }
    }

    // 3. Ensure self patch (x, y, radius) is present in place in smem wxy/wz (aliased with gxy/gz).
    intr.subgroupBarrier();
    if (sub_lane_id == 0) {
        const self_xy: u32 = (y << 16) | x;
        var found_self: bool = false;
        inline for (0..8) |k| {
            const m_xy: bool = smem[wxy_base + @as(u32, k)] == self_xy;
            const m_z: bool = if (temporal != 0) smem[wz_base + @as(u32, k)] == radius else true;
            if (m_xy and m_z) found_self = true;
        }
        if (!found_self) {
            inline for (0..7) |ri| {
                const k: comptime_int = 7 - ri;
                smem[wxy_base + k] = smem[wxy_base + (k - 1)];
                smem[wz_base + k] = smem[wz_base + (k - 1)];
            }
            smem[wxy_base] = self_xy;
            smem[wz_base] = radius;
        }
    }
    intr.subgroupBarrier();

    // 4. Collaborative filtering & deterministic fixed-point i32 atomic scatter per plane.
    var denoising_patch: [64]f32 = undefined;
    var ref_patch: [64]f32 = undefined;

    const max_planes: u32 = if (chroma != 0) 3 else 1;
    var plane: u32 = 0;
    while (plane < max_planes) : (plane += 1) {
        const sigma: f32 = if (plane == 0) pc.sigma0 else if (plane == 1) pc.sigma1 else pc.sigma2;
        if (chroma != 0 and sigma == 0.0) continue;

        const res_addr: u64 = if (plane == 0) pc.res0_addr else if (plane == 1) pc.res1_addr else pc.res2_addr;
        const res_stride: u32 = if (plane == 0) pc.res_stride0 else if (plane == 1) pc.res_stride1 else pc.res_stride2;

        const adaptive_weight: f32 = if (final_pass != 0) blk: {
            if (temporal == 0) {
                const ref_entry: u32 = plane * tw;
                const src_entry: u32 = (num_planes + plane) * tw;
                const rp = loadSrcPtr(tbl_u64, ref_entry);
                const r_st = loadSrcStride(tbl_u32, ref_entry);
                const sp = loadSrcPtr(tbl_u64, src_entry);
                const s_st = loadSrcStride(tbl_u32, src_entry);
                inline for (0..8) |i| {
                    const pxy_i: u32 = smem[wxy_base + @as(u32, i)];
                    const tmp_x: u32 = pxy_i & 0xFFFF;
                    const tmp_y: u32 = pxy_i >> 16;
                    const roff0: u32 = tmp_y * r_st + tmp_x + sub_lane_id;
                    const soff0: u32 = tmp_y * s_st + tmp_x + sub_lane_id;
                    inline for (0..8) |j| {
                        ref_patch[i * 8 + j] = rp.load(roff0 + @as(u32, j) * r_st);
                        denoising_patch[i * 8 + j] = sp.load(soff0 + @as(u32, j) * s_st);
                    }
                }
            } else {
                inline for (0..8) |i| {
                    const pxy_i: u32 = smem[wxy_base + @as(u32, i)];
                    const tmp_x: u32 = pxy_i & 0xFFFF;
                    const tmp_y: u32 = pxy_i >> 16;
                    const tmp_z: u32 = smem[wz_base + @as(u32, i)];

                    const ref_entry: u32 = plane * tw + tmp_z;
                    const src_entry: u32 = (num_planes + plane) * tw + tmp_z;
                    const rp = loadSrcPtr(tbl_u64, ref_entry);
                    const r_st = loadSrcStride(tbl_u32, ref_entry);
                    const sp = loadSrcPtr(tbl_u64, src_entry);
                    const s_st = loadSrcStride(tbl_u32, src_entry);

                    const roff0: u32 = tmp_y * r_st + tmp_x + sub_lane_id;
                    const soff0: u32 = tmp_y * s_st + tmp_x + sub_lane_id;
                    inline for (0..8) |j| {
                        ref_patch[i * 8 + j] = rp.load(roff0 + @as(u32, j) * r_st);
                        denoising_patch[i * 8 + j] = sp.load(soff0 + @as(u32, j) * s_st);
                    }
                }
            }
            break :blk collaborativeWiener(t2d, t1d, &denoising_patch, &ref_patch, sigma, wbase, lane_id, sub_lane_id);
        } else blk: {
            if (temporal == 0) {
                const src_entry: u32 = plane * tw;
                const sp = loadSrcPtr(tbl_u64, src_entry);
                const s_st = loadSrcStride(tbl_u32, src_entry);
                inline for (0..8) |i| {
                    const pxy_i: u32 = smem[wxy_base + @as(u32, i)];
                    const tmp_x: u32 = pxy_i & 0xFFFF;
                    const tmp_y: u32 = pxy_i >> 16;
                    const soff0: u32 = tmp_y * s_st + tmp_x + sub_lane_id;
                    inline for (0..8) |j| {
                        denoising_patch[i * 8 + j] = sp.load(soff0 + @as(u32, j) * s_st);
                    }
                }
            } else {
                inline for (0..8) |i| {
                    const pxy_i: u32 = smem[wxy_base + @as(u32, i)];
                    const tmp_x: u32 = pxy_i & 0xFFFF;
                    const tmp_y: u32 = pxy_i >> 16;
                    const tmp_z: u32 = smem[wz_base + @as(u32, i)];

                    const src_entry: u32 = plane * tw + tmp_z;
                    const sp = loadSrcPtr(tbl_u64, src_entry);
                    const s_st = loadSrcStride(tbl_u32, src_entry);
                    const soff0: u32 = tmp_y * s_st + tmp_x + sub_lane_id;
                    inline for (0..8) |j| {
                        denoising_patch[i * 8 + j] = sp.load(soff0 + @as(u32, j) * s_st);
                    }
                }
            }
            break :blk collaborativeHard(t2d, t1d, &denoising_patch, sigma, wbase, lane_id, sub_lane_id);
        };

        if (active) {
            const plane_elems: u32 = height * res_stride;
            const plane_bytes: u64 = @as(u64, plane_elems) << 2;
            const row_bytes: u64 = @as(u64, res_stride) << 2;
            const w_scaled: f32 = adaptive_weight * pc.fp_scale;
            const weight_i: i32 = f32ToI32SatRte(w_scaled);

            inline for (0..8) |i| {
                const pxy_i: u32 = smem[wxy_base + @as(u32, i)];
                const tmp_x: u32 = pxy_i & 0xFFFF;
                const tmp_y: u32 = pxy_i >> 16;
                const tmp_z: u32 = if (temporal != 0) smem[wz_base + @as(u32, i)] else 0;

                const base_idx: u32 = tmp_z * 2 * plane_elems + tmp_y * res_stride + tmp_x + sub_lane_id;
                var wdst_addr: u64 = res_addr + (@as(u64, base_idx) << 2);
                var wgt_addr: u64 = wdst_addr + plane_bytes;
                inline for (0..8) |j| {
                    const wdst_i: i32 = f32ToI32SatRte(w_scaled * denoising_patch[i * 8 + j]);
                    _ = intr.atomicAddDeviceI32(wdst_addr, wdst_i);
                    _ = intr.atomicAddDeviceI32(wgt_addr, weight_i);
                    if (j + 1 < 8) {
                        wdst_addr += row_bytes;
                        wgt_addr += row_bytes;
                    }
                }
            }
        }
    }
}
