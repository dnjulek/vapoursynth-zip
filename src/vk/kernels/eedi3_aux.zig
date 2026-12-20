//! Auxiliary SPIR-V compute kernels for `EEDI3` / `EEDI3H` (Vulkan).
//!
//! Exports:
//! - `pad_src_{u8,u16,f16,f32}` (`16x8`): mirror-pad source rows into f32 `[0, 1]` scratch.
//! - `pad_hp` (`16x8`): cubic half-pel precompute over padded f32 rows.
//! - `copy_kept_{b1,b2,b4}` (`16x8`): verbatim bit-exact copy of kept field rows.
//! - `vcheck_{u8,u16,f16,f32}_{256,1024}`: vertical consistency check (single-WG or parallel band-split).
//! - `vcheck_fixup_{u8,u16,f16,f32}_1024`: exact boundary-convergence fixup pass for band-split `vcheck`.

const std = @import("std");
const spirv = std.spirv;
const gpu = @import("gpu");
const bda = gpu.bda;
const intr = gpu.intr;
const io = gpu.io;
const sh = @import("shared").eedi3;

pub const panic = std.debug.no_panic;

const pc = @extern(*addrspace(.push_constant) const sh.AuxPush, .{
    .name = "pc",
});

// 8-row on-chip ring cache (`d2p[2]` + `kept[3]` + `intp[3]`) for `vcheck` (`u8`/`u16`/`f16`, 32640 B),
// also aliased as `d2p[2]` (pairs of u16) for `f32`, keeping the module's total Workgroup smem at
// 32652 B (<= 32 KiB for AMD RDNA2/3/4).
const vc_smem_max_w: u32 = sh.vc_smem_max_w;
extern var smem_vc_u16: [8 * vc_smem_max_w]u16 addrspace(.shared);
// 3-slot ring flags for race-free 1-barrier workgroup-any reduction in `vcheck_fixup` (12 bytes).
extern var smem_flag0: u32 addrspace(.shared);
extern var smem_flag1: u32 addrspace(.shared);
extern var smem_flag2: u32 addrspace(.shared);

inline fn wgAnyFlag(local_diff: bool, fp: *u32, lid: u32) bool {
    const cur = fp.*;
    var any: bool = false;
    if (cur == 0) {
        if (local_diff) _ = intr.atomicOrSharedU32(&smem_flag0, 1);
        if (lid == 0) smem_flag1 = 0;
        intr.workgroupBarrier();
        fp.* = 1;
        any = smem_flag0 != 0;
    } else if (cur == 1) {
        if (local_diff) _ = intr.atomicOrSharedU32(&smem_flag1, 1);
        if (lid == 0) smem_flag2 = 0;
        intr.workgroupBarrier();
        fp.* = 2;
        any = smem_flag1 != 0;
    } else {
        if (local_diff) _ = intr.atomicOrSharedU32(&smem_flag2, 1);
        if (lid == 0) smem_flag0 = 0;
        intr.workgroupBarrier();
        fp.* = 0;
        any = smem_flag2 != 0;
    }
    return any;
}

inline fn loadD2pF32(idx: u32) f32 {
    const lo: u32 = smem_vc_u16[2 * idx];
    const hi: u32 = smem_vc_u16[2 * idx + 1];
    return @bitCast(lo | (hi << 16));
}

inline fn storeD2pF32(idx: u32, val: f32) void {
    const bits: u32 = @bitCast(val);
    smem_vc_u16[2 * idx] = @truncate(bits);
    smem_vc_u16[2 * idx + 1] = @truncate(bits >> 16);
}

inline fn absI32(x: i32) i32 {
    return if (x < 0) -x else x;
}

inline fn refl(i_in: i32, w: i32) u32 {
    var i: i32 = 0;
    if (w != 1) {
        i = i_in;
        while (i < 0 or i >= w) {
            if (i < 0) i = -i;
            if (i >= w) i = 2 * (w - 1) - i;
        }
    }
    return @bitCast(i);
}

inline fn loadEedi(comptime fmt: io.SampleFormat, base: u64, idx: u32) f32 {
    return switch (fmt) {
        .u8 => io.loadSample(.u8, base, idx) * (1.0 / 255.0),
        .u16 => io.loadSample(.u16, base, idx) * (1.0 / 65535.0),
        .f16 => io.loadSample(.f16, base, idx),
        .f32 => io.loadSample(.f32, base, idx),
    };
}

inline fn storeEedi(comptime fmt: io.SampleFormat, base: u64, idx: u32, val: f32) void {
    switch (fmt) {
        .u8 => io.storeSample(.u8, base, idx, val * 255.0),
        .u16 => io.storeSample(.u16, base, idx, val * 65535.0),
        .f16 => io.storeSample(.f16, base, idx, val),
        .f32 => io.storeSample(.f32, base, idx, val),
    }
}

inline fn loadRawU16(comptime fmt: io.SampleFormat, base: u64, idx: u32) u16 {
    return switch (fmt) {
        .u8 => (bda.Ptr(u8){ .addr = base }).load(idx),
        .u16, .f16 => (bda.Ptr(u16){ .addr = base }).load(idx),
        .f32 => unreachable,
    };
}

inline fn rawU16ToF32(comptime fmt: io.SampleFormat, raw: u16) f32 {
    return switch (fmt) {
        .u8 => @as(f32, @floatFromInt(raw)) * (1.0 / 255.0),
        .u16 => @as(f32, @floatFromInt(raw)) * (1.0 / 65535.0),
        .f16 => intr.unpackHalf(raw),
        .f32 => unreachable,
    };
}

inline fn quantizeRawU16(comptime fmt: io.SampleFormat, val: f32) u16 {
    return switch (fmt) {
        .u8 => blk: {
            const clamped = @min(@max(intr.roundEven(val * 255.0), 0.0), 255.0);
            const u: u32 = @trunc(clamped);
            break :blk @truncate(u);
        },
        .u16 => blk: {
            const clamped = @min(@max(intr.roundEven(val * 65535.0), 0.0), 65535.0);
            const u: u32 = @trunc(clamped);
            break :blk @truncate(u);
        },
        .f16 => intr.f32ToF16Rte(val),
        .f32 => unreachable,
    };
}

inline fn storeRawU16(comptime fmt: io.SampleFormat, base: u64, idx: u32, raw: u16) void {
    switch (fmt) {
        .u8 => (bda.Ptr(u8){ .addr = base }).store(idx, @truncate(raw)),
        .u16, .f16 => (bda.Ptr(u16){ .addr = base }).store(idx, raw),
        .f32 => unreachable,
    }
}

inline fn computeVcheckPixelU16(
    comptime fmt: io.SampleFormat,
    vmode: u32,
    hp: bool,
    rcp0: f32,
    rcp1: f32,
    rcp2: f32,
    vthresh2: f32,
    w_i: i32,
    x: u32,
    x_i: i32,
    dirt: i32,
    dirc: i32,
    dirb: i32,
    d1p_x: f32,
    d1n_x: f32,
    cint: f32,
    d2p_base: u32,
    d1p_base: u32,
    d1n_base: u32,
    drow_base: u32,
    d2n_base: u32,
) u16 {
    const maxoff: i32 = if (hp)
        if ((dirc & 1) == 0)
            absI32(dirc >> 1)
        else
            @max(absI32(dirc >> 1), absI32((dirc + 1) >> 1))
    else
        absI32(dirc);

    const prod_max: i32 = @max(dirc * dirt, dirc * dirb);
    var res: f32 = cint;
    if (!(dirc == 0 or prod_max < 0 or (dirt == dirb and dirt == 0) or
        x_i + maxoff >= w_i or x_i - maxoff < 0))
    {
        var it: f32 = undefined;
        var ib: f32 = undefined;
        var vt: f32 = undefined;
        var vb: f32 = undefined;
        var dabs: i32 = undefined;

        if (hp and (dirc & 1) != 0) {
            const d20: i32 = dirc >> 1;
            const d21: i32 = (dirc + 1) >> 1;
            const xp0: u32 = @bitCast(x_i + d20);
            const xp1: u32 = @bitCast(x_i + d21);
            const xm0: u32 = @bitCast(x_i - d20);
            const xm1: u32 = @bitCast(x_i - d21);
            const s2psum = rawU16ToF32(fmt, smem_vc_u16[d2p_base + xp0]) + rawU16ToF32(fmt, smem_vc_u16[d2p_base + xp1]);
            const s1psum = rawU16ToF32(fmt, smem_vc_u16[d1p_base + xp0]) + rawU16ToF32(fmt, smem_vc_u16[d1p_base + xp1]);
            const pa0 = rawU16ToF32(fmt, smem_vc_u16[drow_base + xp0]) + rawU16ToF32(fmt, smem_vc_u16[drow_base + xp1]);
            const ps0 = rawU16ToF32(fmt, smem_vc_u16[drow_base + xm0]) + rawU16ToF32(fmt, smem_vc_u16[drow_base + xm1]);
            const s1nsum = rawU16ToF32(fmt, smem_vc_u16[d1n_base + xm0]) + rawU16ToF32(fmt, smem_vc_u16[d1n_base + xm1]);
            const s2nsum = rawU16ToF32(fmt, smem_vc_u16[d2n_base + xm0]) + rawU16ToF32(fmt, smem_vc_u16[d2n_base + xm1]);
            it = (s2psum + ps0) * 0.25;
            vt = (@abs(s2psum - s1psum) + @abs(pa0 - s1psum)) * 0.5;
            ib = (pa0 + s2nsum) * 0.25;
            vb = (@abs(s2nsum - s1nsum) + @abs(ps0 - s1nsum)) * 0.5;
            dabs = absI32(dirc) >> 1;
        } else {
            const offh: i32 = if (hp) (dirc >> 1) else dirc;
            const xpd: u32 = @bitCast(x_i + offh);
            const xmd: u32 = @bitCast(x_i - offh);
            const d2p_xpd = rawU16ToF32(fmt, smem_vc_u16[d2p_base + xpd]);
            const drow_xpd = rawU16ToF32(fmt, smem_vc_u16[drow_base + xpd]);
            const drow_xmd = rawU16ToF32(fmt, smem_vc_u16[drow_base + xmd]);
            const d1p_xpd = rawU16ToF32(fmt, smem_vc_u16[d1p_base + xpd]);
            const d2n_xmd = rawU16ToF32(fmt, smem_vc_u16[d2n_base + xmd]);
            const d1n_xmd = rawU16ToF32(fmt, smem_vc_u16[d1n_base + xmd]);
            it = (d2p_xpd + drow_xmd) * 0.5;
            ib = (drow_xpd + d2n_xmd) * 0.5;
            vt = @abs(d2p_xpd - d1p_xpd) + @abs(drow_xpd - d1p_xpd);
            vb = @abs(d2n_xmd - d1n_xmd) + @abs(drow_xmd - d1n_xmd);
            dabs = if (hp) (absI32(dirc) >> 1) else absI32(dirc);
        }

        const drow_x = rawU16ToF32(fmt, smem_vc_u16[drow_base + x]);
        const vc = @abs(drow_x - d1p_x) + @abs(drow_x - d1n_x);
        const d0 = @abs(it - d1p_x);
        const d1 = @abs(ib - d1n_x);
        const d2 = @abs(vt - vc);
        const d3 = @abs(vb - vc);
        const mdiff0: f32 = if (vmode == 1) @min(d0, d1) else if (vmode == 2) (d0 + d1) * 0.5 else @max(d0, d1);
        const mdiff1: f32 = if (vmode == 1) @min(d2, d3) else if (vmode == 2) (d2 + d3) * 0.5 else @max(d2, d3);
        const a0 = mdiff0 * rcp0;
        const a1 = mdiff1 * rcp1;
        const a2 = @max((vthresh2 - @as(f32, @floatFromInt(dabs))) * rcp2, 0.0);
        const a = @min(@max(a0, @max(a1, a2)), 1.0);
        res = intr.fma(1.0 - a, drow_x, a * cint);
    }
    return quantizeRawU16(fmt, res);
}

inline fn computeVcheckPixelF32(
    vmode: u32,
    hp: bool,
    rcp0: f32,
    rcp1: f32,
    rcp2: f32,
    vthresh2: f32,
    w_i: i32,
    x: u32,
    x_i: i32,
    dirt: i32,
    dirc: i32,
    dirb: i32,
    d1p_x: f32,
    d1n_x: f32,
    cint: f32,
    r_base: u32,
    drow_addr: u64,
    d1p_addr: u64,
    d1n_addr: u64,
    d2n_addr: u64,
) f32 {
    const maxoff: i32 = if (hp)
        if ((dirc & 1) == 0)
            absI32(dirc >> 1)
        else
            @max(absI32(dirc >> 1), absI32((dirc + 1) >> 1))
    else
        absI32(dirc);

    const prod_max: i32 = @max(dirc * dirt, dirc * dirb);
    var res: f32 = cint;
    if (!(dirc == 0 or prod_max < 0 or (dirt == dirb and dirt == 0) or
        x_i + maxoff >= w_i or x_i - maxoff < 0))
    {
        var it: f32 = undefined;
        var ib: f32 = undefined;
        var vt: f32 = undefined;
        var vb: f32 = undefined;
        var dabs: i32 = undefined;

        if (hp and (dirc & 1) != 0) {
            const d20: i32 = dirc >> 1;
            const d21: i32 = (dirc + 1) >> 1;
            const xp0: u32 = @bitCast(x_i + d20);
            const xp1: u32 = @bitCast(x_i + d21);
            const xm0: u32 = @bitCast(x_i - d20);
            const xm1: u32 = @bitCast(x_i - d21);
            const s2psum = loadD2pF32(r_base + xp0) + loadD2pF32(r_base + xp1);
            const s1psum = loadEedi(.f32, d1p_addr, xp0) + loadEedi(.f32, d1p_addr, xp1);
            const pa0 = loadEedi(.f32, drow_addr, xp0) + loadEedi(.f32, drow_addr, xp1);
            const ps0 = loadEedi(.f32, drow_addr, xm0) + loadEedi(.f32, drow_addr, xm1);
            const s1nsum = loadEedi(.f32, d1n_addr, xm0) + loadEedi(.f32, d1n_addr, xm1);
            const s2nsum = loadEedi(.f32, d2n_addr, xm0) + loadEedi(.f32, d2n_addr, xm1);
            it = (s2psum + ps0) * 0.25;
            vt = (@abs(s2psum - s1psum) + @abs(pa0 - s1psum)) * 0.5;
            ib = (pa0 + s2nsum) * 0.25;
            vb = (@abs(s2nsum - s1nsum) + @abs(ps0 - s1nsum)) * 0.5;
            dabs = absI32(dirc) >> 1;
        } else {
            const offh: i32 = if (hp) (dirc >> 1) else dirc;
            const xpd: u32 = @bitCast(x_i + offh);
            const xmd: u32 = @bitCast(x_i - offh);
            const d2p_xpd = loadD2pF32(r_base + xpd);
            const drow_xpd = loadEedi(.f32, drow_addr, xpd);
            const drow_xmd = loadEedi(.f32, drow_addr, xmd);
            const d1p_xpd = loadEedi(.f32, d1p_addr, xpd);
            const d2n_xmd = loadEedi(.f32, d2n_addr, xmd);
            const d1n_xmd = loadEedi(.f32, d1n_addr, xmd);
            it = (d2p_xpd + drow_xmd) * 0.5;
            ib = (drow_xpd + d2n_xmd) * 0.5;
            vt = @abs(d2p_xpd - d1p_xpd) + @abs(drow_xpd - d1p_xpd);
            vb = @abs(d2n_xmd - d1n_xmd) + @abs(drow_xmd - d1n_xmd);
            dabs = if (hp) (absI32(dirc) >> 1) else absI32(dirc);
        }

        const drow_x = loadEedi(.f32, drow_addr, x);
        const vc = @abs(drow_x - d1p_x) + @abs(drow_x - d1n_x);
        const d0 = @abs(it - d1p_x);
        const d1 = @abs(ib - d1n_x);
        const d2 = @abs(vt - vc);
        const d3 = @abs(vb - vc);
        const mdiff0: f32 = if (vmode == 1) @min(d0, d1) else if (vmode == 2) (d0 + d1) * 0.5 else @max(d0, d1);
        const mdiff1: f32 = if (vmode == 1) @min(d2, d3) else if (vmode == 2) (d2 + d3) * 0.5 else @max(d2, d3);
        const a0 = mdiff0 * rcp0;
        const a1 = mdiff1 * rcp1;
        const a2 = @max((vthresh2 - @as(f32, @floatFromInt(dabs))) * rcp2, 0.0);
        const a = @min(@max(a0, @max(a1, a2)), 1.0);
        // Blend shape pinned: fma(1 - a, drow, a * cint) for bit-exactness with CUDA/OpenCL.
        res = intr.fma(1.0 - a, drow_x, a * cint);
    }
    return res;
}

inline fn loadD2pWide(comptime fmt: io.SampleFormat, idx: u32) f32 {
    return if (fmt == .f32) loadD2pF32(idx) else rawU16ToF32(fmt, smem_vc_u16[idx]);
}

/// Single-exit wide-width `vcheck` pixel evaluator (`2048 < w <= 8192` u8/u16/f16, `<= 4096` f32):
/// reads `d2p` from the 2-row `smem_vc_u16` ping-pong ring and read-only `dst` rows from L1/L2.
inline fn computeVcheckPixelWide(
    comptime fmt: io.SampleFormat,
    vmode: u32,
    hp: bool,
    rcp0: f32,
    rcp1: f32,
    rcp2: f32,
    vthresh2: f32,
    w_i: i32,
    x: u32,
    x_i: i32,
    dirt: i32,
    dirc: i32,
    dirb: i32,
    d1p_x: f32,
    d1n_x: f32,
    cint: f32,
    r_base: u32,
    drow_addr: u64,
    d1p_addr: u64,
    d1n_addr: u64,
    d2n_addr: u64,
) f32 {
    const maxoff: i32 = if (hp)
        if ((dirc & 1) == 0)
            absI32(dirc >> 1)
        else
            @max(absI32(dirc >> 1), absI32((dirc + 1) >> 1))
    else
        absI32(dirc);

    const prod_max: i32 = @max(dirc * dirt, dirc * dirb);
    var res: f32 = cint;
    if (!(dirc == 0 or prod_max < 0 or (dirt == dirb and dirt == 0) or
        x_i + maxoff >= w_i or x_i - maxoff < 0))
    {
        var it: f32 = undefined;
        var ib: f32 = undefined;
        var vt: f32 = undefined;
        var vb: f32 = undefined;
        var dabs: i32 = undefined;

        if (hp and (dirc & 1) != 0) {
            const d20: i32 = dirc >> 1;
            const d21: i32 = (dirc + 1) >> 1;
            const xp0: u32 = @bitCast(x_i + d20);
            const xp1: u32 = @bitCast(x_i + d21);
            const xm0: u32 = @bitCast(x_i - d20);
            const xm1: u32 = @bitCast(x_i - d21);
            const s2psum = loadD2pWide(fmt, r_base + xp0) + loadD2pWide(fmt, r_base + xp1);
            const s1psum = loadEedi(fmt, d1p_addr, xp0) + loadEedi(fmt, d1p_addr, xp1);
            const pa0 = loadEedi(fmt, drow_addr, xp0) + loadEedi(fmt, drow_addr, xp1);
            const ps0 = loadEedi(fmt, drow_addr, xm0) + loadEedi(fmt, drow_addr, xm1);
            const s1nsum = loadEedi(fmt, d1n_addr, xm0) + loadEedi(fmt, d1n_addr, xm1);
            const s2nsum = loadEedi(fmt, d2n_addr, xm0) + loadEedi(fmt, d2n_addr, xm1);
            it = (s2psum + ps0) * 0.25;
            vt = (@abs(s2psum - s1psum) + @abs(pa0 - s1psum)) * 0.5;
            ib = (pa0 + s2nsum) * 0.25;
            vb = (@abs(s2nsum - s1nsum) + @abs(ps0 - s1nsum)) * 0.5;
            dabs = absI32(dirc) >> 1;
        } else {
            const offh: i32 = if (hp) (dirc >> 1) else dirc;
            const xpd: u32 = @bitCast(x_i + offh);
            const xmd: u32 = @bitCast(x_i - offh);
            const d2p_xpd = loadD2pWide(fmt, r_base + xpd);
            const drow_xpd = loadEedi(fmt, drow_addr, xpd);
            const drow_xmd = loadEedi(fmt, drow_addr, xmd);
            const d1p_xpd = loadEedi(fmt, d1p_addr, xpd);
            const d2n_xmd = loadEedi(fmt, d2n_addr, xmd);
            const d1n_xmd = loadEedi(fmt, d1n_addr, xmd);
            it = (d2p_xpd + drow_xmd) * 0.5;
            ib = (drow_xpd + d2n_xmd) * 0.5;
            vt = @abs(d2p_xpd - d1p_xpd) + @abs(drow_xpd - d1p_xpd);
            vb = @abs(d2n_xmd - d1n_xmd) + @abs(drow_xmd - d1n_xmd);
            dabs = if (hp) (absI32(dirc) >> 1) else absI32(dirc);
        }

        const drow_x = loadEedi(fmt, drow_addr, x);
        const vc = @abs(drow_x - d1p_x) + @abs(drow_x - d1n_x);
        const d0 = @abs(it - d1p_x);
        const d1 = @abs(ib - d1n_x);
        const d2 = @abs(vt - vc);
        const d3 = @abs(vb - vc);
        const mdiff0: f32 = if (vmode == 1) @min(d0, d1) else if (vmode == 2) (d0 + d1) * 0.5 else @max(d0, d1);
        const mdiff1: f32 = if (vmode == 1) @min(d2, d3) else if (vmode == 2) (d2 + d3) * 0.5 else @max(d2, d3);
        const a0 = mdiff0 * rcp0;
        const a1 = mdiff1 * rcp1;
        const a2 = @max((vthresh2 - @as(f32, @floatFromInt(dabs))) * rcp2, 0.0);
        const a = @min(@max(a0, @max(a1, a2)), 1.0);
        res = intr.fma(1.0 - a, drow_x, a * cint);
    }
    return res;
}

inline fn padSrcImpl(comptime fmt: io.SampleFormat) void {
    const gid = spirv.global_invocation_id;
    const px: u32 = gid[0];
    const y: u32 = gid[1];
    const w: u32 = pc.p0;
    const src_stride: u32 = pc.p1;
    const pstride: u32 = pc.p2;
    const pad: u32 = pc.p3;
    const src_h: u32 = pc.p4;

    if (px >= pad + w + pad or y >= src_h) return;

    const px_i: i32 = @bitCast(px);
    const pad_i: i32 = @bitCast(pad);
    const w_i: i32 = @bitCast(w);
    const sx = refl(px_i - pad_i, w_i);

    const out = bda.Ptr(f32){ .addr = pc.addr0 };
    out.store(y * pstride + px, loadEedi(fmt, pc.addr1, y * src_stride + sx));
}

pub export fn pad_src_u8() callconv(.{ .spirv_kernel = .{ .x = 16, .y = 8, .z = 1 } }) void {
    padSrcImpl(.u8);
}

pub export fn pad_src_u16() callconv(.{ .spirv_kernel = .{ .x = 16, .y = 8, .z = 1 } }) void {
    padSrcImpl(.u16);
}

pub export fn pad_src_f16() callconv(.{ .spirv_kernel = .{ .x = 16, .y = 8, .z = 1 } }) void {
    padSrcImpl(.f16);
}

pub export fn pad_src_f32() callconv(.{ .spirv_kernel = .{ .x = 16, .y = 8, .z = 1 } }) void {
    padSrcImpl(.f32);
}

pub export fn pad_hp() callconv(.{ .spirv_kernel = .{ .x = 16, .y = 8, .z = 1 } }) void {
    const gid = spirv.global_invocation_id;
    const px: u32 = gid[0];
    const y: u32 = gid[1];
    const pstride: u32 = pc.p0;
    const src_h: u32 = pc.p1;
    const pad: u32 = pc.p2;
    const w: u32 = pc.p3;
    const pw: u32 = pad + w + pad;
    if (px >= pw or y >= src_h) return;

    const r = (bda.Ptr(f32){ .addr = pc.addr1 }).offsetBytes(y * pstride * 4);
    const v: f32 = if (px >= 1 and px + 2 <= pw - 1)
        0.5625 * (r.load(px) + r.load(px + 1)) - 0.0625 * (r.load(px - 1) + r.load(px + 2))
    else
        r.load(px);

    const hpout = bda.Ptr(f32){ .addr = pc.addr0 };
    hpout.store(y * pstride + px, v);
}

inline fn copyKeptImpl(comptime T: type) void {
    const gid = spirv.global_invocation_id;
    const x: u32 = gid[0];
    const ky: u32 = gid[1];
    const w: u32 = pc.p0;
    const src_stride: u32 = pc.p1;
    const dst_stride: u32 = pc.p2;
    const dst2_stride: u32 = pc.p3;
    const dh: u32 = pc.p4;
    const field: u32 = pc.p5;
    const dst_h: u32 = pc.p6;
    const dual: u32 = pc.p7;

    const kept: u32 = 1 - field;
    const y: u32 = (ky << 1) | kept;
    if (x >= w or y >= dst_h) return;

    const sy: u32 = if (dh != 0) ky else y;
    const src = bda.Ptr(T){ .addr = pc.addr1 };
    const dst = bda.Ptr(T){ .addr = pc.addr0 };
    const v = src.load(sy * src_stride + x);
    dst.store(y * dst_stride + x, v);
    if (dual != 0) {
        const dst2 = bda.Ptr(T){ .addr = pc.addr2 };
        dst2.store(y * dst2_stride + x, v);
    }
}

pub export fn copy_kept_b1() callconv(.{ .spirv_kernel = .{ .x = 16, .y = 8, .z = 1 } }) void {
    copyKeptImpl(u8);
}

pub export fn copy_kept_b2() callconv(.{ .spirv_kernel = .{ .x = 16, .y = 8, .z = 1 } }) void {
    copyKeptImpl(u16);
}

pub export fn copy_kept_b4() callconv(.{ .spirv_kernel = .{ .x = 16, .y = 8, .z = 1 } }) void {
    copyKeptImpl(u32);
}

inline fn vcheckImpl(comptime fmt: io.SampleFormat, comptime wg: u32) void {
    @setEvalBranchQuota(20000);
    const elem_bytes: u32 = fmt.bytesPerSample();
    const w: u32 = pc.p0;
    const dst_h: u32 = pc.p1;
    const src_stride: u32 = pc.p2;
    const dst_stride: u32 = pc.p3;
    const out_stride: u32 = pc.p4;
    const scp_stride: u32 = pc.p5;
    const dmap_stride: u32 = pc.p6;
    const field: u32 = pc.p7;
    const vmode: u32 = spirv.specConst(u32, 2, 0);
    const use_scp: bool = spirv.specConst(u32, 0, 1) != 0;
    const hp: bool = spirv.specConst(u32, 0, 2) != 0;
    const rcp0: f32 = pc.f0;
    const rcp1: f32 = pc.f1;
    const rcp2: f32 = pc.f2;
    const vthresh2: f32 = pc.f3;

    const w_i: i32 = @bitCast(w);
    const n_interp: u32 = if (dst_h > field) (dst_h - field + 1) / 2 else 0;
    const lid: u32 = spirv.local_invocation_id[0];

    const rowidx = bda.Ptr(i32){ .addr = pc.addr5 };
    const dmap = bda.Ptr(u8){ .addr = pc.addr4 };

    if (wg == sh.vc_wg_hi and w <= vc_smem_max_w and n_interp > 2) {
        const max_chunks: comptime_int = (vc_smem_max_w + sh.vc_wg_hi - 1) / sh.vc_wg_hi;
        const band_h: u32 = pc.p8;
        const warmup: u32 = pc.p9 & 0xFFFF;
        const b: u32 = spirv.workgroup_id[0];
        const start_b: u32 = if (band_h == 0) 1 else 1 + b * band_h;
        const end_b: u32 = if (band_h == 0) n_interp - 1 else @min(start_b + band_h, n_interp - 1);
        if (start_b < end_b) {
            const warm_start: u32 = if (b == 0 or band_h == 0)
                1
            else if (start_b > 1 + warmup)
                start_b - warmup
            else
                1;
            const init_off: u32 = warm_start - 1;
            const init_y: u32 = field + 2 * warm_start;
            const init_d2p_addr = if (init_off == 0)
                pc.addr0 + @as(u64, (field * out_stride) * elem_bytes)
            else
                pc.addr1 + @as(u64, ((field + 2 * init_off) * dst_stride) * elem_bytes);
            const save_spec: bool = b > 0 and band_h != 0;
            const spec_row_addr = if (save_spec)
                pc.addr6 + @as(u64, ((b - 1) * w) * elem_bytes)
            else
                0;

            if (fmt != .f32) {
                // Full on-chip 8-row shared-memory ring (`d2p[2]`, `kept[3]`, `intp[3]` in 32 KiB) for u8/u16/f16:
                // ZERO scattered global reads on real edges; supports single-WG (band_h==0) or parallel band-split.
                var d_prev: [max_chunks]i32 = @splat(0);
                var d_curr: [max_chunks]i32 = @splat(0);
                var d3p_reg: [max_chunks]f32 = @splat(0.0);
                var d1p_reg: [max_chunks]f32 = @splat(0.0);
                var d1n_reg: [max_chunks]f32 = @splat(0.0);

                const init_r3p_y: u32 = @bitCast(rowidx.load(warm_start * 4 + 0));
                const init_d3p_addr = pc.addr2 + @as(u64, (init_r3p_y * src_stride) * elem_bytes);
                const init_d1p_addr = pc.addr1 + @as(u64, ((init_y - 1) * dst_stride) * elem_bytes);
                const init_drow_addr = pc.addr1 + @as(u64, (init_y * dst_stride) * elem_bytes);
                const init_d1n_addr = pc.addr1 + @as(u64, ((init_y + 1) * dst_stride) * elem_bytes);
                const init_d2n_addr = pc.addr1 + @as(u64, ((init_y + 2) * dst_stride) * elem_bytes);
                const init_dm_prev: u32 = init_off * dmap_stride;
                const init_dm_curr: u32 = warm_start * dmap_stride;
                inline for (0..max_chunks) |j| {
                    const x: u32 = lid + @as(u32, j) * wg;
                    if (x < w) {
                        const d2p_raw = loadRawU16(fmt, init_d2p_addr, x);
                        smem_vc_u16[x] = d2p_raw;
                        if (save_spec and warm_start == start_b) {
                            storeRawU16(fmt, spec_row_addr, x, d2p_raw);
                        }
                        const k0_raw = loadRawU16(fmt, init_d1p_addr, x);
                        const k1_raw = loadRawU16(fmt, init_d1n_addr, x);
                        smem_vc_u16[2 * vc_smem_max_w + x] = k0_raw;
                        smem_vc_u16[3 * vc_smem_max_w + x] = k1_raw;
                        smem_vc_u16[5 * vc_smem_max_w + x] = loadRawU16(fmt, init_drow_addr, x);
                        smem_vc_u16[6 * vc_smem_max_w + x] = loadRawU16(fmt, init_d2n_addr, x);
                        d_prev[j] = io.u8ToI32(dmap.load(init_dm_prev + x)) - 128;
                        d_curr[j] = io.u8ToI32(dmap.load(init_dm_curr + x)) - 128;
                        if (!use_scp) d3p_reg[j] = loadEedi(fmt, init_d3p_addr, x);
                        d1p_reg[j] = rawU16ToF32(fmt, k0_raw);
                        d1n_reg[j] = rawU16ToF32(fmt, k1_raw);
                    }
                }
                intr.workgroupBarrier();

                var ping: u32 = 0;
                var ring: u32 = 0;
                var off: u32 = warm_start;
                while (off < end_b) : (off += 1) {
                    const pong: u32 = ping ^ 1;
                    const k0: u32 = ring;
                    const k1: u32 = if (ring == 2) 0 else ring + 1;
                    const k2: u32 = if (k1 == 2) 0 else k1 + 1;

                    const d2p_base: u32 = ping * vc_smem_max_w;
                    const out_base: u32 = pong * vc_smem_max_w;
                    const d1p_base: u32 = (2 + k0) * vc_smem_max_w;
                    const d1n_base: u32 = (2 + k1) * vc_smem_max_w;
                    const next_kept_base: u32 = (2 + k2) * vc_smem_max_w;
                    const drow_base: u32 = (5 + k0) * vc_smem_max_w;
                    const d2n_base: u32 = (5 + k1) * vc_smem_max_w;
                    const next_intp_base: u32 = (5 + k2) * vc_smem_max_w;

                    const y: u32 = field + 2 * off;
                    const out_row_addr = pc.addr0 + @as(u64, (y * out_stride) * elem_bytes);
                    const scp_row_addr = pc.addr3 + @as(u64, (y * scp_stride) * elem_bytes);
                    const next_kept_addr = pc.addr1 + @as(u64, ((y + 3) * dst_stride) * elem_bytes);
                    const next_intp_addr = pc.addr1 + @as(u64, ((y + 4) * dst_stride) * elem_bytes);
                    const r3n_y: u32 = @bitCast(rowidx.load(off * 4 + 3));
                    const d3n_addr = pc.addr2 + @as(u64, (r3n_y * src_stride) * elem_bytes);
                    const next_dmap_off: u32 = (off + 1) * dmap_stride;
                    const has_next_kept: bool = (y + 3) < dst_h;
                    const has_next_intp: bool = (y + 4) < dst_h;
                    const write_out: bool = off >= start_b;
                    const write_spec: bool = save_spec and (off + 1) == start_b;

                    inline for (0..max_chunks) |j| {
                        const x: u32 = lid + @as(u32, j) * wg;
                        if (x < w) {
                            const x_i: i32 = @bitCast(x);
                            const dirt = d_prev[j];
                            const dirc = d_curr[j];
                            const dirb = io.u8ToI32(dmap.load(next_dmap_off + x)) - 128;
                            d_prev[j] = dirc;
                            d_curr[j] = dirb;

                            const d3p_x = d3p_reg[j];
                            const d1p_x = d1p_reg[j];
                            const d1n_x = d1n_reg[j];
                            var d3n_x: f32 = 0.0;
                            if (has_next_kept) {
                                const nk_raw = loadRawU16(fmt, next_kept_addr, x);
                                smem_vc_u16[next_kept_base + x] = nk_raw;
                                d3n_x = rawU16ToF32(fmt, nk_raw);
                            } else if (!use_scp) {
                                d3n_x = loadEedi(fmt, d3n_addr, x);
                            }
                            if (has_next_intp) {
                                smem_vc_u16[next_intp_base + x] = loadRawU16(fmt, next_intp_addr, x);
                            }
                            d3p_reg[j] = d1p_x;
                            d1p_reg[j] = d1n_x;
                            d1n_reg[j] = d3n_x;

                            const cint: f32 = if (use_scp)
                                loadEedi(fmt, scp_row_addr, x)
                            else
                                0.5625 * (d1p_x + d1n_x) - 0.0625 * (d3p_x + d3n_x);

                            const raw = computeVcheckPixelU16(
                                fmt,
                                vmode,
                                hp,
                                rcp0,
                                rcp1,
                                rcp2,
                                vthresh2,
                                w_i,
                                x,
                                x_i,
                                dirt,
                                dirc,
                                dirb,
                                d1p_x,
                                d1n_x,
                                cint,
                                d2p_base,
                                d1p_base,
                                d1n_base,
                                drow_base,
                                d2n_base,
                            );
                            smem_vc_u16[out_base + x] = raw;
                            if (write_out) {
                                storeRawU16(fmt, out_row_addr, x, raw);
                            } else if (write_spec) {
                                storeRawU16(fmt, spec_row_addr, x, raw);
                            }
                        }
                    }
                    intr.workgroupBarrier();
                    ping = pong;
                    ring = k1;
                }
            } else {
                // Fast on-chip shared-memory `d2p` path for `f32` (single-WG or parallel band-split).
                var d_prev: [max_chunks]i32 = @splat(0);
                var d_curr: [max_chunks]i32 = @splat(0);
                var d3p_reg: [max_chunks]f32 = @splat(0.0);
                var d1p_reg: [max_chunks]f32 = @splat(0.0);
                var d1n_reg: [max_chunks]f32 = @splat(0.0);

                const init_r3p_y: u32 = @bitCast(rowidx.load(warm_start * 4 + 0));
                const init_d3p_addr = pc.addr2 + @as(u64, (init_r3p_y * src_stride) * elem_bytes);
                const init_d1p_addr = pc.addr1 + @as(u64, ((init_y - 1) * dst_stride) * elem_bytes);
                const init_d1n_addr = pc.addr1 + @as(u64, ((init_y + 1) * dst_stride) * elem_bytes);
                const init_dm_prev: u32 = init_off * dmap_stride;
                const init_dm_curr: u32 = warm_start * dmap_stride;
                inline for (0..max_chunks) |j| {
                    const x: u32 = lid + @as(u32, j) * wg;
                    if (x < w) {
                        const d2p_val = loadEedi(.f32, init_d2p_addr, x);
                        storeD2pF32(x, d2p_val);
                        if (save_spec and warm_start == start_b) {
                            (bda.Ptr(f32){ .addr = spec_row_addr }).store(x, d2p_val);
                        }
                        d_prev[j] = io.u8ToI32(dmap.load(init_dm_prev + x)) - 128;
                        d_curr[j] = io.u8ToI32(dmap.load(init_dm_curr + x)) - 128;
                        if (!use_scp) d3p_reg[j] = loadEedi(.f32, init_d3p_addr, x);
                        d1p_reg[j] = loadEedi(.f32, init_d1p_addr, x);
                        d1n_reg[j] = loadEedi(.f32, init_d1n_addr, x);
                    }
                }
                intr.workgroupBarrier();

                var ping: u32 = 0;
                var off: u32 = warm_start;
                while (off < end_b) : (off += 1) {
                    const pong: u32 = ping ^ 1;
                    const r_base: u32 = ping * vc_smem_max_w;
                    const w_base: u32 = pong * vc_smem_max_w;
                    const y: u32 = field + 2 * off;
                    const drow_addr = pc.addr1 + @as(u64, (y * dst_stride) * elem_bytes);
                    const d1p_addr = pc.addr1 + @as(u64, ((y - 1) * dst_stride) * elem_bytes);
                    const d1n_addr = pc.addr1 + @as(u64, ((y + 1) * dst_stride) * elem_bytes);
                    const d2n_addr = pc.addr1 + @as(u64, ((y + 2) * dst_stride) * elem_bytes);
                    const out_row_addr = pc.addr0 + @as(u64, (y * out_stride) * elem_bytes);
                    const scp_row_addr = pc.addr3 + @as(u64, (y * scp_stride) * elem_bytes);

                    const r3n_y: u32 = @bitCast(rowidx.load(off * 4 + 3));
                    const d3n_addr = pc.addr2 + @as(u64, (r3n_y * src_stride) * elem_bytes);
                    const next_dmap_off: u32 = (off + 1) * dmap_stride;
                    const write_out: bool = off >= start_b;
                    const write_spec: bool = save_spec and (off + 1) == start_b;

                    inline for (0..max_chunks) |j| {
                        const x: u32 = lid + @as(u32, j) * wg;
                        if (x < w) {
                            const x_i: i32 = @bitCast(x);
                            const dirt = d_prev[j];
                            const dirc = d_curr[j];
                            const dirb = io.u8ToI32(dmap.load(next_dmap_off + x)) - 128;
                            d_prev[j] = dirc;
                            d_curr[j] = dirb;

                            const d3p_x = d3p_reg[j];
                            const d1p_x = d1p_reg[j];
                            const d1n_x = d1n_reg[j];
                            const d3n_x: f32 = if (use_scp)
                                if (y + 3 < dst_h) loadEedi(.f32, pc.addr1 + @as(u64, ((y + 3) * dst_stride) * elem_bytes), x) else 0.0
                            else
                                loadEedi(.f32, d3n_addr, x);
                            d3p_reg[j] = d1p_x;
                            d1p_reg[j] = d1n_x;
                            d1n_reg[j] = d3n_x;

                            const cint: f32 = if (use_scp)
                                loadEedi(.f32, scp_row_addr, x)
                            else
                                0.5625 * (d1p_x + d1n_x) - 0.0625 * (d3p_x + d3n_x);

                            const val = computeVcheckPixelF32(
                                vmode,
                                hp,
                                rcp0,
                                rcp1,
                                rcp2,
                                vthresh2,
                                w_i,
                                x,
                                x_i,
                                dirt,
                                dirc,
                                dirb,
                                d1p_x,
                                d1n_x,
                                cint,
                                r_base,
                                drow_addr,
                                d1p_addr,
                                d1n_addr,
                                d2n_addr,
                            );
                            storeD2pF32(w_base + x, val);
                            if (write_out) {
                                (bda.Ptr(f32){ .addr = out_row_addr }).store(x, val);
                            } else if (write_spec) {
                                (bda.Ptr(f32){ .addr = spec_row_addr }).store(x, val);
                            }
                        }
                    }
                    intr.workgroupBarrier();
                    ping = pong;
                }
            }
        }
    } else if (wg == sh.vc_wg_hi and w <= (if (fmt == .f32) sh.vc_band_max_w_f32 else sh.vc_band_max_w_u16) and n_interp > 2) {
        // Wide-width (`2048 < w <= 8192` u8/u16/f16, `<= 4096` f32) parallel band-split path:
        // reuses `smem_vc_u16` (32 KiB) as a 2-row `d2p` ping-pong ring (eliminating 1-WG stalls and
        // per-row `workgroupStorageBarrier()` on 4K+ frames).
        const band_h: u32 = pc.p8;
        const warmup: u32 = pc.p9 & 0xFFFF;
        const b: u32 = spirv.workgroup_id[0];
        const start_b: u32 = if (band_h == 0) 1 else 1 + b * band_h;
        const end_b: u32 = if (band_h == 0) n_interp - 1 else @min(start_b + band_h, n_interp - 1);
        if (start_b < end_b) {
            const warm_start: u32 = if (b == 0 or band_h == 0)
                1
            else if (start_b > 1 + warmup)
                start_b - warmup
            else
                1;
            const init_off: u32 = warm_start - 1;
            const init_d2p_addr = if (init_off == 0)
                pc.addr0 + @as(u64, (field * out_stride) * elem_bytes)
            else
                pc.addr1 + @as(u64, ((field + 2 * init_off) * dst_stride) * elem_bytes);
            const save_spec: bool = b > 0 and band_h != 0;
            const spec_row_addr = if (save_spec)
                pc.addr6 + @as(u64, ((b - 1) * w) * elem_bytes)
            else
                0;

            var x0: u32 = lid;
            while (x0 < w) : (x0 += wg) {
                if (fmt != .f32) {
                    const d2p_raw = loadRawU16(fmt, init_d2p_addr, x0);
                    smem_vc_u16[x0] = d2p_raw;
                    if (save_spec and warm_start == start_b) storeRawU16(fmt, spec_row_addr, x0, d2p_raw);
                } else {
                    const d2p_val = loadEedi(.f32, init_d2p_addr, x0);
                    storeD2pF32(x0, d2p_val);
                    if (save_spec and warm_start == start_b) (bda.Ptr(f32){ .addr = spec_row_addr }).store(x0, d2p_val);
                }
            }
            intr.workgroupBarrier();

            var ping: u32 = 0;
            var off: u32 = warm_start;
            while (off < end_b) : (off += 1) {
                const pong: u32 = ping ^ 1;
                const r_base: u32 = ping * w;
                const w_base: u32 = pong * w;
                const y: u32 = field + 2 * off;
                const drow_addr = pc.addr1 + @as(u64, (y * dst_stride) * elem_bytes);
                const d1p_addr = pc.addr1 + @as(u64, ((y - 1) * dst_stride) * elem_bytes);
                const d1n_addr = pc.addr1 + @as(u64, ((y + 1) * dst_stride) * elem_bytes);
                const d2n_addr = pc.addr1 + @as(u64, ((y + 2) * dst_stride) * elem_bytes);
                const out_row_addr = pc.addr0 + @as(u64, (y * out_stride) * elem_bytes);
                const scp_row_addr = pc.addr3 + @as(u64, (y * scp_stride) * elem_bytes);
                const r3p_y: u32 = @bitCast(rowidx.load(off * 4 + 0));
                const r3n_y: u32 = @bitCast(rowidx.load(off * 4 + 3));
                const d3p_addr = pc.addr2 + @as(u64, (r3p_y * src_stride) * elem_bytes);
                const d3n_addr = pc.addr2 + @as(u64, (r3n_y * src_stride) * elem_bytes);
                const dm_prev_off: u32 = (off - 1) * dmap_stride;
                const dm_curr_off: u32 = off * dmap_stride;
                const dm_next_off: u32 = (off + 1) * dmap_stride;
                const write_out: bool = off >= start_b;
                const write_spec: bool = save_spec and (off + 1) == start_b;

                var x: u32 = lid;
                while (x < w) : (x += wg) {
                    const x_i: i32 = @bitCast(x);
                    const dirt = io.u8ToI32(dmap.load(dm_prev_off + x)) - 128;
                    const dirc = io.u8ToI32(dmap.load(dm_curr_off + x)) - 128;
                    const dirb = io.u8ToI32(dmap.load(dm_next_off + x)) - 128;
                    const d1p_x = loadEedi(fmt, d1p_addr, x);
                    const d1n_x = loadEedi(fmt, d1n_addr, x);
                    const cint: f32 = if (use_scp)
                        loadEedi(fmt, scp_row_addr, x)
                    else
                        0.5625 * (d1p_x + d1n_x) - 0.0625 * (loadEedi(fmt, d3p_addr, x) + loadEedi(fmt, d3n_addr, x));

                    const val = computeVcheckPixelWide(
                        fmt,
                        vmode,
                        hp,
                        rcp0,
                        rcp1,
                        rcp2,
                        vthresh2,
                        w_i,
                        x,
                        x_i,
                        dirt,
                        dirc,
                        dirb,
                        d1p_x,
                        d1n_x,
                        cint,
                        r_base,
                        drow_addr,
                        d1p_addr,
                        d1n_addr,
                        d2n_addr,
                    );
                    if (fmt != .f32) {
                        const raw = quantizeRawU16(fmt, val);
                        smem_vc_u16[w_base + x] = raw;
                        if (write_out) {
                            storeRawU16(fmt, out_row_addr, x, raw);
                        } else if (write_spec) {
                            storeRawU16(fmt, spec_row_addr, x, raw);
                        }
                    } else {
                        storeD2pF32(w_base + x, val);
                        if (write_out) {
                            (bda.Ptr(f32){ .addr = out_row_addr }).store(x, val);
                        } else if (write_spec) {
                            (bda.Ptr(f32){ .addr = spec_row_addr }).store(x, val);
                        }
                    }
                }
                intr.workgroupBarrier();
                ping = pong;
            }
        }
    } else {
        var off: u32 = 1;
        while (off + 1 < n_interp) : (off += 1) {
            const y: u32 = field + 2 * off;
            if (y >= 2 and y + 2 < dst_h) {
                const drow_addr = pc.addr1 + @as(u64, (y * dst_stride) * elem_bytes);
                const d1p_addr = pc.addr1 + @as(u64, ((y - 1) * dst_stride) * elem_bytes);
                const d2p_addr = pc.addr0 + @as(u64, ((y - 2) * out_stride) * elem_bytes);
                const d1n_addr = pc.addr1 + @as(u64, ((y + 1) * dst_stride) * elem_bytes);
                const d2n_addr = pc.addr1 + @as(u64, ((y + 2) * dst_stride) * elem_bytes);
                const out_row_addr = pc.addr0 + @as(u64, (y * out_stride) * elem_bytes);
                const scp_row_addr = pc.addr3 + @as(u64, (y * scp_stride) * elem_bytes);

                const r3p_y: u32 = @bitCast(rowidx.load(off * 4 + 0));
                const r3n_y: u32 = @bitCast(rowidx.load(off * 4 + 3));
                const d3p_addr = pc.addr2 + @as(u64, (r3p_y * src_stride) * elem_bytes);
                const d3n_addr = pc.addr2 + @as(u64, (r3n_y * src_stride) * elem_bytes);

                var x: u32 = lid;
                while (x < w) : (x += wg) {
                    const x_i: i32 = @bitCast(x);
                    const dirc = io.u8ToI32(dmap.load(off * dmap_stride + x)) - 128;
                    const cint: f32 = if (use_scp)
                        loadEedi(fmt, scp_row_addr, x)
                    else
                        0.5625 * (loadEedi(fmt, d1p_addr, x) + loadEedi(fmt, d1n_addr, x)) -
                            0.0625 * (loadEedi(fmt, d3p_addr, x) + loadEedi(fmt, d3n_addr, x));

                    const dirt = io.u8ToI32(dmap.load((off - 1) * dmap_stride + x)) - 128;
                    const dirb = io.u8ToI32(dmap.load((off + 1) * dmap_stride + x)) - 128;

                    const maxoff: i32 = if (hp)
                        if ((dirc & 1) == 0)
                            absI32(dirc >> 1)
                        else
                            @max(absI32(dirc >> 1), absI32((dirc + 1) >> 1))
                    else
                        absI32(dirc);

                    const prod_max: i32 = @max(dirc * dirt, dirc * dirb);
                    var res: f32 = cint;
                    if (!(dirc == 0 or prod_max < 0 or (dirt == dirb and dirt == 0) or
                        x_i + maxoff >= w_i or x_i - maxoff < 0))
                    {
                        var it: f32 = undefined;
                        var ib: f32 = undefined;
                        var vt: f32 = undefined;
                        var vb: f32 = undefined;
                        var dabs: i32 = undefined;

                        if (hp and (dirc & 1) != 0) {
                            const d20: i32 = dirc >> 1;
                            const d21: i32 = (dirc + 1) >> 1;
                            const xp0: u32 = @bitCast(x_i + d20);
                            const xp1: u32 = @bitCast(x_i + d21);
                            const xm0: u32 = @bitCast(x_i - d20);
                            const xm1: u32 = @bitCast(x_i - d21);
                            const s2psum = loadEedi(fmt, d2p_addr, xp0) + loadEedi(fmt, d2p_addr, xp1);
                            const s1psum = loadEedi(fmt, d1p_addr, xp0) + loadEedi(fmt, d1p_addr, xp1);
                            const pa0 = loadEedi(fmt, drow_addr, xp0) + loadEedi(fmt, drow_addr, xp1);
                            const ps0 = loadEedi(fmt, drow_addr, xm0) + loadEedi(fmt, drow_addr, xm1);
                            const s1nsum = loadEedi(fmt, d1n_addr, xm0) + loadEedi(fmt, d1n_addr, xm1);
                            const s2nsum = loadEedi(fmt, d2n_addr, xm0) + loadEedi(fmt, d2n_addr, xm1);
                            it = (s2psum + ps0) * 0.25;
                            vt = (@abs(s2psum - s1psum) + @abs(pa0 - s1psum)) * 0.5;
                            ib = (pa0 + s2nsum) * 0.25;
                            vb = (@abs(s2nsum - s1nsum) + @abs(ps0 - s1nsum)) * 0.5;
                            dabs = absI32(dirc) >> 1;
                        } else {
                            const offh: i32 = if (hp) (dirc >> 1) else dirc;
                            const xpd: u32 = @bitCast(x_i + offh);
                            const xmd: u32 = @bitCast(x_i - offh);
                            it = (loadEedi(fmt, d2p_addr, xpd) + loadEedi(fmt, drow_addr, xmd)) * 0.5;
                            ib = (loadEedi(fmt, drow_addr, xpd) + loadEedi(fmt, d2n_addr, xmd)) * 0.5;
                            vt = @abs(loadEedi(fmt, d2p_addr, xpd) - loadEedi(fmt, d1p_addr, xpd)) +
                                @abs(loadEedi(fmt, drow_addr, xpd) - loadEedi(fmt, d1p_addr, xpd));
                            vb = @abs(loadEedi(fmt, d2n_addr, xmd) - loadEedi(fmt, d1n_addr, xmd)) +
                                @abs(loadEedi(fmt, drow_addr, xmd) - loadEedi(fmt, d1n_addr, xmd));
                            dabs = if (hp) (absI32(dirc) >> 1) else absI32(dirc);
                        }

                        const drow_x = loadEedi(fmt, drow_addr, x);
                        const d1p_x = loadEedi(fmt, d1p_addr, x);
                        const d1n_x = loadEedi(fmt, d1n_addr, x);
                        const vc = @abs(drow_x - d1p_x) + @abs(drow_x - d1n_x);
                        const d0 = @abs(it - d1p_x);
                        const d1 = @abs(ib - d1n_x);
                        const d2 = @abs(vt - vc);
                        const d3 = @abs(vb - vc);
                        const mdiff0: f32 = if (vmode == 1) @min(d0, d1) else if (vmode == 2) (d0 + d1) * 0.5 else @max(d0, d1);
                        const mdiff1: f32 = if (vmode == 1) @min(d2, d3) else if (vmode == 2) (d2 + d3) * 0.5 else @max(d2, d3);
                        const a0 = mdiff0 * rcp0;
                        const a1 = mdiff1 * rcp1;
                        const a2 = @max((vthresh2 - @as(f32, @floatFromInt(dabs))) * rcp2, 0.0);
                        const a = @min(@max(a0, @max(a1, a2)), 1.0);
                        // Blend shape pinned: fma(1 - a, drow, a * cint) for bit-exactness with CUDA/OpenCL.
                        res = intr.fma(1.0 - a, drow_x, a * cint);
                    }
                    storeEedi(fmt, out_row_addr, x, res);
                }
            }
            // Row-to-row feedback: row y becomes d2p for iteration off+1 across all threads in WG.
            intr.workgroupStorageBarrier();
        }
    }
}

pub export fn vcheck_u8_256() callconv(.{ .spirv_kernel = .{ .x = sh.vc_wg_lo, .y = 1, .z = 1 } }) void {
    vcheckImpl(.u8, sh.vc_wg_lo);
}

pub export fn vcheck_u16_256() callconv(.{ .spirv_kernel = .{ .x = sh.vc_wg_lo, .y = 1, .z = 1 } }) void {
    vcheckImpl(.u16, sh.vc_wg_lo);
}

pub export fn vcheck_f16_256() callconv(.{ .spirv_kernel = .{ .x = sh.vc_wg_lo, .y = 1, .z = 1 } }) void {
    vcheckImpl(.f16, sh.vc_wg_lo);
}

pub export fn vcheck_f32_256() callconv(.{ .spirv_kernel = .{ .x = sh.vc_wg_lo, .y = 1, .z = 1 } }) void {
    vcheckImpl(.f32, sh.vc_wg_lo);
}

pub export fn vcheck_u8_1024() callconv(.{ .spirv_kernel = .{ .x = sh.vc_wg_hi, .y = 1, .z = 1 } }) void {
    vcheckImpl(.u8, sh.vc_wg_hi);
}

pub export fn vcheck_u16_1024() callconv(.{ .spirv_kernel = .{ .x = sh.vc_wg_hi, .y = 1, .z = 1 } }) void {
    vcheckImpl(.u16, sh.vc_wg_hi);
}

pub export fn vcheck_f16_1024() callconv(.{ .spirv_kernel = .{ .x = sh.vc_wg_hi, .y = 1, .z = 1 } }) void {
    vcheckImpl(.f16, sh.vc_wg_hi);
}

pub export fn vcheck_f32_1024() callconv(.{ .spirv_kernel = .{ .x = sh.vc_wg_hi, .y = 1, .z = 1 } }) void {
    vcheckImpl(.f32, sh.vc_wg_hi);
}

inline fn vcheckFixupImpl(comptime fmt: io.SampleFormat) void {
    @setEvalBranchQuota(20000);
    const wg: comptime_int = sh.vc_wg_hi;
    const max_chunks: comptime_int = (vc_smem_max_w + sh.vc_wg_hi - 1) / sh.vc_wg_hi;
    const elem_bytes: u32 = fmt.bytesPerSample();
    const w: u32 = pc.p0;
    const dst_h: u32 = pc.p1;
    const src_stride: u32 = pc.p2;
    const dst_stride: u32 = pc.p3;
    const out_stride: u32 = pc.p4;
    const scp_stride: u32 = pc.p5;
    const dmap_stride: u32 = pc.p6;
    const field: u32 = pc.p7;
    const band_h: u32 = pc.p8;
    const num_bands: u32 = pc.p9 >> 16;
    const vmode: u32 = spirv.specConst(u32, 2, 0);
    const use_scp: bool = spirv.specConst(u32, 0, 1) != 0;
    const hp: bool = spirv.specConst(u32, 0, 2) != 0;
    const rcp0: f32 = pc.f0;
    const rcp1: f32 = pc.f1;
    const rcp2: f32 = pc.f2;
    const vthresh2: f32 = pc.f3;

    const vc_band_max_w: u32 = if (fmt == .f32) sh.vc_band_max_w_f32 else sh.vc_band_max_w_u16;
    const w_i: i32 = @bitCast(w);
    const n_interp: u32 = if (dst_h > field) (dst_h - field + 1) / 2 else 0;
    if (band_h != 0 and num_bands > 1 and w <= vc_band_max_w and n_interp > 2) {
        const lid: u32 = spirv.local_invocation_id[0];
        const rowidx = bda.Ptr(i32){ .addr = pc.addr5 };
        const dmap = bda.Ptr(u8){ .addr = pc.addr4 };

        if (lid == 0) {
            smem_flag0 = 0;
            smem_flag1 = 0;
            smem_flag2 = 0;
        }
        intr.workgroupBarrier();
        var fp: u32 = 0;

        if (w > vc_smem_max_w) {
            // Wide-width (`2048 < w <= vc_band_max_w`) exact boundary-convergence fixup.
            var b: u32 = 1;
            while (b < num_bands and 1 + b * band_h < n_interp - 1) : (b += 1) {
                const start_b: u32 = 1 + b * band_h;
                const end_b: u32 = @min(start_b + band_h, n_interp - 1);

                const prev_y: u32 = field + 2 * (start_b - 1);
                const prev_out_addr = pc.addr0 + @as(u64, (prev_y * out_stride) * elem_bytes);
                const spec_row_addr = pc.addr6 + @as(u64, ((b - 1) * w) * elem_bytes);
                var local_diff: bool = false;
                var x0: u32 = lid;
                while (x0 < w) : (x0 += wg) {
                    if (fmt != .f32) {
                        const t_raw = loadRawU16(fmt, prev_out_addr, x0);
                        const s_raw = loadRawU16(fmt, spec_row_addr, x0);
                        smem_vc_u16[x0] = t_raw;
                        if (t_raw != s_raw) local_diff = true;
                    } else {
                        const t_val = loadEedi(.f32, prev_out_addr, x0);
                        const s_val = loadEedi(.f32, spec_row_addr, x0);
                        storeD2pF32(x0, t_val);
                        const tb: u32 = @bitCast(t_val);
                        const sb: u32 = @bitCast(s_val);
                        if (tb != sb) local_diff = true;
                    }
                }
                if (wgAnyFlag(local_diff, &fp, lid)) {
                    var ping: u32 = 0;
                    var off: u32 = start_b;
                    var active_fix: bool = true;
                    while (off < end_b and active_fix) : (off += 1) {
                        const pong: u32 = ping ^ 1;
                        const r_base: u32 = ping * w;
                        const w_base: u32 = pong * w;
                        const y: u32 = field + 2 * off;
                        const drow_addr = pc.addr1 + @as(u64, (y * dst_stride) * elem_bytes);
                        const d1p_addr = pc.addr1 + @as(u64, ((y - 1) * dst_stride) * elem_bytes);
                        const d1n_addr = pc.addr1 + @as(u64, ((y + 1) * dst_stride) * elem_bytes);
                        const d2n_addr = pc.addr1 + @as(u64, ((y + 2) * dst_stride) * elem_bytes);
                        const out_row_addr = pc.addr0 + @as(u64, (y * out_stride) * elem_bytes);
                        const scp_row_addr = pc.addr3 + @as(u64, (y * scp_stride) * elem_bytes);
                        const r3p_y: u32 = @bitCast(rowidx.load(off * 4 + 0));
                        const r3n_y: u32 = @bitCast(rowidx.load(off * 4 + 3));
                        const d3p_addr = pc.addr2 + @as(u64, (r3p_y * src_stride) * elem_bytes);
                        const d3n_addr = pc.addr2 + @as(u64, (r3n_y * src_stride) * elem_bytes);
                        const dm_prev_off: u32 = (off - 1) * dmap_stride;
                        const dm_curr_off: u32 = off * dmap_stride;
                        const dm_next_off: u32 = (off + 1) * dmap_stride;

                        var row_diff: bool = false;
                        var x: u32 = lid;
                        while (x < w) : (x += wg) {
                            const x_i: i32 = @bitCast(x);
                            const dirt = io.u8ToI32(dmap.load(dm_prev_off + x)) - 128;
                            const dirc = io.u8ToI32(dmap.load(dm_curr_off + x)) - 128;
                            const dirb = io.u8ToI32(dmap.load(dm_next_off + x)) - 128;
                            const d1p_x = loadEedi(fmt, d1p_addr, x);
                            const d1n_x = loadEedi(fmt, d1n_addr, x);
                            const cint: f32 = if (use_scp)
                                loadEedi(fmt, scp_row_addr, x)
                            else
                                0.5625 * (d1p_x + d1n_x) - 0.0625 * (loadEedi(fmt, d3p_addr, x) + loadEedi(fmt, d3n_addr, x));

                            const new_val = computeVcheckPixelWide(
                                fmt,
                                vmode,
                                hp,
                                rcp0,
                                rcp1,
                                rcp2,
                                vthresh2,
                                w_i,
                                x,
                                x_i,
                                dirt,
                                dirc,
                                dirb,
                                d1p_x,
                                d1n_x,
                                cint,
                                r_base,
                                drow_addr,
                                d1p_addr,
                                d1n_addr,
                                d2n_addr,
                            );
                            if (fmt != .f32) {
                                const new_raw = quantizeRawU16(fmt, new_val);
                                smem_vc_u16[w_base + x] = new_raw;
                                const old_raw = loadRawU16(fmt, out_row_addr, x);
                                if (new_raw != old_raw) {
                                    storeRawU16(fmt, out_row_addr, x, new_raw);
                                    row_diff = true;
                                }
                            } else {
                                storeD2pF32(w_base + x, new_val);
                                const old_val = loadEedi(.f32, out_row_addr, x);
                                const nb: u32 = @bitCast(new_val);
                                const ob: u32 = @bitCast(old_val);
                                if (nb != ob) {
                                    (bda.Ptr(f32){ .addr = out_row_addr }).store(x, new_val);
                                    row_diff = true;
                                }
                            }
                        }
                        active_fix = wgAnyFlag(row_diff, &fp, lid);
                        ping = pong;
                    }
                }
            }
        } else if (fmt != .f32) {
            var b: u32 = 1;
            while (b < num_bands and 1 + b * band_h < n_interp - 1) : (b += 1) {
                const start_b: u32 = 1 + b * band_h;
                const end_b: u32 = @min(start_b + band_h, n_interp - 1);

                const prev_y: u32 = field + 2 * (start_b - 1);
                const prev_out_addr = pc.addr0 + @as(u64, (prev_y * out_stride) * elem_bytes);
                const spec_row_addr = pc.addr6 + @as(u64, ((b - 1) * w) * elem_bytes);
                var local_diff: bool = false;
                inline for (0..max_chunks) |j| {
                    const x: u32 = lid + @as(u32, j) * wg;
                    if (x < w) {
                        const t_raw = loadRawU16(fmt, prev_out_addr, x);
                        const s_raw = loadRawU16(fmt, spec_row_addr, x);
                        smem_vc_u16[x] = t_raw;
                        if (t_raw != s_raw) local_diff = true;
                    }
                }
                if (wgAnyFlag(local_diff, &fp, lid)) {
                    var d_prev: [max_chunks]i32 = @splat(0);
                    var d_curr: [max_chunks]i32 = @splat(0);
                    var d3p_reg: [max_chunks]f32 = @splat(0.0);
                    var d1p_reg: [max_chunks]f32 = @splat(0.0);
                    var d1n_reg: [max_chunks]f32 = @splat(0.0);

                    const init_y: u32 = field + 2 * start_b;
                    const init_r3p_y: u32 = @bitCast(rowidx.load(start_b * 4 + 0));
                    const init_d3p_addr = pc.addr2 + @as(u64, (init_r3p_y * src_stride) * elem_bytes);
                    const init_d1p_addr = pc.addr1 + @as(u64, ((init_y - 1) * dst_stride) * elem_bytes);
                    const init_drow_addr = pc.addr1 + @as(u64, (init_y * dst_stride) * elem_bytes);
                    const init_d1n_addr = pc.addr1 + @as(u64, ((init_y + 1) * dst_stride) * elem_bytes);
                    const init_d2n_addr = pc.addr1 + @as(u64, ((init_y + 2) * dst_stride) * elem_bytes);
                    const init_dm_prev: u32 = (start_b - 1) * dmap_stride;
                    const init_dm_curr: u32 = start_b * dmap_stride;
                    inline for (0..max_chunks) |j| {
                        const x: u32 = lid + @as(u32, j) * wg;
                        if (x < w) {
                            const k0_raw = loadRawU16(fmt, init_d1p_addr, x);
                            const k1_raw = loadRawU16(fmt, init_d1n_addr, x);
                            smem_vc_u16[2 * vc_smem_max_w + x] = k0_raw;
                            smem_vc_u16[3 * vc_smem_max_w + x] = k1_raw;
                            smem_vc_u16[5 * vc_smem_max_w + x] = loadRawU16(fmt, init_drow_addr, x);
                            smem_vc_u16[6 * vc_smem_max_w + x] = loadRawU16(fmt, init_d2n_addr, x);
                            d_prev[j] = io.u8ToI32(dmap.load(init_dm_prev + x)) - 128;
                            d_curr[j] = io.u8ToI32(dmap.load(init_dm_curr + x)) - 128;
                            if (!use_scp) d3p_reg[j] = loadEedi(fmt, init_d3p_addr, x);
                            d1p_reg[j] = rawU16ToF32(fmt, k0_raw);
                            d1n_reg[j] = rawU16ToF32(fmt, k1_raw);
                        }
                    }
                    intr.workgroupBarrier();

                    var ping: u32 = 0;
                    var ring: u32 = 0;
                    var off: u32 = start_b;
                    var active_fix: bool = true;
                    while (off < end_b and active_fix) : (off += 1) {
                        const pong: u32 = ping ^ 1;
                        const k0: u32 = ring;
                        const k1: u32 = if (ring == 2) 0 else ring + 1;
                        const k2: u32 = if (k1 == 2) 0 else k1 + 1;

                        const d2p_base: u32 = ping * vc_smem_max_w;
                        const out_base: u32 = pong * vc_smem_max_w;
                        const d1p_base: u32 = (2 + k0) * vc_smem_max_w;
                        const d1n_base: u32 = (2 + k1) * vc_smem_max_w;
                        const next_kept_base: u32 = (2 + k2) * vc_smem_max_w;
                        const drow_base: u32 = (5 + k0) * vc_smem_max_w;
                        const d2n_base: u32 = (5 + k1) * vc_smem_max_w;
                        const next_intp_base: u32 = (5 + k2) * vc_smem_max_w;

                        const y: u32 = field + 2 * off;
                        const out_row_addr = pc.addr0 + @as(u64, (y * out_stride) * elem_bytes);
                        const scp_row_addr = pc.addr3 + @as(u64, (y * scp_stride) * elem_bytes);
                        const next_kept_addr = pc.addr1 + @as(u64, ((y + 3) * dst_stride) * elem_bytes);
                        const next_intp_addr = pc.addr1 + @as(u64, ((y + 4) * dst_stride) * elem_bytes);
                        const r3n_y: u32 = @bitCast(rowidx.load(off * 4 + 3));
                        const d3n_addr = pc.addr2 + @as(u64, (r3n_y * src_stride) * elem_bytes);
                        const next_dmap_off: u32 = (off + 1) * dmap_stride;
                        const has_next_kept: bool = (y + 3) < dst_h;
                        const has_next_intp: bool = (y + 4) < dst_h;

                        var row_diff: bool = false;
                        inline for (0..max_chunks) |j| {
                            const x: u32 = lid + @as(u32, j) * wg;
                            if (x < w) {
                                const x_i: i32 = @bitCast(x);
                                const dirt = d_prev[j];
                                const dirc = d_curr[j];
                                const dirb = io.u8ToI32(dmap.load(next_dmap_off + x)) - 128;
                                d_prev[j] = dirc;
                                d_curr[j] = dirb;

                                const d3p_x = d3p_reg[j];
                                const d1p_x = d1p_reg[j];
                                const d1n_x = d1n_reg[j];
                                var d3n_x: f32 = 0.0;
                                if (has_next_kept) {
                                    const nk_raw = loadRawU16(fmt, next_kept_addr, x);
                                    smem_vc_u16[next_kept_base + x] = nk_raw;
                                    d3n_x = rawU16ToF32(fmt, nk_raw);
                                } else if (!use_scp) {
                                    d3n_x = loadEedi(fmt, d3n_addr, x);
                                }
                                if (has_next_intp) {
                                    smem_vc_u16[next_intp_base + x] = loadRawU16(fmt, next_intp_addr, x);
                                }
                                d3p_reg[j] = d1p_x;
                                d1p_reg[j] = d1n_x;
                                d1n_reg[j] = d3n_x;

                                const cint: f32 = if (use_scp)
                                    loadEedi(fmt, scp_row_addr, x)
                                else
                                    0.5625 * (d1p_x + d1n_x) - 0.0625 * (d3p_x + d3n_x);

                                const new_raw = computeVcheckPixelU16(
                                    fmt,
                                    vmode,
                                    hp,
                                    rcp0,
                                    rcp1,
                                    rcp2,
                                    vthresh2,
                                    w_i,
                                    x,
                                    x_i,
                                    dirt,
                                    dirc,
                                    dirb,
                                    d1p_x,
                                    d1n_x,
                                    cint,
                                    d2p_base,
                                    d1p_base,
                                    d1n_base,
                                    drow_base,
                                    d2n_base,
                                );
                                smem_vc_u16[out_base + x] = new_raw;
                                const old_raw = loadRawU16(fmt, out_row_addr, x);
                                if (new_raw != old_raw) {
                                    storeRawU16(fmt, out_row_addr, x, new_raw);
                                    row_diff = true;
                                }
                            }
                        }
                        active_fix = wgAnyFlag(row_diff, &fp, lid);
                        ping = pong;
                        ring = k1;
                    }
                }
            }
        } else {
            // `.f32` exact boundary-convergence fixup.
            var b: u32 = 1;
            while (b < num_bands and 1 + b * band_h < n_interp - 1) : (b += 1) {
                const start_b: u32 = 1 + b * band_h;
                const end_b: u32 = @min(start_b + band_h, n_interp - 1);

                const prev_y: u32 = field + 2 * (start_b - 1);
                const prev_out_addr = pc.addr0 + @as(u64, (prev_y * out_stride) * elem_bytes);
                const spec_row_addr = pc.addr6 + @as(u64, ((b - 1) * w) * elem_bytes);
                var local_diff: bool = false;
                inline for (0..max_chunks) |j| {
                    const x: u32 = lid + @as(u32, j) * wg;
                    if (x < w) {
                        const t_val = loadEedi(.f32, prev_out_addr, x);
                        const s_val = loadEedi(.f32, spec_row_addr, x);
                        storeD2pF32(x, t_val);
                        const tb: u32 = @bitCast(t_val);
                        const sb: u32 = @bitCast(s_val);
                        if (tb != sb) local_diff = true;
                    }
                }
                if (wgAnyFlag(local_diff, &fp, lid)) {
                    var d_prev: [max_chunks]i32 = @splat(0);
                    var d_curr: [max_chunks]i32 = @splat(0);
                    var d3p_reg: [max_chunks]f32 = @splat(0.0);
                    var d1p_reg: [max_chunks]f32 = @splat(0.0);
                    var d1n_reg: [max_chunks]f32 = @splat(0.0);

                    const init_y: u32 = field + 2 * start_b;
                    const init_r3p_y: u32 = @bitCast(rowidx.load(start_b * 4 + 0));
                    const init_d3p_addr = pc.addr2 + @as(u64, (init_r3p_y * src_stride) * elem_bytes);
                    const init_d1p_addr = pc.addr1 + @as(u64, ((init_y - 1) * dst_stride) * elem_bytes);
                    const init_d1n_addr = pc.addr1 + @as(u64, ((init_y + 1) * dst_stride) * elem_bytes);
                    const init_dm_prev: u32 = (start_b - 1) * dmap_stride;
                    const init_dm_curr: u32 = start_b * dmap_stride;
                    inline for (0..max_chunks) |j| {
                        const x: u32 = lid + @as(u32, j) * wg;
                        if (x < w) {
                            d_prev[j] = io.u8ToI32(dmap.load(init_dm_prev + x)) - 128;
                            d_curr[j] = io.u8ToI32(dmap.load(init_dm_curr + x)) - 128;
                            if (!use_scp) d3p_reg[j] = loadEedi(.f32, init_d3p_addr, x);
                            d1p_reg[j] = loadEedi(.f32, init_d1p_addr, x);
                            d1n_reg[j] = loadEedi(.f32, init_d1n_addr, x);
                        }
                    }
                    intr.workgroupBarrier();

                    var ping: u32 = 0;
                    var off: u32 = start_b;
                    var active_fix: bool = true;
                    while (off < end_b and active_fix) : (off += 1) {
                        const pong: u32 = ping ^ 1;
                        const r_base: u32 = ping * vc_smem_max_w;
                        const w_base: u32 = pong * vc_smem_max_w;
                        const y: u32 = field + 2 * off;
                        const drow_addr = pc.addr1 + @as(u64, (y * dst_stride) * elem_bytes);
                        const d1p_addr = pc.addr1 + @as(u64, ((y - 1) * dst_stride) * elem_bytes);
                        const d1n_addr = pc.addr1 + @as(u64, ((y + 1) * dst_stride) * elem_bytes);
                        const d2n_addr = pc.addr1 + @as(u64, ((y + 2) * dst_stride) * elem_bytes);
                        const out_row_addr = pc.addr0 + @as(u64, (y * out_stride) * elem_bytes);
                        const scp_row_addr = pc.addr3 + @as(u64, (y * scp_stride) * elem_bytes);

                        const r3n_y: u32 = @bitCast(rowidx.load(off * 4 + 3));
                        const d3n_addr = pc.addr2 + @as(u64, (r3n_y * src_stride) * elem_bytes);
                        const next_dmap_off: u32 = (off + 1) * dmap_stride;

                        var row_diff: bool = false;
                        inline for (0..max_chunks) |j| {
                            const x: u32 = lid + @as(u32, j) * wg;
                            if (x < w) {
                                const x_i: i32 = @bitCast(x);
                                const dirt = d_prev[j];
                                const dirc = d_curr[j];
                                const dirb = io.u8ToI32(dmap.load(next_dmap_off + x)) - 128;
                                d_prev[j] = dirc;
                                d_curr[j] = dirb;

                                const d3p_x = d3p_reg[j];
                                const d1p_x = d1p_reg[j];
                                const d1n_x = d1n_reg[j];
                                const d3n_x: f32 = if (use_scp)
                                    if (y + 3 < dst_h) loadEedi(.f32, pc.addr1 + @as(u64, ((y + 3) * dst_stride) * elem_bytes), x) else 0.0
                                else
                                    loadEedi(.f32, d3n_addr, x);
                                d3p_reg[j] = d1p_x;
                                d1p_reg[j] = d1n_x;
                                d1n_reg[j] = d3n_x;

                                const cint: f32 = if (use_scp)
                                    loadEedi(.f32, scp_row_addr, x)
                                else
                                    0.5625 * (d1p_x + d1n_x) - 0.0625 * (d3p_x + d3n_x);

                                const new_val = computeVcheckPixelF32(
                                    vmode,
                                    hp,
                                    rcp0,
                                    rcp1,
                                    rcp2,
                                    vthresh2,
                                    w_i,
                                    x,
                                    x_i,
                                    dirt,
                                    dirc,
                                    dirb,
                                    d1p_x,
                                    d1n_x,
                                    cint,
                                    r_base,
                                    drow_addr,
                                    d1p_addr,
                                    d1n_addr,
                                    d2n_addr,
                                );
                                storeD2pF32(w_base + x, new_val);
                                const old_val = loadEedi(.f32, out_row_addr, x);
                                const nb: u32 = @bitCast(new_val);
                                const ob: u32 = @bitCast(old_val);
                                if (nb != ob) {
                                    (bda.Ptr(f32){ .addr = out_row_addr }).store(x, new_val);
                                    row_diff = true;
                                }
                            }
                        }
                        active_fix = wgAnyFlag(row_diff, &fp, lid);
                        ping = pong;
                    }
                }
            }
        }
    }
}

pub export fn vcheck_fixup_u8_1024() callconv(.{ .spirv_kernel = .{ .x = sh.vc_wg_hi, .y = 1, .z = 1 } }) void {
    vcheckFixupImpl(.u8);
}

pub export fn vcheck_fixup_u16_1024() callconv(.{ .spirv_kernel = .{ .x = sh.vc_wg_hi, .y = 1, .z = 1 } }) void {
    vcheckFixupImpl(.u16);
}

pub export fn vcheck_fixup_f16_1024() callconv(.{ .spirv_kernel = .{ .x = sh.vc_wg_hi, .y = 1, .z = 1 } }) void {
    vcheckFixupImpl(.f16);
}

pub export fn vcheck_fixup_f32_1024() callconv(.{ .spirv_kernel = .{ .x = sh.vc_wg_hi, .y = 1, .z = 1 } }) void {
    vcheckFixupImpl(.f32);
}
