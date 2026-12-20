//! Shared device math helpers for `NLMeans` SPIR-V kernels (`nlmeans_split` & `nlmeans_fused_*`).

const gpu = @import("gpu");
const bda = gpu.bda;
const intr = gpu.intr;
const io = gpu.io;

pub inline fn absI32(x: i32) i32 {
    return if (x < 0) -x else x;
}

/// Joint multi-channel patch distance (constants and operand order match KNLMeansCL).
pub inline fn pixDist(
    u1p: bda.Ptr(f32),
    u1_layer: u32,
    u1_plane: u32,
    pstride: u32,
    pad: i32,
    nlm_ref: u32,
    t: i32,
    qz: i32,
    xx: i32,
    y: i32,
    qx: i32,
    qy: i32,
) f32 {
    const t_u: u32 = @bitCast(t);
    const tq_u: u32 = @bitCast(t + qz);
    const yp_u: u32 = @bitCast(y + pad);
    const xp_u: u32 = @bitCast(xx + pad);
    const yq_u: u32 = @bitCast(y + qy + pad);
    const xq_u: u32 = @bitCast(xx + qx + pad);

    const ac: u32 = t_u * u1_layer + yp_u * pstride + xp_u;
    const bc: u32 = tq_u * u1_layer + yq_u * pstride + xq_u;

    if (nlm_ref == 0) {
        const d0 = u1p.load(ac) - u1p.load(bc);
        return 3.0 * (d0 * d0);
    } else if (nlm_ref == 1) {
        const du = u1p.load(ac) - u1p.load(bc);
        const dv = u1p.load(u1_plane + ac) - u1p.load(u1_plane + bc);
        return 1.5 * (du * du + dv * dv);
    } else if (nlm_ref == 2) {
        const dy = u1p.load(ac) - u1p.load(bc);
        const du = u1p.load(u1_plane + ac) - u1p.load(u1_plane + bc);
        const dv = u1p.load(2 * u1_plane + ac) - u1p.load(2 * u1_plane + bc);
        return dy * dy + du * du + dv * dv;
    } else {
        const ar = u1p.load(ac);
        const br = u1p.load(bc);
        const dr = ar - br;
        const dg = u1p.load(u1_plane + ac) - u1p.load(u1_plane + bc);
        const db = u1p.load(2 * u1_plane + ac) - u1p.load(2 * u1_plane + bc);
        const m_red = (ar + br) / 6.0;
        return (2.0 / 3.0 + m_red) * (dr * dr) + (4.0 / 3.0) * (dg * dg) + (1.0 - m_red) * (db * db);
    }
}

pub inline fn weightFromSum(sum: f32, h2_inv_norm: f32, wmode: u32) f32 {
    const arg = @max(sum, 0.0) * h2_inv_norm;
    if (wmode == 0) {
        // Host pre-multiplies `h2_inv_norm` by `log2(e)` when `wmode == 0` so this lowers to 1x `MUFU.EX2`.
        return intr.exp2(-arg);
    } else if (wmode == 1) {
        return @max(1.0 - arg, 0.0);
    } else if (wmode == 2) {
        const c = @max(1.0 - arg, 0.0);
        return c * c;
    } else {
        var c = @max(1.0 - arg, 0.0);
        c = c * c;
        c = c * c;
        return c * c;
    }
}

pub inline fn storeDynamic(fmt_u: u32, base_addr: u64, idx: u32, val: f32) void {
    if (fmt_u == 0) {
        io.storeSample(.u8, base_addr, idx, val * 255.0);
    } else if (fmt_u == 1) {
        io.storeSample(.u16, base_addr, idx, val * 65535.0);
    } else if (fmt_u == 2) {
        io.storeSample(.f16, base_addr, idx, val);
    } else {
        io.storeSample(.f32, base_addr, idx, val);
    }
}
