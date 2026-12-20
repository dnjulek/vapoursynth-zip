//! Fused single-pass Scale-0 Mega-Tile SPIR-V kernel for `vszip.SSIMULACRA2`.
//!
//! Uses the exact same 23,296-byte `smem` footprint (`4` blocks/SM on Ampere, `2` blocks/CU
//! on RDNA2) and eliminates all full-res XYB VRAM traffic:
//! - For `YUV420`, temporarily stages the `24x24` chroma neighborhood of both clips (`4 x 576 = 2,304`
//!   floats <= `2,560` floats in `smem_v0..v1`) BEFORE Phase 1, replacing 128 global chroma loads/quad
//!   with fast `LDS` reads.
//! - Each of the 256 threads processes one interior `2x2` quad (emitting Scale-1 half-res linear RGB
//!   for both clips AND populating the `32x32` interior of `smem_a`/`smem_b` with Scale-0 `Y` XYB),
//!   then all 256 threads cooperatively fill the 576 border halo pixels (3 iterations).
//! - Immediately runs the shared 2-phase 9x9 blur + SSIM/Edge + subgroup/WG reduction into `partials`.

const std = @import("std");
const spirv = std.spirv;
const gpu = @import("gpu");
const bda = gpu.bda;
const intr = gpu.intr;
const io = gpu.io;
const sh = @import("shared").ssimulacra2;
const cmn = @import("ssimulacra2_common.zig");

pub const panic = std.debug.no_panic;

extern var smem: [sh.smem_floats]f32 addrspace(.shared);

const pc = @extern(*addrspace(.push_constant) const sh.Scale0MegaPush, .{
    .name = "pc",
});

// Chroma staging inside `smem_v0..v1` (2,560 floats available; 4 x 24 x 24 = 2,304 floats used).
const c_tile: u32 = 24;
const c_plane: u32 = c_tile * c_tile; // 576
const off_u1: u32 = sh.smem_v0_off + 0 * c_plane;
const off_v1: u32 = sh.smem_v0_off + 1 * c_plane;
const off_u2: u32 = sh.smem_v0_off + 2 * c_plane;
const off_v2: u32 = sh.smem_v0_off + 3 * c_plane;

inline fn loadNorm(comptime fmt: sh.SampleFormat, addr: u64, idx: u32, mul: f32, add: f32) f32 {
    const raw = io.loadSample(fmt, addr, idx);
    return if (comptime fmt == .f32 or fmt == .f16) raw else intr.fma(raw, mul, add);
}

inline fn unpackHShift(packed_cfg: u32) f32 {
    return if (((packed_cfg >> 1) & 3) == 1) 0.25 else 0.0;
}

inline fn unpackVShift(packed_cfg: u32) f32 {
    const code = (packed_cfg >> 3) & 3;
    return if (code == 1) 0.25 else if (code == 2) -0.25 else 0.0;
}

/// Evaluate 4x4 Catmull-Rom chroma for all 4 staged planes (`u1, v1, u2, v2`) at luma `(x, y)`
/// from the `24x24` staged `smem` tiles whose origin is `((gx0 >> 1) - 4, (gy0 >> 1) - 4)`.
/// Computing weights and row indices once shares address math across all 4 chroma planes.
inline fn sampleChroma4Smem420(
    x: u32,
    y: u32,
    c_org_x: i32,
    c_org_y: i32,
    hshift: f32,
    vshift: f32,
) struct { cb1: f32, cr1: f32, cb2: f32, cr2: f32 } {
    const pos_x = intr.fma(@as(f32, @floatFromInt(x)), 0.5, -0.25 + hshift);
    const fl_x = @floor(pos_x);
    const bx: u32 = @intCast(@as(i32, @intFromFloat(fl_x)) - 1 - c_org_x);
    const wx = cmn.catmullRomWeights(pos_x - fl_x);

    const pos_y = intr.fma(@as(f32, @floatFromInt(y)), 0.5, -0.25 + vshift);
    const fl_y = @floor(pos_y);
    const by: u32 = @intCast(@as(i32, @intFromFloat(fl_y)) - 1 - c_org_y);
    const wy = cmn.catmullRomWeights(pos_y - fl_y);

    var acc_u1: f32 = 0.0;
    var acc_v1: f32 = 0.0;
    var acc_u2: f32 = 0.0;
    var acc_v2: f32 = 0.0;
    inline for (0..4) |ky| {
        const base = (by + @as(u32, ky)) * c_tile + bx;
        const r_u1 = off_u1 + base;
        var x_u1 = wx[0] * smem[r_u1 + 0];
        x_u1 = intr.fma(wx[1], smem[r_u1 + 1], x_u1);
        x_u1 = intr.fma(wx[2], smem[r_u1 + 2], x_u1);
        x_u1 = intr.fma(wx[3], smem[r_u1 + 3], x_u1);
        acc_u1 = intr.fma(wy[ky], x_u1, acc_u1);

        const r_v1 = off_v1 + base;
        var x_v1 = wx[0] * smem[r_v1 + 0];
        x_v1 = intr.fma(wx[1], smem[r_v1 + 1], x_v1);
        x_v1 = intr.fma(wx[2], smem[r_v1 + 2], x_v1);
        x_v1 = intr.fma(wx[3], smem[r_v1 + 3], x_v1);
        acc_v1 = intr.fma(wy[ky], x_v1, acc_v1);

        const r_u2 = off_u2 + base;
        var x_u2 = wx[0] * smem[r_u2 + 0];
        x_u2 = intr.fma(wx[1], smem[r_u2 + 1], x_u2);
        x_u2 = intr.fma(wx[2], smem[r_u2 + 2], x_u2);
        x_u2 = intr.fma(wx[3], smem[r_u2 + 3], x_u2);
        acc_u2 = intr.fma(wy[ky], x_u2, acc_u2);

        const r_v2 = off_v2 + base;
        var x_v2 = wx[0] * smem[r_v2 + 0];
        x_v2 = intr.fma(wx[1], smem[r_v2 + 1], x_v2);
        x_v2 = intr.fma(wx[2], smem[r_v2 + 2], x_v2);
        x_v2 = intr.fma(wx[3], smem[r_v2 + 3], x_v2);
        acc_v2 = intr.fma(wy[ky], x_v2, acc_v2);
    }
    return .{ .cb1 = acc_u1, .cr1 = acc_v1, .cb2 = acc_u2, .cr2 = acc_v2 };
}

fn MegaKernel(comptime kind: sh.InputKind, comptime fmt: sh.SampleFormat) type {
    return struct {
        inline fn loadLinPair(
            x: u32,
            y: u32,
            c_org_x: i32,
            c_org_y: i32,
            hshift: f32,
            vshift: f32,
            is_srgb: bool,
        ) struct { a: [3]f32, b: [3]f32 } {
            if (comptime kind == .yuv420) {
                const y1 = loadNorm(fmt, pc.src1_0, y * pc.stride0 + x, pc.y_mul, pc.y_add);
                const y2 = loadNorm(fmt, pc.src2_0, y * pc.stride0 + x, pc.y_mul, pc.y_add);
                const ch = sampleChroma4Smem420(x, y, c_org_x, c_org_y, hshift, vshift);

                var r1 = intr.fma(pc.cr_r, ch.cr1, y1);
                var g1 = intr.fma(pc.cr_g, ch.cr1, intr.fma(pc.cb_g, ch.cb1, y1));
                var b1 = intr.fma(pc.cb_b, ch.cb1, y1);

                var r2 = intr.fma(pc.cr_r, ch.cr2, y2);
                var g2 = intr.fma(pc.cr_g, ch.cr2, intr.fma(pc.cb_g, ch.cb2, y2));
                var b2 = intr.fma(pc.cb_b, ch.cb2, y2);

                if (is_srgb) {
                    r1 = cmn.srgbToLinear(r1);
                    g1 = cmn.srgbToLinear(g1);
                    b1 = cmn.srgbToLinear(b1);
                    r2 = cmn.srgbToLinear(r2);
                    g2 = cmn.srgbToLinear(g2);
                    b2 = cmn.srgbToLinear(b2);
                }
                return .{ .a = .{ r1, g1, b1 }, .b = .{ r2, g2, b2 } };
            } else {
                const a = cmn.loadLinearRgb(
                    kind,
                    fmt,
                    pc.src1_0,
                    pc.src1_1,
                    pc.src1_2,
                    x,
                    y,
                    pc.w,
                    pc.h,
                    pc.stride0,
                    pc.stride1,
                    pc.y_mul,
                    pc.y_add,
                    pc.c_mul,
                    pc.c_add,
                    pc.cr_r,
                    pc.cb_g,
                    pc.cr_g,
                    pc.cb_b,
                    hshift,
                    vshift,
                    is_srgb,
                );
                const b = cmn.loadLinearRgb(
                    kind,
                    fmt,
                    pc.src2_0,
                    pc.src2_1,
                    pc.src2_2,
                    x,
                    y,
                    pc.w,
                    pc.h,
                    pc.stride0,
                    pc.stride1,
                    pc.y_mul,
                    pc.y_add,
                    pc.c_mul,
                    pc.c_add,
                    pc.cr_r,
                    pc.cb_g,
                    pc.cr_g,
                    pc.cb_b,
                    hshift,
                    vshift,
                    is_srgb,
                );
                return .{ .a = a, .b = b };
            }
        }

        pub fn entry() callconv(.{ .spirv_kernel = .{ .x = sh.blk_x, .y = sh.blk_y, .z = 1 } }) void {
            @setEvalBranchQuota(60_000);
            const lx = spirv.local_invocation_id[0];
            const ly = spirv.local_invocation_id[1];
            const tid = ly * sh.blk_x + lx;
            const gx0 = spirv.workgroup_id[0] * sh.tile_w;
            const gy0 = spirv.workgroup_id[1] * sh.tile_h;
            const wg_x = (pc.packed_cfg >> 8) & 0xFFFF;
            const wg_idx = spirv.workgroup_id[1] * wg_x + spirv.workgroup_id[0];

            const w = pc.w;
            const h = pc.h;
            const wi: i32 = @bitCast(w);
            const hi: i32 = @bitCast(h);
            const gx0i: i32 = @bitCast(gx0);
            const gy0i: i32 = @bitCast(gy0);
            const is_srgb = (pc.packed_cfg & 1) != 0;
            const hshift = unpackHShift(pc.packed_cfg);
            const vshift = unpackVShift(pc.packed_cfg);
            const emit_ds = (pc.packed_cfg & (1 << 5)) != 0;

            const c_org_x: i32 = @as(i32, @bitCast(gx0 >> 1)) - 4;
            const c_org_y: i32 = @as(i32, @bitCast(gy0 >> 1)) - 4;

            // For YUV420: stage 24x24 mirrored chroma for both clips in smem_v0..v1 before Phase 1.
            if (comptime kind == .yuv420) {
                const cw: i32 = @bitCast(w >> 1);
                const ch: i32 = @bitCast(h >> 1);
                const cs = pc.stride1;
                var ci: u32 = tid;
                while (ci < c_plane) : (ci += 256) {
                    const cy_l = ci / c_tile;
                    const cx_l = ci - cy_l * c_tile;
                    const sy = cmn.mirrorZimg(c_org_y + @as(i32, @bitCast(cy_l)), ch);
                    const sx = cmn.mirrorZimg(c_org_x + @as(i32, @bitCast(cx_l)), cw);
                    const off = sy * cs + sx;
                    smem[off_u1 + ci] = loadNorm(fmt, pc.src1_1, off, pc.c_mul, pc.c_add);
                    smem[off_v1 + ci] = loadNorm(fmt, pc.src1_2, off, pc.c_mul, pc.c_add);
                    smem[off_u2 + ci] = loadNorm(fmt, pc.src2_1, off, pc.c_mul, pc.c_add);
                    smem[off_v2 + ci] = loadNorm(fmt, pc.src2_2, off, pc.c_mul, pc.c_add);
                }
                intr.workgroupBarrier();
            }

            // Step 1: 256 threads each compute one interior 2x2 quad -> emit Scale-1 LinRGB + fill 32x32 interior of smem_a/b.
            const qx = tid & 15;
            const qy = tid >> 4;
            const x0 = gx0 + qx * 2;
            const y0 = gy0 + qy * 2;
            const out_w = (w + 1) >> 1;
            const out_h = (h + 1) >> 1;
            const ds_stride = (out_w + 15) & ~@as(u32, 15);
            const ds_pe = ds_stride * out_h;
            const hw = sh.halo_w;

            const in_x0 = x0 < w;
            const in_y0 = y0 < h;
            const hx0 = qx * 2 + sh.blur_rad;
            const hy0 = qy * 2 + sh.blur_rad;

            if (in_x0 and in_y0) {
                var sum_a0: f32 = 0.0;
                var sum_a1: f32 = 0.0;
                var sum_a2: f32 = 0.0;
                var sum_b0: f32 = 0.0;
                var sum_b1: f32 = 0.0;
                var sum_b2: f32 = 0.0;

                var q: u32 = 0;
                while (q < 4) : (q += 1) {
                    const dx = q & 1;
                    const dy = q >> 1;
                    const px = x0 + dx;
                    const py = y0 + dy;
                    const valid = (px < w) and (py < h);
                    const sx = if (px < w) px else x0;
                    const sy = if (py < h) py else y0;
                    const pair = loadLinPair(sx, sy, c_org_x, c_org_y, hshift, vshift, is_srgb);

                    sum_a0 += pair.a[0];
                    sum_a1 += pair.a[1];
                    sum_a2 += pair.a[2];
                    sum_b0 += pair.b[0];
                    sum_b1 += pair.b[1];
                    sum_b2 += pair.b[2];

                    const row = (hy0 + dy) * hw + (hx0 + dx);
                    smem[sh.smem_a_off + row] = if (valid) cmn.linRgbToXybY(pair.a[0], pair.a[1], pair.a[2]) else 0.0;
                    smem[sh.smem_b_off + row] = if (valid) cmn.linRgbToXybY(pair.b[0], pair.b[1], pair.b[2]) else 0.0;
                }

                if (emit_ds) {
                    const ox = (gx0 >> 1) + qx;
                    const oy = (gy0 >> 1) + qy;
                    const ds_idx = oy * ds_stride + ox;
                    const d1 = bda.Ptr(f32){ .addr = pc.dst_ds1 };
                    const d2 = bda.Ptr(f32){ .addr = pc.dst_ds2 };
                    d1.store(0 * ds_pe + ds_idx, sum_a0 * 0.25);
                    d1.store(1 * ds_pe + ds_idx, sum_a1 * 0.25);
                    d1.store(2 * ds_pe + ds_idx, sum_a2 * 0.25);
                    d2.store(0 * ds_pe + ds_idx, sum_b0 * 0.25);
                    d2.store(1 * ds_pe + ds_idx, sum_b1 * 0.25);
                    d2.store(2 * ds_pe + ds_idx, sum_b2 * 0.25);
                }
            } else {
                const row0 = hy0 * hw + hx0;
                const row1 = (hy0 + 1) * hw + hx0;
                smem[sh.smem_a_off + row0] = 0.0;
                smem[sh.smem_b_off + row0] = 0.0;
                smem[sh.smem_a_off + row0 + 1] = 0.0;
                smem[sh.smem_b_off + row0 + 1] = 0.0;
                smem[sh.smem_a_off + row1] = 0.0;
                smem[sh.smem_b_off + row1] = 0.0;
                smem[sh.smem_a_off + row1 + 1] = 0.0;
                smem[sh.smem_b_off + row1 + 1] = 0.0;
            }

            // Step 2: Fill the 576 border halo pixels (top 4*40=160, bottom 4*40=160, left 32*4=128, right 32*4=128).
            const radi: i32 = @intCast(sh.blur_rad);
            var bi: u32 = tid;
            while (bi < 576) : (bi += 256) {
                var hx: u32 = 0;
                var hy: u32 = 0;
                if (bi < 160) {
                    hy = bi / hw;
                    hx = bi - hy * hw;
                } else if (bi < 320) {
                    const k = bi - 160;
                    const r = k / hw;
                    hy = (sh.tile_h + sh.blur_rad) + r;
                    hx = k - r * hw;
                } else if (bi < 448) {
                    const k = bi - 320;
                    hy = sh.blur_rad + (k >> 2);
                    hx = k & 3;
                } else {
                    const k = bi - 448;
                    hy = sh.blur_rad + (k >> 2);
                    hx = (sh.tile_w + sh.blur_rad) + (k & 3);
                }

                const sx = gx0i - radi + @as(i32, @bitCast(hx));
                const sy = gy0i - radi + @as(i32, @bitCast(hy));
                var va: f32 = 0.0;
                var vb: f32 = 0.0;
                if (sx >= 0 and sx < wi and sy >= 0 and sy < hi) {
                    const pair = loadLinPair(@bitCast(sx), @bitCast(sy), c_org_x, c_org_y, hshift, vshift, is_srgb);
                    va = cmn.linRgbToXybY(pair.a[0], pair.a[1], pair.a[2]);
                    vb = cmn.linRgbToXybY(pair.b[0], pair.b[1], pair.b[2]);
                }
                const hidx = hy * hw + hx;
                smem[sh.smem_a_off + hidx] = va;
                smem[sh.smem_b_off + hidx] = vb;
            }

            intr.workgroupBarrier();

            // Step 3: Smem_v0..v1 are now free; run fused 2-phase 9x9 blur + SSIM + Edge + WG reduce.
            cmn.blurReduceFromSmem(
                &smem,
                lx,
                ly,
                gx0,
                gy0,
                w,
                h,
                true,
                true,
                pc.partials,
                wg_idx,
            );
        }
    };
}

comptime {
    for (std.meta.tags(sh.InputKind)) |kind| {
        for (std.meta.tags(sh.SampleFormat)) |fmt| {
            @export(&MegaKernel(kind, fmt).entry, .{ .name = sh.megaEntryName(kind, fmt) });
        }
    }
}
