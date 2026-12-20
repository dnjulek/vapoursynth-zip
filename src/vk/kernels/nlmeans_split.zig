//! Auxiliary and split-path SPIR-V compute kernels for `NLMeans` (Vulkan).
//!
//! Exports:
//! - `nlm_pad_decode_{u8,u16,f16,f32}` (`16x8`): zero-padded UNORM/f16/f32 decode directly from VS GPU plane into `f32` scratch.
//! - `nlm_weight` (`16x8`, `VRT=6`, 16 KiB smem): Q-batched sliding-box patch weight pass.
//! - `nlm_acc` (`16x8`): Q-batched symmetric +q/-q accumulation pass.
//! - `nlm_finish` (`16x8`): final self-weight blend and direct output plane store.

const std = @import("std");
const spirv = std.spirv;
const gpu = @import("gpu");
const bda = gpu.bda;
const intr = gpu.intr;
const io = gpu.io;
const sh = @import("shared").nlmeans;
const common = @import("nlmeans_common.zig");

pub const panic = std.debug.no_panic;

const pc = @extern(*addrspace(.push_constant) const sh.SplitPush, .{
    .name = "pc",
});

// 16 KiB shared memory used exclusively by `nlm_weight` (`dist` + `hsum` partitioned dynamically).
extern var smem: [sh.split_smem_floats]f32 addrspace(.shared);

inline fn padDecodeImpl(comptime fmt: io.SampleFormat) void {
    const px: u32 = spirv.global_invocation_id[0];
    const py: u32 = spirv.global_invocation_id[1];
    const pstride: u32 = pc.pstride;
    const ph: u32 = pc.ph;
    if (px >= pstride or py >= ph) return;

    const pad: u32 = pc.pad;
    const w: u32 = pc.w;
    const h: u32 = pc.h;
    const dst = bda.Ptr(f32){ .addr = pc.u1_addr };

    if (px >= pad and px < pad + w and py >= pad and py < pad + h) {
        const sx: u32 = px - pad;
        const sy: u32 = py - pad;
        const idx: u32 = sy * pc.stride + sx;
        const val: f32 = switch (fmt) {
            .u8 => io.loadSample(.u8, pc.out0_addr, idx) / 255.0,
            .u16 => io.loadSample(.u16, pc.out0_addr, idx) / 65535.0,
            .f16 => io.loadSample(.f16, pc.out0_addr, idx),
            .f32 => io.loadSample(.f32, pc.out0_addr, idx),
        };
        dst.store(py * pstride + px, val);
    } else {
        dst.store(py * pstride + px, 0.0);
    }
}

pub export fn nlm_pad_decode_u8() callconv(.{ .spirv_kernel = .{ .x = 16, .y = 8, .z = 1 } }) void {
    padDecodeImpl(.u8);
}

pub export fn nlm_pad_decode_u16() callconv(.{ .spirv_kernel = .{ .x = 16, .y = 8, .z = 1 } }) void {
    padDecodeImpl(.u16);
}

pub export fn nlm_pad_decode_f16() callconv(.{ .spirv_kernel = .{ .x = 16, .y = 8, .z = 1 } }) void {
    padDecodeImpl(.f16);
}

pub export fn nlm_pad_decode_f32() callconv(.{ .spirv_kernel = .{ .x = 16, .y = 8, .z = 1 } }) void {
    padDecodeImpl(.f32);
}

pub export fn nlm_weight() callconv(.{ .spirv_kernel = .{ .x = sh.split_blk_x, .y = sh.split_blk_y, .z = 1 } }) void {
    const nlm_s = spirv.specConst(u32, 4, sh.SpecId.nlm_s);
    const nlm_ref = spirv.specConst(u32, 0, sh.SpecId.nlm_ref);
    const wmode = spirv.specConst(u32, 0, sh.SpecId.wmode);

    const s_i: i32 = @bitCast(nlm_s);
    const two_s: u32 = 2 * nlm_s;
    const dist_w: u32 = (sh.split_blk_x + two_s) | 1;
    const hsum_w: u32 = sh.split_blk_x | 1;
    const th: u32 = sh.split_vrt * sh.split_blk_y + two_s;
    const hsum_off: u32 = th * dist_w;

    const prow: u32 = (pc.p0 + spirv.workgroup_id[2]) * 8;
    const wq = bda.Ptr(i32){ .addr = pc.q_addr };
    const t: i32 = wq.load(prow + 0);
    const qx: i32 = wq.load(prow + 1);
    const qy: i32 = wq.load(prow + 2);
    const qz: i32 = wq.load(prow + 3);
    const slot: u32 = @bitCast(wq.load(prow + 4));

    const lx: u32 = spirv.local_invocation_id[0];
    const ly: u32 = spirv.local_invocation_id[1];
    const gx0: i32 = @bitCast(spirv.workgroup_id[0] * sh.split_blk_x);
    const gy0: i32 = @bitCast(spirv.workgroup_id[1] * (sh.split_vrt * sh.split_blk_y));
    const w_i: i32 = @bitCast(pc.w);
    const h_i: i32 = @bitCast(pc.h);
    const pad_i: i32 = @bitCast(pc.pad);
    const u1p = bda.Ptr(f32){ .addr = pc.u1_addr };

    const dw: u32 = sh.split_blk_x + two_s;
    var ry: u32 = ly;
    while (ry < th) : (ry += sh.split_blk_y) {
        const yy: i32 = gy0 - s_i + @as(i32, @bitCast(ry));
        var cx: u32 = lx;
        while (cx < dw) : (cx += sh.split_blk_x) {
            const xx: i32 = gx0 - s_i + @as(i32, @bitCast(cx));
            const dval: f32 = if (xx >= 0 and xx < w_i and yy >= 0 and yy < h_i)
                common.pixDist(u1p, pc.u1_layer, pc.u1_plane, pc.pstride, pad_i, nlm_ref, t, qz, xx, yy, qx, qy)
            else
                0.0;
            smem[ry * dist_w + cx] = dval;
        }
    }
    intr.workgroupBarrier();

    // Sliding horizontal box-sum (8 contiguous cols per thread).
    const cchunks: u32 = (sh.split_blk_x + 7) >> 3;
    const n_hc: u32 = th * cchunks;
    const lid_w: u32 = ly * sh.split_blk_x + lx;
    var i: u32 = lid_w;
    while (i < n_hc) : (i += sh.split_blk_x * sh.split_blk_y) {
        const r_y: u32 = i / cchunks;
        const cx0: u32 = (i - r_y * cchunks) << 3;
        const lim: u32 = @min(8, sh.split_blk_x - cx0);
        const d_base: u32 = r_y * dist_w + cx0;
        const h_base: u32 = hsum_off + r_y * hsum_w + cx0;
        if (nlm_s == 0) {
            var c: u32 = 0;
            while (c < lim) : (c += 1) {
                smem[h_base + c] = smem[d_base + c];
            }
        } else {
            var sh_acc: f32 = 0.0;
            var k: u32 = 0;
            while (k <= two_s) : (k += 1) {
                sh_acc += smem[d_base + k];
            }
            smem[h_base] = sh_acc;
            var c: u32 = 1;
            while (c < lim) : (c += 1) {
                sh_acc += smem[d_base + c + two_s] - smem[d_base + c - 1];
                smem[h_base + c] = sh_acc;
            }
        }
    }
    intr.workgroupBarrier();

    const x: u32 = spirv.workgroup_id[0] * sh.split_blk_x + lx;
    if (x >= pc.w) return;
    const r0: u32 = ly * sh.split_vrt;
    const y0: u32 = spirv.workgroup_id[1] * (sh.split_vrt * sh.split_blk_y) + r0;
    if (y0 >= pc.h) return;

    const u4_layer: u32 = pc.stride * pc.h;
    const u4a = bda.Ptr(f32){ .addr = pc.u4a_addr };

    var sum: f32 = 0.0;
    if (nlm_s > 0) {
        var k: u32 = 0;
        while (k <= two_s) : (k += 1) {
            sum += smem[hsum_off + (r0 + k) * hsum_w + lx];
        }
    }
    var r: u32 = 0;
    while (r < sh.split_vrt) : (r += 1) {
        const y: u32 = y0 + r;
        if (y >= pc.h) return;
        if (nlm_s == 0) {
            sum = smem[hsum_off + (r0 + r) * hsum_w + lx];
        } else if (r > 0) {
            sum += smem[hsum_off + (r0 + r + two_s) * hsum_w + lx] - smem[hsum_off + (r0 + r - 1) * hsum_w + lx];
        }
        const wval = common.weightFromSum(sum, pc.h2_inv_norm, wmode);
        u4a.store(slot * u4_layer + y * pc.stride + x, wval);
    }
}

pub export fn nlm_acc() callconv(.{ .spirv_kernel = .{ .x = sh.split_blk_x, .y = sh.split_blk_y, .z = 1 } }) void {
    const nlm_d = spirv.specConst(u32, 1, sh.SpecId.nlm_d);
    const nlm_chans = spirv.specConst(u32, 1, sh.SpecId.nlm_chans);

    const x: u32 = spirv.global_invocation_id[0];
    const y: u32 = spirv.global_invocation_id[1];
    if (x >= pc.w or y >= pc.h) return;

    const g: u32 = y * pc.stride + x;
    const x_i: i32 = @bitCast(x);
    const y_i: i32 = @bitCast(y);
    const w_i: i32 = @bitCast(pc.w);
    const h_i: i32 = @bitCast(pc.h);
    const pad_i: i32 = @bitCast(pc.pad);
    const d_i: i32 = @bitCast(nlm_d);
    const cx: i32 = x_i + pad_i;
    const cy: i32 = y_i + pad_i;

    const u1p = bda.Ptr(f32){ .addr = pc.u1_addr };
    const u2p = bda.Ptr(f32){ .addr = pc.u2_addr };
    const u4a = bda.Ptr(f32){ .addr = pc.u4a_addr };
    const u5p = bda.Ptr(f32){ .addr = pc.u5_addr };
    const aq = bda.Ptr(i32){ .addr = pc.q_addr };

    const u4_layer: u32 = pc.stride * pc.h;
    const first: bool = pc.p2 != 0;
    const u2_stride: u32 = nlm_chans + 1;

    var u5v: f32 = if (first) @as(f32, 0x1p-23) else u5p.load(g);
    var acc0: f32 = if (first) 0.0 else u2p.load(g * u2_stride + 0);
    var acc1: f32 = if (first) 0.0 else if (nlm_chans >= 2) u2p.load(g * u2_stride + 1) else 0.0;
    var acc2: f32 = if (first) 0.0 else if (nlm_chans >= 3) u2p.load(g * u2_stride + 2) else 0.0;
    var accw: f32 = if (first) 0.0 else u2p.load(g * u2_stride + nlm_chans);

    const q_base: u32 = pc.p0;
    const nb: u32 = pc.p1;
    var b: u32 = 0;
    while (b < nb) : (b += 1) {
        const r: u32 = (q_base + b) * 8;
        const qx: i32 = aq.load(r + 0);
        const qy: i32 = aq.load(r + 1);
        const qz: i32 = aq.load(r + 2);
        const sc: u32 = @bitCast(aq.load(r + 3));
        const sm: u32 = @bitCast(aq.load(r + 4));
        // Importance weight of a pruned-ring candidate; `u5v` keeps the raw per-candidate max (see fused).
        const imp: f32 = @bitCast(aq.load(r + 5));

        const w_c0 = u4a.load(sc * u4_layer + g);
        const xm: i32 = x_i - qx;
        const ym: i32 = y_i - qy;
        const w_mq0: f32 = if (xm < 0 or xm >= w_i or ym < 0 or ym >= h_i)
            0.0
        else
            u4a.load(sm * u4_layer + @as(u32, @bitCast(ym)) * pc.stride + @as(u32, @bitCast(xm)));

        u5v = @max(w_c0, @max(w_mq0, u5v));
        const w_c = w_c0 * imp;
        const w_mq = w_mq0 * imp;

        const pq: u32 = @as(u32, @bitCast(d_i + qz)) * pc.u1_layer +
            @as(u32, @bitCast(cy + qy)) * pc.pstride + @as(u32, @bitCast(cx + qx));
        const mq: u32 = @as(u32, @bitCast(d_i - qz)) * pc.u1_layer +
            @as(u32, @bitCast(cy - qy)) * pc.pstride + @as(u32, @bitCast(cx - qx));

        acc0 += (w_c * u1p.load(pq)) + (w_mq * u1p.load(mq));
        if (nlm_chans >= 2) {
            acc1 += (w_c * u1p.load(pc.u1_plane + pq)) + (w_mq * u1p.load(pc.u1_plane + mq));
        }
        if (nlm_chans >= 3) {
            acc2 += (w_c * u1p.load(2 * pc.u1_plane + pq)) + (w_mq * u1p.load(2 * pc.u1_plane + mq));
        }
        accw += (w_c + w_mq);
    }

    u2p.store(g * u2_stride + 0, acc0);
    if (nlm_chans >= 2) u2p.store(g * u2_stride + 1, acc1);
    if (nlm_chans >= 3) u2p.store(g * u2_stride + 2, acc2);
    u2p.store(g * u2_stride + nlm_chans, accw);
    u5p.store(g, u5v);
}

pub export fn nlm_finish() callconv(.{ .spirv_kernel = .{ .x = sh.split_blk_x, .y = sh.split_blk_y, .z = 1 } }) void {
    const nlm_d = spirv.specConst(u32, 1, sh.SpecId.nlm_d);
    const nlm_chans = spirv.specConst(u32, 1, sh.SpecId.nlm_chans);

    const x: u32 = spirv.global_invocation_id[0];
    const y: u32 = spirv.global_invocation_id[1];
    if (x >= pc.w or y >= pc.h) return;

    const g: u32 = y * pc.stride + x;
    const og: u32 = y * pc.out_stride + x;
    const u1p = bda.Ptr(f32){ .addr = pc.u1_addr };
    const u2p = bda.Ptr(f32){ .addr = pc.u2_addr };
    const u5p = bda.Ptr(f32){ .addr = pc.u5_addr };

    const m: f32 = pc.wref * u5p.load(g);
    const uc: u32 = nlm_d * pc.u1_layer + (y + pc.pad) * pc.pstride + (x + pc.pad);
    const u2_stride: u32 = nlm_chans + 1;
    const accw: f32 = u2p.load(g * u2_stride + nlm_chans);
    const den: f32 = m + accw;
    const fmt_u: u32 = pc.p0;

    const v0 = intr.fma(u1p.load(uc), m, u2p.load(g * u2_stride + 0)) / den;
    common.storeDynamic(fmt_u, pc.out0_addr, og, v0);
    if (nlm_chans >= 2) {
        const v1 = intr.fma(u1p.load(pc.u1_plane + uc), m, u2p.load(g * u2_stride + 1)) / den;
        common.storeDynamic(fmt_u, pc.out1_addr, og, v1);
    }
    if (nlm_chans >= 3) {
        const v2 = intr.fma(u1p.load(2 * pc.u1_plane + uc), m, u2p.load(g * u2_stride + 2)) / den;
        common.storeDynamic(fmt_u, pc.out2_addr, og, v2);
    }
}
