//! Shared-memory 9x9 blur + SSIM/Edge reduction, multi-scale step, and final Dekker reduction
//! SPIR-V kernels for `vszip.SSIMULACRA2`.
//!
//! All 3 entry points share a single 23,296-byte `smem` declaration (`VUID-RuntimeSpirv-Workgroup-06530`):
//! - `ssimu2_blur_xyb`: `32x32` fused 2-phase 9x9 blur + SSIM/Edge + subgroup/WG reduce from XYB planes.
//! - `ssimu2_scale_step`: reads linear RGB at scale `s`, emits 2x2 downscaled linear RGB for scale `s+1`,
//!   and runs fused XYB + 9x9 blur + SSIM/Edge + WG reduce in parallel across `z = 0..2`.
//! - `ssimu2_final_reduce`: 108 workgroups (one per slot) x 128 threads performing deterministic
//!   Dekker two-float accumulation + fixed-order shared-memory tree reduction into an 864-byte readback.

const std = @import("std");
const spirv = std.spirv;
const gpu = @import("gpu");
const bda = gpu.bda;
const intr = gpu.intr;
const sh = @import("shared").ssimulacra2;
const cmn = @import("ssimulacra2_common.zig");

pub const panic = std.debug.no_panic;

extern var smem: [sh.smem_floats]f32 addrspace(.shared);

const pc_blur = @extern(*addrspace(.push_constant) const sh.BlurXybPush, .{
    .name = "pc_blur",
});

const pc_scale = @extern(*addrspace(.push_constant) const sh.ScaleStepPush, .{
    .name = "pc_scale",
});

const pc_reduce = @extern(*addrspace(.push_constant) const sh.FinalReducePush, .{
    .name = "pc_reduce",
});

fn blurXybEntry() callconv(.{ .spirv_kernel = .{ .x = sh.blk_x, .y = sh.blk_y, .z = 1 } }) void {
    const lx = spirv.local_invocation_id[0];
    const ly = spirv.local_invocation_id[1];
    const tid = ly * sh.blk_x + lx;
    const gx0 = spirv.workgroup_id[0] * sh.tile_w;
    const gy0 = spirv.workgroup_id[1] * sh.tile_h;
    const wg_idx = spirv.workgroup_id[1] * pc_blur.wg_x + spirv.workgroup_id[0];

    const w = pc_blur.w;
    const h = pc_blur.h;
    const stride = pc_blur.stride;
    const wi: i32 = @bitCast(w);
    const hi: i32 = @bitCast(h);
    const gx0i: i32 = @bitCast(gx0);
    const gy0i: i32 = @bitCast(gy0);
    const radi: i32 = @intCast(sh.blur_rad);
    const hw = sh.halo_w;
    const halo_n = sh.halo_h * sh.halo_w; // 1600

    const ptr_a = bda.Ptr(f32){ .addr = pc_blur.src_a };
    const ptr_b = bda.Ptr(f32){ .addr = pc_blur.src_b };

    // Cooperative 40x40 tile load with exact zero padding outside [0, w) x [0, h).
    // 7 iterations * 256 threads covers 1600 halo elements (last iteration guarded).
    inline for (0..7) |j| {
        const idx = tid + @as(u32, j) * 256;
        if (idx < halo_n) {
            const hy = idx / hw;
            const hx = idx - hy * hw;
            const sy = gy0i - radi + @as(i32, @bitCast(hy));
            const sx = gx0i - radi + @as(i32, @bitCast(hx));
            var va: f32 = 0.0;
            var vb: f32 = 0.0;
            if (sx >= 0 and sx < wi and sy >= 0 and sy < hi) {
                const off = @as(u32, @bitCast(sy)) * stride + @as(u32, @bitCast(sx));
                va = ptr_a.load(off);
                vb = ptr_b.load(off);
            }
            smem[sh.smem_a_off + idx] = va;
            smem[sh.smem_b_off + idx] = vb;
        }
    }

    intr.workgroupBarrier();

    cmn.blurReduceFromSmem(
        &smem,
        lx,
        ly,
        gx0,
        gy0,
        w,
        h,
        (pc_blur.mode_bits & 1) != 0,
        (pc_blur.mode_bits & 2) != 0,
        pc_blur.partials,
        wg_idx,
    );
}

fn scaleStepEntry() callconv(.{ .spirv_kernel = .{ .x = sh.blk_x, .y = sh.blk_y, .z = 1 } }) void {
    @setEvalBranchQuota(50_000);
    const lx = spirv.local_invocation_id[0];
    const ly = spirv.local_invocation_id[1];
    const tid = ly * sh.blk_x + lx;
    const gx0 = spirv.workgroup_id[0] * sh.tile_w;
    const gy0 = spirv.workgroup_id[1] * sh.tile_h;
    const p = spirv.workgroup_id[2];
    const wg_idx = spirv.workgroup_id[1] * pc_scale.wg_x + spirv.workgroup_id[0];

    const w = pc_scale.w;
    const h = pc_scale.h;
    const in_stride = pc_scale.in_stride;
    const in_pe = pc_scale.in_plane_elems;
    const ptr1 = bda.Ptr(f32){ .addr = pc_scale.in_lin1 };
    const ptr2 = bda.Ptr(f32){ .addr = pc_scale.in_lin2 };

    // Optional 2x2 box downscale of linear RGB -> scale s+1 (only z==0 emits it).
    if (p == 0 and (pc_scale.active_flags & (1 << 6)) != 0) {
        const out_w = (w + 1) >> 1;
        const out_h = (h + 1) >> 1;
        const ox = (gx0 >> 1) + (tid & 15);
        const oy = (gy0 >> 1) + (tid >> 4);
        if (ox < out_w and oy < out_h) {
            const x0 = ox * 2;
            const y0 = oy * 2;
            const x1 = if (x0 + 1 < w) x0 + 1 else x0;
            const y1 = if (y0 + 1 < h) y0 + 1 else y0;
            const r0 = y0 * in_stride;
            const r1 = y1 * in_stride;
            const ds_idx = oy * pc_scale.ds_stride + ox;
            const ds_pe = pc_scale.ds_plane_elems;
            const d1 = bda.Ptr(f32){ .addr = pc_scale.out_ds1 };
            const d2 = bda.Ptr(f32){ .addr = pc_scale.out_ds2 };
            inline for (0..3) |c| {
                const base = @as(u32, c) * in_pe;
                const a00 = ptr1.load(base + r0 + x0);
                const a10 = ptr1.load(base + r0 + x1);
                const a01 = ptr1.load(base + r1 + x0);
                const a11 = ptr1.load(base + r1 + x1);
                d1.store(@as(u32, c) * ds_pe + ds_idx, (((a00 + a10) + a01) + a11) * 0.25);

                const b00 = ptr2.load(base + r0 + x0);
                const b10 = ptr2.load(base + r0 + x1);
                const b01 = ptr2.load(base + r1 + x0);
                const b11 = ptr2.load(base + r1 + x1);
                d2.store(@as(u32, c) * ds_pe + ds_idx, (((b00 + b10) + b01) + b11) * 0.25);
            }
        }
    }

    const wi: i32 = @bitCast(w);
    const hi: i32 = @bitCast(h);
    const gx0i: i32 = @bitCast(gx0);
    const gy0i: i32 = @bitCast(gy0);
    const radi: i32 = @intCast(sh.blur_rad);
    const hw = sh.halo_w;
    const halo_n = sh.halo_h * sh.halo_w; // 1600

    const bits = (pc_scale.active_flags >> @as(u5, @intCast(2 * p))) & 3;
    if (bits != 0) {
        var j: u32 = 0;
        while (j < 7) : (j += 1) {
            const idx = tid + j * 256;
            if (idx < halo_n) {
                const hy = idx / hw;
                const hx = idx - hy * hw;
                const sy = gy0i - radi + @as(i32, @bitCast(hy));
                const sx = gx0i - radi + @as(i32, @bitCast(hx));
                var va: f32 = 0.0;
                var vb: f32 = 0.0;
                if (sx >= 0 and sx < wi and sy >= 0 and sy < hi) {
                    const off = @as(u32, @bitCast(sy)) * in_stride + @as(u32, @bitCast(sx));
                    const r1 = ptr1.load(off);
                    const g1 = ptr1.load(in_pe + off);
                    const b1 = ptr1.load(2 * in_pe + off);
                    va = cmn.linRgbToXybPlaneRuntime(p, r1, g1, b1);

                    const r2 = ptr2.load(off);
                    const g2 = ptr2.load(in_pe + off);
                    const b2 = ptr2.load(2 * in_pe + off);
                    vb = cmn.linRgbToXybPlaneRuntime(p, r2, g2, b2);
                }
                smem[sh.smem_a_off + idx] = va;
                smem[sh.smem_b_off + idx] = vb;
            }
        }

        intr.workgroupBarrier();

        const slot_off = if (p == 0) pc_scale.slot_off[0] else if (p == 1) pc_scale.slot_off[1] else pc_scale.slot_off[2];
        const slot_bytes: u32 = slot_off * @as(u32, @sizeOf(f32));
        cmn.blurReduceFromSmem(
            &smem,
            lx,
            ly,
            gx0,
            gy0,
            w,
            h,
            (bits & 1) != 0,
            (bits & 2) != 0,
            pc_scale.partials + slot_bytes,
            wg_idx,
        );
    }
}

inline fn twoSumAcc(hi: *f32, lo: *f32, v: f32) void {
    const sum = hi.* + v;
    const bb = sum - hi.*;
    const err = (hi.* - (sum - bb)) + (v - bb);
    const lo1 = lo.* + err;
    const t = sum + lo1;
    lo.* = lo1 - (t - sum);
    hi.* = t;
}

fn finalReduceEntry() callconv(.{ .spirv_kernel = .{ .x = sh.reduce_blk_x, .y = 1, .z = 1 } }) void {
    const tid = spirv.local_invocation_id[0];
    const slot = spirv.workgroup_id[0];

    const s = slot / 18;
    const rem = slot - s * 18;
    const p = rem / 6;
    const m = rem - p * 6;

    const n_wgs = pc_reduce.wgs_per_scale[s];
    const base_off = pc_reduce.slot_off[s * 3 + p];
    const dst = bda.Ptr(f32){ .addr = pc_reduce.readback };

    if (base_off == sh.skip_slot or n_wgs == 0) {
        if (tid == 0) {
            dst.store(slot * 2, 0.0);
            dst.store(slot * 2 + 1, 0.0);
        }
    } else {
        const src = bda.Ptr(f32){ .addr = pc_reduce.partials };
        var hi: f32 = 0.0;
        var lo: f32 = 0.0;

        var i: u32 = tid;
        while (i < n_wgs) : (i += sh.reduce_blk_x) {
            twoSumAcc(&hi, &lo, src.load(base_off + i * 6 + m));
        }

        smem[tid] = hi;
        smem[sh.reduce_blk_x + tid] = lo;

        inline for ([_]u32{ 64, 32, 16, 8, 4, 2, 1 }) |stride| {
            intr.workgroupBarrier();
            if (tid < stride) {
                var h = smem[tid];
                var l = smem[sh.reduce_blk_x + tid];
                twoSumAcc(&h, &l, smem[tid + stride]);
                twoSumAcc(&h, &l, smem[sh.reduce_blk_x + tid + stride]);
                smem[tid] = h;
                smem[sh.reduce_blk_x + tid] = l;
            }
        }

        if (tid == 0) {
            dst.store(slot * 2, smem[0]);
            dst.store(slot * 2 + 1, smem[sh.reduce_blk_x]);
        }
    }
}

comptime {
    @export(&blurXybEntry, .{ .name = sh.entry_blur_xyb });
    @export(&scaleStepEntry, .{ .name = sh.entry_scale_step });
    @export(&finalReduceEntry, .{ .name = sh.entry_final_reduce });
}
