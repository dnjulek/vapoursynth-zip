//! Auxiliary SPIR-V compute kernels for `BM3D` / `BM3Dv2` / `VAggregate` (Vulkan):
//! - `aggregate` (`32x8`): spatial-only (`radius == 0`) `i32` fixed-point `wdst / weight` division.
//! - `res_i2f` (`256`): in-place `i32` fixed-point -> `f32` conversion (`* fp_inv_scale`) for stacked `radius > 0`.
//! - `vaggregate` (`32x8`): native GPU temporal aggregation across `2*r + 1` stacked `f32` GPU frames.
//! - `vaggregate_i32` (`32x8`): direct `i32` fixed-point temporal aggregation for `BM3Dv2` (skips `res_i2f`).

const std = @import("std");
const spirv = std.spirv;
const gpu = @import("gpu");
const bda = gpu.bda;
const sh = @import("shared").bm3d;

pub const panic = std.debug.no_panic;

const pc = @extern(*addrspace(.push_constant) const sh.AuxPush, .{
    .name = "pc",
});

inline fn storeVec4OrTail(dst_addr: u64, dst_stride: u32, width: u32, x: u32, y: u32, out_v: @Vector(4, f32)) void {
    const dst_idx: u32 = y * dst_stride + x;
    if (x + 3 < width and ((dst_stride & 3) == 0) and ((dst_addr & 15) == 0)) {
        const dp4 = bda.Ptr(@Vector(4, f32)){ .addr = dst_addr };
        dp4.store(dst_idx >> 2, out_v);
    } else {
        const dst = bda.Ptr(f32){ .addr = dst_addr };
        dst.store(dst_idx, out_v[0]);
        if (x + 1 < width) dst.store(dst_idx + 1, out_v[1]);
        if (x + 2 < width) dst.store(dst_idx + 2, out_v[2]);
        if (x + 3 < width) dst.store(dst_idx + 3, out_v[3]);
    }
}

pub export fn aggregate() callconv(.{ .spirv_kernel = .{ .x = 32, .y = 8, .z = 1 } }) void {
    const gx: u32 = spirv.global_invocation_id[0];
    const y: u32 = spirv.global_invocation_id[1];
    const x: u32 = gx << 2;
    if (x >= pc.width or y >= pc.height) return;

    // `src_stride` is a multiple of 16 and `src_addr` is 256B aligned -> 4 pixels = aligned LDG.128.
    const src_idx: u32 = y * pc.src_stride + x;
    const plane_elems: u32 = pc.height * pc.src_stride;
    const vp = bda.Ptr(@Vector(4, i32)){ .addr = pc.src_addr };
    const wdst_v: @Vector(4, f32) = @floatFromInt(vp.load(src_idx >> 2));
    const wgt_v: @Vector(4, f32) = @floatFromInt(vp.load((plane_elems + src_idx) >> 2));
    storeVec4OrTail(pc.dst_addr, pc.dst_stride, pc.width, x, y, wdst_v / wgt_v);
}

pub export fn res_i2f() callconv(.{ .spirv_kernel = .{ .x = 256, .y = 1, .z = 1 } }) void {
    const group: u32 = spirv.workgroup_id[0] * spirv.num_workgroups[1] + spirv.workgroup_id[1];
    const i: u32 = group * 256 + spirv.local_invocation_id[0];
    if (i >= pc.count_or_tw) return;

    const p_i32 = bda.Ptr(i32){ .addr = pc.dst_addr };
    const p_f32 = bda.Ptr(f32){ .addr = pc.dst_addr };
    const v: i32 = p_i32.load(i);
    p_f32.store(i, @as(f32, @floatFromInt(v)) * pc.fp_inv_scale);
}

inline fn vaggregateImpl(comptime raw_i32: bool) void {
    const x: u32 = spirv.global_invocation_id[0];
    const y: u32 = spirv.global_invocation_id[1];
    if (x >= pc.width or y >= pc.height) return;

    const tw: u32 = pc.count_or_tw;
    const h: u32 = pc.height;
    const tbl_u64 = bda.Ptr(u64){ .addr = pc.src_addr };
    const tbl_u32 = bda.Ptr(u32){ .addr = pc.src_addr };

    var sum_v: f32 = 0.0;
    var sum_w: f32 = 0.0;
    // Ascending temporal sum order (float add is not associative; matches CPU VAggregate).
    var t: u32 = 0;
    while (t < tw) : (t += 1) {
        const s_addr: u64 = tbl_u64.load(t * 2);
        const s_stride: u32 = tbl_u32.load(t * 4 + 2);
        const z: u32 = tbl_u32.load(t * 4 + 3);
        const base: u32 = (z * 2 * h + y) * s_stride + x;
        if (raw_i32) {
            const s_ptr = bda.Ptr(i32){ .addr = s_addr };
            sum_v += @floatFromInt(s_ptr.load(base));
            sum_w += @floatFromInt(s_ptr.load(base + h * s_stride));
        } else {
            const s_ptr = bda.Ptr(f32){ .addr = s_addr };
            sum_v += s_ptr.load(base);
            sum_w += s_ptr.load(base + h * s_stride);
        }
    }

    const dst = bda.Ptr(f32){ .addr = pc.dst_addr };
    dst.store(y * pc.dst_stride + x, sum_v / sum_w);
}

pub export fn vaggregate() callconv(.{ .spirv_kernel = .{ .x = 32, .y = 8, .z = 1 } }) void {
    vaggregateImpl(false);
}

pub export fn vaggregate_i32() callconv(.{ .spirv_kernel = .{ .x = 32, .y = 8, .z = 1 } }) void {
    vaggregateImpl(true);
}

/// Vectorized 4-pixel planar `i32` temporal aggregation (`LDG.128` / `STG.128`) for fused `BM3Dv2`:
/// preserves exact ascending temporal float sum order (bit-identical to CPU `VAggregate`).
pub export fn vaggregate_i32_vec4() callconv(.{ .spirv_kernel = .{ .x = 32, .y = 8, .z = 1 } }) void {
    const gx: u32 = spirv.global_invocation_id[0];
    const y: u32 = spirv.global_invocation_id[1];
    const x: u32 = gx << 2;
    if (x >= pc.width or y >= pc.height) return;

    const tw: u32 = pc.count_or_tw;
    const h: u32 = pc.height;
    const tbl_u64 = bda.Ptr(u64){ .addr = pc.src_addr };
    const tbl_u32 = bda.Ptr(u32){ .addr = pc.src_addr };

    var sum_v: @Vector(4, f32) = @splat(0.0);
    var sum_w: @Vector(4, f32) = @splat(0.0);
    var t: u32 = 0;
    while (t < tw) : (t += 1) {
        const s_addr: u64 = tbl_u64.load(t * 2);
        const s_stride: u32 = tbl_u32.load(t * 4 + 2);
        const z: u32 = tbl_u32.load(t * 4 + 3);
        const base: u32 = (z * 2 * h + y) * s_stride + x;
        const vp = bda.Ptr(@Vector(4, i32)){ .addr = s_addr };
        const wdst_v: @Vector(4, f32) = @floatFromInt(vp.load(base >> 2));
        const wgt_v: @Vector(4, f32) = @floatFromInt(vp.load((base + h * s_stride) >> 2));
        sum_v += wdst_v;
        sum_w += wgt_v;
    }

    storeVec4OrTail(pc.dst_addr, pc.dst_stride, pc.width, x, y, sum_v / sum_w);
}
