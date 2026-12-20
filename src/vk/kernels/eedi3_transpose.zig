//! Shared-tile transpose SPIR-V compute kernels for `EEDI3H` (Vulkan).
//!
//! Kept in its own tiny SPIR-V module (`1,088 B` LDS) so `transpose_{b1,b2,b4}` keeps
//! maximum workgroup occupancy and does not inflate `eedi3_aux.zig` past AMD's 32 KiB
//! per-module Workgroup shared-memory limit (`VUID-RuntimeSpirv-Workgroup-06530`).

const std = @import("std");
const spirv = std.spirv;
const gpu = @import("gpu");
const bda = gpu.bda;
const intr = gpu.intr;
const sh = @import("shared").eedi3;

pub const panic = std.debug.no_panic;

const pc = @extern(*addrspace(.push_constant) const sh.AuxPush, .{
    .name = "pc",
});

extern var smem_tile: [16][17]u32 addrspace(.shared);

inline fn transposeImpl(comptime T: type) void {
    const lx: u32 = spirv.local_invocation_id[0];
    const ly: u32 = spirv.local_invocation_id[1];
    const c0: u32 = spirv.workgroup_id[0] * 16;
    const r0: u32 = spirv.workgroup_id[1] * 16;
    const in_w: u32 = pc.p0;
    const in_h: u32 = pc.p1;
    const in_stride: u32 = pc.p2;
    const out_stride: u32 = pc.p3;

    const c: u32 = c0 + lx;
    const r: u32 = r0 + ly;
    if (c < in_w and r < in_h) {
        const src = bda.Ptr(T){ .addr = pc.addr1 };
        smem_tile[ly][lx] = src.load(r * in_stride + c);
    }
    intr.workgroupBarrier();

    const oc: u32 = c0 + ly;
    const orr: u32 = r0 + lx;
    if (oc < in_w and orr < in_h) {
        const dst = bda.Ptr(T){ .addr = pc.addr0 };
        dst.store(oc * out_stride + orr, @truncate(smem_tile[lx][ly]));
    }
}

pub export fn transpose_b1() callconv(.{ .spirv_kernel = .{ .x = 16, .y = 16, .z = 1 } }) void {
    transposeImpl(u8);
}

pub export fn transpose_b2() callconv(.{ .spirv_kernel = .{ .x = 16, .y = 16, .z = 1 } }) void {
    transposeImpl(u16);
}

pub export fn transpose_b4() callconv(.{ .spirv_kernel = .{ .x = 16, .y = 16, .z = 1 } }) void {
    transposeImpl(u32);
}
