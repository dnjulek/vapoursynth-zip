//! EEDI3 non-hp wide-GPU latency `interp` SPIR-V tier module for `mdis <= 20`
//! (`LWS=128, BX=96, RUN=16`, ~19.0 KiB smem, 126/128 active threads during cost).

const std = @import("std");
const sh = @import("shared").eedi3;

pub const panic = std.debug.no_panic;

const tier = sh.tier_nh_m20_wide;
extern var smem_pc: [2 * tier.pcSlots()]f32 addrspace(.shared);
extern var smem_cst: [tier.cstFloats()]u32 addrspace(.shared);
extern var smem_r: [tier.cacheCols()]@Vector(4, f32) addrspace(.shared);
const Impl = @import("eedi3_impl.zig").MakeTier(tier, &smem_pc, &smem_cst, &smem_r);

const cc: std.lang.CallingConvention = .{ .spirv_kernel = .{ .x = tier.lws, .y = 1, .z = 1 } };

pub export fn interp_n0() callconv(cc) void {
    Impl.runInterp(0, false);
}

pub export fn interp_n1() callconv(cc) void {
    Impl.runInterp(1, false);
}

pub export fn interp_n2() callconv(cc) void {
    Impl.runInterp(2, false);
}

pub export fn interp_n3() callconv(cc) void {
    Impl.runInterp(3, false);
}

pub export fn interp_m_n0() callconv(cc) void {
    Impl.runInterp(0, true);
}

pub export fn interp_m_n1() callconv(cc) void {
    Impl.runInterp(1, true);
}

pub export fn interp_m_n2() callconv(cc) void {
    Impl.runInterp(2, true);
}

pub export fn interp_m_n3() callconv(cc) void {
    Impl.runInterp(3, true);
}
