//! DFTTest fused SPIR-V compute module for temporal radius 3 (`tbsize=7`).

const std = @import("std");
const sh = @import("shared").dfttest;
const impl = @import("dfttest_fused_impl.zig");

pub const panic = std.debug.no_panic;

const cfg = sh.radiusConfig(3);
extern var smem: [cfg.smem_v2]@Vector(2, f32) addrspace(.shared);

pub export fn fused() callconv(.{ .spirv_kernel = .{ .x = cfg.wg_size, .y = 1, .z = 1 } }) void {
    impl.run(3, &smem);
}
