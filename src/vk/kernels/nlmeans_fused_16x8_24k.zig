//! NLMeans fused SPIR-V tier module: `16x8` (`FVRT=2`), 24 KiB shared memory.

const std = @import("std");
const sh = @import("shared").nlmeans;

pub const panic = std.debug.no_panic;

extern var smem: [sh.tier_16x8_24k.smem_floats]f32 addrspace(.shared);
const Impl = @import("nlmeans_fused_impl.zig").MakeTier(sh.tier_16x8_24k, &smem);

comptime {
    @export(&Impl.entry, .{ .name = "nlm_fused" });
}
