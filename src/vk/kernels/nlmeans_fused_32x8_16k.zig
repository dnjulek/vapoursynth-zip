//! NLMeans fused SPIR-V tier module: `32x8` (`FVRT=4`), 16 KiB shared memory.

const std = @import("std");
const sh = @import("shared").nlmeans;

pub const panic = std.debug.no_panic;

extern var smem: [sh.tier_32x8_16k.smem_floats]f32 addrspace(.shared);
const Impl = @import("nlmeans_fused_impl.zig").MakeTier(sh.tier_32x8_16k, &smem);

comptime {
    @export(&Impl.entry, .{ .name = "nlm_fused" });
}
