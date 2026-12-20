const std = @import("std");
const sh = @import("shared").fgrain;
const common = @import("fgrain_common.zig");

pub const panic = std.debug.no_panic;

const pc = @extern(*addrspace(.push_constant) const sh.PushBinsH, .{ .name = "pc" });
extern var s_cov: [sh.fast_sm24k_floats]f32 addrspace(.shared);
extern var s_cdf: [256]@Vector(4, u32) addrspace(.shared);
extern var s_lam: [256]f32 addrspace(.shared);

comptime {
    @export(&common.BinsHKernel(0, &s_cov, &s_cdf, &s_lam, pc).entry, .{ .name = "fgrain_bins_h_m0" });
    @export(&common.BinsHKernel(3, &s_cov, &s_cdf, &s_lam, pc).entry, .{ .name = "fgrain_bins_h_m3" });
    @export(&common.BinsHKernel(4, &s_cov, &s_cdf, &s_lam, pc).entry, .{ .name = "fgrain_bins_h_m4" });
    @export(&common.BinsHKernel(5, &s_cov, &s_cdf, &s_lam, pc).entry, .{ .name = "fgrain_bins_h_m5" });
    @export(&common.BinsHKernel(6, &s_cov, &s_cdf, &s_lam, pc).entry, .{ .name = "fgrain_bins_h_m6" });
}
