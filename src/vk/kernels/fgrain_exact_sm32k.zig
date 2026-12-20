//! FGrain bit-exact tile kernel — 32 KiB variant (`n_eff <= 384`, 31,744 B <= 32 KiB -> 2 blocks/SM).

const std = @import("std");
const exact = @import("fgrain_exact_common.zig");
const sh = @import("shared").fgrain;

pub const panic = std.debug.no_panic;

const pc = @extern(*addrspace(.push_constant) const sh.PushExact, .{ .name = "pc" });

extern var s_bits: [sh.exact_sm32k_words * sh.exact_npx]u32 addrspace(.shared);
extern var s_qx: [sh.exact_warps * sh.exact_q]f32 addrspace(.shared);
extern var s_qy: [sh.exact_warps * sh.exact_q]f32 addrspace(.shared);
extern var s_qixy: [sh.exact_warps * sh.exact_q]u32 addrspace(.shared);
extern var s_h: [sh.exact_warps * sh.exact_hq]u32 addrspace(.shared);
extern var s_xy: [sh.exact_sm32k_chunk]@Vector(2, f32) addrspace(.shared);

comptime {
    @export(&exact.ExactKernel(0, &s_bits, &s_qx, &s_qy, &s_qixy, &s_h, &s_xy, pc).entry, .{ .name = "fgrain_exact" });
    @export(&exact.ExactKernel(1, &s_bits, &s_qx, &s_qy, &s_qixy, &s_h, &s_xy, pc).entry, .{ .name = "fgrain_exact_big" });
}
