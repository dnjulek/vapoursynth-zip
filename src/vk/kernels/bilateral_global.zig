const std = @import("std");
const sh = @import("shared").bilateral;
const impl = @import("bilateral_impl.zig");

pub const panic = std.debug.no_panic;

comptime {
    for (std.meta.tags(sh.SampleFormat)) |fmt| {
        @export(&impl.GlobalKernel(fmt).entry, .{ .name = sh.entryName(.global, fmt) });
    }
}
