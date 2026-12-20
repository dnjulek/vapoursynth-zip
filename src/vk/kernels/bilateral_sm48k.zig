const std = @import("std");
const sh = @import("shared").bilateral;
const impl = @import("bilateral_impl.zig");

pub const panic = std.debug.no_panic;
extern var smem: [12288]f32 addrspace(.shared);

comptime {
    for (std.meta.tags(sh.SampleFormat)) |fmt| {
        @export(&impl.SmKernel(fmt, &smem).entry, .{ .name = sh.entryName(.sm48k, fmt) });
    }
}
