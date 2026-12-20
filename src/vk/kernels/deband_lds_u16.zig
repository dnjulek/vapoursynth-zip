//! Deband `u16`/`f16` shared-memory tile kernels (`8,192 B` LDS, `64x64` power-of-two tile).

const std = @import("std");
const sh = @import("shared").deband;
const impl = @import("deband_lds_impl.zig");

pub const panic = std.debug.no_panic;

extern var tile: [sh.lds_floats]u16 addrspace(.shared);

const K = impl.MakeLds(u16, &tile);

comptime {
    for ([_]sh.SampleFormat{ .u16, .f16 }) |fmt| {
        @export(&K.PlaneKernel(fmt).entry, .{ .name = sh.entryNameLds(.plane, fmt) });
        @export(&K.FusedKernel(fmt).entry, .{ .name = sh.entryNameLds(.fused, fmt) });
    }
}
