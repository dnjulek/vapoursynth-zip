//! Deband `f32` shared-memory tile kernels (`16,384 B` LDS, `64x64` power-of-two tile).

const std = @import("std");
const sh = @import("shared").deband;
const impl = @import("deband_lds_impl.zig");

pub const panic = std.debug.no_panic;

extern var tile: [sh.lds_floats]f32 addrspace(.shared);

const K = impl.MakeLds(f32, &tile);

comptime {
    @export(&K.PlaneKernel(.f32).entry, .{ .name = sh.entryNameLds(.plane, .f32) });
    @export(&K.FusedKernel(.f32).entry, .{ .name = sh.entryNameLds(.fused, .f32) });
}
