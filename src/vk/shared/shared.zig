const gpu = @import("gpu");

pub const dispatch = @import("dispatch.zig");
pub const gaussblur = @import("gaussblur.zig");
pub const deband = @import("deband.zig");
pub const bilateral = @import("bilateral.zig");
pub const fgrain = @import("fgrain.zig");
pub const resample = @import("resample.zig");
pub const nnedi3 = @import("nnedi3.zig");
pub const eedi3 = @import("eedi3.zig");
pub const nlmeans = @import("nlmeans.zig");
pub const dfttest = @import("dfttest.zig");
pub const bm3d = @import("bm3d.zig");
pub const ssimulacra2 = @import("ssimulacra2.zig");

pub fn entryName(comptime prefix: []const u8, comptime kind: anytype, comptime fmt: gpu.io.SampleFormat) [:0]const u8 {
    return prefix ++ "_" ++ @tagName(kind) ++ "_" ++ @tagName(fmt);
}

pub fn entryNameRuntime(comptime prefix: []const u8, kind: anytype, fmt: gpu.io.SampleFormat) [:0]const u8 {
    return switch (kind) {
        inline else => |k| switch (fmt) {
            inline else => |f| entryName(prefix, k, f),
        },
    };
}
