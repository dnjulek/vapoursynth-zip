//! Sample format abstraction (`u8`, `u16`, `f16`, `f32`) for Zig SPIR-V compute kernels.
//!
//! Guards against Zig 0.17's SPIR-V `OpSConvert` miscompilation when widening unsigned -> signed:
//! always widen unsigned-to-unsigned (`u8/u16 -> u32`) before `@bitCast` to `i32`.

const bda = @import("bda.zig");
const intr = @import("intrinsics.zig");

pub const SampleFormat = enum(u8) {
    u8 = 0,
    u16 = 1,
    f16 = 2,
    f32 = 3,

    pub fn StorageType(comptime self: SampleFormat) type {
        return switch (self) {
            .u8 => u8,
            .u16, .f16 => u16,
            .f32 => f32,
        };
    }

    pub fn bytesPerSample(self: SampleFormat) u32 {
        return switch (self) {
            .u8 => 1,
            .u16, .f16 => 2,
            .f32 => 4,
        };
    }
};

/// Safe unsigned -> signed 32-bit widening (emits OpUConvert + OpBitcast, never OpSConvert).
pub inline fn u8ToI32(v: u8) i32 {
    const u: u32 = v;
    return @bitCast(u);
}

/// Safe unsigned -> signed 32-bit widening (emits OpUConvert + OpBitcast, never OpSConvert).
pub inline fn u16ToI32(v: u16) i32 {
    const u: u32 = v;
    return @bitCast(u);
}

/// Load a sample from a raw BDA plane address as `f32`.
/// `idx` is an element index (not byte offset); byte offset is computed in `u32`.
pub inline fn loadSample(comptime fmt: SampleFormat, base_addr: u64, idx: u32) f32 {
    return switch (fmt) {
        .u8 => @floatFromInt((bda.Ptr(u8){ .addr = base_addr }).load(idx)),
        .u16 => @floatFromInt((bda.Ptr(u16){ .addr = base_addr }).load(idx)),
        .f16 => intr.unpackHalf((bda.Ptr(u16){ .addr = base_addr }).load(idx)),
        .f32 => (bda.Ptr(f32){ .addr = base_addr }).load(idx),
    };
}

/// Store a computed `f32` value into a raw BDA plane address.
/// Integer formats saturate to `[0, 255]` / `[0, 65535]` with IEEE round-to-nearest-even (`RoundEven`),
/// matching OpenCL `convert_uchar_sat_rte` / `convert_ushort_sat_rte`.
/// Half float uses exact IEEE-754 RTE (`f32ToF16Rte`), matching `vstore_half_rte`.
pub inline fn storeSample(comptime fmt: SampleFormat, base_addr: u64, idx: u32, val: f32) void {
    switch (fmt) {
        .u8 => {
            const clamped = @min(@max(intr.roundEven(val), 0.0), 255.0);
            const u: u32 = @trunc(clamped);
            (bda.Ptr(u8){ .addr = base_addr }).store(idx, @truncate(u));
        },
        .u16 => {
            const clamped = @min(@max(intr.roundEven(val), 0.0), 65535.0);
            const u: u32 = @trunc(clamped);
            (bda.Ptr(u16){ .addr = base_addr }).store(idx, @truncate(u));
        },
        .f16 => {
            (bda.Ptr(u16){ .addr = base_addr }).store(idx, intr.f32ToF16Rte(val));
        },
        .f32 => {
            (bda.Ptr(f32){ .addr = base_addr }).store(idx, val);
        },
    }
}

/// Mirror-clamp a coordinate into `[0, limit - 1]`, using reflected border clamping.
/// Safe for BDA: always returns a value in `[0, limit - 1]` (caller guarantees `limit >= 1`).
pub inline fn mirrorClamp(coord: i32, limit: i32) u32 {
    var c = coord;
    if (c < 0) {
        c = -c;
    } else if (c >= limit) {
        c = 2 * (limit - 1) - c;
    }
    if (c < 0) c = 0;
    if (c >= limit) c = limit - 1;
    return @bitCast(c);
}
