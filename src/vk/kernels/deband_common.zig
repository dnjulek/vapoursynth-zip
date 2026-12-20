//! Deband device helpers shared by `deband.zig` (0-smem scatter path) and `deband_lds.zig`
//! (AMD shared-memory tile path). No exports: each module declares its own entry points.
//!
//! Parity-critical details (libplacebo `pl_shader_deband` + `pl_shader_dither`):
//! - UNORM load multiplies by `1.0/255.0` or `1.0/65535.0` (NOT divide).
//! - UNORM store uses NVIDIA (n+4)-bit fixed-point RTZ + half-down rescale (32-bit exact).
//! - f16 store uses RTZ (`f32ToF16Rtz`), matching `r16f` render-target store.

const gpu = @import("gpu");
const bda = gpu.bda;
const intr = gpu.intr;
const sh = @import("shared").deband;

pub const two_pi: f32 = 6.283185;
pub const inv_u32: f32 = 0x1p-32;

pub const pc = @extern(*addrspace(.push_constant) const sh.Push, .{
    .name = "pc",
});

pub inline fn loadNorm(comptime fmt: sh.SampleFormat, base: u64, idx: u32) f32 {
    return switch (fmt) {
        .u8 => @as(f32, @floatFromInt((bda.Ptr(u8){ .addr = base }).load(idx))) * (1.0 / 255.0),
        .u16 => @as(f32, @floatFromInt((bda.Ptr(u16){ .addr = base }).load(idx))) * (1.0 / 65535.0),
        .f16 => intr.unpackHalf((bda.Ptr(u16){ .addr = base }).load(idx)),
        .f32 => (bda.Ptr(f32){ .addr = base }).load(idx),
    };
}

pub inline fn unormStore8(x: f32) u8 {
    const k: u32 = @intFromFloat(@min(@max(x, 0.0), 1.0) * 4096.0);
    return @truncate((k * 255 + 2047) >> 12);
}

pub inline fn storeNorm(comptime fmt: sh.SampleFormat, base: u64, idx: u32, val: f32) void {
    switch (fmt) {
        .u8 => (bda.Ptr(u8){ .addr = base }).store(idx, unormStore8(val)),
        .u16 => (bda.Ptr(u16){ .addr = base }).store(idx, intr.unormStore16(val)),
        .f16 => (bda.Ptr(u16){ .addr = base }).store(idx, intr.f32ToF16Rtz(val)),
        .f32 => (bda.Ptr(f32){ .addr = base }).store(idx, val),
    }
}

pub inline fn storeQuadNorm(comptime fmt: sh.SampleFormat, base: u64, stride: u32, y: u32, quad_x: u32, v0: f32, v1: f32, v2: f32, v3: f32) void {
    const qidx = y * (stride >> 2) + quad_x;
    switch (fmt) {
        .u8 => {
            const b0: u32 = unormStore8(v0);
            const b1: u32 = unormStore8(v1);
            const b2: u32 = unormStore8(v2);
            const b3: u32 = unormStore8(v3);
            (bda.Ptr(u32){ .addr = base }).store(qidx, b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
        },
        .u16 => {
            const b0: u64 = intr.unormStore16(v0);
            const b1: u64 = intr.unormStore16(v1);
            const b2: u64 = intr.unormStore16(v2);
            const b3: u64 = intr.unormStore16(v3);
            (bda.Ptr(u64){ .addr = base }).store(qidx, b0 | (b1 << 16) | (b2 << 32) | (b3 << 48));
        },
        .f16 => {
            const h0: u64 = intr.f32ToF16Rtz(v0);
            const h1: u64 = intr.f32ToF16Rtz(v1);
            const h2: u64 = intr.f32ToF16Rtz(v2);
            const h3: u64 = intr.f32ToF16Rtz(v3);
            (bda.Ptr(u64){ .addr = base }).store(qidx, h0 | (h1 << 16) | (h2 << 32) | (h3 << 48));
        },
        .f32 => {
            (bda.Ptr(@Vector(4, f32)){ .addr = base }).store(qidx, .{ v0, v1, v2, v3 });
        },
    }
}

pub inline fn pcg3d(v_in: [3]u32) [3]u32 {
    var x = v_in[0] *% 1664525 +% 1013904223;
    var y = v_in[1] *% 1664525 +% 1013904223;
    var z = v_in[2] *% 1664525 +% 1013904223;
    x +%= y *% z;
    y +%= z *% x;
    z +%= x *% y;
    x ^= x >> 16;
    y ^= y >> 16;
    z ^= z >> 16;
    x +%= y *% z;
    y +%= z *% x;
    z +%= x *% y;
    return .{ x, y, z };
}

/// Shared first-step `pcg3d` precomputation across 4 horizontally adjacent pixels `(gx0 + 0..3, gy, zseed)`.
/// Bit-exact with `pcg3d(.{ gx0 + dx, gy, zseed })` while eliminating 14 quarter-rate `v_mul_lo_u32`s/thread on RDNA.
pub const PcgRowBase = struct {
    x0: u32,
    y0: u32,
    z0: u32,
    yz: u32,
};

pub inline fn pcg3dRowBase(gx0: u32, gy: u32, zseed: u32) PcgRowBase {
    const x0 = gx0 *% 1664525 +% 1013904223;
    const y0 = gy *% 1664525 +% 1013904223;
    const z0 = zseed *% 1664525 +% 1013904223;
    return .{ .x0 = x0, .y0 = y0, .z0 = z0, .yz = y0 *% z0 };
}

pub inline fn pcg3dFirst(base: PcgRowBase, comptime dx: u32) [3]u32 {
    var x = (base.x0 +% dx *% 1664525) +% base.yz;
    var y = base.y0 +% base.z0 *% x;
    var z = base.z0 +% x *% y;
    x ^= x >> 16;
    y ^= y >> 16;
    z ^= z >> 16;
    x +%= y *% z;
    y +%= z *% x;
    z +%= x *% y;
    return .{ x, y, z };
}

pub inline fn iterBound(threshold: f32, thresh_div3: f32, i: u32, fi: f32) f32 {
    return if (i == 1)
        threshold
    else if (i == 2)
        threshold * 0.5
    else if (i == 3)
        thresh_div3
    else if (i == 4)
        threshold * 0.25
    else
        threshold / fi;
}
