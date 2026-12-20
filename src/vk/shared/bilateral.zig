//! Shared CPU/GPU ABI for Bilateral (Vulkan).

const gpu = @import("gpu");
const root = @import("shared.zig");
pub const SampleFormat = gpu.io.SampleFormat;

pub const blk_x: u32 = 16;
pub const blk_y: u32 = 16;

pub const smem_budget_bytes: usize = 48 * 1024;

pub const Kind = enum {
    sm8k,
    sm16k,
    sm24k,
    sm32k,
    sm48k,
    global,

    pub fn smemFloats(self: Kind) ?usize {
        return switch (self) {
            .sm8k => 2048,
            .sm16k => 4096,
            .sm24k => 6144,
            .sm32k => 8192,
            .sm48k => 12288,
            .global => null,
        };
    }

    pub fn smemBytes(self: Kind) ?usize {
        return (self.smemFloats() orelse return null) * @sizeOf(f32);
    }
};

pub const smem_kinds = [_]Kind{ .sm8k, .sm16k, .sm24k, .sm32k, .sm48k };

pub const SpecId = struct {
    pub const radius: u32 = 0;
    pub const has_ref: u32 = 1;
    pub const smem_w: u32 = 2;
    pub const cols: u32 = 3;
};

pub const SpecData = extern struct {
    radius: u32,
    has_ref: u32,
    smem_w: u32,
    cols: u32,
};

/// Precomputed tap entry for shared-memory kernels (8 bytes, L1-cached uniform broadcast).
pub const SmTap = extern struct {
    off: u32,
    sp_term: f32,
};

/// Precomputed tap entry for global-memory kernels (8 bytes, L1-cached uniform broadcast).
pub const GlobalTap = extern struct {
    dx: i16,
    dy: i16,
    sp_term: f32,
};

/// Push constants for all Bilateral kernels (64 bytes <= 128).
/// When `n_taps > 0`, `taps` points to `n_taps` `SmTap` or `GlobalTap` entries.
/// When `n_taps == 0` (procedural global fallback for broad `radius > 128`), `taps` points to
/// a `(radius + 2)`-element `f32` reverse cumulative 1D spatial Gaussian table
/// `T[d] = sum_{k=d..radius} exp2(k^2 * sigma_spatial_scaled)` with `T[radius + 1] = 0.0`,
/// giving exact repeated-edge clamping in O(in-frame area) device work and O(radius) host memory.
pub const Push = extern struct {
    dst: u64,
    src: u64,
    ref: u64,
    taps: u64,
    width: u32,
    height: u32,
    dst_stride: u32,
    src_stride: u32,
    ref_stride: u32,
    n_taps: u32,
    sigma_spatial_scaled: f32,
    sigma_color_scaled: f32,
};

comptime {
    if (@sizeOf(SmTap) != 8) @compileError("Bilateral SmTap size mismatch");
    if (@sizeOf(GlobalTap) != 8) @compileError("Bilateral GlobalTap size mismatch");
    if (@sizeOf(Push) != 64) @compileError("Bilateral Push size mismatch");
}

/// Bank-conflict-free shared-memory row stride (`smem_w % 32 == 16`) for `16x16` workgroups
/// (each 32-lane warp holds two consecutive rows, so `smem_w % 32 == 16` maps them to 32
/// disjoint banks for every tap offset).
pub fn smemPitchBankFree(radius: usize, cols: u32) usize {
    const raw = 2 * radius + @as(usize, cols) * blk_x;
    return raw + (((@as(usize, blk_x) + 32) - (raw & 31)) & 31);
}

pub fn smemPitchCompact(radius: usize, cols: u32) usize {
    return 2 * radius + @as(usize, cols) * blk_x;
}

pub fn entryName(comptime kind: Kind, comptime fmt: SampleFormat) [:0]const u8 {
    return root.entryName("bilateral", kind, fmt);
}

pub fn entryNameRuntime(kind: Kind, fmt: SampleFormat) [:0]const u8 {
    return root.entryNameRuntime("bilateral", kind, fmt);
}
