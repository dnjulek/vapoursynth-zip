//! Shared CPU/GPU ABI for DebandPlacebo.

const gpu = @import("gpu");
const root = @import("shared.zig");
pub const SampleFormat = gpu.io.SampleFormat;

pub const blk_x: u32 = 32;
pub const blk_y: u32 = 8;
pub const cols: u32 = 4;
pub const tile_x: u32 = blk_x * cols; // 128 (0-smem: full 128 KiB L1 cache + packed 4-sample loadQuad/storeQuad)

pub const max_iterations: u32 = 32;

/// `deband_lds` module (auto on AMD and NVIDIA Turing): each `8x32`-thread workgroup stages a
/// `(32 + 2*lds_halo)^2` edge-clamped tile in shared memory, then does the random scatter
/// reads from it. RDNA's 16 KiB per-CU L0 cannot hold the `128x8` tile's `r = 16` scatter
/// footprint; Ampere+ NVIDIA keeps the 0-smem path because smem halves Ampere's L1 cache.
pub const lds_blk_x: u32 = 8; // threads; 4 pixels each
pub const lds_blk_y: u32 = 32;
pub const lds_tile_w: u32 = lds_blk_x * cols; // 32
pub const lds_tile_h: u32 = lds_blk_y; // 32
/// Exact power-of-two `64x64` tile (`lds_halo = 16`): for `gx in [x0, x0+31]` and `|dx| <= 16.0`,
/// `floor(gx + 0.5 +- dx)` lies in `[x0 - 16, x0 + 47]` = 64 cells with 0.5 px slack on both ends.
pub const lds_halo: u32 = 16;
pub const lds_w: u32 = lds_tile_w + 2 * lds_halo; // 64
pub const lds_h: u32 = lds_tile_h + 2 * lds_halo; // 64
pub const lds_floats: u32 = lds_w * lds_h; // 4096 (16,384 B f32; 8,192 B u16/f16)
/// Largest `iterations * radius` the tile covers (`<= 16.0`).
pub const lds_max_reach: f32 = @floatFromInt(lds_halo);
/// AMD auto-selects `deband_lds` (`f32`, 16 KiB) for `iterations * radius >= 8` and
/// `deband_lds_u16` (`u16`/`f16`, 8 KiB) for `iterations * radius >= 13` (measured crossover on
/// RX 6600: u16 r12 lds0 0.138 vs lds1 0.141 ms; r16 lds0 0.162 vs lds1 0.140 ms).
pub const lds_auto_min_reach: f32 = 8.0;
pub const lds_auto_min_reach_u16: f32 = 13.0;
/// NVIDIA Turing auto-selects `deband_lds` for `iterations * radius >= 8` (u16/f16/f32). Turing's
/// small L1 (shared with smem, 32 warps/SM) makes the 0-smem scatter path miss; Ampere/Ada/
/// Blackwell lose 2-30% with the tile and never auto-select it.
/// Measured 2026-12-11 at 1080p, unfused, 0-smem/tile ms ratio, RTX 2080 Ti (2060 in brackets):
/// u16 r4 0.905x (0.94x), r8 1.19x (1.23x), r12 1.41x (1.43x), r16 1.28x, it2 r8 1.72x;
/// f32 r4 1.08x (1.26x), r8 1.21x (1.55x), r12 1.64x (1.77x), r16 1.76x, it2 r8 2.01x.
/// Fused (the default) f32 r4 splits: 2060 1.18x, 2080 Ti 0.89x, so f32 also starts at 8.
pub const lds_auto_min_reach_turing: f32 = 8.0;

pub const SpecId = struct {
    pub const iterations: u32 = 0;
    pub const grain_on: u32 = 1;
    pub const dither_on: u32 = 2;
    pub const dmode: u32 = 3;
};

pub const SpecData = extern struct {
    iterations: u32,
    grain_on: u32,
    dither_on: u32,
    dmode: u32,
};

/// Unified push-constant layout shared by `deband_plane_*` and `deband_fused_*` (96 bytes <= 128).
pub const Push = extern struct {
    src0: u64,
    src1: u64,
    src2: u64,
    dst0: u64,
    dst1: u64,
    dst2: u64,
    dlut: u64,
    width: u32,
    height: u32,
    stride: u32,
    threshold: f32,
    radius: f32,
    grain: f32,
    zbase: u32,
    z_off: u32,
    dither_z0: u32,
    thresh_div3: f32,
};

comptime {
    if (@sizeOf(Push) != 96) @compileError("Deband Push size mismatch");
}

pub const Kind = enum { plane, fused };

pub fn entryName(comptime kind: Kind, comptime fmt: SampleFormat) [:0]const u8 {
    return root.entryName("deband", kind, fmt);
}

/// `deband_lds` entry points (u16/f16/f32 only; u8 keeps the dithering 0-smem path).
pub fn entryNameLds(comptime kind: Kind, comptime fmt: SampleFormat) [:0]const u8 {
    return root.entryName("deband_lds", kind, fmt);
}

pub fn ldsSupports(fmt: SampleFormat) bool {
    return fmt != .u8;
}

pub fn entryNameLdsRuntime(kind: Kind, fmt: SampleFormat) [:0]const u8 {
    return root.entryNameRuntime("deband_lds", kind, if (fmt == .u8) .u16 else fmt);
}

pub fn entryNameRuntime(kind: Kind, fmt: SampleFormat) [:0]const u8 {
    return root.entryNameRuntime("deband", kind, fmt);
}
