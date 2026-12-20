//! Shared host/GPU ABI for `vszip.SSIMULACRA2`.
//!
//! All push-constant structs stay within Vulkan's 128-byte minimum guarantee.

const std = @import("std");
const gpu = @import("gpu");
pub const SampleFormat = gpu.io.SampleFormat;

pub const InputKind = enum(u8) {
    rgb = 0,
    yuv444 = 1,
    yuv422 = 2,
    yuv440 = 3,
    yuv420 = 4,
};

/// 32x32 output tile processed by 32x8 = 256 threads (4 pixels/thread).
/// Input halo is (32 + 8) x (32 + 8) = 40 x 40 (exact radius-4 zero-padded blur).
pub const blk_x: u32 = 32;
pub const blk_y: u32 = 8;
pub const tile_w: u32 = 32;
pub const tile_h: u32 = 32;
pub const blur_rad: u32 = 4;
pub const halo_w: u32 = tile_w + 2 * blur_rad; // 40
pub const halo_h: u32 = tile_h + 2 * blur_rad; // 40
/// Padded stride for `smem_v0`/`smem_v1` (41 mod 32 = 9, coprime to 4 -> zero bank conflicts
/// across all 32 lanes when horizontal blur assigns 8 threads/row x 4 columns/thread).
pub const vblur_w: u32 = halo_w + 1; // 41

/// Shared-memory layout (5,824 floats = 23,296 bytes <= 24 KiB, 4 blocks/SM on Ampere):
/// - `smem_a` [40*40 = 1600]
/// - `smem_b` [40*40 = 1600]
/// - `smem_v0` [32*41 = 1312]
/// - `smem_v1` [32*41 = 1312]
pub const smem_a_off: u32 = 0;
pub const smem_b_off: u32 = halo_h * halo_w; // 1600
pub const smem_v0_off: u32 = 2 * halo_h * halo_w; // 3200
pub const smem_v1_off: u32 = smem_v0_off + tile_h * vblur_w; // 4512
pub const smem_floats: u32 = smem_v1_off + tile_h * vblur_w; // 5824 (23,296 B)

/// Prep kernel: 32x8 = 256 threads, each processes a 2x2 pixel quad -> 64x16 input tile.
pub const prep_blk_x: u32 = 32;
pub const prep_blk_y: u32 = 8;
pub const prep_tile_w: u32 = 64;
pub const prep_tile_h: u32 = 16;

/// Final Dekker reduction: 108 workgroups (one per slot = 6 scales * 3 planes * 6 moments) x 128 threads.
pub const reduce_blk_x: u32 = 128;
pub const num_reduce_slots: u32 = 108;
pub const readback_bytes: u64 = num_reduce_slots * 2 * @sizeOf(f32); // 864 bytes

pub const skip_slot: u32 = 0xFFFF_FFFF;

pub const PrepFlags = struct {
    pub const is_srgb: u32 = 1 << 0;
    pub const y_only: u32 = 1 << 1;
    pub const emit_ds: u32 = 1 << 2;
};

/// Push constants for `ssimulacra2_prep` (124 bytes <= 128).
pub const PrepPush = extern struct {
    src0: u64 = 0,
    src1: u64 = 0,
    src2: u64 = 0,
    /// Destination XYB base (Y when `y_only`, else X with `xyb_plane_elems` stride to Y, B).
    dst_xyb0: u64 = 0,
    /// Destination Scale-1 half-res linear RGB base (R, with `ds_plane_elems` stride to G, B).
    dst_ds0: u64 = 0,
    w: u32 = 0,
    h: u32 = 0,
    stride0: u32 = 0,
    stride1: u32 = 0,
    xyb_stride: u32 = 0,
    xyb_plane_elems: u32 = 0,
    ds_stride: u32 = 0,
    ds_plane_elems: u32 = 0,
    y_mul: f32 = 1.0,
    y_add: f32 = 0.0,
    c_mul: f32 = 1.0,
    c_add: f32 = 0.0,
    cr_r: f32 = 0.0,
    cb_g: f32 = 0.0,
    cr_g: f32 = 0.0,
    cb_b: f32 = 0.0,
    hshift: f32 = 0.0,
    vshift: f32 = 0.0,
    flags: u32 = 0,
};

/// Push constants for `blur_reduce_xyb` (Scale 0 in 2-stage path, 48 bytes <= 128).
pub const BlurXybPush = extern struct {
    src_a: u64 = 0,
    src_b: u64 = 0,
    partials: u64 = 0,
    w: u32 = 0,
    h: u32 = 0,
    stride: u32 = 0,
    /// Bit 0 = compute SSIM, bit 1 = compute Edge.
    mode_bits: u32 = 3,
    /// Number of workgroups along X (for linear WG index `gy * wg_x + gx`).
    wg_x: u32 = 1,
    _pad: u32 = 0,
};

/// Push constants for `scale_step` (Scales 1..5 from linear RGB, 80 bytes <= 128).
pub const ScaleStepPush = extern struct {
    in_lin1: u64 = 0,
    in_lin2: u64 = 0,
    out_ds1: u64 = 0,
    out_ds2: u64 = 0,
    partials: u64 = 0,
    w: u32 = 0,
    h: u32 = 0,
    in_stride: u32 = 0,
    in_plane_elems: u32 = 0,
    ds_stride: u32 = 0,
    ds_plane_elems: u32 = 0,
    /// 2 bits per plane `(bit 0 = ssim, bit 1 = edge)` packed at bits `[2*p .. 2*p+1]`,
    /// bit 6 = emit 2x2 downscale to `out_ds1`/`out_ds2`.
    active_flags: u32 = 0,
    wg_x: u32 = 1,
    /// Per-plane base offset (in f32 elements) inside `partials` (`skip_slot` if skipped).
    slot_off: [3]u32 = .{ skip_slot, skip_slot, skip_slot },
};

/// Push constants for `final_reduce` (112 bytes <= 128).
pub const FinalReducePush = extern struct {
    partials: u64 = 0,
    readback: u64 = 0,
    /// Workgroup count for each scale `0..5` (0 if scale skipped).
    wgs_per_scale: [6]u32 = @splat(0),
    /// Base f32 offset in `partials` for `(scale * 3 + plane)`, or `skip_slot`.
    slot_off: [18]u32 = @splat(skip_slot),
};

/// Push constants for fused single-pass Scale-0 mega-tile (124 bytes <= 128).
/// Scale-1 `ds_stride = alignUp((w + 1) >> 1, 16)` and `ds_plane_elems = ds_stride * ((h + 1) >> 1)`
/// are derived in-shader from `(w, h)`.
pub const Scale0MegaPush = extern struct {
    src1_0: u64 = 0,
    src1_1: u64 = 0,
    src1_2: u64 = 0,
    src2_0: u64 = 0,
    src2_1: u64 = 0,
    src2_2: u64 = 0,
    dst_ds1: u64 = 0,
    dst_ds2: u64 = 0,
    partials: u64 = 0,
    w: u32 = 0,
    h: u32 = 0,
    stride0: u32 = 0,
    stride1: u32 = 0,
    y_mul: f32 = 1.0,
    y_add: f32 = 0.0,
    c_mul: f32 = 1.0,
    c_add: f32 = 0.0,
    cr_r: f32 = 0.0,
    cb_g: f32 = 0.0,
    cr_g: f32 = 0.0,
    cb_b: f32 = 0.0,
    /// Packed: bit 0 = is_srgb, bits 1..2 = hshift_code (0=0.0, 1=+0.25), bits 3..4 = vshift_code (0=0.0, 1=+0.25, 2=-0.25),
    /// bit 5 = emit_ds, bits 8..23 = wg_x.
    packed_cfg: u32 = 0,
};

comptime {
    if (@sizeOf(PrepPush) > 128) @compileError("PrepPush exceeds 128 bytes");
    if (@sizeOf(BlurXybPush) > 128) @compileError("BlurXybPush exceeds 128 bytes");
    if (@sizeOf(ScaleStepPush) > 128) @compileError("ScaleStepPush exceeds 128 bytes");
    if (@sizeOf(FinalReducePush) > 128) @compileError("FinalReducePush exceeds 128 bytes");
    if (@sizeOf(Scale0MegaPush) > 128) @compileError("Scale0MegaPush exceeds 128 bytes");
}

pub fn prepEntryName(comptime kind: InputKind, comptime fmt: SampleFormat) [:0]const u8 {
    return "ssimu2_prep_" ++ @tagName(kind) ++ "_" ++ @tagName(fmt);
}

pub fn prepEntryNameRuntime(kind: InputKind, fmt: SampleFormat) [:0]const u8 {
    return switch (kind) {
        inline else => |k| switch (fmt) {
            inline else => |f| prepEntryName(k, f),
        },
    };
}

pub fn megaEntryName(comptime kind: InputKind, comptime fmt: SampleFormat) [:0]const u8 {
    return "ssimu2_mega_" ++ @tagName(kind) ++ "_" ++ @tagName(fmt);
}

pub fn megaEntryNameRuntime(kind: InputKind, fmt: SampleFormat) [:0]const u8 {
    return switch (kind) {
        inline else => |k| switch (fmt) {
            inline else => |f| megaEntryName(k, f),
        },
    };
}

pub const entry_blur_xyb: [:0]const u8 = "ssimu2_blur_xyb";
pub const entry_scale_step: [:0]const u8 = "ssimu2_scale_step";
pub const entry_final_reduce: [:0]const u8 = "ssimu2_final_reduce";
