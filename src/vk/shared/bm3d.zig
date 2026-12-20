//! Shared host/device constants and push-constant layouts for `BM3D` / `BM3Dv2` / `VAggregate` (Vulkan).

const std = @import("std");

pub const max_radius: u32 = 16;
pub const max_tw: u32 = 2 * max_radius + 1; // 33
pub const patch_size: u32 = 8;
pub const max_packed_origin: u32 = std.math.maxInt(u16); // 65535

/// True when a processed plane's dimensions allow every 8x8 patch origin
/// (`0 .. dim - patch_size`) to fit in the packed `(y << 16) | x` u32 coordinate.
pub fn fitsPackedCoords(width: i32, height: i32) bool {
    if (width < patch_size or height < patch_size) return false;
    const max_origin_x: u32 = @as(u32, @intCast(width)) - patch_size;
    const max_origin_y: u32 = @as(u32, @intCast(height)) - patch_size;
    return max_origin_x <= max_packed_origin and max_origin_y <= max_packed_origin;
}

pub const warps: u32 = 1;
pub const wg_size: u32 = warps * 32; // 32 threads/WG = 4 groups of 8 lanes
pub const smem_stride: u32 = 33; // 32 + 1 (bank-conflict-free transpose)

/// Per-warp shared memory layout (`328` u32s = 1,312 B/warp in `smem` + `72` vec4s = 1,152 B/warp in `smem_cur`;
/// total `2,464` bytes/WG for 1 warp):
/// - `smem_cur[warps * 4 * 18]@Vector(4, f32)`: per-group 8x8 reference patch (`16` vec4s + `2` vec4s pad = 72 floats,
///   0 bank conflicts on `LDS.128` broadcast).
/// - `smem` aliased across phases:
///   - Phase 0 (ref load): `0..256` (`le[4][64]` coalesced load scratch).
///   - Phase 1-2 (block matching):
///     - `0..32`:    `seed_xy[4][8]` (u32 temporal seed `(y << 16) | x`)
///     - `32..64`:   `ge[4][8]`      (f32 bits, lane-0 global top-8 errors)
///     - `64..96`:   `sxy[4][8]`     (u32 spatial top-8 saved for `dir=1` temporal seed)
///     - `264..296`: `gxy[4][8]`     (u32 final/global matched `(y << 16) | x`, also `wxy`)
///     - `296..328`: `gz[4][8]`      (u32 final/global matched `z`, also `wz`)
///   - Phase 4 (collaborative filtering & scatter):
///     - `0..264`:   `buffer[8 * 33]` (f32 bits transpose scratch)
///     - `264..296`: `wxy[4][8]` (preserved in place from `gxy`)
///     - `296..328`: `wz[4][8]`  (preserved in place from `gz`)
pub const warp_smem_u32: u32 = 328;
pub const smem_u32: u32 = warps * warp_smem_u32;
pub const cur_group_v4: u32 = 18; // 16 vec4 (64 f32) + 2 vec4 pad -> 72 floats/group (0 bank conflicts)
pub const smem_cur_v4: u32 = warps * 4 * cur_group_v4;
pub const total_smem_bytes: u32 = smem_u32 * @sizeOf(u32) + smem_cur_v4 * @sizeOf(@Vector(4, f32));

pub const off_le: u32 = 0;
pub const off_seed_xy: u32 = 0;
pub const off_ge: u32 = 32;
pub const off_sxy: u32 = 64;
pub const off_gxy: u32 = 264;
pub const off_gz: u32 = 296;
pub const off_wxy: u32 = off_gxy;
pub const off_wz: u32 = off_gz;

pub const bm_err_ssd: u32 = 0;
pub const bm_err_sad: u32 = 1;
pub const bm_err_zssd: u32 = 2;
pub const bm_err_zsad: u32 = 3;
pub const bm_err_ssd_norm: u32 = 4;

pub const xform_dct: u32 = 0;
pub const xform_haar: u32 = 1;
pub const xform_wht: u32 = 2;
pub const xform_bior1_5: u32 = 3;

/// Per-slice source descriptor uploaded via `vkCmdUpdateBuffer` into `FrameScratch`.
/// Indexed by `((clip * num_planes + plane) * tw + t)`.
pub const SrcEntry = extern struct {
    addr: u64,
    stride: u32,
    _pad: u32 = 0,
};

/// Per-frame stacked source descriptor for `vaggregate`, uploaded via `vkCmdUpdateBuffer`.
pub const VaggEntry = extern struct {
    addr: u64,
    stride: u32,
    z: u32,
};

/// Push constants for `bm3d` (88 bytes <= 128-byte Vulkan minimum).
pub const Bm3dPush = extern struct {
    src_table_addr: u64,
    res0_addr: u64,
    res1_addr: u64,
    res2_addr: u64,
    width: u32,
    height: u32,
    res_stride0: u32,
    res_stride1: u32,
    res_stride2: u32,
    radius: u32,
    block_step: u32,
    bm_range: u32,
    ps_num: u32,
    ps_range: u32,
    sigma0: f32,
    sigma1: f32,
    sigma2: f32,
    fp_scale: f32,
};

/// Push constants for `bm3d_aux` (`aggregate`, `res_i2f`, `vaggregate`; 48 bytes).
pub const AuxPush = extern struct {
    dst_addr: u64,
    src_addr: u64,
    width: u32,
    height: u32,
    dst_stride: u32,
    src_stride: u32,
    count_or_tw: u32,
    fp_inv_scale: f32,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
};

comptime {
    if (@sizeOf(SrcEntry) != 16) @compileError("SrcEntry must be 16 bytes");
    if (@sizeOf(VaggEntry) != 16) @compileError("VaggEntry must be 16 bytes");
    if (@sizeOf(Bm3dPush) != 88) @compileError("Bm3dPush size mismatch");
    if (@sizeOf(AuxPush) != 48) @compileError("AuxPush size mismatch");
}
