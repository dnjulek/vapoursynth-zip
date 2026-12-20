//! Host + GPU shared ABI for GaussBlur.

const io = @import("gpu").io;
const root = @import("shared.zig");

pub const SampleFormat = io.SampleFormat;

pub const Push = extern struct {
    dst_addr: u64 = 0,
    src_addr: u64 = 0,
    weights_addr: u64 = 0,
};

pub const SpecId = struct {
    pub const width: u32 = 0;
    pub const height: u32 = 1;
    pub const stride: u32 = 2;
    pub const klen: u32 = 3;
    pub const radius: u32 = 4;
    /// Single-pass tap weights `w0 .. w0 + small_max_klen - 1` (0.0 past `klen`).
    pub const w0: u32 = 5;
};

pub const SpecData = extern struct {
    width: u32,
    height: u32,
    stride: u32,
    klen: u32,
    radius: u32,
    /// Single-pass weights as specialization constants (`small` uses `0..16`).
    w: [small_max_klen]f32,
};

/// Shared 16 KiB smem budget (4096 floats), aliased across disjoint entry points.
pub const smem_floats: u32 = 4096;

/// Single-pass fused small kernel (`32x8` WG, `VRT=4` -> `32x32` output tile, `RAD <= 8`).
/// Loads the `(32+2*RAD)x(32+2*RAD)` input tile once into `smem` (<= 2304 floats) and stages
/// `32x(32+2*RAD)` vertically blurred floats (<= 1536 floats) -> total <= 3840 <= 4096 floats.
pub const small_blk_x: u32 = 32;
pub const small_blk_y: u32 = 8;
pub const small_vrt: u32 = 4;
pub const small_max_radius: u32 = 8;
comptime {
    const tw = small_blk_x + 2 * small_max_radius;
    if (tw * tw + small_blk_x * tw > smem_floats) @compileError("small tile + vertical stage exceed smem");
    if (tw > 2 * small_blk_x) @compileError("small fill assumes <= 2 columns per thread");
    if ((small_vrt * small_blk_y / 4) * tw > 2 * small_blk_x * small_blk_y) @compileError("small vertBand4 assumes <= 2 jobs per thread");
}
pub const small_max_klen: u32 = 2 * small_max_radius + 1; // 17
/// Fill rows per thread: `ceil((32 + 2*small_max_radius) / small_blk_y)`.
pub const small_fill_rows: u32 = (small_vrt * small_blk_y + 2 * small_max_radius + small_blk_y - 1) / small_blk_y; // 6

/// Separable vertical pass (`32x8` WG, 8 rows/thread -> `32x64` tile, 32-lane coalesced).
/// For `RAD <= 32`, stages `32 x (64 + 2*RAD) <= 4096` floats in `smem` (0 bank conflicts,
/// 4x-unrolled rolling window: 4 LDS per 32 FFMAs, reading `src` ~1.4x instead of ~4.5x).
pub const vert_blk_x: u32 = 32;
pub const vert_blk_y: u32 = 8;
pub const large_rv: u32 = 8;
pub const vert_tile_h: u32 = vert_blk_y * large_rv; // 64
pub const vert_smem_max_radius: u32 = (smem_floats / vert_blk_x - vert_tile_h) / 2; // 32

/// Separable horizontal pass (`32x8` WG, 4 contiguous cols/thread -> `128x8` tile, 100% coalesced).
/// For `RAD <= 188`, stages `vec4<f32>` rows in `smem_v4` (`1024` vec4s = 16 KiB, 0 bank conflicts,
/// `LDG.128` + `LDS.128` rolling window + packed 4-sample `STG.32/64/128` stores).
pub const horiz_blk_x: u32 = 32;
pub const horiz_blk_y: u32 = 8;
pub const horiz_cols: u32 = 4;
pub const horiz_tile_x: u32 = horiz_blk_x * horiz_cols; // 128
pub const horiz_smem_max_radius: u32 = 188; // row_v4 = 32 + 2*47 + 1 = 127 <= 128 vec4s/row

/// High-PSNR 2x pyramid path (`sigma >= 6.0` on even planes `>= 64x64`).
/// - `vert_ds2` (`32x8` WG, `RV=8` -> `32x64` half-res tile of the padded scratch): fused
///   `[1,3,3,1]/8` prefilter + 2x decimation + half-res vertical Gaussian, staged in `smem` chunks of
///   `ds2_chunk_rows` rows at any radius (each prefiltered sample is computed once per workgroup).
/// - `horiz_us2` (`32x8` WG -> `32x8` half-res = `64x16` full-res): half-res horizontal Gaussian
///   in bank-free odd-pitch `smem` + separable 4-tap Catmull-Rom 2x2 upsample to `dst`.
///
/// Prefilter: `vert_ds2` decimates with a separable `[1,3,3,1]/8` filter (variance 0.75, response
/// `cos^3(pi f)`) instead of a 2x2 box, so near-Nyquist content does not alias into the passband (the
/// box leaked up to 5% of a `f = 0.47` stripe at `sigma = 6`, 8% of white-noise residual).
///
/// Borders: the exact path mirrors full-res samples without repeating the edge (`-1 -> 1`). That
/// mirror maps the half-res grid (centres `2i + 0.5`) onto the odd phase (`2j + 1.5`), so `vert_ds2`
/// writes a padded scratch (`pyr_pad_y` rows and `RAD_H + pyr_pad_y` cols per side) whose outside
/// samples are odd-phase prefilter outputs; `horiz_us2` then reads it without mirroring.
///
/// Half-res kernel: radius about `R / 2` (`R` = exact radius), weights least-squares fitted on the
/// host (`pyramidKernel` in `filters/gaussblur.zig`) so the whole chain matches the exact kernel.
pub const pyramid_min_sigma: f32 = 6.0;
/// Scratch padding rows per side (the Catmull-Rom upsample reaches 2 half-res rows/cols).
pub const pyr_pad_y: u32 = 2;
pub inline fn pyrPadX(rad_h: u32) u32 {
    return rad_h + pyr_pad_y;
}
pub inline fn pyrScratchW(hw: u32, rad_h: u32) u32 {
    return hw + 2 * pyrPadX(rad_h);
}
pub inline fn pyrScratchH(hh: u32) u32 {
    return hh + 2 * pyr_pad_y;
}
pub inline fn pyrScratchStride(hw: u32, rad_h: u32) u32 {
    return halfStride(pyrScratchW(hw, rad_h));
}
pub const pyramid_min_dim: u32 = 64;
pub const ds2_blk_x: u32 = 32;
pub const ds2_blk_y: u32 = 8;
pub const ds2_rv: u32 = 8;
pub const ds2_tile_h: u32 = ds2_blk_y * ds2_rv; // 64
/// `smem` rows per `vert_ds2` chunk (`RAD_H <= 32` fits the `64 + 2*RAD_H` input rows in one chunk).
pub const ds2_chunk_rows: u32 = smem_floats / ds2_blk_x; // 128
pub const us2_blk_x: u32 = 32;
pub const us2_blk_y: u32 = 8;
pub const us2_hb_w: u32 = us2_blk_x + 4; // 36
pub const us2_hb_h: u32 = us2_blk_y + 4; // 12
pub const us2_hb_stride: u32 = us2_hb_w + 1; // 37 (odd pitch -> 0 bank conflicts)
pub const us2_hb_total: u32 = us2_hb_w * us2_hb_h; // 432
pub const us2_smem_max_radius: u32 = (smem_floats / us2_hb_h - us2_hb_w) / 2; // 152 (in_w|1 <= 341, 12*341 = 4092 <= 4096)

pub inline fn halfStride(hw: u32) u32 {
    return (hw + 15) & ~@as(u32, 15);
}

pub const Kind = enum { small, vert, horiz, vert_ds2, horiz_us2 };

pub fn entryName(comptime kind: Kind, comptime fmt: SampleFormat) [:0]const u8 {
    return root.entryName("gauss", kind, fmt);
}

pub fn entryNameRuntime(kind: Kind, fmt: SampleFormat) [:0]const u8 {
    return root.entryNameRuntime("gauss", kind, fmt);
}
