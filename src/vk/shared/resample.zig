//! Shared CPU/GPU ABI for Resample (Vulkan).

const gpu = @import("gpu");
const root = @import("shared.zig");
pub const SampleFormat = gpu.io.SampleFormat;

pub const sep_blk_x: u32 = 32;
pub const sep_blk_y: u32 = 8;
pub const sep_v_cols: u32 = 4; // PassV & Prep: 32x8 WG processes 128x8 pixels via loadQuad/storeQuad
pub const sep_h_rows: u32 = 4; // PassH: 32x8 WG processes 32x32 pixels, amortizing lut2d 4x across rows
pub const polar_blk_x: u32 = 32;
pub const polar_blk_y: u32 = 8;
pub const polar_sm_blk_x: u32 = 16;
pub const polar_sm_blk_y: u32 = 16;
pub const polar_lut_entries: u32 = 256; // 256 d-indexed vec2<f32> (w0, w1-w0) entries => 100% exact, 1 LDS.64/tap
pub const polar_lut_f32s: u32 = polar_lut_entries * 2; // 512 floats (2,048 B)
pub const polar_smem_max_src: u32 = 3584; // 14 KiB source tile (fits 32x32 phase-shared tiles down to 0.67x & 16x16 down to 0.5x)
pub const polar_smem_bytes: u32 = (polar_smem_max_src + polar_lut_f32s) * @sizeOf(f32); // 16,384 B (16 KiB => 6 WGs/SM = 100% occ)

pub const Kind = enum { prep, pass_v, pass_h, polar, polar_smem };

pub const SpecId = struct {
    pub const linearize: u32 = 0;
    pub const trc: u32 = 1;
    pub const lin_scale_out: u32 = 2;
    pub const delin_scale: u32 = 3;
    pub const sigmoid: u32 = 4;
    pub const use_linear: u32 = 5;
    pub const use_ar: u32 = 6;
    pub const bound_or_n: u32 = 7;
    pub const px_stride: u32 = 8; // 0=no X share, 12 or 16=X phase-sharing stride
    pub const py_stride: u32 = 9; // 0=no Y share, 12 or 16=Y phase-sharing stride
};

pub const SpecData = extern struct {
    linearize: u32,
    trc: u32,
    lin_scale_out: u32,
    delin_scale: u32,
    sigmoid: u32,
    use_linear: u32,
    use_ar: u32,
    bound_or_n: u32,
    px_stride: u32 = 0,
    py_stride: u32 = 0,
};

/// Unified push constants for `prep`, `pass_v`, `pass_h`, `polar`, and `polar_smem` (120 bytes <= 128).
pub const Push = extern struct {
    src: u64,
    dst: u64,
    lut: u64,
    trc_params: u64,
    sw: i32,
    sh: i32,
    dw: i32,
    dh: i32,
    sstride: i32,
    dstride: i32,
    y_off: u32,
    lutw: u32,
    nx0: f32,
    nx1: f32,
    ny0: f32,
    ny1: f32,
    osx: f32,
    osy: f32,
    delta_sx: u32 = 0,
    delta_sy: u32 = 0,
    pradius: f32,
    parradius: f32,
    antiring: f32,
    pradius_sq: f32 = 0,
    inv_pradius_255: f32 = 0,
    parradius_sq: f32 = 0,
};

comptime {
    if (@sizeOf(Push) != 120) @compileError("Resample Push size mismatch");
}

pub fn entryName(comptime kind: Kind, comptime fmt: SampleFormat) [:0]const u8 {
    return root.entryName("resample", kind, fmt);
}

pub fn entryNameRuntime(kind: Kind, fmt: SampleFormat) [:0]const u8 {
    return root.entryNameRuntime("resample", kind, fmt);
}
