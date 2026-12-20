//! Shared CPU/GPU ABI for NNEDI3 (Vulkan).

const gpu = @import("gpu");
const root = @import("shared.zig");
pub const SampleFormat = gpu.io.SampleFormat;

pub const margin_h: i32 = 24;
pub const margin_v: i32 = 3;
pub const pad_blk_x: u32 = 32;
pub const pad_blk_y: u32 = 8;
pub const ps_blk_x: u32 = 32;
pub const ps_blk_y: u32 = 4;
pub const max_fs: u32 = 48 * 6; // 288

pub const PredCfg = struct {
    max_fs: u32,
    epl: u32,
    warps: u32,
    px_groups: u32, // pixels per warp = px_groups * 4

    pub fn pxPerWarp(self: PredCfg) u32 {
        return self.px_groups * 4;
    }

    pub fn wgPx(self: PredCfg) u32 {
        return self.warps * self.px_groups * 4;
    }

    pub fn smemBytes(self: PredCfg) u32 {
        return self.warps * self.max_fs * self.px_groups * 16;
    }
};

// Per-fs smem tiers (separate SPIR-V modules so Workgroup smem never sums across tiers; all <= 18 KiB).
pub const pred_tier_s: PredCfg = .{ .max_fs = 64, .epl = 2, .warps = 4, .px_groups = 2 }; // 8 px/warp, 32 px/WG,  8 KiB
pub const pred_tier_m: PredCfg = .{ .max_fs = 128, .epl = 4, .warps = 4, .px_groups = 2 }; // 8 px/warp, 32 px/WG, 16 KiB
pub const pred_tier_l: PredCfg = .{ .max_fs = 288, .epl = 9, .warps = 2, .px_groups = 2 }; // 8 px/warp, 16 px/WG, 18 KiB

pub fn selectPredCfg(fs: u32) PredCfg {
    if (fs <= pred_tier_s.max_fs) return pred_tier_s;
    if (fs <= pred_tier_m.max_fs) return pred_tier_m;
    return pred_tier_l;
}

pub const SpecId = struct {
    pub const pscrn: u32 = 0;
    pub const xdim: u32 = 1;
    pub const ydim: u32 = 2;
    pub const nns: u32 = 3;
    pub const qual: u32 = 4;
};

pub const SpecData = extern struct {
    pscrn: u32,
    xdim: u32,
    ydim: u32,
    nns: u32,
    qual: u32,
};

/// Push constants for `pad` and `prescreen` (72 bytes <= 128).
pub const PushPadPs = extern struct {
    pad_buf: u64,
    field_or_dst: u64,
    kept_or_psw: u64,
    list_buf: u64,
    pred_count: u64,
    width: i32,
    rows: i32,
    stride_a: i32, // pad: fieldStride; prescreen: padStride
    stride_b: i32, // pad: padStride;   prescreen: dstStride
    stride_c: i32, // pad: keptStride
    fp: i32, // pad: 1 - parity
    peak_f: f32,
    wg_px: u32 = 0, // prescreen: pixels per predict workgroup (for indirect dispatch x)
};

/// Push constants for `predict` (64 bytes <= 128).
pub const PushPredict = extern struct {
    dst_buf: u64,
    pad_buf: u64,
    pdw: u64,
    pdb: u64,
    list_buf: u64,
    pred_count: u64,
    width: i32,
    rows: i32,
    pad_stride: i32,
    dst_stride: i32,
    peak_f: f32,
    _pad: u32 = 0,
};

comptime {
    if (@sizeOf(PushPadPs) > 128) @compileError("PushPadPs > 128");
    if (@sizeOf(PushPredict) > 128) @compileError("PushPredict > 128");
}

pub const PadPsKind = enum { pad, prescreen };

pub fn padPsEntry(comptime kind: PadPsKind, comptime fmt: SampleFormat) [:0]const u8 {
    return root.entryName("nnedi3", kind, fmt);
}

pub fn padPsEntryRuntime(kind: PadPsKind, fmt: SampleFormat) [:0]const u8 {
    return root.entryNameRuntime("nnedi3", kind, fmt);
}

pub const PplTier = enum { ppl1, ppl2, ppl4 };

pub fn predictEntry(comptime tier: PplTier, comptime fmt: SampleFormat) [:0]const u8 {
    return root.entryName("nnedi3_predict", tier, fmt);
}

pub fn predictEntryRuntime(tier: PplTier, fmt: SampleFormat) [:0]const u8 {
    return root.entryNameRuntime("nnedi3_predict", tier, fmt);
}
