//! Shared host/GPU push-constant structs, specialization IDs, and tier constants for `NLMeans`.

pub const ref_luma: u32 = 0;
pub const ref_chroma: u32 = 1;
pub const ref_yuv: u32 = 2;
pub const ref_rgb: u32 = 3;

pub const split_blk_x: u32 = 16;
pub const split_blk_y: u32 = 8;
pub const split_vrt: u32 = 6;
/// Max floats in `nlm_weight` shared memory across all `s in 0..8`:
/// th = 6*8 + 16 = 64, dist_w = 33, hsum_w = 17 => 64 * 50 = 3200 <= 4096 (16 KiB).
pub const split_smem_floats: u32 = 4096;

pub const FusedTier = struct {
    blk_x: u32,
    blk_y: u32,
    vrt: u32,
    smem_floats: u32,

    pub fn fth(comptime self: FusedTier) u32 {
        return self.vrt * self.blk_y;
    }

    pub fn fnt(comptime self: FusedTier) u32 {
        return self.blk_x * self.blk_y;
    }
};

// Shared-memory tiers for `nlmFused`. Because `wr` aliases `dist` (dead after Step 2) and
// `qz != 0` temporal passes keep weights in registers (`w_c`/`w_mq` never touch smem), smem holds
// ONLY `dist + hsum`:
// - 3840 floats = 15,360 B (+1 KiB driver = 16.0 KiB -> up to 6 blocks/SM on Ampere 100 KiB smem,
//   fitting `a<=4, s<=4` which needs 3608 floats and `a<=2, s<=4` which needs 3276 floats).
// - 5504 floats = 22,016 B (+1 KiB driver = 23.0 KiB -> 4 blocks/SM on Ampere, fitting `a<=12, s<=4`
//   and `a<=8, s<=8` which needs 5488 floats).
pub const tier_32x8_16k: FusedTier = .{ .blk_x = 32, .blk_y = 8, .vrt = 4, .smem_floats = 3840 };
pub const tier_32x8_24k: FusedTier = .{ .blk_x = 32, .blk_y = 8, .vrt = 4, .smem_floats = 5504 };
pub const tier_32x8_48k: FusedTier = .{ .blk_x = 32, .blk_y = 8, .vrt = 4, .smem_floats = 12288 };
pub const tier_16x8_24k: FusedTier = .{ .blk_x = 16, .blk_y = 8, .vrt = 2, .smem_floats = 6144 };

/// Per-(layer, channel) GPU plane descriptor uploaded via `cmdUpdateBuffer` for `direct_mode == 2`.
pub const SrcEntry = extern struct {
    addr: u64 = 0,
    stride: u32 = 0,
    _pad: u32 = 0,
};

/// Specialization constant IDs for `nlmeans_split` and `nlmeans_fused_*`.
pub const SpecId = struct {
    pub const nlm_s: u32 = 0;
    pub const nlm_d: u32 = 1;
    pub const nlm_ref: u32 = 2;
    pub const nlm_chans: u32 = 3;
    pub const wmode: u32 = 4;
    // Fused-only layout constants (ignored by split kernels):
    pub const fa: u32 = 5;
    pub const fdw: u32 = 6;
    pub const fhsw: u32 = 7;
    pub const frw: u32 = 8;
    pub const off_hsum: u32 = 9;
    /// 0 = f32 u1 scratch, 1 = push-const 1c direct (d<=1, !has_ref), 2 = SrcEntry BDA table direct (all d/chans/rclip).
    pub const direct_mode: u32 = 10;
    pub const src_fmt: u32 = 11;
};

pub const SpecData = extern struct {
    nlm_s: u32 = 4,
    nlm_d: u32 = 1,
    nlm_ref: u32 = 0,
    nlm_chans: u32 = 1,
    wmode: u32 = 0,
    fa: u32 = 2,
    fdw: u32 = 43,
    fhsw: u32 = 35,
    frw: u32 = 34,
    off_hsum: u32 = 1806,
    direct_mode: u32 = 0,
    src_fmt: u32 = 0,
};

/// Unified 120-byte push-constant block shared by all entry points in `nlmeans_split.zig`
/// (`nlm_pad_decode_*`, `nlm_weight`, `nlm_acc`, `nlm_finish`).
pub const SplitPush = extern struct {
    u1_addr: u64 = 0,
    u2_addr: u64 = 0,
    u4a_addr: u64 = 0,
    u5_addr: u64 = 0,
    q_addr: u64 = 0,
    out0_addr: u64 = 0,
    out1_addr: u64 = 0,
    out2_addr: u64 = 0,
    w: u32 = 0,
    h: u32 = 0,
    stride: u32 = 0,
    out_stride: u32 = 0,
    pstride: u32 = 0,
    ph: u32 = 0,
    pad: u32 = 0,
    u1_layer: u32 = 0,
    u1_plane: u32 = 0,
    p0: u32 = 0,
    p1: u32 = 0,
    p2: u32 = 0,
    h2_inv_norm: f32 = 0,
    wref: f32 = 0,
};

/// 104-byte push-constant block for `nlmFused` tiers.
pub const FusedPush = extern struct {
    u1w_addr: u64,
    u1_addr: u64,
    aq_addr: u64,
    out0_addr: u64,
    out1_addr: u64,
    out2_addr: u64,
    w: u32,
    h: u32,
    out_stride: u32,
    pstride: u32,
    ph: u32,
    pad: u32,
    u1_layer: u32,
    u1_plane: u32,
    q_base: u32,
    q_cnt: u32,
    fmt: u32,
    _pad0: u32 = 0,
    h2_inv_norm: f32,
    wref: f32,
};
