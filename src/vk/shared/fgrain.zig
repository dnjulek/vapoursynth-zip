//! Shared CPU/GPU ABI for FGrain (Vulkan).

const std = @import("std");

pub const fast_tile_x: u32 = 128; // FB_TX
pub const fast_tile_k: u32 = 4; // FB_TK=4 keeps s_cov compact (<=16 KiB => 4 blocks/SM = 32 warps/SM under Vulkan's 64 KiB carveout)
pub const fast_threads: u32 = 256;
pub const fast_sm24k_floats: usize = 2688; // 10,752 B s_cov + 4,096 B s_cdf + 1,024 B s_lam = 15,872 B (<= 16 KiB => 4 blocks/SM)
pub const fast_sm48k_floats: usize = 6912; // 27,648 B s_cov + 5,120 B = 32,768 B (== 32 KiB => 2 blocks/SM)
pub const fast_sm24k_bytes: usize = fast_sm24k_floats * 4 + 256 * 16 + 256 * 4;
pub const fast_sm48k_bytes: usize = fast_sm48k_floats * 4 + 256 * 16 + 256 * 4;

pub const exact_tile: u32 = 16; // EX_T
pub const exact_npx: u32 = exact_tile * exact_tile; // 256
pub const exact_threads: u32 = 512; // EX_THREADS (16 warps, 48,384 B <= 48 KiB -> 2 blocks/SM = 1024 threads/SM on Ampere)
pub const exact_warps: u32 = exact_threads / 32; // 16
pub const exact_q: u32 = 64; // EX_Q
pub const exact_hq: u32 = 64; // 32 + 32 (drained per-u so hn <= 63)
pub const exact_max_words: u32 = 25; // 800 iters/chunk -> single chunk (halves cell scans!) for default num_iterations=800
pub const exact_max_chunk: u32 = exact_max_words * 32; // 800
pub const exact_smem_bytes: usize = exact_max_words * exact_npx * 4 + exact_warps * exact_q * 12 + exact_warps * exact_hq * 4 + exact_max_chunk * 8;
pub const exact_sm32k_words: u32 = 8; // 256 iters/chunk -> 22,528 B (big) / 26,624 B (small) <= 24 KiB -> 2 blocks/SM under 48 KiB carveout
pub const exact_sm32k_chunk: u32 = exact_sm32k_words * 32; // 256
pub const exact_sm32k_bytes: usize = exact_sm32k_words * exact_npx * 4 + exact_warps * exact_q * 12 + exact_warps * exact_hq * 4 + exact_sm32k_chunk * 8;

/// Push constants for `fgrain_bins_h` (104 bytes <= 128).
pub const PushBinsH = extern struct {
    tmp: u64,
    src: u64,
    gain: u64,
    level: u64,
    width: i32,
    height: i32,
    stride: i32,
    bw: i32,
    bh: i32,
    jx0: i32,
    jy0: i32,
    bin_m: i32,
    seed: i32,
    tile_w: i32,
    ag: f32,
    q: f32,
    log2_1mq: f32,
    gain_scale: f32,
    bin: f32,
    neg_inv2s2_log2e: f32,
    reach: f32,
    _pad: u32 = 0,
};

/// Push constants for `fgrain_filter_v` (48 bytes <= 128).
pub const PushFilterV = extern struct {
    dst: u64,
    tmp: u64,
    width: i32,
    height: i32,
    stride: i32,
    bh: i32,
    jy0: i32,
    bin: f32,
    neg_inv2s2_log2e: f32,
    reach: f32,
};

/// Push constants for `fgrain_exact` (128 bytes <= 128).
pub const PushExact = extern struct {
    dst: u64,
    src: u64,
    lambda: u64,
    exp_lambda: u64,
    offs: u64,
    lstart: u64,
    lidx: u64,
    width: i32,
    height: i32,
    stride: i32,
    num_iterations: i32,
    seed: i32,
    n_eff: i32,
    chunk: i32,
    list_len: i32,
    nbuck: i32,
    mult: i32,
    r: f32,
    sigma: f32,
    reach_x: f32,
    reach_y: f32,
    cand_r: f32,
    inv_r: f32,
    ag: f32,
    _pad: u32 = 0,
};

/// Push constants for `fgrain_legacy` (88 bytes <= 128).
pub const PushLegacy = extern struct {
    dst: u64,
    src: u64,
    lambda: u64,
    exp_lambda: u64,
    x_gauss: u64,
    y_gauss: u64,
    width: i32,
    height: i32,
    stride: i32,
    num_iterations: i32,
    seed: i32,
    grain_radius_mean: f32,
    sigma: f32,
    inv_r: f32,
    ag: f32,
    _pad: u32 = 0,
};

/// Exact `u32` threshold `thr` such that `(@as(f32, @floatFromInt(r)) * 0x1p-32) > c` iff `r > thr`
/// (equivalently `u <= c` iff `r <= thr`) for every `r: u32` under IEEE-754 round-to-nearest-even.
pub fn f32ToU32Threshold(c: f32) u32 {
    if (std.math.isNan(c) or c >= 1.0) return std.math.maxInt(u32);
    if (c < 0.0) return 0;
    var lo: u64 = 0;
    var hi: u64 = std.math.maxInt(u32);
    while (lo < hi) {
        const mid: u64 = (lo + hi + 1) >> 1;
        const u: f32 = @as(f32, @floatFromInt(@as(u32, @intCast(mid)))) * 0x1p-32;
        if (u <= c) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    return @intCast(lo);
}

comptime {
    if (@sizeOf(PushBinsH) > 128) @compileError("PushBinsH > 128");
    if (@sizeOf(PushFilterV) > 128) @compileError("PushFilterV > 128");
    if (@sizeOf(PushExact) > 128) @compileError("PushExact > 128");
    if (@sizeOf(PushLegacy) > 128) @compileError("PushLegacy > 128");
}
