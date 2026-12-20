//! BilateralDirect: CPU SIMD 2D spatial-range bilateral filter.
//!
//! Host-independent kernel (shared by VapourSynth `vszip.BilateralDirect` and
//! AviSynth+ `avszip_BilateralDirect`). Supports 8–16-bit integer (`u8`, `u16`
//! with arbitrary `bits` in 8..16 via `peak = (1 << bits) - 1`), `f16`, and
//! `f32`, with optional joint-bilateral `ref` guide clip.
//!
//! Core design:
//! - Isotropic multi-ring importance-weighted circular disk tap schedule for
//!   `radius <= 128` (exact full square for `radius <= 2`, dense `2*sigma`
//!   core, 50% checkerboard to `2.75*sigma`, 25% stride-2 to `3.25*sigma`,
//!   12.5% beyond, `-24` log2 spatial cutoff). Narrow sigmas with `radius > 128`
//!   truncate to the `128` table when all outer taps fall below `-24`; broad
//!   `radius > 128` is rejected in `Config.init` (use `BilateralRecursive`).
//! - Taps grouped by `dy` row with center `(0, 0)` hoisted (`num = s0, den = 1`).
//! - L1-resident vertical column strips (`strip_w = 64`) with a sliding
//!   `2*rad + 1` padded `f32` row ring: converts each input sample to `f32`
//!   once per strip and clamps left/right borders up front so every pixel
//!   (including borders, odd widths, and 1x1 frames) runs the same branchless
//!   `V`-wide contiguous vector loop (`V=16` AVX-512, `V=8` AVX2+FMA, `V=4`
//!   SSE2/NEON) using degree-5 `vcl.exp2Bounded` (~1.8 ULP accuracy).

const std = @import("std");
const math = std.math;
const common = @import("../common.zig");
const simd = @import("simd.zig");
const vcl = @import("../vcl.zig");

pub const allocator = common.kernel_allocator;

pub const max_table_radius: u32 = 128;
pub const max_radius: u32 = 1_000_000;
pub const max_sigma: f64 = 1.0e6;
pub const strip_w: usize = 64;

pub const V: comptime_int = if (simd.use_avx512f) 16 else if (simd.use_avx2 and simd.has_fma) 8 else 4;
const F32V = @Vector(V, f32);
const I32V = @Vector(V, i32);
const U32V = @Vector(V, u32);

const stack_ring_floats: usize = 8192;

pub const RowGroup = struct {
    dy: i32,
    start: u32,
    len: u32,
};

pub const TapX = struct {
    dx_off: u32,
    sp_term: f32,
};

pub const PlanePlan = struct {
    active: bool = false,
    radius: u32 = 0,
    sp_scaled: f32 = 0.0,
    sc_scaled: f32 = 0.0,
    row_groups: []RowGroup = &.{},
    taps: []TapX = &.{},

    pub fn deinit(self: *PlanePlan) void {
        if (self.row_groups.len > 0) allocator.free(self.row_groups);
        if (self.taps.len > 0) allocator.free(self.taps);
        self.* = .{};
    }
};

pub const Config = struct {
    plans: [3]PlanePlan = .{ .{}, .{}, .{} },
    bits: u6 = 8,
    peak: f32 = 255.0,

    pub fn deinit(self: *Config) void {
        for (&self.plans) |*p| p.deinit();
    }

    pub fn init(
        sigma_spatial: [3]f32,
        sigma_color: [3]f32,
        radius: [3]u32,
        process: [3]bool,
        is_float: bool,
        bits: u6,
    ) error{ OutOfMemory, RadiusTooLarge }!Config {
        var cfg: Config = .{
            .bits = bits,
            .peak = if (is_float) 1.0 else @floatFromInt((@as(u32, 1) << @as(u5, @intCast(bits))) - 1),
        };
        errdefer cfg.deinit();

        const peak_f64: f64 = cfg.peak;
        const peak_sq: f64 = peak_f64 * peak_f64;
        const log2e: f64 = math.log2e;
        const eps: f32 = math.floatEps(f32);

        for (0..3) |p| {
            if (!process[p] or sigma_spatial[p] < eps or sigma_color[p] < eps) continue;
            const sig_s = sigma_spatial[p];
            const sig_c = sigma_color[p];
            const sp_scaled: f32 = @floatCast((-0.5 / (@as(f64, sig_s) * @as(f64, sig_s))) * log2e);
            const sc_scaled: f32 = @floatCast(((-0.5 / (@as(f64, sig_c) * @as(f64, sig_c))) * log2e) / peak_sq);
            cfg.plans[p] = try buildPlanePlan(radius[p], sig_s, sp_scaled, sc_scaled);
        }
        return cfg;
    }
};

/// Default chroma spatial sigma scaled by subsampling area (`sigma[0] / sqrt((1<<ssw)*(1<<ssh))`).
pub fn chromaSigmaDefault(luma_sigma: f32, ssw: u5, ssh: u5) f32 {
    const scale: f64 = @sqrt(@as(f64, @floatFromInt((@as(u32, 1) << ssh) * (@as(u32, 1) << ssw))));
    return @floatCast(@as(f64, luma_sigma) / scale);
}

/// Default spatial radius from `sigma_spatial` (`clamp(round(3 * sigma), 1, max_radius)`).
pub fn defaultRadius(sigma_spatial: f32) u32 {
    const r_f = @min(@round(sigma_spatial * 3.0), @as(f32, @floatFromInt(max_radius)));
    return @max(1, @as(u32, @intFromFloat(r_f)));
}

/// Evaluate the isotropic multi-ring importance-weighted circular disk schedule.
/// Returns `null` if `(cx, cy)` is skipped, or `log2(importance_weight)` (`0, 1, 2, 3`) if kept.
fn tapLog2Weight(cx: i32, cy: i32, rad: u32, sig_s: f32, sp_scale: f32) ?f32 {
    if (cx == 0 and cy == 0) return 0.0;
    const d2: u64 = @as(u64, @intCast(cx * cx)) + @as(u64, @intCast(cy * cy));
    if (rad <= 2) return 0.0;
    const r2: u64 = @as(u64, rad) * @as(u64, rad);
    if (d2 > r2) return null;
    if (@as(f32, @floatFromInt(d2)) * sp_scale < -24.0) return null;

    const max_r_f: f32 = @floatFromInt(max_table_radius);
    const c1_raw: u64 = @intFromFloat(@round(@min(2.0 * sig_s, max_r_f)));
    const c2_raw: u64 = @intFromFloat(@round(@min(2.75 * sig_s, max_r_f)));
    const c3_raw: u64 = @intFromFloat(@round(@min(3.25 * sig_s, max_r_f)));
    const c1: u64 = @max(3, c1_raw);
    const c2: u64 = @max(c1 + 2, c2_raw);
    const c3: u64 = @max(c2 + 2, c3_raw);

    if (d2 <= c1 * c1) return 0.0;
    if (d2 <= c2 * c2) {
        return if (((cx + cy) & 1) == 0) 1.0 else null;
    }
    if (d2 <= c3 * c3) {
        return if ((cx & 1) == 0 and (cy & 1) == 0) 2.0 else null;
    }
    return if ((cx & 1) == 0 and (cy & 1) == 0 and (((cx >> 1) + (cy >> 1)) & 1) == 0) 3.0 else null;
}

fn buildPlanePlan(rad: u32, sig_s: f32, sp_scaled: f32, sc_scaled: f32) error{ OutOfMemory, RadiusTooLarge }!PlanePlan {
    var eff_radius: u32 = rad;
    if (rad > max_table_radius) {
        const beyond_d2: f32 = @floatFromInt(@as(u64, max_table_radius) * max_table_radius + 1);
        if (beyond_d2 * sp_scaled < -24.0) {
            eff_radius = max_table_radius;
        } else {
            return error.RadiusTooLarge;
        }
    }

    var groups: std.ArrayList(RowGroup) = .empty;
    defer groups.deinit(allocator);
    var taps: std.ArrayList(TapX) = .empty;
    defer taps.deinit(allocator);

    const radi: i32 = @intCast(eff_radius);
    var cy: i32 = -radi;
    while (cy <= radi) : (cy += 1) {
        const start: u32 = @intCast(taps.items.len);
        var cx: i32 = -radi;
        while (cx <= radi) : (cx += 1) {
            // Center tap (0, 0) is folded into initial accumulators (num = s0, den = 1.0).
            if (cx == 0 and cy == 0) continue;
            const log2_w = tapLog2Weight(cx, cy, eff_radius, sig_s, sp_scaled) orelse continue;
            const d2_f: f32 = @floatFromInt(cx * cx + cy * cy);
            const sp_term: f32 = d2_f * sp_scaled + log2_w;
            try taps.append(allocator, .{
                .dx_off = @intCast(cx + radi),
                .sp_term = sp_term,
            });
        }
        const len: u32 = @intCast(taps.items.len - start);
        if (len > 0) {
            try groups.append(allocator, .{ .dy = cy, .start = start, .len = len });
        }
    }

    const owned_groups = try groups.toOwnedSlice(allocator);
    errdefer allocator.free(owned_groups);
    const owned_taps = try taps.toOwnedSlice(allocator);

    return .{
        .active = true,
        .radius = eff_radius,
        .sp_scaled = sp_scaled,
        .sc_scaled = sc_scaled,
        .row_groups = owned_groups,
        .taps = owned_taps,
    };
}

// ---------------------------------------------------------------------------
// Sample I/O & scalar helpers
// ---------------------------------------------------------------------------

inline fn loadScalar(comptime T: type, v: T) f32 {
    return switch (T) {
        u8, u16 => @floatFromInt(v),
        f16 => @floatCast(v),
        f32 => v,
        else => @compileError("unsupported sample type"),
    };
}

inline fn storeScalar(comptime T: type, dst: *T, val: f32, peak: f32) void {
    switch (T) {
        u8 => {
            const clamped = @min(@max(val, 0.0), 255.0);
            const q: u32 = @intFromFloat(clamped + 0.5);
            dst.* = @truncate(q);
        },
        u16 => {
            const clamped = @min(@max(val, 0.0), peak);
            const q: u32 = @intFromFloat(clamped + 0.5);
            dst.* = @truncate(q);
        },
        f16 => dst.* = @floatCast(val),
        f32 => dst.* = val,
        else => @compileError("unsupported sample type"),
    }
}

inline fn storeVec(comptime T: type, dst: [*]T, val: F32V, peak_v: F32V) void {
    switch (T) {
        u8 => {
            const clamped = @min(@max(val, @as(F32V, @splat(0.0))), @as(F32V, @splat(255.0)));
            const qi: I32V = @intFromFloat(clamped + @as(F32V, @splat(0.5)));
            dst[0..V].* = simd.intCastSignedToUnsigned(@Vector(V, u8), qi);
        },
        u16 => {
            const clamped = @min(@max(val, @as(F32V, @splat(0.0))), peak_v);
            const qi: I32V = @intFromFloat(clamped + @as(F32V, @splat(0.5)));
            dst[0..V].* = simd.intCastSignedToUnsigned(@Vector(V, u16), qi);
        },
        f16 => {
            const out: @Vector(V, f16) = @floatCast(val);
            dst[0..V].* = out;
        },
        f32 => {
            dst[0..V].* = val;
        },
        else => @compileError("unsupported sample type"),
    }
}

inline fn storePartial(comptime T: type, dst: [*]T, count: usize, val: F32V, peak: f32) void {
    const arr: [V]f32 = val;
    for (0..count) |i| {
        storeScalar(T, &dst[i], arr[i], peak);
    }
}

/// Convert `src_row[0..w]` into a padded f32 slice `dst[0..row_len]` for strip
/// `[x0, x0 + blk_w)` with left halo `rad` and right halo `rad + V`, clamping
/// out-of-range x coordinates to `[0, w - 1]`.
fn loadRowPadded(
    comptime T: type,
    dst: [*]f32,
    src_row: [*]const T,
    w: usize,
    x0: usize,
    rad: usize,
    row_len: usize,
) void {
    const left_pad: usize = if (x0 < rad) rad - x0 else 0;
    if (left_pad > 0) {
        const edge_l = loadScalar(T, src_row[0]);
        @memset(dst[0..left_pad], edge_l);
    }

    const src_start: usize = if (x0 >= rad) x0 - rad else 0;
    const avail: usize = w - src_start;
    const copy_len: usize = @min(row_len - left_pad, avail);

    const d = dst + left_pad;
    const s = src_row + src_start;
    if (comptime T == f32) {
        @memcpy(d[0..copy_len], s[0..copy_len]);
    } else {
        var i: usize = 0;
        while (i + V <= copy_len) : (i += V) {
            const sv: @Vector(V, T) = s[i..][0..V].*;
            const fv: F32V = switch (T) {
                u8, u16 => @floatFromInt(sv),
                f16 => @floatCast(sv),
                else => unreachable,
            };
            d[i..][0..V].* = fv;
        }
        while (i < copy_len) : (i += 1) {
            d[i] = loadScalar(T, s[i]);
        }
    }

    const right_start = left_pad + copy_len;
    if (right_start < row_len) {
        const edge_r = loadScalar(T, src_row[w - 1]);
        @memset(dst[right_start..row_len], edge_r);
    }
}

// ---------------------------------------------------------------------------
// Execution path
// ---------------------------------------------------------------------------

fn processTable(
    comptime T: type,
    comptime join: bool,
    plan: *const PlanePlan,
    peak: f32,
    srcp: [*]const T,
    refp: [*]const T,
    dstp: [*]T,
    w: usize,
    h: usize,
    src_stride: usize,
    ref_stride: usize,
    dst_stride: usize,
) error{OutOfMemory}!void {
    const rad: usize = plan.radius;
    const ring_h: usize = 2 * rad + 1;
    const max_blk: usize = @min(strip_w, w);
    const max_row_len: usize = 2 * rad + max_blk + V;
    const row_stride: usize = (max_row_len + 15) & ~@as(usize, 15);
    const layers: usize = if (comptime join) 2 else 1;
    const total_floats: usize = layers * ring_h * row_stride;

    var stack_buf: [stack_ring_floats]f32 align(64) = undefined;
    const heap_buf: ?[]f32 = if (total_floats > stack_ring_floats)
        try allocator.alloc(f32, total_floats)
    else
        null;
    defer if (heap_buf) |hb| allocator.free(hb);

    const ring_base: [*]f32 = if (heap_buf) |hb| hb.ptr else &stack_buf;
    const g_ring: [*]f32 = ring_base;
    const s_ring: [*]f32 = if (comptime join) ring_base + ring_h * row_stride else g_ring;

    const guidep: [*]const T = if (comptime join) refp else srcp;
    const guide_stride: usize = if (comptime join) ref_stride else src_stride;

    const row_groups = plan.row_groups;
    const taps = plan.taps;
    const sc_v: F32V = @splat(plan.sc_scaled);
    const peak_v: F32V = @splat(peak);
    const one_v: F32V = @splat(1.0);

    var g_ptrs: [2 * max_table_radius + 1][*]const f32 = undefined;
    var s_ptrs: [2 * max_table_radius + 1][*]const f32 = undefined;

    const hi: isize = @intCast(h);
    const init_rows: usize = @min(rad + 1, h);

    var x0: usize = 0;
    while (x0 < w) : (x0 += strip_w) {
        const blk_w: usize = @min(strip_w, w - x0);
        const row_len: usize = 2 * rad + blk_w + V;

        // Prime initial rows 0..min(rad, h - 1) into ring slots 0..init_rows.
        for (0..init_rows) |sy| {
            const slot_off = sy * row_stride;
            loadRowPadded(T, g_ring + slot_off, guidep + sy * guide_stride, w, x0, rad, row_len);
            if (comptime join) {
                loadRowPadded(T, s_ring + slot_off, srcp + sy * src_stride, w, x0, rad, row_len);
            }
        }

        var y: usize = 0;
        while (y < h) : (y += 1) {
            // Stream the newly entering bottom halo row y + rad into its ring slot.
            if (y > 0) {
                const enter_y = y + rad;
                if (enter_y < h) {
                    const slot_off = (enter_y % ring_h) * row_stride;
                    loadRowPadded(T, g_ring + slot_off, guidep + enter_y * guide_stride, w, x0, rad, row_len);
                    if (comptime join) {
                        loadRowPadded(T, s_ring + slot_off, srcp + enter_y * src_stride, w, x0, rad, row_len);
                    }
                }
            }

            const yi: isize = @intCast(y);
            const center_slot_off = (y % ring_h) * row_stride + rad;
            const g_center_row: [*]const f32 = g_ring + center_slot_off;
            const s_center_row: [*]const f32 = if (comptime join) s_ring + center_slot_off else g_center_row;

            for (row_groups, 0..) |rg, gi| {
                const sy: usize = @intCast(@min(@max(yi + rg.dy, 0), hi - 1));
                const slot_off = (sy % ring_h) * row_stride;
                g_ptrs[gi] = g_ring + slot_off;
                if (comptime join) {
                    s_ptrs[gi] = s_ring + slot_off;
                }
            }

            const dst_row = dstp + y * dst_stride + x0;
            var lx: usize = 0;
            while (lx < blk_w) : (lx += V) {
                const c: F32V = g_center_row[lx..][0..V].*;
                var num: F32V = if (comptime join) s_center_row[lx..][0..V].* else c;
                var den: F32V = one_v;

                for (row_groups, 0..) |rg, gi| {
                    const gr = g_ptrs[gi] + lx;
                    const sr = if (comptime join) s_ptrs[gi] + lx else gr;
                    const rtaps = taps[rg.start .. rg.start + rg.len];
                    for (rtaps) |tap| {
                        const off: usize = tap.dx_off;
                        const g: F32V = gr[off..][0..V].*;
                        const d = g - c;
                        const expo = simd.madd(F32V, d * d, sc_v, @splat(tap.sp_term));
                        const wv = vcl.exp2Bounded(5, expo);
                        const sv: F32V = if (comptime join) sr[off..][0..V].* else g;
                        num = simd.madd(F32V, wv, sv, num);
                        den += wv;
                    }
                }

                const res = num / den;
                if (lx + V <= blk_w) {
                    storeVec(T, dst_row + lx, res, peak_v);
                } else {
                    storePartial(T, dst_row + lx, blk_w - lx, res, peak);
                }
            }
        }
    }
}

pub fn processPlane(
    comptime T: type,
    comptime join: bool,
    cfg: *const Config,
    plane: usize,
    srcp: [*]const T,
    refp: [*]const T,
    dstp: [*]T,
    w: usize,
    h: usize,
    src_stride: usize,
    ref_stride: usize,
    dst_stride: usize,
) error{OutOfMemory}!void {
    const plan = &cfg.plans[plane];
    if (!plan.active) return;
    try processTable(T, join, plan, cfg.peak, srcp, refp, dstp, w, h, src_stride, ref_stride, dst_stride);
}

// ---------------------------------------------------------------------------
// Host-independent unit tests
// ---------------------------------------------------------------------------

fn oracleTablePlane(
    comptime T: type,
    comptime join: bool,
    plan: *const PlanePlan,
    peak: f32,
    srcp: [*]const T,
    refp: [*]const T,
    dstp: [*]T,
    w: usize,
    h: usize,
    src_stride: usize,
    ref_stride: usize,
    dst_stride: usize,
) void {
    const guidep = if (join) refp else srcp;
    const g_stride = if (join) ref_stride else src_stride;
    const rad: i32 = @intCast(plan.radius);
    const wi: i32 = @intCast(w);
    const hi: i32 = @intCast(h);

    for (0..h) |y| {
        const yi: i32 = @intCast(y);
        for (0..w) |x| {
            const xi: i32 = @intCast(x);
            const c: f64 = loadScalar(T, guidep[y * g_stride + x]);
            var num: f64 = loadScalar(T, srcp[y * src_stride + x]);
            var den: f64 = 1.0;

            for (plan.row_groups) |rg| {
                const sy: usize = @intCast(@min(@max(yi + rg.dy, 0), hi - 1));
                for (plan.taps[rg.start .. rg.start + rg.len]) |tap| {
                    const dx: i32 = @as(i32, @intCast(tap.dx_off)) - rad;
                    const sx: usize = @intCast(@min(@max(xi + dx, 0), wi - 1));
                    const g: f64 = loadScalar(T, guidep[sy * g_stride + sx]);
                    const d = g - c;
                    const expo = d * d * @as(f64, plan.sc_scaled) + @as(f64, tap.sp_term);
                    const wt = if (expo < -126.0) 0.0 else math.exp2(expo);
                    const s: f64 = if (join) loadScalar(T, srcp[sy * src_stride + sx]) else g;
                    num += wt * s;
                    den += wt;
                }
            }
            storeScalar(T, &dstp[y * dst_stride + x], @floatCast(num / den), peak);
        }
    }
}

fn fillPattern(comptime T: type, buf: []T, w: usize, h: usize, stride: usize, bits: u6, seed: u32) void {
    var st: u32 = seed;
    const peak_u: u32 = if (T == f16 or T == f32) 1 else (@as(u32, 1) << @as(u5, @intCast(bits))) - 1;
    for (0..h) |y| {
        for (0..w) |x| {
            st = st *% 1664525 +% 1013904223;
            const u: f32 = @as(f32, @floatFromInt(st >> 16)) / 65535.0;
            const grad: f32 = @as(f32, @floatFromInt(x + y * 3)) / @as(f32, @floatFromInt(w + h * 3));
            const v = @min(@max(0.7 * grad + 0.3 * u, 0.0), 1.0);
            buf[y * stride + x] = switch (T) {
                u8 => @intFromFloat(@round(v * 255.0)),
                u16 => @intFromFloat(@round(v * @as(f32, @floatFromInt(peak_u)))),
                f16 => @floatCast(v),
                f32 => v,
                else => unreachable,
            };
        }
    }
}

fn checkSimdVsOracle(comptime T: type, comptime join: bool, bits: u6, w: usize, h: usize, rad: u32, sig_s: f32, sig_c: f32) !void {
    const is_float = (T == f16 or T == f32);
    var cfg = try Config.init(
        .{ sig_s, sig_s, sig_s },
        .{ sig_c, sig_c, sig_c },
        .{ rad, rad, rad },
        .{ true, false, false },
        is_float,
        bits,
    );
    defer cfg.deinit();

    const s_stride = w + 7;
    const r_stride = w + 11;
    const d_stride = w + 5;
    const src = try allocator.alloc(T, h * s_stride);
    defer allocator.free(src);
    const ref = try allocator.alloc(T, h * r_stride);
    defer allocator.free(ref);
    const dst = try allocator.alloc(T, h * d_stride);
    defer allocator.free(dst);
    const exp = try allocator.alloc(T, h * d_stride);
    defer allocator.free(exp);

    @memset(src, switch (T) {
        u8, u16 => 0,
        f16, f32 => 0.0,
        else => unreachable,
    });
    @memset(ref, switch (T) {
        u8, u16 => 0,
        f16, f32 => 0.0,
        else => unreachable,
    });
    fillPattern(T, src, w, h, s_stride, bits, 0x1234567);
    fillPattern(T, ref, w, h, r_stride, bits, 0x7654321);

    try processPlane(T, join, &cfg, 0, src.ptr, ref.ptr, dst.ptr, w, h, s_stride, r_stride, d_stride);
    oracleTablePlane(T, join, &cfg.plans[0], cfg.peak, src.ptr, ref.ptr, exp.ptr, w, h, s_stride, r_stride, d_stride);

    for (0..h) |y| {
        for (0..w) |x| {
            const a = loadScalar(T, dst[y * d_stride + x]);
            const b = loadScalar(T, exp[y * d_stride + x]);
            const tol: f32 = switch (T) {
                u8, u16 => 1.0,
                f16 => 1e-3,
                f32 => 2e-6,
                else => unreachable,
            };
            try std.testing.expectApproxEqAbs(b, a, tol);
        }
    }
}

test "bilateral_direct SIMD matches f64 oracle across formats, ref, odd widths, and strides" {
    try checkSimdVsOracle(u8, false, 8, 73, 19, 9, 3.0, 0.05);
    try checkSimdVsOracle(u8, true, 8, 17, 13, 2, 1.0, 0.05);
    try checkSimdVsOracle(u16, false, 10, 65, 17, 6, 2.0, 0.03);
    try checkSimdVsOracle(u16, false, 16, 71, 21, 9, 3.0, 0.02);
    try checkSimdVsOracle(u16, true, 16, 33, 16, 9, 3.0, 0.04);
    try checkSimdVsOracle(f16, false, 16, 37, 11, 5, 2.0, 0.05);
    try checkSimdVsOracle(f16, true, 16, 19, 9, 3, 1.5, 0.05);
    try checkSimdVsOracle(f32, false, 32, 79, 23, 9, 3.0, 0.02);
    try checkSimdVsOracle(f32, true, 32, 1, 1, 9, 3.0, 0.02);
    try checkSimdVsOracle(f32, false, 32, 3, 2, 14, 4.0, 0.05);
}

test "bilateral_direct radius 128/129 narrow cutoff and broad rejection" {
    // Narrow sigma: r=128 and r=129 both truncate to the r=128 table and match bit-for-bit.
    var cfg128 = try Config.init(.{ 2.0, 0, 0 }, .{ 0.1, 0, 0 }, .{ 128, 1, 1 }, .{ true, false, false }, true, 32);
    defer cfg128.deinit();
    var cfg129 = try Config.init(.{ 2.0, 0, 0 }, .{ 0.1, 0, 0 }, .{ 129, 1, 1 }, .{ true, false, false }, true, 32);
    defer cfg129.deinit();
    try std.testing.expect(cfg128.plans[0].active);
    try std.testing.expect(cfg129.plans[0].active);

    var src: [16 * 32]f32 = @splat(0.0);
    src[0] = 1.0;
    src[16 * 32 - 1] = 0.8;
    var dst128: [16 * 32]f32 = undefined;
    var dst129: [16 * 32]f32 = undefined;
    try processPlane(f32, false, &cfg128, 0, &src, &src, &dst128, 32, 16, 32, 32, 32);
    try processPlane(f32, false, &cfg129, 0, &src, &src, &dst129, 32, 16, 32, 32, 32);
    try std.testing.expectEqualSlices(f32, &dst128, &dst129);

    // Broad sigma with radius > 128 is rejected up front.
    try std.testing.expectError(
        error.RadiusTooLarge,
        Config.init(.{ 48.0, 0, 0 }, .{ 0.25, 0, 0 }, .{ 129, 1, 1 }, .{ true, false, false }, true, 32),
    );
}
