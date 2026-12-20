//! Native Vulkan 1.4 Resample filter (Vulkan)
//! (libplacebo separable + polar EWA resampler with linearize, sigmoidize, antiring, and TDR band-splitting).

const std = @import("std");
const builtin = @import("builtin");
const math = std.math;
const vk = @import("vulkan");
const vapoursynth = @import("vapoursynth");
const vs = vapoursynth.vapoursynth4;
const ZAPI = vapoursynth.ZAPI;

const vkctx = @import("../vkctx.zig");
const vkutil = @import("../vkutil.zig");
const sh = @import("shared").resample;

const allocator = std.heap.c_allocator;
const spv_bytes = @embedFile("spv_resample");
const spv_polar_smem_bytes = @embedFile("spv_resample_polar_smem");

const libm = struct {
    extern "c" fn powf(x: f32, y: f32) f32;
    extern "c" fn expf(x: f32) f32;
    extern "c" fn log2f(x: f32) f32;
};

const besselJ1 = if (builtin.os.tag == .windows)
    struct {
        extern "c" fn _j1(x: f64) f64;
    }._j1
else
    struct {
        extern "c" fn j1(x: f64) f64;
    }.j1;

const SCALER_LUT_SIZE = 256;
const POLAR_CUTOFF: f32 = 1e-3;
const MAX_FILTER_RADIUS: f32 = 2048.0;
const ORTHO_MAX_ROW_SIZE: i32 = 4096;
const launch_tap_budget: usize = 30_000_000_000;
const radius_err = "Resample: effective filter radius too large (radius * blur * downscale ratio > 2048; check blur/src_width/src_height).";

const FilterCtx = struct {
    radius: f32,
    params: [2]f32,
};

const WeightFn = *const fn (f: *const FilterCtx, x: f64) f64;

const FilterFunction = struct {
    name: []const u8,
    weight: WeightFn,
    radius: f32,
    resizable: bool = false,
    params: [2]f32 = .{ 0, 0 },
    tunable: [2]bool = .{ false, false },
};

fn wBox(_: *const FilterCtx, _: f64) f64 {
    return 1.0;
}
fn wTriangle(f: *const FilterCtx, x: f64) f64 {
    return 1.0 - x / @as(f64, f.radius);
}
fn wHann(_: *const FilterCtx, x: f64) f64 {
    return 0.5 + 0.5 * @cos(math.pi * x);
}
fn wGaussian(f: *const FilterCtx, x: f64) f64 {
    return @exp(-2.0 * x * x / @as(f64, f.params[0]));
}
fn wSinc(_: *const FilterCtx, x_in: f64) f64 {
    if (x_in < 1e-8) return 1.0;
    const x = x_in * math.pi;
    return @sin(x) / x;
}
fn wJinc(_: *const FilterCtx, x_in: f64) f64 {
    if (x_in < 1e-8) return 1.0;
    const x = x_in * math.pi;
    return 2.0 * besselJ1(x) / x;
}
fn wCubic(f: *const FilterCtx, x: f64) f64 {
    const b: f64 = f.params[0];
    const c: f64 = f.params[1];
    const p0 = 6.0 - 2.0 * b;
    const p2 = -18.0 + 12.0 * b + 6.0 * c;
    const p3 = 12.0 - 9.0 * b - 6.0 * c;
    const q0 = 8.0 * b + 24.0 * c;
    const q1 = -12.0 * b - 48.0 * c;
    const q2 = 6.0 * b + 30.0 * c;
    const q3 = -b - 6.0 * c;
    if (x < 1.0) return (p0 + x * x * (p2 + x * p3)) / p0;
    return (q0 + x * (q1 + x * (q2 + x * q3))) / p0;
}
fn wSpline16(_: *const FilterCtx, x: f64) f64 {
    if (x < 1.0) return ((x - 9.0 / 5.0) * x - 1.0 / 5.0) * x + 1.0;
    return ((-1.0 / 3.0 * (x - 1.0) + 4.0 / 5.0) * (x - 1.0) - 7.0 / 15.0) * (x - 1.0);
}
fn wSpline36(_: *const FilterCtx, x: f64) f64 {
    if (x < 1.0) return ((13.0 / 11.0 * x - 453.0 / 209.0) * x - 3.0 / 209.0) * x + 1.0;
    if (x < 2.0) return ((-6.0 / 11.0 * (x - 1.0) + 270.0 / 209.0) * (x - 1.0) - 156.0 / 209.0) * (x - 1.0);
    return ((1.0 / 11.0 * (x - 2.0) - 45.0 / 209.0) * (x - 2.0) + 26.0 / 209.0) * (x - 2.0);
}
fn wSpline64(_: *const FilterCtx, x: f64) f64 {
    if (x < 1.0) return ((49.0 / 41.0 * x - 6387.0 / 2911.0) * x - 3.0 / 2911.0) * x + 1.0;
    if (x < 2.0) return ((-24.0 / 41.0 * (x - 1.0) + 4032.0 / 2911.0) * (x - 1.0) - 2328.0 / 2911.0) * (x - 1.0);
    if (x < 3.0) return ((6.0 / 41.0 * (x - 2.0) - 1008.0 / 2911.0) * (x - 2.0) + 582.0 / 2911.0) * (x - 2.0);
    return ((-1.0 / 41.0 * (x - 3.0) + 168.0 / 2911.0) * (x - 3.0) - 97.0 / 2911.0) * (x - 3.0);
}

const ff_box = FilterFunction{ .name = "box", .weight = wBox, .radius = 1.0, .resizable = true };
const ff_triangle = FilterFunction{ .name = "triangle", .weight = wTriangle, .radius = 1.0, .resizable = true };
const ff_hann = FilterFunction{ .name = "hann", .weight = wHann, .radius = 1.0 };
const ff_gaussian = FilterFunction{ .name = "gaussian", .weight = wGaussian, .radius = 2.0, .resizable = true, .params = .{ 1.0, 0 }, .tunable = .{ true, false } };
const ff_sinc = FilterFunction{ .name = "sinc", .weight = wSinc, .radius = 1.0, .resizable = true };
const ff_jinc = FilterFunction{ .name = "jinc", .weight = wJinc, .radius = 1.2196698912665045, .resizable = true };
const ff_cubic = FilterFunction{ .name = "cubic", .weight = wCubic, .radius = 2.0, .params = .{ 1.0, 0.0 }, .tunable = .{ true, true } };
const ff_hermite = FilterFunction{ .name = "hermite", .weight = wCubic, .radius = 1.0, .params = .{ 0.0, 0.0 } };
const ff_spline16 = FilterFunction{ .name = "spline16", .weight = wSpline16, .radius = 2.0 };
const ff_spline36 = FilterFunction{ .name = "spline36", .weight = wSpline36, .radius = 3.0 };
const ff_spline64 = FilterFunction{ .name = "spline64", .weight = wSpline64, .radius = 4.0 };

const USAGE_UP: u8 = 1 << 0;
const USAGE_DOWN: u8 = 1 << 1;
const USAGE_MIXING: u8 = 1 << 2;
const USAGE_SCALING: u8 = USAGE_UP | USAGE_DOWN;
const USAGE_ALL: u8 = USAGE_SCALING | USAGE_MIXING;

const M_SQRT2: f64 = 1.41421356237309504880;
const JINC_ZERO3: f32 = 3.2383154841662362076499;
const JINC_ZERO4: f32 = 4.2410628637960698819573;

const FilterConfig = struct {
    name: []const u8,
    kernel: *const FilterFunction,
    window: ?*const FilterFunction = null,
    radius: f32 = 0,
    params: [2]f32 = .{ 0, 0 },
    wparams: [2]f32 = .{ 0, 0 },
    clamp: f32 = 0,
    blur: f32 = 0,
    taper: f32 = 0,
    antiring: f32 = 0,
    polar: bool = false,
    allowed: u8,
};

const robidoux_b: f32 = @floatCast(12.0 / (19.0 + 9.0 * M_SQRT2));
const robidoux_c: f32 = @floatCast(113.0 / (58.0 + 216.0 * M_SQRT2));
const robidouxsharp_b: f32 = @floatCast(6.0 / (13.0 + 7.0 * M_SQRT2));
const robidouxsharp_c: f32 = @floatCast(7.0 / (2.0 + 12.0 * M_SQRT2));

const filter_configs = [_]FilterConfig{
    .{ .name = "bilinear", .kernel = &ff_triangle, .allowed = USAGE_ALL },
    .{ .name = "triangle", .kernel = &ff_triangle, .allowed = USAGE_SCALING },
    .{ .name = "linear", .kernel = &ff_triangle, .allowed = USAGE_MIXING },
    .{ .name = "nearest", .kernel = &ff_box, .radius = 0.5, .allowed = USAGE_UP },
    .{ .name = "spline16", .kernel = &ff_spline16, .allowed = USAGE_ALL },
    .{ .name = "spline36", .kernel = &ff_spline36, .allowed = USAGE_ALL },
    .{ .name = "spline64", .kernel = &ff_spline64, .allowed = USAGE_ALL },
    .{ .name = "lanczos", .kernel = &ff_sinc, .window = &ff_sinc, .radius = 3.0, .allowed = USAGE_ALL },
    .{ .name = "ewa_lanczos", .kernel = &ff_jinc, .window = &ff_jinc, .radius = JINC_ZERO3, .polar = true, .allowed = USAGE_SCALING },
    .{ .name = "ewa_lanczossharp", .kernel = &ff_jinc, .window = &ff_jinc, .radius = JINC_ZERO3, .blur = 0.98125058372237073562493, .polar = true, .allowed = USAGE_SCALING },
    .{ .name = "ewa_lanczos4sharpest", .kernel = &ff_jinc, .window = &ff_jinc, .radius = JINC_ZERO4, .blur = 0.88451209326050047745788, .antiring = 0.8, .polar = true, .allowed = USAGE_SCALING },
    .{ .name = "bicubic", .kernel = &ff_cubic, .params = .{ 1.0, 0.0 }, .allowed = USAGE_SCALING },
    .{ .name = "cubic", .kernel = &ff_cubic, .params = .{ 1.0, 0.0 }, .allowed = USAGE_MIXING },
    .{ .name = "hermite", .kernel = &ff_hermite, .allowed = USAGE_ALL },
    .{ .name = "gaussian", .kernel = &ff_gaussian, .params = .{ 1.0, 0 }, .allowed = USAGE_ALL },
    .{ .name = "mitchell", .kernel = &ff_cubic, .params = .{ 1.0 / 3.0, 1.0 / 3.0 }, .allowed = USAGE_ALL },
    .{ .name = "mitchell_clamp", .kernel = &ff_cubic, .params = .{ 1.0 / 3.0, 1.0 / 3.0 }, .clamp = 1.0, .allowed = USAGE_ALL },
    .{ .name = "sinc", .kernel = &ff_sinc, .radius = 2.0, .allowed = USAGE_ALL },
    .{ .name = "ginseng", .kernel = &ff_sinc, .window = &ff_jinc, .radius = 3.0, .allowed = USAGE_ALL },
    .{ .name = "ewa_jinc", .kernel = &ff_jinc, .radius = JINC_ZERO3, .polar = true, .allowed = USAGE_SCALING },
    .{ .name = "ewa_ginseng", .kernel = &ff_jinc, .window = &ff_sinc, .radius = JINC_ZERO3, .polar = true, .allowed = USAGE_SCALING },
    .{ .name = "ewa_hann", .kernel = &ff_jinc, .window = &ff_hann, .radius = JINC_ZERO3, .polar = true, .allowed = USAGE_SCALING },
    .{ .name = "ewa_hanning", .kernel = &ff_jinc, .window = &ff_hann, .radius = JINC_ZERO3, .polar = true, .allowed = USAGE_SCALING },
    .{ .name = "catmull_rom", .kernel = &ff_cubic, .params = .{ 0.0, 0.5 }, .allowed = USAGE_ALL },
    .{ .name = "robidoux", .kernel = &ff_cubic, .params = .{ robidoux_b, robidoux_c }, .allowed = USAGE_ALL },
    .{ .name = "robidouxsharp", .kernel = &ff_cubic, .params = .{ robidouxsharp_b, robidouxsharp_c }, .allowed = USAGE_ALL },
    .{ .name = "ewa_robidoux", .kernel = &ff_cubic, .params = .{ robidoux_b, robidoux_c }, .polar = true, .allowed = USAGE_SCALING },
    .{ .name = "ewa_robidouxsharp", .kernel = &ff_cubic, .params = .{ robidouxsharp_b, robidouxsharp_c }, .polar = true, .allowed = USAGE_SCALING },
};

fn findFilterConfig(name: []const u8) ?*const FilterConfig {
    for (&filter_configs) |*c| {
        if ((c.allowed & USAGE_SCALING) != USAGE_SCALING) continue;
        if (std.mem.eql(u8, name, c.name)) return c;
    }
    return null;
}

const ResolvedConfig = struct {
    kernel: FilterFunction,
    window: ?*const FilterFunction,
    radius: f32,
    params: [2]f32,
    wparams: [2]f32,
    clamp: f32,
    blur: f32,
    taper: f32,
    polar: bool,
};

fn radiusBound(c: *const ResolvedConfig) f32 {
    const r: f32 = if (c.radius != 0 and c.kernel.resizable) c.radius else c.kernel.radius;
    return if (c.blur > 0.0) r * c.blur else r;
}

fn plFilterSample(c: *const ResolvedConfig, x_in: f64) f64 {
    const radius: f32 = radiusBound(c);
    const x = @abs(x_in);
    if (x > @as(f64, radius)) return 0.0;

    var kx: f64 = if (x <= @as(f64, c.taper))
        0.0
    else
        (x - @as(f64, c.taper)) / (1.0 - @as(f64, c.taper / radius));
    if (c.blur > 0.0) kx /= @as(f64, c.blur);

    const kctx = FilterCtx{
        .radius = radius,
        .params = .{
            if (c.kernel.tunable[0]) c.params[0] else c.kernel.params[0],
            if (c.kernel.tunable[1]) c.params[1] else c.kernel.params[1],
        },
    };
    var k = c.kernel.weight(&kctx, kx);

    if (c.window) |w| {
        const wx: f64 = x / @as(f64, radius) * @as(f64, w.radius);
        const wctx = FilterCtx{
            .radius = w.radius,
            .params = .{
                if (w.tunable[0]) c.wparams[0] else w.params[0],
                if (w.tunable[1]) c.wparams[1] else w.params[1],
            },
        };
        k *= w.weight(&wctx, wx);
    }

    return if (k < 0) (1.0 - @as(f64, c.clamp)) * k else k;
}

fn filterCutoffs(c: *const ResolvedConfig, cutoff: f32, out_radius: *f32, out_radius_zero: *f32) void {
    const bound: f32 = radiusBound(c);
    var prev: f32 = 0.0;
    var fprev: f32 = @floatCast(plFilterSample(c, prev));
    var found_root = false;

    const step: f32 = 1e-2;
    var x: f32 = 0.0;
    while (x < bound + step) : (x += step) {
        const fx: f32 = @floatCast(plFilterSample(c, x));
        if ((fprev > cutoff and fx <= cutoff) or (fprev < -cutoff and fx >= -cutoff)) {
            var root: f32 = x - fx * (x - prev) / (fx - fprev);
            root = @min(root, bound);
            out_radius.* = root;
            if (!found_root) out_radius_zero.* = root;
            found_root = true;
        }
        prev = x;
        fprev = fx;
    }

    if (!found_root) {
        out_radius.* = bound;
        out_radius_zero.* = bound;
    }
}

const GeneratedFilter = struct {
    radius: f32,
    radius_zero: f32,
    row_size: i32 = 0,
    row_stride: i32 = 0,
    clamped_from: ?i32 = null,
    weights: []f32,
};

fn generateFilter(c: *const ResolvedConfig, cutoff: f32, max_row_size: i32) !GeneratedFilter {
    var f: GeneratedFilter = .{
        .radius = 0,
        .radius_zero = 0,
        .weights = &.{},
    };
    filterCutoffs(c, cutoff, &f.radius, &f.radius_zero);

    if (c.polar) {
        const w = try allocator.alloc(f32, SCALER_LUT_SIZE);
        for (0..SCALER_LUT_SIZE) |i| {
            const x: f32 = f.radius * @as(f32, @floatFromInt(i)) / @as(f32, SCALER_LUT_SIZE - 1);
            w[i] = @floatCast(plFilterSample(c, x));
            if (!math.isFinite(w[i])) {
                allocator.free(w);
                return error.DegenerateFilter;
            }
        }
        if (!(f.radius_zero > math.sqrt1_2 + 1e-3)) {
            allocator.free(w);
            return error.DegenerateFilter;
        }
        f.weights = w;
        return f;
    }

    const r_ceil: i32 = @intFromFloat(@ceil(f.radius));
    var row_size: i32 = r_ceil * 2;
    if (max_row_size > 0 and row_size > max_row_size) {
        f.clamped_from = row_size;
        row_size = max_row_size;
    }
    const row_stride: i32 = (row_size + 3) & ~@as(i32, 3);
    f.row_size = row_size;
    f.row_stride = row_stride;

    const n: usize = @intCast(row_stride);
    const w = try allocator.alloc(f32, SCALER_LUT_SIZE * n);
    @memset(w, 0);

    for (0..SCALER_LUT_SIZE) |i| {
        const offset: f64 = @as(f64, @floatFromInt(i)) / @as(f64, SCALER_LUT_SIZE - 1);
        const row = w[i * n ..][0..n];
        var wsum: f64 = 0.0;
        const base: i32 = @divTrunc(row_size, 2) - 1;
        const center: f64 = @as(f64, @floatFromInt(base)) + offset;
        for (0..@intCast(row_size)) |j| {
            const ww = plFilterSample(c, @as(f64, @floatFromInt(j)) - center);
            row[j] = @floatCast(ww);
            wsum += ww;
        }
        if (!math.isFinite(wsum) or wsum == 0) {
            allocator.free(w);
            return error.DegenerateFilter;
        }
        var abs_sum: f64 = 0;
        var kept: f64 = 0;
        for (0..@intCast(row_size)) |j| {
            const v = @as(f64, row[j]) / wsum;
            row[j] = @floatCast(v);
            abs_sum += @abs(v);
            kept += @abs(@as(f64, row[j]));
        }
        if (kept == 0) {
            abs_sum = 0;
            kept = 0;
            for (0..@intCast(row_size)) |j| {
                const v = plFilterSample(c, @as(f64, @floatFromInt(j)) - center) / wsum;
                row[j] = @floatCast(v);
                abs_sum += @abs(v);
                kept += @abs(@as(f64, row[j]));
            }
        }
        if (kept == 0 or !(abs_sum <= 1e3)) {
            allocator.free(w);
            return error.DegenerateFilter;
        }
    }

    if (f.radius == f.radius_zero) {
        for (0..SCALER_LUT_SIZE) |i| {
            const row = w[i * n ..][0..n];
            var j: usize = 0;
            while (j < @as(usize, @intCast(row_size))) : (j += 2) {
                const w0 = row[j];
                const w1 = row[j + 1];
                row[j] = w0 + w1;
                row[j + 1] = if (w0 + w1 == 0) 0 else w1 / (w0 + w1);
            }
            while (j < n) : (j += 1)
                row[j] = if (j >= 4) row[j - 4] else 0;
        }
    }

    f.weights = w;
    return f;
}

const PL_COLOR_SDR_WHITE: f32 = 203.0;
const PL_COLOR_HDR_BLACK: f32 = 1e-6;
const PL_COLOR_HLG_PEAK: f32 = 1000.0;
const PL_COLOR_SDR_CONTRAST: f32 = 1000.0;

const TRC_UNKNOWN = 0;
const TRC_BT_1886 = 1;
const TRC_SRGB = 2;
const TRC_LINEAR = 3;
const TRC_GAMMA18 = 4;
const TRC_GAMMA20 = 5;
const TRC_GAMMA22 = 6;
const TRC_GAMMA24 = 7;
const TRC_GAMMA26 = 8;
const TRC_GAMMA28 = 9;
const TRC_PRO_PHOTO = 10;
const TRC_ST428 = 11;
const TRC_PQ = 12;
const TRC_HLG = 13;
const TRC_V_LOG = 14;
const TRC_S_LOG1 = 15;
const TRC_S_LOG2 = 16;
const TRC_SCRGB = 17;
const TRC_COUNT = 18;

const PQ_M1: f32 = 2610.0 / 4096.0 * 1.0 / 4.0;
const PQ_M2: f32 = 2523.0 / 4096.0 * 128.0;
const PQ_C1: f32 = 3424.0 / 4096.0;
const PQ_C2: f32 = 2413.0 / 4096.0 * 32.0;
const PQ_C3: f32 = 2392.0 / 4096.0 * 32.0;
const HLG_A: f32 = 0.17883277;
const HLG_B: f32 = 0.28466892;
const HLG_C: f32 = 0.55991073;
const HLG_REF: f32 = 1000.0 / PL_COLOR_SDR_WHITE;
const HLG_75: f32 = 3.17955;
const VLOG_B: f32 = 0.00873;
const VLOG_C: f32 = 0.241514;
const VLOG_D: f32 = 0.598206;
const SLOG_A: f32 = 0.432699;
const SLOG_B: f32 = 0.037584;
const SLOG_C: f32 = 0.616596 + 0.03;
const SLOG_P: f32 = 3.538813;
const SLOG_Q: f32 = 0.030001;
const SLOG_K2: f32 = 155.0 / 219.0;

fn nominalPeak(trc: i32) f32 {
    return switch (trc) {
        TRC_SCRGB, TRC_PQ => 10000.0 / PL_COLOR_SDR_WHITE,
        TRC_HLG => 12.0 / HLG_75,
        TRC_V_LOG => 46.0855,
        TRC_S_LOG1 => 6.52,
        TRC_S_LOG2 => 9.212,
        else => 1.0,
    };
}
fn hdrNitsToNorm(x_in: f32) f32 {
    if (x_in == 0) return 0;
    return @max(x_in, 0.0) / PL_COLOR_SDR_WHITE;
}
fn hdrPqToNorm(x_in: f32) f32 {
    if (x_in == 0) return 0;
    var x = @max(x_in, 0.0);
    x = libm.powf(x, 1.0 / PQ_M2);
    x = @max(x - PQ_C1, 0.0) / (PQ_C2 - PQ_C3 * x);
    x = libm.powf(x, 1.0 / PQ_M1);
    return (x * 10000.0) / PL_COLOR_SDR_WHITE;
}
fn nominalLuma(trc: i32, user_min_luma: f32, out_min: *f32, out_max: *f32) void {
    var min_luma: f32 = hdrNitsToNorm(user_min_luma);
    var max_luma: f32 = 0;
    const hdr_min: f32 = hdrNitsToNorm(PL_COLOR_HDR_BLACK);
    const hdr_max: f32 = hdrPqToNorm(1.0);
    min_luma = if (min_luma != 0) math.clamp(min_luma, hdr_min, hdr_max) else 0;
    if (min_luma >= hdr_max) {
        min_luma = 0;
        max_luma = 0;
    }
    if (max_luma == 0) {
        max_luma = if (trc == TRC_HLG) hdrNitsToNorm(PL_COLOR_HLG_PEAK) else nominalPeak(trc);
    }
    if (min_luma == 0) {
        min_luma = if (nominalPeak(trc) > 1.0) hdr_min else hdrNitsToNorm((max_luma * PL_COLOR_SDR_WHITE) / PL_COLOR_SDR_CONTRAST);
    }
    out_min.* = min_luma;
    out_max.* = max_luma;
}
fn signalBlack(min: f32) f32 {
    return if (min <= hdrNitsToNorm(PL_COLOR_HDR_BLACK)) 0 else min;
}
fn isBlackScaled(trc: i32) bool {
    return switch (trc) {
        TRC_UNKNOWN, TRC_SRGB, TRC_LINEAR, TRC_GAMMA18, TRC_GAMMA20, TRC_GAMMA22, TRC_GAMMA24, TRC_GAMMA26, TRC_GAMMA28, TRC_PRO_PHOTO, TRC_ST428, TRC_HLG => true,
        else => false,
    };
}
fn bt709LumaR() f32 {
    const rx: f32 = 0.640;
    const ry: f32 = 0.330;
    const gx: f32 = 0.300;
    const gy: f32 = 0.600;
    const bx: f32 = 0.150;
    const by: f32 = 0.060;
    const wx: f32 = 0.3127;
    const wy: f32 = 0.3290;
    const X = [4]f32{ rx / ry, gx / gy, bx / by, wx / wy };
    const Z = [4]f32{ (1 - rx - ry) / ry, (1 - gx - gy) / gy, (1 - bx - by) / by, (1 - wx - wy) / wy };
    const m00: f64 = X[0];
    const m01: f64 = X[1];
    const m02: f64 = X[2];
    const m10: f64 = 1;
    const m11: f64 = 1;
    const m12: f64 = 1;
    const m20: f64 = Z[0];
    const m21: f64 = Z[1];
    const m22: f64 = Z[2];
    const a00 = m11 * m22 - m21 * m12;
    const a01 = -(m01 * m22 - m21 * m02);
    const a02 = m01 * m12 - m11 * m02;
    const inv_det = 1.0 / (m00 * a00 + m10 * a01 + m20 * a02);
    const r0: f32 = @floatCast(inv_det * a00);
    const r1: f32 = @floatCast(inv_det * a01);
    const r2: f32 = @floatCast(inv_det * a02);
    return r0 * X[3] + r1 * 1.0 + r2 * Z[3];
}
fn f6(x: f64) f32 {
    var buf: [64]u8 = undefined;
    const s = std.fmt.bufPrint(&buf, "{d:.6}", .{x}) catch unreachable;
    return std.fmt.parseFloat(f32, s) catch unreachable;
}
fn foldDiv(a: f64, b: f64) f32 {
    return @floatCast(a / b);
}

fn fillTrcParams(
    trc: i32,
    linearize: bool,
    sigm: bool,
    csp_min: f32,
    csp_max: f32,
    sig_offset: f32,
    sig_scale: f32,
    sig_slope: f32,
    lin_scale_out: *bool,
    delin_scale_out: *bool,
) [24]f32 {
    var p: [24]f32 = @splat(0.0);
    lin_scale_out.* = false;
    delin_scale_out.* = false;

    if (linearize) {
        const cmin: f64 = csp_min;
        const cmax: f64 = csp_max;
        switch (trc) {
            TRC_SRGB => {
                p[0] = foldDiv(1.0, 12.92);
                p[1] = foldDiv(1.0, 2.4);
            },
            TRC_BT_1886 => {
                const lb = libm.powf(csp_min, 1.0 / 2.4);
                const lw = libm.powf(csp_max, 1.0 / 2.4);
                const a = libm.powf(lw - lb, 2.4);
                const b = lb / (lw - lb);
                p[0] = a;
                p[1] = b;
                p[2] = @floatCast(1.0 / @as(f64, a));
                p[3] = foldDiv(1.0, 2.4);
            },
            TRC_UNKNOWN, TRC_GAMMA22 => {
                p[0] = 2.2;
                p[1] = foldDiv(1.0, 2.2);
            },
            TRC_GAMMA18 => {
                p[0] = 1.8;
                p[1] = foldDiv(1.0, 1.8);
            },
            TRC_GAMMA20 => {
                p[0] = 2.0;
                p[1] = foldDiv(1.0, 2.0);
            },
            TRC_GAMMA24 => {
                p[0] = 2.4;
                p[1] = foldDiv(1.0, 2.4);
            },
            TRC_GAMMA26 => {
                p[0] = 2.6;
                p[1] = foldDiv(1.0, 2.6);
            },
            TRC_GAMMA28 => {
                p[0] = 2.8;
                p[1] = foldDiv(1.0, 2.8);
            },
            TRC_PRO_PHOTO => {
                p[0] = foldDiv(1.0, 16.0);
                p[1] = foldDiv(1.0, 1.8);
            },
            TRC_ST428 => {
                p[0] = foldDiv(52.37, 48.0);
                p[1] = foldDiv(48.0, 52.37);
                p[2] = foldDiv(1.0, 2.6);
            },
            TRC_PQ => {
                p[0] = @floatCast(1.0 / @as(f64, f6(PQ_M2)));
                p[1] = f6(PQ_C1);
                p[2] = f6(PQ_C2);
                p[3] = f6(PQ_C3);
                p[4] = @floatCast(1.0 / @as(f64, f6(PQ_M1)));
                p[5] = f6(10000.0 / @as(f64, PL_COLOR_SDR_WHITE));
                p[6] = @floatCast(1.0 / @as(f64, f6(10000.0 / @as(f64, PL_COLOR_SDR_WHITE))));
                p[7] = f6(PQ_M1);
                p[8] = f6(PQ_M2);
            },
            TRC_HLG => {
                const y: f32 = 1.2 * libm.powf(1.111, libm.log2f(csp_max / HLG_REF));
                const b: f32 = @sqrt(3.0 * libm.powf(csp_min / csp_max, 1.0 / y));
                p[0] = @floatCast(1.0 - @as(f64, b));
                p[1] = b;
                p[2] = f6(HLG_C);
                p[3] = @floatCast(1.0 / @as(f64, f6(HLG_A)));
                p[4] = f6(HLG_B);
                p[5] = csp_max;
                p[6] = @floatCast(@as(f64, y) - 1.0);
                p[7] = bt709LumaR();
                p[8] = @floatCast(1.0 / cmax);
                p[9] = @floatCast((1.0 - @as(f64, y)) / @as(f64, y));
                p[10] = f6(HLG_A);
                p[11] = @floatCast(1.0 / (1.0 - @as(f64, b)));
                p[12] = @floatCast(-@as(f64, b) / (1.0 - @as(f64, b)));
            },
            TRC_V_LOG => {
                p[0] = f6(VLOG_D);
                p[1] = @floatCast(1.0 / @as(f64, f6(VLOG_C)));
                p[2] = f6(VLOG_B);
                p[3] = foldDiv(1.0, 5.6);
                p[4] = f6(@as(f64, VLOG_C) / @log(@as(f64, 10.0)));
            },
            TRC_S_LOG1, TRC_S_LOG2 => {
                p[0] = f6(SLOG_C);
                p[1] = @floatCast(1.0 / @as(f64, f6(SLOG_A)));
                p[2] = f6(SLOG_B);
                p[3] = f6(@as(f64, SLOG_A) / @log(@as(f64, 10.0)));
                if (trc == TRC_S_LOG2) {
                    p[4] = @floatCast(1.0 / @as(f64, f6(SLOG_K2)));
                    p[5] = f6(SLOG_Q);
                    p[6] = @floatCast(1.0 / @as(f64, f6(SLOG_P)));
                    p[7] = f6(SLOG_K2);
                    p[8] = f6(SLOG_P);
                }
            },
            TRC_SCRGB => {
                p[0] = f6(80.0 / @as(f64, PL_COLOR_SDR_WHITE));
                p[1] = f6(@as(f64, PL_COLOR_SDR_WHITE) / 80.0);
            },
            else => {},
        }
        const scale_out_trc = switch (trc) {
            TRC_SRGB, TRC_UNKNOWN, TRC_GAMMA18, TRC_GAMMA20, TRC_GAMMA22, TRC_GAMMA24, TRC_GAMMA26, TRC_GAMMA28, TRC_PRO_PHOTO, TRC_ST428 => true,
            else => false,
        };
        const scaled = csp_max != 1.0 or csp_min != 0.0;
        lin_scale_out.* = scale_out_trc and scaled;
        if (lin_scale_out.*) {
            p[13] = @floatCast(cmax - cmin);
            p[14] = csp_min;
        }
        delin_scale_out.* = isBlackScaled(trc) and trc != TRC_HLG and scaled;
        if (delin_scale_out.*) {
            p[15] = @floatCast(1.0 / (cmax - cmin));
            p[16] = @floatCast(-cmin / (cmax - cmin));
        }
    }
    if (sigm) {
        const bias: f64 = @log(@as(f64, sig_offset) / (1.0 - @as(f64, sig_offset)));
        p[17] = sig_offset;
        p[18] = sig_scale;
        p[19] = sig_slope;
        p[20] = @floatCast(1.0 / @as(f64, sig_slope));
        p[21] = @floatCast(1.0 / @as(f64, sig_scale));
        p[22] = @floatCast(bias);
        p[23] = @floatCast(1.0 / (1.0 + @exp(-bias)));
    }
    return p;
}

const PlaneCfg = struct {
    sw: i32,
    sh: i32,
    dw: i32,
    dh: i32,
    tstride: i32,
    sxf: f32,
    syf: f32,
    srcw_eff: f32,
    srch_eff: f32,
    // Polar fields
    p_radius: f32 = 0,
    p_radius_zero: f32 = 0,
    p_bound: i32 = 0,
    p_use_smem: bool = false,
    p_px_stride: u32 = 0,
    p_py_stride: u32 = 0,
    p_delta_sx: u32 = 0,
    p_delta_sy: u32 = 0,
    p_lut: ?vkutil.FilterBuffer = null,
    // Separable fields
    nv: u32 = 0,
    lutwv: u32 = 0,
    nh: u32 = 0,
    lutwh: u32 = 0,
    lut_v: ?vkutil.FilterBuffer = null,
    lut_h: ?vkutil.FilterBuffer = null,
    // Pipelines
    pipe_v: vk.Pipeline = .null,
    pipe_h: vk.Pipeline = .null,
    pipe_polar: vk.Pipeline = .null,

    fn deinit(self: *PlaneCfg, ctx: *const vkctx.VkCtx) void {
        ctx.destroyPipeline(self.pipe_v);
        ctx.destroyPipeline(self.pipe_h);
        ctx.destroyPipeline(self.pipe_polar);
        if (self.p_lut) |*b| b.deinit();
        if (self.lut_v) |*b| b.deinit();
        if (self.lut_h) |*b| b.deinit();
        self.pipe_v = .null;
        self.pipe_h = .null;
        self.pipe_polar = .null;
        self.p_lut = null;
        self.lut_v = null;
        self.lut_h = null;
    }
};

const Data = struct {
    node: ?*vs.Node = null,
    vi_out: vs.VideoInfo = undefined,
    ctx: ?*vkctx.VkCtx = null,
    pool: ?vkutil.ExecPool = null,
    layout: vk.PipelineLayout = .null,

    fmt: sh.SampleFormat = .f32,
    polar: bool = false,
    prep: bool = false,
    antiring: f32 = 0,
    n_planes: usize = 0,
    n_cfg: usize = 0,
    plane_cfg: [3]usize = @splat(0),
    cfgs: [2]PlaneCfg = undefined,

    pipe_prep: vk.Pipeline = .null,
    trc_buf: ?vkutil.FilterBuffer = null,

    fn deinit(self: *Data, vsapi: *const vs.API) void {
        const drained = if (self.pool) |p| p.drainForTeardown() else true;
        if (drained) {
            if (self.ctx) |ctx| {
                ctx.destroyPipeline(self.pipe_prep);
                for (self.cfgs[0..self.n_cfg]) |*c| c.deinit(ctx);
                if (self.trc_buf) |*b| b.deinit();
                ctx.destroyPipelineLayout(self.layout);
                vkctx.release(ctx);
            }
            if (self.pool) |p| p.free();
        }
        if (self.node) |n| vsapi.freeNode.?(n);
    }
};

fn dispatchBanded(
    ctx: *const vkctx.VkCtx,
    cmd: vk.CommandBuffer,
    layout: vk.PipelineLayout,
    pipe: vk.Pipeline,
    base_push: sh.Push,
    gw: u32,
    gh: u32,
    bx: u32,
    by: u32,
    taps: usize,
) void {
    const dev = ctx.dev;
    dev.cmdBindPipeline(cmd, .compute, pipe);
    const gx = vkutil.ceilDiv(gw, bx);
    const row_cost = @max(@as(usize, 1), taps * @as(usize, gx) * @as(usize, bx));
    const band_rows: u32 = @intCast(@max(@as(usize, by), (launch_tap_budget / row_cost) / by * by));
    var y0: u32 = 0;
    while (y0 < gh) : (y0 += band_rows) {
        var push = base_push;
        push.y_off = y0;
        vkutil.pushConstants(ctx, cmd, layout, push);
        const h_rem = @min(band_rows, gh - y0);
        dev.cmdDispatch(cmd, gx, vkutil.ceilDiv(h_rem, by), 1);
    }
}

fn getFrame(
    n: c_int,
    activation_reason: vs.ActivationReason,
    instance_data: ?*anyopaque,
    _: ?*?*anyopaque,
    frame_ctx: ?*vs.FrameContext,
    core: ?*vs.Core,
    vsapi: ?*const vs.API,
) callconv(.c) ?*const vs.Frame {
    const d: *Data = @ptrCast(@alignCast(instance_data));
    const zapi = ZAPI.init(vsapi, core, frame_ctx);

    if (activation_reason == .Initial) {
        zapi.requestFrameFilter(n, d.node);
        return null;
    }
    if (activation_reason != .AllFramesReady) return null;

    const src = zapi.getFrameFilter(n, d.node) orelse return null;
    defer zapi.freeFrame(src);

    const ctx = d.ctx.?;
    const dst = ctx.vkapi.newGPUVideoFrame.?(&d.vi_out.format, d.vi_out.width, d.vi_out.height, src, core).?;
    var keep_dst = false;
    defer if (!keep_dst) zapi.freeFrame(dst);

    const bps: usize = d.fmt.bytesPerSample();
    var src_addr: [3]u64 = @splat(0);
    var dst_addr: [3]u64 = @splat(0);
    var src_stride: [3]i32 = @splat(0);
    var dst_stride: [3]i32 = @splat(0);

    var prep_off: [3]u64 = @splat(0);
    var prep_total: u64 = 0;
    var tmp_off: [3]u64 = @splat(0);
    var tmp_total: u64 = 0;

    for (0..d.n_planes) |p| {
        const pi: c_int = @intCast(p);
        const cfg = d.cfgs[d.plane_cfg[p]];
        const sp = vkutil.resolveGpuPlane(ctx, zapi, src, pi, bps);
        const dp = vkutil.resolveGpuPlane(ctx, zapi, dst, pi, bps);
        src_addr[p] = sp.addr;
        dst_addr[p] = dp.addr;
        src_stride[p] = @intCast(sp.stride_elems);
        dst_stride[p] = @intCast(dp.stride_elems);

        if (d.prep) {
            prep_off[p] = prep_total;
            const pbytes: u64 = @as(u64, @intCast(cfg.sh)) * sp.stride_bytes;
            prep_total += std.mem.alignForward(u64, pbytes, 256);
        }
        if (!d.polar) {
            tmp_off[p] = tmp_total;
            const tbytes: u64 = @as(u64, @intCast(cfg.dh)) * @as(u64, @intCast(cfg.tstride)) * bps;
            tmp_total += std.mem.alignForward(u64, tbytes, 256);
        }
    }

    var rec = d.pool.?.acquire() catch |err| {
        ctx.logCore(.Critical, "Resample: gpuExecAcquire failed: {}", .{err});
        vkutil.setFrameError(zapi, "Resample: failed to begin GPU execution");
        return null;
    };
    defer rec.abandon();

    rec.readsFrame(src);
    for (0..d.n_planes) |p| rec.writesPlane(dst, @intCast(p));

    const trc_addr: u64 = if (d.trc_buf) |b| b.address else 0;
    var samp_addr = src_addr;

    // Optional Stage 0: linearize / sigmoidize across all planes in parallel.
    if (d.prep) {
        const scratch_prep = vkutil.FrameScratch.createDeviceLocal(ctx, prep_total) catch {
            vkutil.setFrameError(zapi, "Resample: failed to allocate prep scratch buffer");
            return null;
        };
        rec.usesBuffer(scratch_prep.handle);

        for (0..d.n_planes) |p| {
            const cfg = d.cfgs[d.plane_cfg[p]];
            const p_dst = scratch_prep.address + prep_off[p];
            samp_addr[p] = p_dst;
            const push = sh.Push{
                .src = src_addr[p],
                .dst = p_dst,
                .lut = 0,
                .trc_params = trc_addr,
                .sw = cfg.sw,
                .sh = cfg.sh,
                .dw = cfg.sw,
                .dh = cfg.sh,
                .sstride = src_stride[p],
                .dstride = src_stride[p],
                .y_off = 0,
                .lutw = 0,
                .nx0 = 0,
                .nx1 = 0,
                .ny0 = 0,
                .ny1 = 0,
                .osx = 0,
                .osy = 0,
                .pradius = 0,
                .parradius = 0,
                .antiring = 0,
            };
            dispatchBanded(ctx, rec.cmd, d.layout, d.pipe_prep, push, vkutil.ceilDiv(@intCast(cfg.sw), sh.sep_v_cols), @intCast(cfg.sh), sh.sep_blk_x, sh.sep_blk_y, 1);
        }
        vkutil.cmdComputeBarrier(ctx, rec.cmd);
    }

    if (d.polar) {
        for (0..d.n_planes) |p| {
            const cfg = d.cfgs[d.plane_cfg[p]];
            const inv_sw: f32 = 1.0 / @as(f32, @floatFromInt(cfg.sw));
            const inv_sh: f32 = 1.0 / @as(f32, @floatFromInt(cfg.sh));
            const inv_dw: f32 = 1.0 / @as(f32, @floatFromInt(cfg.dw));
            const inv_dh: f32 = 1.0 / @as(f32, @floatFromInt(cfg.dh));
            const push = sh.Push{
                .src = samp_addr[p],
                .dst = dst_addr[p],
                .lut = cfg.p_lut.?.address,
                .trc_params = trc_addr,
                .sw = cfg.sw,
                .sh = cfg.sh,
                .dw = cfg.dw,
                .dh = cfg.dh,
                .sstride = src_stride[p],
                .dstride = dst_stride[p],
                .y_off = 0,
                .lutw = sh.polar_lut_f32s,
                .nx0 = inv_sw * cfg.sxf,
                .nx1 = inv_sw * (cfg.sxf + cfg.srcw_eff),
                .ny0 = inv_sh * cfg.syf,
                .ny1 = inv_sh * (cfg.syf + cfg.srch_eff),
                .osx = inv_dw,
                .osy = inv_dh,
                .delta_sx = cfg.p_delta_sx,
                .delta_sy = cfg.p_delta_sy,
                .pradius = cfg.p_radius,
                .parradius = cfg.p_radius_zero,
                .antiring = d.antiring,
                .pradius_sq = cfg.p_radius * cfg.p_radius,
                .inv_pradius_255 = 255.0 / cfg.p_radius,
                .parradius_sq = cfg.p_radius_zero * cfg.p_radius_zero,
            };
            const side: usize = 2 * @as(usize, @intCast(cfg.p_bound));
            const bx: u32 = if (!cfg.p_use_smem)
                sh.polar_blk_x
            else if (cfg.p_px_stride != 0)
                cfg.p_px_stride * 2
            else
                sh.polar_sm_blk_x;
            const by: u32 = if (!cfg.p_use_smem)
                sh.polar_blk_y
            else if (cfg.p_py_stride != 0)
                cfg.p_py_stride * 2
            else
                sh.polar_sm_blk_y;
            dispatchBanded(ctx, rec.cmd, d.layout, cfg.pipe_polar, push, @intCast(cfg.dw), @intCast(cfg.dh), bx, by, side * side);
        }
    } else {
        const scratch_tmp = vkutil.FrameScratch.createDeviceLocal(ctx, tmp_total) catch {
            vkutil.setFrameError(zapi, "Resample: failed to allocate intermediate scratch buffer");
            return null;
        };
        rec.usesBuffer(scratch_tmp.handle);

        // Pass 1 (vertical) across all planes in parallel.
        for (0..d.n_planes) |p| {
            const cfg = d.cfgs[d.plane_cfg[p]];
            const inv_sw: f32 = 1.0 / @as(f32, @floatFromInt(cfg.sw));
            const inv_sh: f32 = 1.0 / @as(f32, @floatFromInt(cfg.sh));
            const inv_dh: f32 = 1.0 / @as(f32, @floatFromInt(cfg.dh));
            const push = sh.Push{
                .src = samp_addr[p],
                .dst = scratch_tmp.address + tmp_off[p],
                .lut = cfg.lut_v.?.address,
                .trc_params = trc_addr,
                .sw = cfg.sw,
                .sh = cfg.sh,
                .dw = cfg.sw,
                .dh = cfg.dh,
                .sstride = src_stride[p],
                .dstride = cfg.tstride,
                .y_off = 0,
                .lutw = cfg.lutwv,
                .nx0 = 0.0,
                .nx1 = inv_sw * @as(f32, @floatFromInt(cfg.sw)),
                .ny0 = inv_sh * cfg.syf,
                .ny1 = inv_sh * (cfg.syf + cfg.srch_eff),
                .osx = inv_sw,
                .osy = inv_dh,
                .pradius = 0,
                .parradius = 0,
                .antiring = d.antiring,
            };
            dispatchBanded(ctx, rec.cmd, d.layout, cfg.pipe_v, push, vkutil.ceilDiv(@intCast(cfg.sw), sh.sep_v_cols), @intCast(cfg.dh), sh.sep_blk_x, sh.sep_blk_y, cfg.nv);
        }

        // Single barrier between all planes' vertical and horizontal passes.
        vkutil.cmdComputeBarrier(ctx, rec.cmd);

        // Pass 2 (horizontal + tail) across all planes in parallel.
        for (0..d.n_planes) |p| {
            const cfg = d.cfgs[d.plane_cfg[p]];
            const inv_sw: f32 = 1.0 / @as(f32, @floatFromInt(cfg.sw));
            const inv_dw: f32 = 1.0 / @as(f32, @floatFromInt(cfg.dw));
            const inv_dh: f32 = 1.0 / @as(f32, @floatFromInt(cfg.dh));
            const push = sh.Push{
                .src = scratch_tmp.address + tmp_off[p],
                .dst = dst_addr[p],
                .lut = cfg.lut_h.?.address,
                .trc_params = trc_addr,
                .sw = cfg.sw,
                .sh = cfg.dh,
                .dw = cfg.dw,
                .dh = cfg.dh,
                .sstride = cfg.tstride,
                .dstride = dst_stride[p],
                .y_off = 0,
                .lutw = cfg.lutwh,
                .nx0 = inv_sw * cfg.sxf,
                .nx1 = inv_sw * (cfg.sxf + cfg.srcw_eff),
                .ny0 = 0.0,
                .ny1 = inv_dh * @as(f32, @floatFromInt(cfg.dh)),
                .osx = inv_dw,
                .osy = inv_dh,
                .pradius = 0,
                .parradius = 0,
                .antiring = d.antiring,
            };
            dispatchBanded(ctx, rec.cmd, d.layout, cfg.pipe_h, push, @intCast(cfg.dw), @intCast(cfg.dh), sh.sep_blk_x, sh.sep_blk_y * sh.sep_h_rows, cfg.nh);
        }
    }

    _ = rec.submit() catch |err| {
        ctx.logCore(.Critical, "Resample: gpuExecSubmit failed: {}", .{err});
        vkutil.setFrameError(zapi, "Resample: GPU execution submission failed");
        return null;
    };

    keep_dst = true;
    return dst;
}

fn free(instance_data: ?*anyopaque, _: ?*vs.Core, vsapi: ?*const vs.API) callconv(.c) void {
    const d: *Data = @ptrCast(@alignCast(instance_data));
    d.deinit(vsapi.?);
    allocator.destroy(d);
}

fn filterErrMsg(err: anyerror) [:0]const u8 {
    return if (err == error.DegenerateFilter)
        "Resample: degenerate filter (blur/radius/param1/param2 leave no usable taps or overflow the weights)."
    else
        "Resample: out of memory.";
}

fn phaseStepDelta(stride: u32, dim: i32, step: f64) ?u64 {
    if (stride == 0) return 0;
    if (dim <= @as(i32, @intCast(stride))) return null;
    const df = @as(f64, @floatFromInt(stride)) * step;
    const di: i64 = @intFromFloat(@round(df));
    if (di < 0 or @abs(df - @as(f64, @floatFromInt(di))) > 1e-6) return null;
    return @intCast(di);
}

pub fn create(
    in: ?*const vs.Map,
    out: ?*vs.Map,
    _: ?*anyopaque,
    core: ?*vs.Core,
    vsapi: ?*const vs.API,
) callconv(.c) void {
    var d: Data = .{};
    var keep = false;
    defer if (!keep) d.deinit(vsapi.?);

    const zapi = ZAPI.init(vsapi, core, null);
    const map_in = zapi.initZMap(in);
    const map_out = zapi.initZMap(out);

    d.node, const vi = map_in.getNodeVi("clip").?;

    d.fmt = vkutil.validateStandardFormat(vi) orelse {
        return map_out.setError("Resample: input bitdepth must be 8/16 (integer), 16 (half) or 32 (float), Gray/YUV/RGB.");
    };

    const width = map_in.get(i32, "width").?;
    const height = map_in.get(i32, "height").?;
    if (width <= 0 or height <= 0) return map_out.setError("Resample: width/height must be positive.");
    if (!vkutil.checkVideoInfoFitsU32(vi) or !vkutil.checkPlaneDimsFitU32(width, height, d.fmt.bytesPerSample())) {
        return map_out.setError("Resample: plane exceeds 4 GiB addressing limit.");
    }
    const subW: u5 = @intCast(vi.format.subSamplingW);
    const subH: u5 = @intCast(vi.format.subSamplingH);
    if ((width >> subW) <= 0 or (height >> subH) <= 0) {
        return map_out.setError("Resample: output too small for the chroma subsampling.");
    }
    if ((width & ((@as(i32, 1) << subW) - 1)) != 0 or (height & ((@as(i32, 1) << subH) - 1)) != 0) {
        return map_out.setError("Resample: output dimensions must be divisible by chroma subsampling.");
    }

    const src_width = map_in.get(f32, "src_width") orelse @as(f32, @floatFromInt(vi.width));
    const src_height = map_in.get(f32, "src_height") orelse @as(f32, @floatFromInt(vi.height));
    const src_x = map_in.get(f32, "sx") orelse 0.0;
    const src_y = map_in.get(f32, "sy") orelse 0.0;
    if (!math.isFinite(src_width) or src_width <= 0 or !math.isFinite(src_height) or src_height <= 0)
        return map_out.setError("Resample: src_width/src_height must be finite and positive.");
    if (!math.isFinite(src_x) or !math.isFinite(src_y))
        return map_out.setError("Resample: sx/sy must be finite.");

    const is_rgb_default = vi.format.colorFamily == .RGB;
    var linear = map_in.get(bool, "linearize") orelse is_rgb_default;
    linear = linear and (vi.format.colorFamily == .RGB or vi.format.colorFamily == .Gray);
    var sigm = map_in.get(bool, "sigmoidize") orelse is_rgb_default;
    sigm = sigm and (vi.format.colorFamily == .RGB or vi.format.colorFamily == .Gray);

    const trc = map_in.get(i32, "trc") orelse 1;
    if (trc < 0 or trc >= TRC_COUNT) return map_out.setError("Resample: trc must be 0..17.");
    const min_luma = map_in.get(f32, "min_luma") orelse PL_COLOR_HDR_BLACK;
    if (!math.isFinite(min_luma) or min_luma < 0) return map_out.setError("Resample: min_luma must be finite and >= 0.");
    const sig_center = map_in.get(f32, "sigmoid_center") orelse 0.75;
    const sig_slope = map_in.get(f32, "sigmoid_slope") orelse 6.50;
    if (!math.isFinite(sig_center) or sig_center <= 0.0 or sig_center >= 1.0)
        return map_out.setError("Resample: sigmoid_center must be in (0, 1).");
    if (!math.isFinite(sig_slope) or sig_slope <= 0.0 or sig_slope > 20.0)
        return map_out.setError("Resample: sigmoid_slope must be in (0, 20].");

    const linearize = linear and trc != TRC_LINEAR;
    d.prep = linearize or sigm;

    const explicit_filter = map_in.get([]const u8, "filter");
    const filter_name = explicit_filter orelse "ewa_lanczos";
    const fcfg: *const FilterConfig = findFilterConfig(filter_name) orelse blk: {
        if (explicit_filter != null) {
            vkutil.logCore(zapi.vsapi, zapi.core, .Warning, "Resample: unsupported filter '{s}', falling back to 'ewa_lanczos'.", .{filter_name});
        }
        break :blk findFilterConfig("ewa_lanczos").?;
    };
    d.polar = fcfg.polar;

    const opt_clamp = map_in.get(f32, "clamp");
    const opt_blur = map_in.get(f32, "blur");
    const opt_taper = map_in.get(f32, "taper");
    const user_antiring = map_in.get(f32, "antiring") orelse 0.0;
    if (opt_clamp) |v| {
        if (!math.isFinite(v) or v < 0 or v > 1) return map_out.setError("Resample: clamp must be in [0, 1].");
    }
    if (opt_blur) |v| {
        if (!math.isFinite(v) or v < 0 or v > 100) return map_out.setError("Resample: blur must be in [0, 100].");
    }
    if (opt_taper) |v| {
        if (!math.isFinite(v) or v < 0 or v > 1) return map_out.setError("Resample: taper must be in [0, 1].");
    }
    if (!math.isFinite(user_antiring) or user_antiring < 0 or user_antiring > 1) return map_out.setError("Resample: antiring must be in [0, 1].");

    // Precedence: omitted clamp/blur/taper inherit the preset; explicit 0 overrides the preset
    // (blur=0 -> neutral 1.0 before downscale scaling; clamp=0 -> disables clamping).
    const resolved_clamp: f32 = opt_clamp orelse fcfg.clamp;
    const resolved_blur: f32 = opt_blur orelse fcfg.blur;
    const resolved_taper: f32 = opt_taper orelse fcfg.taper;
    const base_blur: f32 = if (resolved_blur != 0.0) resolved_blur else 1.0;

    var res: ResolvedConfig = .{
        .kernel = fcfg.kernel.*,
        .window = fcfg.window,
        .radius = fcfg.radius,
        .params = fcfg.params,
        .wparams = fcfg.wparams,
        .clamp = resolved_clamp,
        .blur = resolved_blur,
        .taper = resolved_taper,
        .polar = d.polar,
    };
    if (map_in.get(f32, "radius")) |r| {
        if (!math.isFinite(r) or r <= 0 or r > 16) return map_out.setError("Resample: radius must be in (0, 16].");
        if (res.kernel.resizable) res.radius = r;
    }
    if (map_in.get(f32, "param1")) |p1| {
        if (!math.isFinite(p1)) return map_out.setError("Resample: param1 must be finite.");
        if (res.kernel.tunable[0]) res.params[0] = p1;
    }
    if (map_in.get(f32, "param2")) |p2| {
        if (!math.isFinite(p2)) return map_out.setError("Resample: param2 must be finite.");
        if (res.kernel.tunable[1]) res.params[1] = p2;
    }
    d.antiring = if (fcfg.antiring != 0) fcfg.antiring else user_antiring;

    var csp_min: f32 = 0;
    var csp_max: f32 = 1;
    if (linearize) {
        nominalLuma(trc, min_luma, &csp_min, &csp_max);
        csp_min = signalBlack(csp_min);
        if (!(csp_min < csp_max)) {
            return map_out.setError("Resample: min_luma must be strictly less than the transfer function nominal peak.");
        }
    }
    const sig_offset: f32 = 1.0 / (1.0 + libm.expf(sig_slope * sig_center));
    const sig_scale: f32 = 1.0 / (1.0 + libm.expf(sig_slope * (sig_center - 1.0))) - sig_offset;
    if (sigm) {
        if (!math.isFinite(sig_offset) or sig_offset <= 0.0 or sig_offset >= 1.0 or
            !math.isFinite(sig_scale) or sig_scale <= 0.0)
        {
            return map_out.setError("Resample: sigmoid_slope produces unrepresentable f32 sigmoid coefficients.");
        }
        const inv_slope: f32 = @floatCast(1.0 / @as(f64, sig_slope));
        const inv_scale: f32 = @floatCast(1.0 / @as(f64, sig_scale));
        const bias_f64: f64 = @log(@as(f64, sig_offset) / (1.0 - @as(f64, sig_offset)));
        const bias_f32: f32 = @floatCast(bias_f64);
        const inv_bias_f32: f32 = @floatCast(1.0 / (1.0 + @exp(-bias_f64)));
        if (!math.isFinite(inv_slope) or !math.isFinite(inv_scale) or !math.isFinite(bias_f32) or !math.isFinite(inv_bias_f32)) {
            return map_out.setError("Resample: sigmoid_slope produces nonfinite f32 sigmoid reciprocals.");
        }
    }
    var lin_scale_out = false;
    var delin_scale = false;
    const trc_params = fillTrcParams(trc, linearize, sigm, csp_min, csp_max, sig_offset, sig_scale, sig_slope, &lin_scale_out, &delin_scale);
    for (trc_params) |v| {
        if (!math.isFinite(v)) {
            return map_out.setError("Resample: invalid transfer function or sigmoid parameters (nonfinite coefficients).");
        }
    }
    if (linearize and trc == TRC_HLG and !(trc_params[0] > 0.0)) {
        return map_out.setError("Resample: min_luma is too large for the HLG transfer function.");
    }

    d.vi_out = vi.*;
    d.vi_out.width = width;
    d.vi_out.height = height;
    d.n_planes = @intCast(vi.format.numPlanes);

    const ctx = vkctx.acquire(zapi.core, zapi.vsapi) catch |err| {
        vkutil.logCore(zapi.vsapi, zapi.core, .Critical, "Resample: Vulkan init failed: {}", .{err});
        return vkutil.setCreateError(map_out, "Resample: Vulkan device initialization failed");
    };
    d.ctx = ctx;

    d.pool = vkutil.ExecPool.init(ctx, .compute) catch {
        return vkutil.setCreateError(map_out, "Resample: failed to create GPU exec pool");
    };
    var up = vkutil.StaticUploader.init(ctx, &d.pool.?);
    defer up.deinit();
    d.layout = ctx.createPushOnlyLayout(@sizeOf(sh.Push)) catch {
        return map_out.setError("Resample: failed to create pipeline layout.");
    };

    if (d.prep) {
        d.trc_buf = up.upload(std.mem.sliceAsBytes(&trc_params)) catch {
            return vkutil.setCreateError(map_out, "Resample: failed to allocate TRC params GPU buffer");
        };
        const sd = sh.SpecData{
            .linearize = @intFromBool(linearize),
            .trc = @intCast(trc),
            .lin_scale_out = @intFromBool(lin_scale_out),
            .delin_scale = 0,
            .sigmoid = @intFromBool(sigm),
            .use_linear = 0,
            .use_ar = 0,
            .bound_or_n = 0,
        };
        const si = vkutil.specInfo(sh.SpecData, &sd);
        d.pipe_prep = ctx.createComputePipeline(.{
            .spv = spv_bytes,
            .entry = sh.entryNameRuntime(.prep, d.fmt),
            .layout = d.layout,
            .spec_info = &si,
            .debug_label = "Resample",
        }) catch {
            return map_out.setError("Resample: failed to build prep Vulkan pipeline.");
        };
    }

    for (0..d.n_planes) |p| {
        const sw: i32 = if (p == 0) vi.width else vi.width >> subW;
        const sh_: i32 = if (p == 0) vi.height else vi.height >> subH;
        const dw: i32 = if (p == 0) width else width >> subW;
        const dh: i32 = if (p == 0) height else height >> subH;

        const ssw: f32 = @floatFromInt(@as(i32, 1) << subW);
        const ssh: f32 = @floatFromInt(@as(i32, 1) << subH);
        const shift_w: f32 = (0.5 * (1.0 - @as(f32, @floatFromInt(dw)) / @as(f32, @floatFromInt(vi.width)))) / ssw;
        const shifted = vi.format.colorFamily == .YUV and p > 0;
        const sxp: f32 = if (shifted) shift_w + src_x / ssw else src_x;
        const syp: f32 = if (shifted) 0.0 + src_y / ssh else src_y;
        const srcwp: f32 = if (shifted) src_width / ssw else src_width;
        const srchp: f32 = if (shifted) src_height / ssh else src_height;

        const srcw_eff: f32 = (sxp + srcwp) - sxp;
        const srch_eff: f32 = (syp + srchp) - syp;

        var hit: ?usize = null;
        for (0..d.n_cfg) |m| {
            const c = &d.cfgs[m];
            if (c.sw == sw and c.sh == sh_ and c.dw == dw and c.dh == dh and
                c.sxf == sxp and c.syf == syp and c.srcw_eff == srcw_eff and c.srch_eff == srch_eff)
            {
                hit = m;
                break;
            }
        }
        if (hit) |m| {
            d.plane_cfg[p] = m;
            continue;
        }

        const rx: f32 = @floatCast(@as(f64, @floatFromInt(dw)) / @abs(@as(f64, srcw_eff)));
        const ry: f32 = @floatCast(@as(f64, @floatFromInt(dh)) / @abs(@as(f64, srch_eff)));
        const tstride_u64 = vkutil.alignUpChecked(@intCast(sw), 64) catch
            return map_out.setError("Resample: frame too large.");
        if (tstride_u64 > math.maxInt(i32)) {
            return map_out.setError("Resample: frame too large.");
        }
        const tstride: i32 = @intCast(tstride_u64);
        if (!d.polar) {
            const tstride_bytes = std.math.mul(usize, @intCast(tstride), d.fmt.bytesPerSample()) catch
                return map_out.setError("Resample: intermediate plane exceeds 4 GiB addressing limit.");
            if (!vkutil.checkPlaneFitsU32(tstride_bytes, @intCast(dh))) {
                return map_out.setError("Resample: intermediate plane exceeds 4 GiB addressing limit.");
            }
        }
        var cfg = PlaneCfg{
            .sw = sw,
            .sh = sh_,
            .dw = dw,
            .dh = dh,
            .tstride = tstride,
            .sxf = sxp,
            .syf = syp,
            .srcw_eff = srcw_eff,
            .srch_eff = srch_eff,
        };
        var keep_cfg = false;
        defer if (!keep_cfg) cfg.deinit(ctx);

        if (d.polar) {
            var inv_scale: f32 = @floatCast(1.0 / @as(f64, @min(rx, ry)));
            inv_scale = @max(inv_scale, 1.0);
            var pres = res;
            pres.blur = base_blur * inv_scale;
            if (!(radiusBound(&pres) <= MAX_FILTER_RADIUS)) return map_out.setError(radius_err);
            const gf = generateFilter(&pres, POLAR_CUTOFF, 0) catch |err| return map_out.setError(filterErrMsg(err));
            defer allocator.free(gf.weights);

            cfg.p_radius = gf.radius;
            cfg.p_radius_zero = gf.radius_zero;
            cfg.p_bound = @intFromFloat(@ceil(gf.radius));

            // Pack 256-entry exact d-indexed vec2<f32>(w0, w1 - w0) LUT (2 KiB) + per-row disk bounds [x_lo, x_hi].
            const n_entries: usize = sh.polar_lut_entries;
            const n_rows: usize = @intCast(2 * cfg.p_bound);
            const packed_len: usize = sh.polar_lut_f32s + n_rows * 2;
            const packed_words = allocator.alloc(u32, packed_len) catch {
                return map_out.setError("Resample: out of memory.");
            };
            defer allocator.free(packed_words);
            for (0..n_entries) |i| {
                const w0: f32 = gf.weights[i];
                const w1: f32 = if (i + 1 < n_entries) gf.weights[i + 1] else gf.weights[n_entries - 1];
                packed_words[i * 2] = @bitCast(w0);
                packed_words[i * 2 + 1] = @bitCast(w1 - w0);
            }
            for (0..n_rows) |r_idx| {
                const yy: i32 = (1 - cfg.p_bound) + @as(i32, @intCast(r_idx));
                const y2: i32 = if (yy > 0) yy - 1 else yy;
                const y2_sq: i32 = y2 * y2;
                var x_lo: i32 = cfg.p_bound + 1;
                var x_hi: i32 = -cfg.p_bound;
                var xx: i32 = 1 - cfg.p_bound;
                while (xx <= cfg.p_bound) : (xx += 1) {
                    const x2: i32 = if (xx > 0) xx - 1 else xx;
                    const dmin: f32 = @sqrt(@as(f32, @floatFromInt(x2 * x2 + y2_sq)));
                    if (dmin < gf.radius) {
                        if (xx < x_lo) x_lo = xx;
                        if (xx > x_hi) x_hi = xx;
                    }
                }
                packed_words[sh.polar_lut_f32s + r_idx * 2] = @bitCast(x_lo);
                packed_words[sh.polar_lut_f32s + r_idx * 2 + 1] = @bitCast(x_hi);
            }

            cfg.p_lut = up.upload(std.mem.sliceAsBytes(packed_words)) catch {
                return vkutil.setCreateError(map_out, "Resample: failed to allocate polar LUT buffer");
            };

            const smem_ok = ctx.caps.max_shared_mem >= sh.polar_smem_bytes;
            const step_x: f64 = @abs(@as(f64, srcw_eff)) / @as(f64, @floatFromInt(dw));
            const step_y: f64 = @abs(@as(f64, srch_eff)) / @as(f64, @floatFromInt(dh));
            const b2_pad: u64 = 2 * @as(u64, @intCast(cfg.p_bound)) + 2;

            // Choose highest-throughput phase-sharing tile (px_stride, py_stride) in {16, 12, 0}
            // that keeps exact subpixel phase alignment and fits 14 KiB smem_src.
            const candidates = [_][2]u32{
                .{ 16, 16 }, .{ 16, 12 }, .{ 12, 16 }, .{ 12, 12 },
                .{ 16, 0 },  .{ 0, 16 },  .{ 12, 0 },  .{ 0, 12 },
                .{ 0, 0 },
            };
            cfg.p_use_smem = false;
            if (smem_ok) {
                for (candidates) |cand| {
                    const pxs = cand[0];
                    const pys = cand[1];
                    const dsx_u = phaseStepDelta(pxs, dw, step_x) orelse continue;
                    const dsy_u = phaseStepDelta(pys, dh, step_y) orelse continue;
                    const tx_m1: f64 = if (pxs == 12) 11.0 else 15.0;
                    const ty_m1: f64 = if (pys == 12) 11.0 else 15.0;
                    const span_x: u64 = @as(u64, @intFromFloat(@ceil(tx_m1 * step_x))) + b2_pad + dsx_u;
                    const span_y: u64 = @as(u64, @intFromFloat(@ceil(ty_m1 * step_y))) + b2_pad + dsy_u;
                    if ((span_x | 1) * span_y <= sh.polar_smem_max_src) {
                        cfg.p_use_smem = true;
                        cfg.p_px_stride = pxs;
                        cfg.p_py_stride = pys;
                        cfg.p_delta_sx = @intCast(dsx_u);
                        cfg.p_delta_sy = @intCast(dsy_u);
                        break;
                    }
                }
            }

            const sd = sh.SpecData{
                .linearize = @intFromBool(linearize),
                .trc = @intCast(trc),
                .lin_scale_out = 0,
                .delin_scale = @intFromBool(delin_scale),
                .sigmoid = @intFromBool(sigm),
                .use_linear = 0,
                .use_ar = @intFromBool(d.antiring > 0),
                .bound_or_n = @intCast(cfg.p_bound),
                .px_stride = cfg.p_px_stride,
                .py_stride = cfg.p_py_stride,
            };
            const si = vkutil.specInfo(sh.SpecData, &sd);
            cfg.pipe_polar = ctx.createComputePipeline(.{
                .spv = if (cfg.p_use_smem) spv_polar_smem_bytes else spv_bytes,
                .entry = sh.entryNameRuntime(if (cfg.p_use_smem) .polar_smem else .polar, d.fmt),
                .layout = d.layout,
                .spec_info = &si,
                .debug_label = "Resample",
            }) catch {
                return map_out.setError("Resample: failed to build polar pipeline.");
            };
        } else {
            var vres = res;
            vres.polar = false;
            const inv_v: f32 = @max(@as(f32, @floatCast(1.0 / @as(f64, ry))), 1.0);
            vres.blur = base_blur * inv_v;
            if (!(radiusBound(&vres) <= MAX_FILTER_RADIUS)) return map_out.setError(radius_err);
            const gv = generateFilter(&vres, 0.0, ORTHO_MAX_ROW_SIZE) catch |err| return map_out.setError(filterErrMsg(err));
            defer allocator.free(gv.weights);
            if (gv.clamped_from) |req_sz| {
                ctx.logCore(.Warning, "Resample: required filter size {d} exceeds the maximum {d}; expect aliasing.", .{ req_sz, ORTHO_MAX_ROW_SIZE });
            }

            var hres = res;
            hres.polar = false;
            const inv_h: f32 = @max(@as(f32, @floatCast(1.0 / @as(f64, rx))), 1.0);
            hres.blur = base_blur * inv_h;
            if (!(radiusBound(&hres) <= MAX_FILTER_RADIUS)) return map_out.setError(radius_err);
            const gh = generateFilter(&hres, 0.0, ORTHO_MAX_ROW_SIZE) catch |err| return map_out.setError(filterErrMsg(err));
            defer allocator.free(gh.weights);
            if (gh.clamped_from) |req_sz| {
                ctx.logCore(.Warning, "Resample: required filter size {d} exceeds the maximum {d}; expect aliasing.", .{ req_sz, ORTHO_MAX_ROW_SIZE });
            }

            cfg.nv = @intCast(gv.row_size);
            cfg.lutwv = @intCast(@divExact(gv.row_stride, 4));
            cfg.nh = @intCast(gh.row_size);
            cfg.lutwh = @intCast(@divExact(gh.row_stride, 4));

            cfg.lut_v = up.upload(std.mem.sliceAsBytes(gv.weights)) catch {
                return vkutil.setCreateError(map_out, "Resample: failed to allocate vertical LUT buffer");
            };
            cfg.lut_h = up.upload(std.mem.sliceAsBytes(gh.weights)) catch {
                return vkutil.setCreateError(map_out, "Resample: failed to allocate horizontal LUT buffer");
            };

            const lin_v = gv.radius == gv.radius_zero;
            const ar_v = d.antiring > 0 and ry > 1.0 and !lin_v;
            const sd_v = sh.SpecData{
                .linearize = 0,
                .trc = 0,
                .lin_scale_out = 0,
                .delin_scale = 0,
                .sigmoid = 0,
                .use_linear = @intFromBool(lin_v),
                .use_ar = @intFromBool(ar_v),
                .bound_or_n = cfg.nv,
            };
            const si_v = vkutil.specInfo(sh.SpecData, &sd_v);
            cfg.pipe_v = ctx.createComputePipeline(.{
                .spv = spv_bytes,
                .entry = sh.entryNameRuntime(.pass_v, d.fmt),
                .layout = d.layout,
                .spec_info = &si_v,
                .debug_label = "Resample",
            }) catch {
                return map_out.setError("Resample: failed to build vertical pipeline.");
            };

            const lin_h = gh.radius == gh.radius_zero;
            const ar_h = d.antiring > 0 and rx > 1.0 and !lin_h;
            const sd_h = sh.SpecData{
                .linearize = @intFromBool(linearize),
                .trc = @intCast(trc),
                .lin_scale_out = 0,
                .delin_scale = @intFromBool(delin_scale),
                .sigmoid = @intFromBool(sigm),
                .use_linear = @intFromBool(lin_h),
                .use_ar = @intFromBool(ar_h),
                .bound_or_n = cfg.nh,
            };
            const si_h = vkutil.specInfo(sh.SpecData, &sd_h);
            cfg.pipe_h = ctx.createComputePipeline(.{
                .spv = spv_bytes,
                .entry = sh.entryNameRuntime(.pass_h, d.fmt),
                .layout = d.layout,
                .spec_info = &si_h,
                .debug_label = "Resample",
            }) catch {
                return map_out.setError("Resample: failed to build horizontal pipeline.");
            };
        }

        d.cfgs[d.n_cfg] = cfg;
        keep_cfg = true;
        d.plane_cfg[p] = d.n_cfg;
        d.n_cfg += 1;
    }

    up.finish() catch {
        return vkutil.setCreateError(map_out, "Resample: failed to upload LUT buffers to GPU");
    };

    const data = allocator.create(Data) catch return map_out.setError("Resample: out of memory.");
    data.* = d;
    keep = true;

    var dep = [_]vs.FilterDependency{
        .{ .source = data.node, .requestPattern = .StrictSpatial },
    };
    zapi.createVideoFilterEx(out, "Resample", &data.vi_out, getFrame, free, .Parallel, .{ .gpu_output = true }, &dep, data);
}
