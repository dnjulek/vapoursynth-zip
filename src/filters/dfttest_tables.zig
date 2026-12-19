//! Host-free DFTTest table generator and argument validator:
//! window functions (0..11), Shewchuk exact `fsum`, 3D RDFT `window_freq`,
//! frequency-dependent sigma curves, geometry checks, and `kx`-major table
//! packing for the CPU SIMD kernel (`filters/dfttest.zig`).

const std = @import("std");
const math = std.math;
const common = @import("../common.zig");

const allocator = common.kernel_allocator;

extern "c" fn cos(f64) f64;
extern "c" fn sin(f64) f64;
extern "c" fn pow(f64, f64) f64;

pub const BS: i32 = 16;

pub const InitError = error{
    OutOfMemory,
    InvalidFtype,
    NonFiniteParam,
    NegativePminPmax,
    InvalidSbsize,
    InvalidSosize,
    InvalidOverlapDivisor,
    InvalidTbsize,
    EvenTbsize,
    InvalidWindowMode,
    NonFiniteBeta,
    InvalidF0Beta,
    InvalidSsystem,
    InvalidCurveLength,
    InvalidCurveValue,
    NoPlanes,
    PlaneTooSmall,
    NonFiniteWindow,
    IncompleteRange,
    DuplicateLocations,
    ParamOverflowF32,
    PeakGainOverflow,
    Ftype4NanRisk,
    ZeroMeanWindow,
};

pub fn errorMessage(err: InitError) [:0]const u8 {
    return switch (err) {
        error.OutOfMemory => "out of memory.",
        error.InvalidFtype => "ftype must be 0, 1, 2, 3, or 4.",
        error.NonFiniteParam => "sigma/sigma2/pmin/pmax must be finite.",
        error.NegativePminPmax => "pmin/pmax must be >= 0.",
        error.InvalidSbsize => "sbsize must be 16.",
        error.InvalidSosize => "sosize must be 0..15.",
        error.InvalidOverlapDivisor => "spatial overlap > 50% requires that sbsize-sosize is a divisor of sbsize.",
        error.InvalidTbsize => "tbsize must be odd, 1..7 (temporal radius 0..3).",
        error.EvenTbsize => "tbsize must be odd.",
        error.InvalidWindowMode => "swin/twin must be 0..11.",
        error.NonFiniteBeta => "sbeta/tbeta must be finite.",
        error.InvalidF0Beta => "f0beta must be > 0 (and a normal f32 value).",
        error.InvalidSsystem => "ssystem must be 0 or 1.",
        error.InvalidCurveLength => "number of elements in slocation/ssx/ssy/sst must be a non-zero multiple of 2.",
        error.InvalidCurveValue => "slocation/ssx/ssy/sst values must be finite, with sigmas >= 0.",
        error.NoPlanes => "no planes to process.",
        error.PlaneTooSmall => "a processed plane is too small for the padded block layout.",
        error.NonFiniteWindow => "sbeta/tbeta too large (the Kaiser window is not finite).",
        error.IncompleteRange => "slocation/ssx/ssy/sst must cover the full [0, 1] frequency range.",
        error.DuplicateLocations => "slocation/ssx/ssy/sst must not contain duplicate frequency positions.",
        error.ParamOverflowF32 => "sigma/sigma2/pmin/pmax too large (overflow f32 after window scaling).",
        error.PeakGainOverflow => "sigma/sigma2 too large for ftype=2/3/4 (filtered coefficients overflow f32).",
        error.Ftype4NanRisk => "pmax too large for ftype=4 with this pmin (psd=0 gives 0*inf = NaN).",
        error.ZeroMeanWindow => "zmean=true requires a window with non-zero DC response (e.g. swin=6 with sosize=0 has zero DC).",
    };
}

pub const Norm = enum { identity, sqrt, cbrt };

const CurveError = error{
    OutOfMemory,
    IncompleteRange,
    DuplicateLocations,
};

const SigmaFunc = struct {
    locs: []f64 = &.{},
    sigmas: []f64 = &.{},
    constant: f64 = 0.0,

    fn initConst(n: Norm, sigma: f64) SigmaFunc {
        return .{ .constant = applyNorm(n, sigma) };
    }

    fn initPacks(data: []const f64, n: Norm) CurveError!SigmaFunc {
        const cnt = data.len / 2;
        if (cnt < 2) return error.IncompleteRange;
        const locs = try allocator.alloc(f64, cnt);
        errdefer allocator.free(locs);
        const sigmas = try allocator.alloc(f64, cnt);
        errdefer allocator.free(sigmas);
        for (0..cnt) |i| {
            locs[i] = data[i * 2];
            sigmas[i] = data[i * 2 + 1];
        }
        var i: usize = 1;
        while (i < cnt) : (i += 1) {
            const kl = locs[i];
            const ks = sigmas[i];
            var j = i;
            while (j > 0 and locs[j - 1] > kl) : (j -= 1) {
                locs[j] = locs[j - 1];
                sigmas[j] = sigmas[j - 1];
            }
            locs[j] = kl;
            sigmas[j] = ks;
        }
        for (0..cnt - 1) |k| {
            if (!(locs[k] < locs[k + 1])) return error.DuplicateLocations;
        }
        if (locs[0] > 0.0 or locs[cnt - 1] < 1.0) return error.IncompleteRange;
        for (sigmas) |*s| s.* = applyNorm(n, s.*);
        return .{ .locs = locs, .sigmas = sigmas };
    }

    fn deinit(self: *const SigmaFunc) void {
        if (self.locs.len > 0) {
            allocator.free(self.locs);
            allocator.free(self.sigmas);
        }
    }

    fn eval(self: *const SigmaFunc, x: f64) ?f64 {
        if (self.locs.len == 0) return self.constant;
        if (x < self.locs[0]) return null;
        var i: usize = 0;
        while (i + 1 < self.locs.len) : (i += 1) {
            if (x <= self.locs[i + 1]) {
                const w = (x - self.locs[i]) / (self.locs[i + 1] - self.locs[i]);
                return (1.0 - w) * self.sigmas[i] + w * self.sigmas[i + 1];
            }
        }
        return null;
    }
};

const SigmaCurves = struct {
    fx: SigmaFunc,
    fy: SigmaFunc,
    ft: SigmaFunc,
    shared: bool,

    fn init(
        slocation: ?[]const f64,
        ssx: ?[]const f64,
        ssy: ?[]const f64,
        sst: ?[]const f64,
        norm: Norm,
        sigma: f64,
    ) CurveError!SigmaCurves {
        if (slocation) |sl| {
            const fx = try SigmaFunc.initPacks(sl, norm);
            return .{ .fx = fx, .fy = fx, .ft = fx, .shared = true };
        }
        const fx = if (ssx) |a| try SigmaFunc.initPacks(a, norm) else SigmaFunc.initConst(norm, sigma);
        errdefer fx.deinit();
        const fy = if (ssy) |a| try SigmaFunc.initPacks(a, norm) else SigmaFunc.initConst(norm, sigma);
        errdefer fy.deinit();
        const ft = if (sst) |a| try SigmaFunc.initPacks(a, norm) else SigmaFunc.initConst(norm, sigma);
        return .{ .fx = fx, .fy = fy, .ft = ft, .shared = false };
    }

    fn deinit(self: *const SigmaCurves) void {
        self.fx.deinit();
        if (!self.shared) {
            self.fy.deinit();
            self.ft.deinit();
        }
    }
};

fn applyNorm(n: Norm, x: f64) f64 {
    return switch (n) {
        .identity => x,
        .sqrt => @sqrt(x),
        .cbrt => pow(x, 1.0 / 3.0),
    };
}

/// Shewchuk exact summation for `wscale` (matches Python `math.fsum` and `vszipvk`).
pub fn fsum(values: []const f64) f64 {
    var partials: [64]f64 = undefined;
    var n: usize = 0;
    for (values) |item| {
        var x = item;
        var i: usize = 0;
        var j: usize = 0;
        while (j < n) : (j += 1) {
            var y = partials[j];
            if (@abs(x) < @abs(y)) {
                const t = x;
                x = y;
                y = t;
            }
            const hi = x + y;
            const lo = y - (hi - x);
            if (lo != 0.0) {
                partials[i] = lo;
                i += 1;
            }
            x = hi;
        }
        partials[i] = x;
        n = i + 1;
    }
    if (n == 0) return 0.0;
    var hi = partials[n - 1];
    var lo: f64 = 0.0;
    var k = n - 1;
    while (k > 0) {
        const x = hi;
        const y = partials[k - 1];
        k -= 1;
        hi = x + y;
        const yr = hi - x;
        lo = y - yr;
        if (lo != 0.0) break;
    }
    if (k > 0 and ((lo < 0.0 and partials[k - 1] < 0.0) or (lo > 0.0 and partials[k - 1] > 0.0))) {
        const y2 = lo * 2.0;
        const x2 = hi + y2;
        if (y2 == x2 - hi) hi = x2;
    }
    return hi;
}

fn besselI0(p_in: f64) f64 {
    const p = p_in / 2.0;
    var n: f64 = 1.0;
    var t: f64 = 1.0;
    var d: f64 = 1.0;
    var k: i32 = 1;
    while (true) {
        n *= p;
        d *= @floatFromInt(k);
        const v = n / d;
        t += v * v;
        k += 1;
        if (k >= 15 or v <= 1e-8) break;
    }
    return t;
}

fn getWindowValue(location: f64, size: i32, mode: i32, beta: f64) f64 {
    const size_f: f64 = @floatFromInt(size);
    const temp = math.pi * location / size_f;
    return switch (mode) {
        0 => 0.5 * (1.0 - cos(2.0 * temp)),
        1 => 0.53836 - 0.46164 * cos(2.0 * temp),
        2 => 0.42 - 0.5 * cos(2.0 * temp) + 0.08 * cos(4.0 * temp),
        3 => 0.35875 - 0.48829 * cos(2.0 * temp) + 0.14128 * cos(4.0 * temp) - 0.01168 * cos(6.0 * temp),
        4 => blk: {
            const v = 2.0 * location / size_f - 1.0;
            break :blk besselI0(math.pi * beta * @sqrt(1.0 - v * v)) / besselI0(math.pi * beta);
        },
        5 => 0.27105140069342415 - 0.433297939234486060 * cos(2.0 * temp) + 0.218122999543110620 * cos(4.0 * temp) - 0.065925446388030898 * cos(6.0 * temp) + 0.010811742098372268 * cos(8.0 * temp) - 7.7658482522509342e-4 * cos(10.0 * temp) + 1.3887217350903198e-5 * cos(12.0 * temp),
        6 => 0.2810639 - 0.5208972 * cos(2.0 * temp) + 0.1980399 * cos(4.0 * temp),
        7 => 1.0,
        8 => 1.0 - 2.0 * @abs(location - size_f / 2.0) / size_f,
        9 => 0.62 - 0.48 * (location / size_f - 0.5) - 0.38 * cos(2.0 * temp),
        10 => 0.355768 - 0.487396 * cos(2.0 * temp) + 0.144232 * cos(4.0 * temp) - 0.012604 * cos(6.0 * temp),
        11 => 0.3635819 - 0.4891775 * cos(2.0 * temp) + 0.1365995 * cos(4.0 * temp) - 0.0106411 * cos(6.0 * temp),
        else => unreachable,
    };
}

fn normalizeWindow(window: []f64, size: i32, step: i32) void {
    var nw: [16]f64 = @splat(0.0);
    var q: i32 = 0;
    while (q < size) : (q += 1) {
        var h: i32 = q;
        while (h >= 0) : (h -= step) {
            nw[@intCast(q)] += window[@intCast(h)] * window[@intCast(h)];
        }
        h = q + step;
        while (h < size) : (h += step) {
            nw[@intCast(q)] += window[@intCast(h)] * window[@intCast(h)];
        }
    }
    q = 0;
    while (q < size) : (q += 1) {
        window[@intCast(q)] = window[@intCast(q)] / @sqrt(nw[@intCast(q)]);
    }
}

const Complex = struct { re: f64, im: f64 };

fn dftReal(dst: []Complex, dst_stride: usize, src: []const f64, src_stride: usize, n: i32) void {
    const out_num = @divTrunc(n, 2) + 1;
    var i: i32 = 0;
    while (i < out_num) : (i += 1) {
        var sum: Complex = .{ .re = 0.0, .im = 0.0 };
        var j: i32 = 0;
        while (j < n) : (j += 1) {
            const imag = @as(f64, @floatFromInt(-2 * i * j)) * math.pi / @as(f64, @floatFromInt(n));
            const s = src[@as(usize, @intCast(j)) * src_stride];
            sum.re += s * cos(imag);
            sum.im += s * sin(imag);
        }
        dst[@as(usize, @intCast(i)) * dst_stride] = sum;
    }
}

fn dftCplx(dst: []Complex, src: []const Complex, n: i32, stride: usize) void {
    var out: [7]Complex = undefined;
    var out16: [16]Complex = undefined;
    const o: []Complex = if (n <= 7) out[0..@intCast(n)] else out16[0..@intCast(n)];
    var i: i32 = 0;
    while (i < n) : (i += 1) {
        var sum: Complex = .{ .re = 0.0, .im = 0.0 };
        var j: i32 = 0;
        while (j < n) : (j += 1) {
            const imag = @as(f64, @floatFromInt(-2 * i * j)) * math.pi / @as(f64, @floatFromInt(n));
            const wre = cos(imag);
            const wim = sin(imag);
            const s = src[@as(usize, @intCast(j)) * stride];
            sum.re += s.re * wre - s.im * wim;
            sum.im += s.re * wim + s.im * wre;
        }
        o[@intCast(i)] = sum;
    }
    i = 0;
    while (i < n) : (i += 1) {
        dst[@as(usize, @intCast(i)) * stride] = o[@intCast(i)];
    }
}

fn rdftTables(radius: i32, input: []const f64) error{OutOfMemory}![]f64 {
    const tw: usize = @intCast(2 * radius + 1);
    const cols: usize = 9;
    const csize = tw * 16 * cols;

    const output = try allocator.alloc(Complex, csize);
    defer allocator.free(output);
    const output2 = try allocator.alloc(Complex, csize);
    defer allocator.free(output2);

    if (radius == 0) {
        for (0..16) |i| dftReal(output[i * cols ..], 1, input[i * 16 ..], 1, BS);
        for (0..cols) |i| dftCplx(output2[i..], output[i..], BS, cols);
        const ret = try allocator.alloc(f64, csize * 2);
        for (output2, 0..) |v, i| {
            ret[i * 2] = v.re;
            ret[i * 2 + 1] = v.im;
        }
        return ret;
    }

    for (0..tw * 16) |i| dftReal(output[i * cols ..], 1, input[i * 16 ..], 1, BS);
    for (0..tw) |i| {
        for (0..cols) |j| {
            dftCplx(output2[i * 16 * cols + j ..], output[i * 16 * cols + j ..], BS, cols);
        }
    }
    for (0..16 * cols) |i| dftCplx(output[i..], output2[i..], 2 * radius + 1, 16 * cols);
    const ret = try allocator.alloc(f64, csize * 2);
    for (output, 0..) |v, i| {
        ret[i * 2] = v.re;
        ret[i * 2 + 1] = v.im;
    }
    return ret;
}

fn getLocation(position: i32, length: i32) f64 {
    if (length == 1) return 0.0;
    const half = @divTrunc(length, 2);
    if (position > half) return @as(f64, @floatFromInt(length - position)) / @as(f64, @floatFromInt(half));
    return @as(f64, @floatFromInt(position)) / @as(f64, @floatFromInt(half));
}

fn getSigma(position: i32, length: i32, func: *const SigmaFunc) ?f64 {
    if (length == 1) return 1.0;
    return func.eval(getLocation(position, length));
}

pub fn calcPadSize(size: u32, block_step: u32) u32 {
    const rem = size % 16;
    return size + (if (rem != 0) 16 - rem else 0) + @max(16 - block_step, block_step) * 2;
}

pub fn calcPadNum(size: u32, block_step: u32) u32 {
    return (calcPadSize(size, block_step) - 16) / block_step + 1;
}

pub const Args = struct {
    ftype: i64 = 0,
    sigma: f64 = 8.0,
    sigma2: f64 = 8.0,
    pmin: f64 = 0.0,
    pmax: f64 = 500.0,
    sbsize: i64 = 16,
    sosize: i64 = 12,
    tbsize: i64 = 3,
    swin: i64 = 0,
    twin: i64 = 7,
    sbeta: f64 = 2.5,
    tbeta: f64 = 2.5,
    zmean: bool = true,
    f0beta: f64 = 1.0,
    ssystem: i64 = 0,
    slocation: ?[]const f64 = null,
    ssx: ?[]const f64 = null,
    ssy: ?[]const f64 = null,
    sst: ?[]const f64 = null,
};

pub const Tables = struct {
    radius: u32 = 0,
    tw: u32 = 1,
    block_step: u32 = 4,
    filter_type: u32 = 0,
    zmean_mode: u32 = 0, // 0=off, 1=t0-only (twin=7), 2=full 3D
    sigma_is_scalar: bool = true,
    peak_f: f32 = 0.0,

    /// `temporal[t] / div * scale` (analysis)
    temporal_analysis_f32: [7]f32 = @splat(0.0),
    /// `spatial[y] * spatial[x]` precomputed 2D analysis window
    spatial2d_f32: [256]f32 = @splat(0.0),
    /// `spatial[y] * spatial[x] * temporal[radius] / div * inv_scale` precomputed synthesis window
    synth2d_f32: [256]f32 = @splat(0.0),

    // Spectral filter params (already scaled by wscale where applicable)
    sigma_scalar_f32: f32 = 0.0,
    sigma2_f32: f32 = 0.0,
    pmin_f32: f32 = 0.0,
    pmax_f32: f32 = 0.0,
    beta_f32: f32 = 1.0,

    /// `1.0 / wfreq[0].re` (when `zmean_mode != 0`)
    inv_wfreq0_f32: f32 = 0.0,

    /// `kx`-major layout `[9][16][tw]` for L1-sequential access in `processBatchKxFused`.
    wfreq_kxm_re: []f32 = &.{},
    wfreq_kxm_im: []f32 = &.{},
    sigma_kxm: []f32 = &.{},

    /// Validate all arguments, plane geometries, window finiteness/DC response,
    /// sigma curves, and `f32` overflow bounds, then build the packed tables.
    pub fn init(
        args: Args,
        is_float: bool,
        bits: u32,
        num_planes: usize,
        width: i32,
        height: i32,
        sub_w: u5,
        sub_h: u5,
        process: [3]bool,
    ) InitError!Tables {
        if (args.ftype < 0 or args.ftype > 4) return error.InvalidFtype;
        if (!math.isFinite(args.sigma) or !math.isFinite(args.sigma2) or
            !math.isFinite(args.pmin) or !math.isFinite(args.pmax))
        {
            return error.NonFiniteParam;
        }
        if (args.pmin < 0 or args.pmax < 0) return error.NegativePminPmax;

        if (args.sbsize != BS) return error.InvalidSbsize;
        if (args.sosize < 0 or args.sosize > 15) return error.InvalidSosize;
        const sosize: i32 = @intCast(args.sosize);
        const block_step: i32 = BS - sosize;
        if (sosize > 8 and @mod(BS, block_step) != 0) return error.InvalidOverlapDivisor;

        if (args.tbsize < 1 or args.tbsize > 7) return error.InvalidTbsize;
        const tbsize: i32 = @intCast(args.tbsize);
        if (@mod(tbsize, 2) == 0) return error.EvenTbsize;

        if (args.swin < 0 or args.swin > 11 or args.twin < 0 or args.twin > 11) return error.InvalidWindowMode;
        const swin: i32 = @intCast(args.swin);
        const twin: i32 = @intCast(args.twin);

        if (!math.isFinite(args.sbeta) or !math.isFinite(args.tbeta)) return error.NonFiniteBeta;

        const b32: f32 = @floatCast(args.f0beta);
        if (!(args.f0beta > 0) or !math.isFinite(b32) or b32 < math.floatMin(f32)) return error.InvalidF0Beta;

        if (args.ssystem < 0 or args.ssystem > 1) return error.InvalidSsystem;
        const ssystem: i32 = @intCast(args.ssystem);

        inline for (.{ args.slocation, args.ssx, args.ssy, args.sst }) |arr| {
            if (arr) |a| {
                if (a.len < 2 or (a.len % 2) != 0) return error.InvalidCurveLength;
                for (a, 0..) |v, i| {
                    if (!math.isFinite(v) or ((i % 2) == 1 and v < 0)) return error.InvalidCurveValue;
                }
            }
        }

        const step_u32: u32 = @intCast(block_step);
        var any_plane = false;
        for (0..num_planes) |pi| {
            if (!process[pi]) continue;
            any_plane = true;
            const pw_in_i: i32 = if (pi == 0) width else width >> sub_w;
            const ph_in_i: i32 = if (pi == 0) height else height >> sub_h;
            if (pw_in_i <= 1 or ph_in_i <= 1) return error.PlaneTooSmall;
            const pw_in: u32 = @intCast(pw_in_i);
            const ph_in: u32 = @intCast(ph_in_i);
            const pw = calcPadSize(pw_in, step_u32);
            const ph = calcPadSize(ph_in, step_u32);
            const ox = (pw - pw_in) / 2;
            const oy = (ph - ph_in) / 2;
            if (ox > pw_in - 1 or (pw - pw_in - ox) > pw_in - 1 or
                oy > ph_in - 1 or (ph - ph_in - oy) > ph_in - 1)
            {
                return error.PlaneTooSmall;
            }
        }
        if (!any_plane) return error.NoPlanes;

        const radius: i32 = @divTrunc(tbsize - 1, 2);
        const tw: usize = @intCast(2 * radius + 1);

        var filter_type: u32 = @intCast(args.ftype);
        if (args.ftype == 0) {
            if (@abs(args.f0beta - 1.0) < 0.00005) {
                filter_type = 0;
            } else if (@abs(args.f0beta - 0.5) < 0.0005) {
                filter_type = 6;
            } else {
                filter_type = 5;
            }
        }

        var temporal: [7]f64 = @splat(0.0);
        for (0..tw) |i| {
            temporal[i] = getWindowValue(@as(f64, @floatFromInt(i)) + 0.5, 2 * radius + 1, twin, args.tbeta);
        }
        var spatial_f64: [16]f64 = undefined;
        for (0..16) |i| {
            spatial_f64[i] = getWindowValue(@as(f64, @floatFromInt(i)) + 0.5, BS, swin, args.sbeta);
        }
        normalizeWindow(spatial_f64[0..16], BS, block_step);

        const div = @sqrt(@as(f64, @floatFromInt(2 * radius + 1))) * @as(f64, @floatFromInt(BS));
        var temporal_div: [7]f64 = @splat(0.0);
        for (0..tw) |t| temporal_div[t] = temporal[t] / div;

        const window = try allocator.alloc(f64, tw * 256);
        defer allocator.free(window);
        var idx: usize = 0;
        for (0..tw) |t| {
            for (0..16) |s1| {
                for (0..16) |s2| {
                    const wv = (temporal[t] * spatial_f64[s1] * spatial_f64[s2]) / div;
                    if (!math.isFinite(wv)) return error.NonFiniteWindow;
                    window[idx] = wv;
                    idx += 1;
                }
            }
        }

        const sq = try allocator.alloc(f64, window.len);
        defer allocator.free(sq);
        for (sq, window) |*s, wv| s.* = wv * wv;
        const wscale = fsum(sq);

        const sigma_is_scalar = args.slocation == null and args.ssx == null and args.ssy == null and args.sst == null;
        var sigma_f64: []f64 = &.{};
        defer if (sigma_f64.len > 0) allocator.free(sigma_f64);

        if (!sigma_is_scalar) {
            const norm: Norm = if (args.slocation != null and ssystem == 1)
                .identity
            else if (tbsize == 1)
                .sqrt
            else
                .cbrt;
            const curves = try SigmaCurves.init(args.slocation, args.ssx, args.ssy, args.sst, norm, args.sigma);
            defer curves.deinit();

            sigma_f64 = try allocator.alloc(f64, tw * 16 * 9);
            var si: usize = 0;
            if (ssystem == 0) {
                var t: i32 = 0;
                while (t < 2 * radius + 1) : (t += 1) {
                    const st = getSigma(t, 2 * radius + 1, &curves.ft) orelse return error.IncompleteRange;
                    var y: i32 = 0;
                    while (y < BS) : (y += 1) {
                        const sy = getSigma(y, BS, &curves.fy) orelse return error.IncompleteRange;
                        var x: i32 = 0;
                        while (x < 9) : (x += 1) {
                            const sx = getSigma(x, BS, &curves.fx) orelse return error.IncompleteRange;
                            sigma_f64[si] = st * sy * sx;
                            si += 1;
                        }
                    }
                }
            } else {
                const ndim: f64 = if (radius > 0) 3.0 else 2.0;
                var t: i32 = 0;
                while (t < 2 * radius + 1) : (t += 1) {
                    const lt = getLocation(t, 2 * radius + 1);
                    var y: i32 = 0;
                    while (y < BS) : (y += 1) {
                        const ly = getLocation(y, BS);
                        var x: i32 = 0;
                        while (x < 9) : (x += 1) {
                            const lx = getLocation(x, BS);
                            const loc = @sqrt((lt * lt + ly * ly + lx * lx) / ndim);
                            sigma_f64[si] = curves.ft.eval(loc) orelse return error.IncompleteRange;
                            si += 1;
                        }
                    }
                }
            }
        }

        var sigma_s = args.sigma;
        var sigma2_s = args.sigma2;
        var pmin_s = args.pmin;
        var pmax_s = args.pmax;
        if (args.ftype < 2) {
            if (sigma_is_scalar) {
                sigma_s *= wscale;
            } else {
                for (sigma_f64) |*s| s.* *= wscale;
            }
            sigma2_s *= wscale;
        }
        pmin_s *= wscale;
        pmax_s *= wscale;

        {
            var ok = math.isFinite(@as(f32, @floatCast(sigma2_s))) and
                math.isFinite(@as(f32, @floatCast(pmin_s))) and
                math.isFinite(@as(f32, @floatCast(pmax_s)));
            if (sigma_is_scalar) {
                ok = ok and math.isFinite(@as(f32, @floatCast(sigma_s)));
            } else {
                for (sigma_f64) |sv| ok = ok and math.isFinite(@as(f32, @floatCast(sv)));
            }
            if (!ok) return error.ParamOverflowF32;
        }

        if (args.ftype >= 2) {
            var sumw: f64 = 0.0;
            for (window) |wv| sumw += @abs(wv);
            const max_f32_mult = @as(f64, math.floatMax(f32)) / (255.0 * sumw * sumw * 1024.0);
            var peak_val: f64 = if (args.ftype == 3) @abs(sigma2_s) else 0.0;
            if (sigma_is_scalar) {
                peak_val = @max(peak_val, @abs(sigma_s));
            } else {
                for (sigma_f64) |sv| peak_val = @max(peak_val, @abs(sv));
            }
            if (!(peak_val <= max_f32_mult)) return error.PeakGainOverflow;
        }

        if (args.ftype == 4) {
            const pmin32: f32 = @floatCast(pmin_s);
            const pmax32: f32 = @floatCast(pmax_s);
            var den: f32 = pmin32 * pmax32;
            if (den < math.floatMin(f32)) den = 0.0;
            const q: f32 = pmax32 / (den + 1e-15);
            if (!math.isFinite(q)) return error.Ftype4NanRisk;
        }

        var wfreq_f64: []f64 = &.{};
        defer if (wfreq_f64.len > 0) allocator.free(wfreq_f64);
        var zmean_mode: u32 = 0;
        var inv_wfreq0_f64: f64 = 0.0;
        if (args.zmean) {
            const scaled = try allocator.alloc(f64, window.len);
            defer allocator.free(scaled);
            var sum_abs_scaled: f64 = 0.0;
            for (scaled, window) |*s, wv| {
                const sv = wv * 255.0;
                s.* = sv;
                sum_abs_scaled += @abs(sv);
            }
            wfreq_f64 = try rdftTables(radius, scaled);
            const w0_abs = @abs(wfreq_f64[0]);
            // Guard against zero-DC windows (notably swin=6 flat-top with sosize=0) where 1/wfreq[0] = inf -> NaN.
            if (!(w0_abs > 1e-9 * sum_abs_scaled)) return error.ZeroMeanWindow;
            inv_wfreq0_f64 = 1.0 / wfreq_f64[0];
            var t0_only = true;
            if (radius > 0) {
                // Relative threshold against |wfreq[0]|: avoids DFT rounding residue
                // (~1e-12..8.5e-12) falsely demoting constant temporal windows (twin=7) to mode 2.
                const tol = 1e-9 * w0_abs;
                for (wfreq_f64[288..]) |v| {
                    if (@abs(v) > tol) {
                        t0_only = false;
                        break;
                    }
                }
            }
            zmean_mode = if (t0_only) 1 else 2;
        }

        const scale_f64: f64 = if (is_float) 255.0 else 1.0 / @as(f64, @floatFromInt(@as(u32, 1) << @intCast(bits - 8)));
        const inv_scale_f64: f64 = if (is_float) 1.0 / 255.0 else @floatFromInt(@as(u32, 1) << @intCast(bits - 8));
        const peak_f: f32 = if (is_float) 0.0 else @floatFromInt((@as(u32, 1) << @intCast(bits)) - 1);

        var temporal_analysis_f32: [7]f32 = @splat(0.0);
        for (0..tw) |t| {
            temporal_analysis_f32[t] = @floatCast(temporal_div[t] * scale_f64);
        }
        const temporal_synth_f64 = temporal_div[@intCast(radius)] * inv_scale_f64;

        var spatial2d_f32: [256]f32 = undefined;
        var synth2d_f32: [256]f32 = undefined;
        for (0..16) |y| {
            for (0..16) |x| {
                const sw = spatial_f64[y] * spatial_f64[x];
                spatial2d_f32[y * 16 + x] = @floatCast(sw);
                synth2d_f32[y * 16 + x] = @floatCast(sw * temporal_synth_f64);
            }
        }

        // Pack into `kx`-major layout `[9][16][tw]` for sequential L1D access.
        const nbins = tw * 16 * 9;
        const wfreq_kxm_re: []f32 = if (wfreq_f64.len > 0) try allocator.alloc(f32, nbins) else &.{};
        errdefer if (wfreq_kxm_re.len > 0) allocator.free(wfreq_kxm_re);
        const wfreq_kxm_im: []f32 = if (wfreq_f64.len > 0) try allocator.alloc(f32, nbins) else &.{};
        errdefer if (wfreq_kxm_im.len > 0) allocator.free(wfreq_kxm_im);
        if (wfreq_f64.len > 0) {
            for (0..9) |kx| {
                for (0..16) |ky| {
                    for (0..tw) |t| {
                        const src_i = (t * 144 + ky * 9 + kx) * 2;
                        const dst_i = (kx * 16 + ky) * tw + t;
                        wfreq_kxm_re[dst_i] = @floatCast(wfreq_f64[src_i]);
                        wfreq_kxm_im[dst_i] = @floatCast(wfreq_f64[src_i + 1]);
                    }
                }
            }
        }

        const sigma_kxm: []f32 = if (sigma_f64.len > 0) try allocator.alloc(f32, nbins) else &.{};
        errdefer if (sigma_kxm.len > 0) allocator.free(sigma_kxm);
        if (sigma_f64.len > 0) {
            for (0..9) |kx| {
                for (0..16) |ky| {
                    for (0..tw) |t| {
                        const src_i = t * 144 + ky * 9 + kx;
                        const dst_i = (kx * 16 + ky) * tw + t;
                        sigma_kxm[dst_i] = @floatCast(sigma_f64[src_i]);
                    }
                }
            }
        }

        return .{
            .radius = @intCast(radius),
            .tw = @intCast(tw),
            .block_step = step_u32,
            .filter_type = filter_type,
            .zmean_mode = zmean_mode,
            .sigma_is_scalar = sigma_is_scalar,
            .peak_f = peak_f,
            .temporal_analysis_f32 = temporal_analysis_f32,
            .spatial2d_f32 = spatial2d_f32,
            .synth2d_f32 = synth2d_f32,
            .sigma_scalar_f32 = @floatCast(sigma_s),
            .sigma2_f32 = @floatCast(sigma2_s),
            .pmin_f32 = @floatCast(pmin_s),
            .pmax_f32 = @floatCast(pmax_s),
            .beta_f32 = b32,
            .inv_wfreq0_f32 = @floatCast(inv_wfreq0_f64),
            .wfreq_kxm_re = wfreq_kxm_re,
            .wfreq_kxm_im = wfreq_kxm_im,
            .sigma_kxm = sigma_kxm,
        };
    }

    pub fn deinit(self: *const Tables) void {
        if (self.wfreq_kxm_re.len > 0) allocator.free(self.wfreq_kxm_re);
        if (self.wfreq_kxm_im.len > 0) allocator.free(self.wfreq_kxm_im);
        if (self.sigma_kxm.len > 0) allocator.free(self.sigma_kxm);
    }
};
