//! Host-only transactional allocation helpers for NNEDI3, DFTTest, and NLMeans filter constructors.
//! Kept free of Vulkan, VapourSynth, and embedded shader imports so `zig build test` can run
//! `std.testing.checkAllAllocationFailures` directly against the production constructors.

const std = @import("std");

// --- NNEDI3 model storage -----------------------------------------------------

pub const Nnedi3Model = struct {
    xdim: u32,
    ydim: u32,
    nns: u32,
    softmax_q1: []f32,
    elliott_q1: []f32,
    softmax_bias_q1: []f32,
    elliott_bias_q1: []f32,
    softmax_q2: []f32,
    elliott_q2: []f32,
    softmax_bias_q2: []f32,
    elliott_bias_q2: []f32,

    pub fn init(alloc: std.mem.Allocator, xdim: u32, ydim: u32, nns: u32, qual: usize) error{OutOfMemory}!Nnedi3Model {
        const fs: usize = @as(usize, xdim) * @as(usize, ydim);
        const nns_u: usize = nns;
        const w_len: usize = nns_u * fs;

        const softmax_q1 = try alloc.alloc(f32, w_len);
        errdefer alloc.free(softmax_q1);
        const elliott_q1 = try alloc.alloc(f32, w_len);
        errdefer alloc.free(elliott_q1);
        const softmax_bias_q1 = try alloc.alloc(f32, nns_u);
        errdefer alloc.free(softmax_bias_q1);
        const elliott_bias_q1 = try alloc.alloc(f32, nns_u);
        errdefer alloc.free(elliott_bias_q1);

        var softmax_q2: []f32 = &.{};
        var elliott_q2: []f32 = &.{};
        var softmax_bias_q2: []f32 = &.{};
        var elliott_bias_q2: []f32 = &.{};
        if (qual >= 2) {
            softmax_q2 = try alloc.alloc(f32, w_len);
            errdefer alloc.free(softmax_q2);
            elliott_q2 = try alloc.alloc(f32, w_len);
            errdefer alloc.free(elliott_q2);
            softmax_bias_q2 = try alloc.alloc(f32, nns_u);
            errdefer alloc.free(softmax_bias_q2);
            elliott_bias_q2 = try alloc.alloc(f32, nns_u);
        }

        return .{
            .xdim = xdim,
            .ydim = ydim,
            .nns = nns,
            .softmax_q1 = softmax_q1,
            .elliott_q1 = elliott_q1,
            .softmax_bias_q1 = softmax_bias_q1,
            .elliott_bias_q1 = elliott_bias_q1,
            .softmax_q2 = softmax_q2,
            .elliott_q2 = elliott_q2,
            .softmax_bias_q2 = softmax_bias_q2,
            .elliott_bias_q2 = elliott_bias_q2,
        };
    }

    pub fn deinit(self: *const Nnedi3Model, alloc: std.mem.Allocator) void {
        alloc.free(self.softmax_q1);
        alloc.free(self.elliott_q1);
        alloc.free(self.softmax_bias_q1);
        alloc.free(self.elliott_bias_q1);
        if (self.softmax_q2.len > 0) alloc.free(self.softmax_q2);
        if (self.elliott_q2.len > 0) alloc.free(self.elliott_q2);
        if (self.softmax_bias_q2.len > 0) alloc.free(self.softmax_bias_q2);
        if (self.elliott_bias_q2.len > 0) alloc.free(self.elliott_bias_q2);
    }
};

// --- DFTTest frequency curves -------------------------------------------------

pub const DftNorm = enum { identity, sqrt, cbrt };

pub const DftCurveError = error{
    OutOfMemory,
    IncompleteRange,
    DuplicateLocations,
};

pub const DftNormFn = *const fn (DftNorm, f64) f64;

pub const DftSigmaFunc = struct {
    locs: []f64 = &.{},
    sigmas: []f64 = &.{},
    constant: f64 = 0.0,

    pub fn initConst(n: DftNorm, sigma: f64, norm_fn: DftNormFn) DftSigmaFunc {
        return .{ .constant = norm_fn(n, sigma) };
    }

    pub fn initPacks(alloc: std.mem.Allocator, data: []const f64, n: DftNorm, norm_fn: DftNormFn) DftCurveError!DftSigmaFunc {
        const cnt = data.len / 2;
        if (cnt < 2) return error.IncompleteRange;
        const locs = try alloc.alloc(f64, cnt);
        errdefer alloc.free(locs);
        const sigmas = try alloc.alloc(f64, cnt);
        errdefer alloc.free(sigmas);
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
        for (sigmas) |*s| s.* = norm_fn(n, s.*);
        return .{ .locs = locs, .sigmas = sigmas };
    }

    pub fn deinit(self: *const DftSigmaFunc, alloc: std.mem.Allocator) void {
        if (self.locs.len > 0) {
            alloc.free(self.locs);
            alloc.free(self.sigmas);
        }
    }

    pub fn eval(self: *const DftSigmaFunc, x: f64) ?f64 {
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

pub const DftSigmaCurves = struct {
    fx: DftSigmaFunc,
    fy: DftSigmaFunc,
    ft: DftSigmaFunc,
    shared: bool,

    pub fn init(
        alloc: std.mem.Allocator,
        slocation: ?[]const f64,
        ssx: ?[]const f64,
        ssy: ?[]const f64,
        sst: ?[]const f64,
        norm: DftNorm,
        sigma: f64,
        norm_fn: DftNormFn,
    ) DftCurveError!DftSigmaCurves {
        if (slocation) |sl| {
            const fx = try DftSigmaFunc.initPacks(alloc, sl, norm, norm_fn);
            return .{ .fx = fx, .fy = fx, .ft = fx, .shared = true };
        }
        const fx = if (ssx) |a| try DftSigmaFunc.initPacks(alloc, a, norm, norm_fn) else DftSigmaFunc.initConst(norm, sigma, norm_fn);
        errdefer fx.deinit(alloc);
        const fy = if (ssy) |a| try DftSigmaFunc.initPacks(alloc, a, norm, norm_fn) else DftSigmaFunc.initConst(norm, sigma, norm_fn);
        errdefer fy.deinit(alloc);
        const ft = if (sst) |a| try DftSigmaFunc.initPacks(alloc, a, norm, norm_fn) else DftSigmaFunc.initConst(norm, sigma, norm_fn);
        return .{ .fx = fx, .fy = fy, .ft = ft, .shared = false };
    }

    pub fn deinit(self: *const DftSigmaCurves, alloc: std.mem.Allocator) void {
        self.fx.deinit(alloc);
        if (!self.shared) {
            self.fy.deinit(alloc);
            self.ft.deinit(alloc);
        }
    }
};

// --- NLMeans sweep tables & variant offsets -----------------------------------

pub const NlmVariant = struct {
    w_base: u32,
    q_base: u32,
    q_cnt: u32,
    w_boff: []u32,
};

pub fn freeNlmVariants(alloc: std.mem.Allocator, variants: []NlmVariant) void {
    for (variants) |v| alloc.free(v.w_boff);
    alloc.free(variants);
}

pub const NlmSweepTables = struct {
    variants: []NlmVariant,
    wq: std.ArrayList(i32),
    aq: std.ArrayList(i32),

    pub fn deinit(self: *NlmSweepTables, alloc: std.mem.Allocator) void {
        freeNlmVariants(alloc, self.variants);
        self.wq.deinit(alloc);
        self.aq.deinit(alloc);
    }
};

pub fn buildNlmSweepTables(alloc: std.mem.Allocator, dd: i32, a: i32, ss: i32, qb: u32) error{OutOfMemory}!NlmSweepTables {
    var wq_list: std.ArrayList(i32) = .empty;
    errdefer wq_list.deinit(alloc);
    var aq_list: std.ArrayList(i32) = .empty;
    errdefer aq_list.deinit(alloc);

    const spt_side: i32 = 2 * a + 1;
    const spt_area: i32 = spt_side * spt_side;
    const center: i32 = dd;
    const variants = try alloc.alloc(NlmVariant, @intCast(dd + 1));
    for (variants) |*v| v.* = .{ .w_base = 0, .q_base = 0, .q_cnt = 0, .w_boff = &.{} };
    errdefer freeNlmVariants(alloc, variants);

    var m: i32 = 0;
    while (m <= dd) : (m += 1) {
        const v = &variants[@intCast(m)];
        v.w_base = @intCast(wq_list.items.len / 8);
        v.q_base = @intCast(aq_list.items.len / 8);
        var boff: std.ArrayList(u32) = .empty;
        defer boff.deinit(alloc);
        var q_idx: u32 = 0;
        var kk: i32 = -m;
        while (kk <= 0) : (kk += 1) {
            var j: i32 = -a;
            while (j <= a) : (j += 1) {
                var i: i32 = -a;
                while (i <= a) : (i += 1) {
                    if (kk * spt_area + j * spt_side + i < 0) {
                        // Search-window schedule (`s >= 1`, antipodally symmetric, identical for `fused`
                        // and `split`): dense 9x9 core (`max(|i|,|j|) <= 4`) in every frame, then a 50% 3D
                        // interleaved checkerboard whose kept candidates carry importance weight `2`.
                        const cheb: u32 = @max(@abs(i), @abs(j));
                        const outer: bool = ss > 0 and cheb > 4;
                        if (outer and ((i + j + kk) & 1) != 0) continue;
                        const imp: f32 = if (outer) 2.0 else 1.0;

                        const b_local: u32 = q_idx % qb;
                        if (b_local == 0) {
                            try boff.append(alloc, @intCast(wq_list.items.len / 8 - v.w_base));
                        }
                        const slot_c: i32 = if (dd == 0) @intCast(b_local) else 2 * @as(i32, @intCast(b_local));
                        const slot_m: i32 = if (kk != 0) slot_c + 1 else slot_c;
                        try wq_list.appendSlice(alloc, &.{ center, i, j, kk, slot_c, 0, 0, 0 });
                        if (kk != 0) {
                            try wq_list.appendSlice(alloc, &.{ center - kk, i, j, kk, slot_m, 0, 0, 0 });
                        }
                        try aq_list.appendSlice(alloc, &.{ i, j, kk, slot_c, slot_m, @bitCast(imp), 0, 0 });
                        q_idx += 1;
                    }
                }
            }
        }
        try boff.append(alloc, @intCast(wq_list.items.len / 8 - v.w_base));
        v.q_cnt = q_idx;
        v.w_boff = try boff.toOwnedSlice(alloc);
    }

    return .{
        .variants = variants,
        .wq = wq_list,
        .aq = aq_list,
    };
}

// --- Allocation failure tests (imported by `src/abi_tests.zig`) ---------------

fn testNormFn(n: DftNorm, x: f64) f64 {
    return switch (n) {
        .identity => x,
        .sqrt => @sqrt(x),
        .cbrt => std.math.cbrt(x),
    };
}

test "Nnedi3Model.init releases all earlier slices on every allocation failure" {
    const run_q1 = struct {
        fn f(alloc: std.mem.Allocator) !void {
            const m = try Nnedi3Model.init(alloc, 16, 6, 32, 1);
            defer m.deinit(alloc);
            try std.testing.expectEqual(32 * 96, m.softmax_q1.len);
            try std.testing.expectEqual(0, m.softmax_q2.len);
            try std.testing.expectEqual(0, m.elliott_bias_q2.len);
        }
    }.f;
    try std.testing.checkAllAllocationFailures(std.testing.allocator, run_q1, .{});

    const run_q2 = struct {
        fn f(alloc: std.mem.Allocator) !void {
            const m = try Nnedi3Model.init(alloc, 16, 6, 32, 2);
            defer m.deinit(alloc);
            try std.testing.expectEqual(32 * 96, m.softmax_q1.len);
            try std.testing.expectEqual(32, m.elliott_bias_q2.len);
        }
    }.f;
    try std.testing.checkAllAllocationFailures(std.testing.allocator, run_q2, .{});
}

test "DftSigmaCurves.init releases partial axes on every allocation failure and domain error" {
    const c_x = [_]f64{ 0.0, 2.0, 0.5, 6.0, 1.0, 12.0 };
    const c_y = [_]f64{ 1.0, 10.0, 0.0, 4.0 };
    const c_t = [_]f64{ 0.0, 1.0, 0.25, 3.0, 1.0, 8.0 };

    // Shared slocation
    const run_shared = struct {
        fn f(alloc: std.mem.Allocator, sl: []const f64) !void {
            const c = try DftSigmaCurves.init(alloc, sl, null, null, null, .identity, 8.0, testNormFn);
            defer c.deinit(alloc);
            try std.testing.expect(c.shared);
            try std.testing.expectEqual(3, c.fx.locs.len);
        }
    }.f;
    try std.testing.checkAllAllocationFailures(std.testing.allocator, run_shared, .{&c_x});

    // Three independent curves
    const run_indep = struct {
        fn f(alloc: std.mem.Allocator, x: []const f64, y: []const f64, t: []const f64) !void {
            const c = try DftSigmaCurves.init(alloc, null, x, y, t, .cbrt, 8.0, testNormFn);
            defer c.deinit(alloc);
            try std.testing.expect(!c.shared);
            try std.testing.expectEqual(3, c.fx.locs.len);
            try std.testing.expectEqual(2, c.fy.locs.len);
            try std.testing.expectEqual(3, c.ft.locs.len);
        }
    }.f;
    try std.testing.checkAllAllocationFailures(std.testing.allocator, run_indep, .{ &c_x, &c_y, &c_t });

    // Mixed scalar + curve
    const run_mixed = struct {
        fn f(alloc: std.mem.Allocator, x: []const f64, t: []const f64) !void {
            const c = try DftSigmaCurves.init(alloc, null, x, null, t, .sqrt, 8.0, testNormFn);
            defer c.deinit(alloc);
            try std.testing.expectEqual(0, c.fy.locs.len);
            try std.testing.expectEqual(3, c.ft.locs.len);
        }
    }.f;
    try std.testing.checkAllAllocationFailures(std.testing.allocator, run_mixed, .{ &c_x, &c_t });

    // Domain error on later axis after valid fx/fy must not leak.
    const bad_dup = [_]f64{ 0.0, 1.0, 0.5, 2.0, 0.5, 3.0, 1.0, 4.0 };
    try std.testing.expectError(
        error.DuplicateLocations,
        DftSigmaCurves.init(std.testing.allocator, null, &c_x, &c_y, &bad_dup, .cbrt, 8.0, testNormFn),
    );
    const bad_range = [_]f64{ 0.5, 1.0, 1.0, 4.0 };
    try std.testing.expectError(
        error.IncompleteRange,
        DftSigmaCurves.init(std.testing.allocator, null, &c_x, &bad_range, null, .sqrt, 8.0, testNormFn),
    );
}

test "buildNlmSweepTables releases partial variants and boff on every allocation failure" {
    // Small deterministic case (2 variants, multiple boff growths, stays within GPA small buckets).
    const run = struct {
        fn f(alloc: std.mem.Allocator) !void {
            var tbl = try buildNlmSweepTables(alloc, 1, 1, 2, 1);
            defer tbl.deinit(alloc);
            try std.testing.expectEqual(2, tbl.variants.len);
            try std.testing.expectEqual(4, tbl.variants[0].q_cnt);
            try std.testing.expectEqual(13, tbl.variants[1].q_cnt);
            try std.testing.expect(tbl.variants[1].w_boff.len == 14);
        }
    }.f;
    try std.testing.checkAllAllocationFailures(std.testing.allocator, run, .{});

    // Larger multi-variant + outer-checkerboard case with forced remap failures on every alloc index.
    const count = blk: {
        var fa = std.testing.FailingAllocator.init(std.testing.allocator, .{ .resize_fail_index = 0 });
        var tbl = try buildNlmSweepTables(fa.allocator(), 2, 5, 2, 4);
        defer tbl.deinit(fa.allocator());
        try std.testing.expectEqual(3, tbl.variants.len);
        try std.testing.expect(tbl.variants[2].q_cnt > 0);
        try std.testing.expect(tbl.variants[2].w_boff.len >= 2);
        break :blk fa.alloc_index;
    };
    for (0..count) |fail_idx| {
        var fa = std.testing.FailingAllocator.init(std.testing.allocator, .{
            .fail_index = fail_idx,
            .resize_fail_index = 0,
        });
        try std.testing.expectError(error.OutOfMemory, buildNlmSweepTables(fa.allocator(), 2, 5, 2, 4));
        try std.testing.expectEqual(fa.allocated_bytes, fa.freed_bytes);
    }
}
