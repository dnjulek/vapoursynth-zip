//! Host-free NNEDI3 binary weight loader, SHA-256 verifier, process-wide raw
//! cache (for external `nnedi3_weights.bin`), and SIMD layout packer (INT16-HQ / FP32).

const std = @import("std");
const builtin = @import("builtin");
const common = @import("../common.zig");

const allocator = common.kernel_allocator;

pub const xdim_table = [7]u32{ 8, 16, 32, 48, 8, 16, 32 };
pub const ydim_table = [7]u32{ 6, 6, 6, 6, 4, 4, 4 };
pub const nns_table = [5]u32{ 16, 32, 64, 128, 256 };

pub const expected_weight_bytes: usize = 13_574_928;
pub const expected_weight_floats: usize = expected_weight_bytes / 4;

pub const expected_sha256: [32]u8 = .{
    0x27, 0xf3, 0x82, 0x43, 0x04, 0x35, 0xbb, 0x76,
    0x13, 0xde, 0xb1, 0xc5, 0x2f, 0x3c, 0x79, 0xc3,
    0x00, 0xc9, 0x86, 0x98, 0x12, 0xcf, 0xe2, 0x90,
    0x79, 0x43, 0x2a, 0x9c, 0x82, 0x25, 0x1d, 0x42,
};

pub const LoadError = error{
    OpenFailed,
    ReadFailed,
    InvalidWeights,
    OutOfMemory,
};

pub const PackParams = struct {
    nsize: u3,
    nns_sel: u3,
    qual: u2,
    etype: u1,
    pscrn: u3,
    pixel_half: f64,
    int16_predictor: bool = true,
    vec_lanes: usize,
};

pub const PrescreenerOld = struct {
    kernel_l0: [4][48]f32,
    bias_l0: [4]f32,
    kernel_l1: [4][4]f32,
    bias_l1: [4]f32,
    kernel_l2: [4][8]f32,
    bias_l2: [4]f32,
};

pub const PrescreenerNew = struct {
    kernel_l0: [4][64]f32,
    bias_l0: [4]f32,
    kernel_l1: [4][4]f32,
    bias_l1: [4]f32,
};

/// Packed predictor weights for one filter instance (built once in `create`).
/// Allocates only the selected path (`w_nm8_i16` + `w_scale_hq` when `int16_predictor=true`,
/// or `w_m4_f32` when `int16_predictor=false`).
pub const PackedWeights = struct {
    ps_old: PrescreenerOld = undefined,
    ps_new: PrescreenerNew = undefined,
    /// Per-qual biases: `[qual][2*N]` where `[0..N]` = softmax * log2(e), `[N..2*N]` = elliott.
    bias_f32: []align(64) f32 = &.{},
    /// Pixel-major MR=4 paired (softmax * log2(e), elliott) for FP32 GEMM: `[qual][N/4][2][fs][4]`.
    w_m4_f32: []align(64) f32 = &.{},
    /// Neuron-major 8W×1P overflow-proof 14-bit INT16-HQ weights:
    /// `[qual][chunks of cv<=4][fs/2][2*cv][2*V] i16` (paired k, k+1 per neuron lane).
    w_nm8_i16: []align(64) i16 = &.{},
    /// Per-neuron dequantization scales for `w_nm8_i16`: `[qual][2*N]`.
    w_scale_hq: []align(64) f32 = &.{},

    pub fn deinit(self: *const PackedWeights) void {
        allocator.free(self.bias_f32);
        allocator.free(self.w_m4_f32);
        allocator.free(self.w_nm8_i16);
        allocator.free(self.w_scale_hq);
    }
};

/// Refcounted handle to the raw `13.6 MiB` weights bytes. Shared process-wide
/// across filter instances and VapourSynth cores when loaded from disk, and a
/// zero-cost view when embedded (`-Dembed_weights=true`).
pub const RawHandle = struct {
    bytes: []const u8 = &.{},
    owned: bool = false,
    cached: bool = false,

    pub fn fromEmbedded(bytes: []const u8) RawHandle {
        return .{ .bytes = bytes };
    }

    pub fn deinit(self: *RawHandle) void {
        if (self.cached) {
            releaseCached();
        } else if (self.owned) {
            std.heap.c_allocator.free(self.bytes);
        }
        self.* = .{};
    }
};

const CacheState = struct {
    lock: std.Io.Mutex = .init,
    refcount: usize = 0,
    bytes: []u8 = &.{},
    path: []u8 = &.{},
};

var raw_cache: CacheState = .{};

pub fn acquireFile(path: []const u8) LoadError!RawHandle {
    raw_cache.lock.lockUncancelable(common.io);
    defer raw_cache.lock.unlock(common.io);

    if (raw_cache.refcount > 0 and std.mem.eql(u8, raw_cache.path, path)) {
        raw_cache.refcount += 1;
        return .{ .bytes = raw_cache.bytes, .cached = true };
    }

    const buf = try readAndVerifyFile(std.heap.c_allocator, path);
    errdefer std.heap.c_allocator.free(buf);

    if (raw_cache.refcount == 0) {
        const path_copy = std.heap.c_allocator.dupe(u8, path) catch return error.OutOfMemory;
        raw_cache.bytes = buf;
        raw_cache.path = path_copy;
        raw_cache.refcount = 1;
        return .{ .bytes = buf, .cached = true };
    }
    // Another path is already cached (e.g. an isolated test); return an uncached handle.
    return .{ .bytes = buf, .owned = true };
}

fn releaseCached() void {
    raw_cache.lock.lockUncancelable(common.io);
    defer raw_cache.lock.unlock(common.io);

    if (raw_cache.refcount == 0) return;
    raw_cache.refcount -= 1;
    if (raw_cache.refcount == 0) {
        std.heap.c_allocator.free(raw_cache.bytes);
        std.heap.c_allocator.free(raw_cache.path);
        raw_cache.bytes = &.{};
        raw_cache.path = &.{};
    }
}

const ReadResult = struct {
    alloc: std.mem.Allocator,
    path: []const u8,
    bytes: LoadError![]u8 = error.OpenFailed,
};

fn readAndVerifyThread(res: *ReadResult) void {
    res.bytes = readAndVerifyFileImpl(res.alloc, res.path);
}

/// Runs on a dedicated 8 MiB stack thread because `std.Io.Dir.openFile` on
/// Windows calls `wToPrefixedFileW` (>1 MiB stack in Debug, >450 KiB in
/// ReleaseFast), which overflows 1 MiB host stacks such as `vspipe.exe`.
pub fn readAndVerifyFile(alloc: std.mem.Allocator, path: []const u8) LoadError![]u8 {
    var res: ReadResult = .{ .alloc = alloc, .path = path };
    const thread = std.Thread.spawn(.{ .stack_size = 8 * 1024 * 1024 }, readAndVerifyThread, .{&res}) catch return error.OutOfMemory;
    thread.join();
    return res.bytes;
}

fn readAndVerifyFileImpl(alloc: std.mem.Allocator, path: []const u8) LoadError![]u8 {
    const file = std.Io.Dir.cwd().openFile(common.io, path, .{}) catch return error.OpenFailed;
    defer file.close(common.io);

    const buf = alloc.alloc(u8, expected_weight_bytes) catch return error.OutOfMemory;
    errdefer alloc.free(buf);

    var rbuf: [64 * 1024]u8 = undefined;
    var r = file.readerStreaming(common.io, &rbuf);
    r.interface.readSliceAll(buf) catch |err| switch (err) {
        error.EndOfStream => return error.InvalidWeights,
        error.ReadFailed => return error.ReadFailed,
    };
    if (r.interface.takeByte()) |_| {
        return error.InvalidWeights;
    } else |err| switch (err) {
        error.EndOfStream => {},
        error.ReadFailed => return error.ReadFailed,
    }

    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(buf, &digest, .{});
    if (!std.mem.eql(u8, &digest, &expected_sha256)) return error.InvalidWeights;
    return buf;
}

const RawModel = struct {
    xdim: u32,
    ydim: u32,
    nns: u32,
    qual: u32,
    softmax_q1: []f32 = &.{},
    elliott_q1: []f32 = &.{},
    softmax_bias_q1: []f32 = &.{},
    elliott_bias_q1: []f32 = &.{},
    softmax_q2: []f32 = &.{},
    elliott_q2: []f32 = &.{},
    softmax_bias_q2: []f32 = &.{},
    elliott_bias_q2: []f32 = &.{},

    fn init(xdim: u32, ydim: u32, nns: u32, qual: u32) error{OutOfMemory}!RawModel {
        const fs: usize = @as(usize, xdim) * ydim;
        const w_len: usize = @as(usize, nns) * fs;

        var m: RawModel = .{ .xdim = xdim, .ydim = ydim, .nns = nns, .qual = qual };
        errdefer m.deinit();

        m.softmax_q1 = try allocator.alloc(f32, w_len);
        m.elliott_q1 = try allocator.alloc(f32, w_len);
        m.softmax_bias_q1 = try allocator.alloc(f32, nns);
        m.elliott_bias_q1 = try allocator.alloc(f32, nns);
        if (qual >= 2) {
            m.softmax_q2 = try allocator.alloc(f32, w_len);
            m.elliott_q2 = try allocator.alloc(f32, w_len);
            m.softmax_bias_q2 = try allocator.alloc(f32, nns);
            m.elliott_bias_q2 = try allocator.alloc(f32, nns);
        }
        return m;
    }

    fn deinit(self: *const RawModel) void {
        allocator.free(self.softmax_q1);
        allocator.free(self.elliott_q1);
        allocator.free(self.softmax_bias_q1);
        allocator.free(self.elliott_bias_q1);
        allocator.free(self.softmax_q2);
        allocator.free(self.elliott_q2);
        allocator.free(self.softmax_bias_q2);
        allocator.free(self.elliott_bias_q2);
    }
};

fn vecMean(buf: []const f32) f64 {
    var acc: f64 = 0.0;
    for (buf) |v| acc += v;
    return acc / @as(f64, @floatFromInt(buf.len));
}

fn subtractMeanPs(comptime T: type, ps: *T, pixel_half: f64) void {
    for (0..4) |n| {
        const m = vecMean(&ps.kernel_l0[n]);
        for (&ps.kernel_l0[n]) |*x| {
            x.* = @floatCast((x.* - m) / pixel_half);
        }
    }
}

fn subtractMeanModel(m: *RawModel) error{OutOfMemory}!void {
    const fs: usize = @as(usize, m.xdim) * m.ydim;
    const nns: usize = m.nns;

    const sm_means = try allocator.alloc(f64, nns);
    defer allocator.free(sm_means);
    const el_means = try allocator.alloc(f64, nns);
    defer allocator.free(el_means);
    const mf = try allocator.alloc(f64, fs);
    defer allocator.free(mf);

    const onePass = struct {
        fn run(softmax: []f32, ell: []f32, softmax_bias: []f32, fs_: usize, nns_: usize, sm_m: []f64, el_m: []f64, mean_f: []f64) void {
            @memset(mean_f, 0.0);
            for (0..nns_) |nn| {
                sm_m[nn] = vecMean(softmax[nn * fs_ ..][0..fs_]);
                el_m[nn] = vecMean(ell[nn * fs_ ..][0..fs_]);
                for (0..fs_) |k| mean_f[k] += softmax[nn * fs_ + k] - sm_m[nn];
            }
            const nns_f: f64 = @floatFromInt(nns_);
            for (0..fs_) |k| mean_f[k] /= nns_f;
            const mean_bias = vecMean(softmax_bias);
            for (0..nns_) |nn| {
                for (0..fs_) |k| {
                    softmax[nn * fs_ + k] -= @floatCast(sm_m[nn] + mean_f[k]);
                    ell[nn * fs_ + k] -= @floatCast(el_m[nn]);
                }
                softmax_bias[nn] -= @floatCast(mean_bias);
            }
        }
    }.run;

    onePass(m.softmax_q1, m.elliott_q1, m.softmax_bias_q1, fs, nns, sm_means, el_means, mf);
    if (m.softmax_q2.len > 0) {
        onePass(m.softmax_q2, m.elliott_q2, m.softmax_bias_q2, fs, nns, sm_means, el_means, mf);
    }
}

fn readFloats(raw: []const u8, ptr: *usize, dst: []f32) void {
    for (dst) |*out| {
        const off = ptr.* * 4;
        out.* = @bitCast(std.mem.readInt(u32, raw[off..][0..4], .little));
        ptr.* += 1;
    }
}

pub fn packWeights(raw_weights: []const u8, p: PackParams) error{ InvalidWeights, OutOfMemory }!PackedWeights {
    if (raw_weights.len != expected_weight_bytes) return error.InvalidWeights;

    var ptr: usize = 0;
    var ps_old: PrescreenerOld = undefined;
    var ps_new_all: [3]PrescreenerNew = undefined;
    var model: RawModel = undefined;

    for (0..4) |n| readFloats(raw_weights, &ptr, &ps_old.kernel_l0[n]);
    readFloats(raw_weights, &ptr, &ps_old.bias_l0);
    for (0..4) |n| readFloats(raw_weights, &ptr, &ps_old.kernel_l1[n]);
    readFloats(raw_weights, &ptr, &ps_old.bias_l1);
    for (0..4) |n| readFloats(raw_weights, &ptr, &ps_old.kernel_l2[n]);
    readFloats(raw_weights, &ptr, &ps_old.bias_l2);

    for (0..3) |i| {
        var l0s: [4 * 64]f32 = undefined;
        var l1s: [4 * 4]f32 = undefined;
        readFloats(raw_weights, &ptr, &l0s);
        readFloats(raw_weights, &ptr, &ps_new_all[i].bias_l0);
        readFloats(raw_weights, &ptr, &l1s);
        readFloats(raw_weights, &ptr, &ps_new_all[i].bias_l1);
        for (0..4) |n| {
            for (0..64) |k| ps_new_all[i].kernel_l0[n][k] = l0s[(k / 8) * 32 + n * 8 + k % 8];
            for (0..4) |k| ps_new_all[i].kernel_l1[n][k] = l1s[k * 4 + n];
        }
    }

    var found = false;
    for (0..2) |m_| {
        for (0..5) |i| {
            for (0..7) |j| {
                const nns_v: usize = nns_table[i];
                const fs_v: usize = @as(usize, xdim_table[j]) * ydim_table[j];
                if (m_ == p.etype and i == p.nns_sel and j == p.nsize) {
                    var loaded = try RawModel.init(xdim_table[j], ydim_table[j], nns_table[i], p.qual);
                    errdefer loaded.deinit();
                    readFloats(raw_weights, &ptr, loaded.softmax_q1);
                    readFloats(raw_weights, &ptr, loaded.elliott_q1);
                    readFloats(raw_weights, &ptr, loaded.softmax_bias_q1);
                    readFloats(raw_weights, &ptr, loaded.elliott_bias_q1);
                    if (p.qual >= 2) {
                        readFloats(raw_weights, &ptr, loaded.softmax_q2);
                        readFloats(raw_weights, &ptr, loaded.elliott_q2);
                        readFloats(raw_weights, &ptr, loaded.softmax_bias_q2);
                        readFloats(raw_weights, &ptr, loaded.elliott_bias_q2);
                    } else {
                        ptr += 2 * nns_v * fs_v + 2 * nns_v;
                    }
                    model = loaded;
                    found = true;
                } else {
                    ptr += 4 * nns_v * fs_v + 4 * nns_v;
                }
            }
        }
    }
    if (!found or ptr != expected_weight_floats) return error.InvalidWeights;
    defer model.deinit();

    subtractMeanPs(PrescreenerOld, &ps_old, p.pixel_half);
    const ps_idx: usize = if (p.pscrn >= 2) p.pscrn - 2 else 0;
    var ps_new = ps_new_all[ps_idx];
    subtractMeanPs(PrescreenerNew, &ps_new, p.pixel_half);
    try subtractMeanModel(&model);

    const nns: usize = nns_table[p.nns_sel];
    const total_n: usize = 2 * nns;
    const fs: usize = @as(usize, xdim_table[p.nsize]) * ydim_table[p.nsize];
    const num_q: usize = p.qual;

    const bias_f32 = try allocator.alignedAlloc(f32, .@"64", num_q * total_n);
    errdefer allocator.free(bias_f32);

    const log2e: f64 = std.math.log2e;

    if (p.int16_predictor) {
        const w_nm8_i16 = try allocator.alignedAlloc(i16, .@"64", num_q * total_n * fs);
        errdefer allocator.free(w_nm8_i16);
        const w_scale_hq = try allocator.alignedAlloc(f32, .@"64", num_q * total_n);
        errdefer allocator.free(w_scale_hq);
        const sw_hq = try allocator.alloc(f64, total_n);
        defer allocator.free(sw_hq);

        const vl = p.vec_lanes;
        std.debug.assert(nns % vl == 0);
        std.debug.assert(fs % vl == 0);
        std.debug.assert((fs / 2) % 2 == 0);
        const nvh = nns / vl;
        // Overflow-proof 14-bit bound: |x_q[k]| <= 16383 and sum_k |w_q[k]| <= 131071
        // guarantees |sum_k w_q[k] * x_q[k]| <= 16383 * 131071 = 2.1473e9 < INT32_MAX.
        const wq_max_hq: f64 = 16383.0;
        const l1_limit_hq: f64 = 131071.0;

        for (0..num_q) |q| {
            const sm = if (q != 0) model.softmax_q2 else model.softmax_q1;
            const el = if (q != 0) model.elliott_q2 else model.elliott_q1;
            const sm_b = if (q != 0) model.softmax_bias_q2 else model.softmax_bias_q1;
            const el_b = if (q != 0) model.elliott_bias_q2 else model.elliott_bias_q1;

            const q_bias = bias_f32[q * total_n ..][0..total_n];
            const q_sc = w_scale_hq[q * total_n ..][0..total_n];
            const q_nm = w_nm8_i16[q * total_n * fs ..][0 .. total_n * fs];

            for (0..nns) |nn| {
                q_bias[nn] = @floatCast(@as(f64, sm_b[nn]) * log2e);
                q_bias[nns + nn] = el_b[nn];
                var max_sm: f64 = 1e-12;
                var max_el: f64 = 1e-12;
                var l1_sm: f64 = 1e-12;
                var l1_el: f64 = 1e-12;
                for (0..fs) |k| {
                    const sv = @abs(@as(f64, sm[nn * fs + k]) * log2e);
                    const ev = @abs(@as(f64, el[nn * fs + k]));
                    max_sm = @max(max_sm, sv);
                    max_el = @max(max_el, ev);
                    l1_sm += sv;
                    l1_el += ev;
                }
                sw_hq[nn] = @min(wq_max_hq / max_sm, (l1_limit_hq - @as(f64, @floatFromInt(fs))) / l1_sm);
                sw_hq[nns + nn] = @min(wq_max_hq / max_el, (l1_limit_hq - @as(f64, @floatFromInt(fs))) / l1_el);
                q_sc[nn] = @floatCast(1.0 / sw_hq[nn]);
                q_sc[nns + nn] = @floatCast(1.0 / sw_hq[nns + nn]);

                // Verify the overflow proof directly on the quantized integers in safe builds.
                if (comptime builtin.optimize.runtimeSafety()) {
                    var sum_sm: u64 = 0;
                    var sum_el: u64 = 0;
                    for (0..fs) |k| {
                        const qws: i32 = @intFromFloat(@round(@as(f64, sm[nn * fs + k]) * log2e * sw_hq[nn]));
                        const qwe: i32 = @intFromFloat(@round(@as(f64, el[nn * fs + k]) * sw_hq[nns + nn]));
                        std.debug.assert(@abs(qws) <= 16383 and @abs(qwe) <= 16383);
                        sum_sm += @abs(qws);
                        sum_el += @abs(qwe);
                    }
                    std.debug.assert(sum_sm <= 131071 and sum_el <= 131071);
                }
            }

            var out_i: usize = 0;
            var v0: usize = 0;
            while (v0 < nvh) {
                const cv = @min(@as(usize, 4), nvh - v0);
                for (0..fs / 2) |kp| {
                    const k0 = kp * 2;
                    const k1 = kp * 2 + 1;
                    for (0..cv) |c| {
                        for (0..vl) |lane| {
                            const nn = (v0 + c) * vl + lane;
                            q_nm[out_i + 2 * lane + 0] = @intFromFloat(@round(@as(f64, sm[nn * fs + k0]) * log2e * sw_hq[nn]));
                            q_nm[out_i + 2 * lane + 1] = @intFromFloat(@round(@as(f64, sm[nn * fs + k1]) * log2e * sw_hq[nn]));
                        }
                        out_i += 2 * vl;
                    }
                    for (0..cv) |c| {
                        for (0..vl) |lane| {
                            const nn = (v0 + c) * vl + lane;
                            q_nm[out_i + 2 * lane + 0] = @intFromFloat(@round(@as(f64, el[nn * fs + k0]) * sw_hq[nns + nn]));
                            q_nm[out_i + 2 * lane + 1] = @intFromFloat(@round(@as(f64, el[nn * fs + k1]) * sw_hq[nns + nn]));
                        }
                        out_i += 2 * vl;
                    }
                }
                v0 += cv;
            }
        }

        return .{
            .ps_old = ps_old,
            .ps_new = ps_new,
            .bias_f32 = bias_f32,
            .w_nm8_i16 = w_nm8_i16,
            .w_scale_hq = w_scale_hq,
        };
    }

    const w_m4_f32 = try allocator.alignedAlloc(f32, .@"64", num_q * total_n * fs);
    errdefer allocator.free(w_m4_f32);

    const n_blk4_half = nns / 4;
    for (0..num_q) |q| {
        const sm = if (q != 0) model.softmax_q2 else model.softmax_q1;
        const el = if (q != 0) model.elliott_q2 else model.elliott_q1;
        const sm_b = if (q != 0) model.softmax_bias_q2 else model.softmax_bias_q1;
        const el_b = if (q != 0) model.elliott_bias_q2 else model.elliott_bias_q1;

        const q_bias = bias_f32[q * total_n ..][0..total_n];
        const q_m4 = w_m4_f32[q * total_n * fs ..][0 .. total_n * fs];

        for (0..nns) |nn| {
            q_bias[nn] = @floatCast(@as(f64, sm_b[nn]) * log2e);
            q_bias[nns + nn] = el_b[nn];
        }
        for (0..n_blk4_half) |nb| {
            for (0..fs) |k| {
                for (0..4) |lane| {
                    const sm_idx = (nb * 2 + 0) * fs * 4 + k * 4 + lane;
                    const el_idx = (nb * 2 + 1) * fs * 4 + k * 4 + lane;
                    q_m4[sm_idx] = @floatCast(@as(f64, sm[(nb * 4 + lane) * fs + k]) * log2e);
                    q_m4[el_idx] = el[(nb * 4 + lane) * fs + k];
                }
            }
        }
    }

    return .{
        .ps_old = ps_old,
        .ps_new = ps_new,
        .bias_f32 = bias_f32,
        .w_m4_f32 = w_m4_f32,
    };
}
