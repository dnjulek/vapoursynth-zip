//! Phase 0 unit tests:
//! 1. Comptime ABI layout verification for `VSVulkan4` structs & `VSVULKANAPI` slot count (B5).
//! 2. Exact IEEE-754 `f32ToF16Rte` verification against hardware `@as(f16, x)` RTE across normals,
//!    subnormals, tie-to-even boundaries, overflow, signed zero, Inf, and NaN (B3).
//! 3. `roundEven` tie-to-even verification.

const std = @import("std");
const vapoursynth = @import("vapoursynth");
const vs = vapoursynth.vapoursynth4;
const vsvk = vapoursynth.vsvulkan4;
const gpu = @import("gpu");
const intr = gpu.intr;
const io = gpu.io;
const shared = @import("shared");

test "VSVulkan4 struct ABI layouts (x86_64/64-bit C ABI)" {
    if (@sizeOf(usize) != 8) return;

    try std.testing.expectEqual(48, @sizeOf(vsvk.CoreHandles));
    try std.testing.expectEqual(0, @offsetOf(vsvk.CoreHandles, "instance"));
    try std.testing.expectEqual(8, @offsetOf(vsvk.CoreHandles, "physicalDevice"));
    try std.testing.expectEqual(16, @offsetOf(vsvk.CoreHandles, "device"));
    try std.testing.expectEqual(24, @offsetOf(vsvk.CoreHandles, "getInstanceProcAddr"));
    try std.testing.expectEqual(32, @offsetOf(vsvk.CoreHandles, "computeQueueFamily"));
    try std.testing.expectEqual(36, @offsetOf(vsvk.CoreHandles, "computeQueueIndex"));
    try std.testing.expectEqual(40, @offsetOf(vsvk.CoreHandles, "transferQueueFamily"));
    try std.testing.expectEqual(44, @offsetOf(vsvk.CoreHandles, "transferQueueIndex"));

    try std.testing.expectEqual(32, @sizeOf(vsvk.PlaneInfo));
    try std.testing.expectEqual(0, @offsetOf(vsvk.PlaneInfo, "buffer"));
    try std.testing.expectEqual(8, @offsetOf(vsvk.PlaneInfo, "bufferSize"));
    try std.testing.expectEqual(16, @offsetOf(vsvk.PlaneInfo, "readySemaphore"));
    try std.testing.expectEqual(24, @offsetOf(vsvk.PlaneInfo, "readyValue"));

    try std.testing.expectEqual(40, @sizeOf(vsvk.BufferInfo));
    try std.testing.expectEqual(40, @sizeOf(vsvk.MemoryInfo));
    try std.testing.expectEqual(56, @sizeOf(vsvk.ExportedMemory));
    try std.testing.expectEqual(16, @sizeOf(vsvk.ExportedSemaphore));

    // VSVULKANAPI must have exactly 44 function pointers matching stock R82 VSVulkan4.h.
    const api_fields = @typeInfo(vsvk.API).@"struct".field_names;
    try std.testing.expectEqual(44, api_fields.len);
    try std.testing.expectEqual(44 * @sizeOf(usize), @sizeOf(vsvk.API));

    // VSAPI must include getCoreInfo2 before API 4.3 entries (createVideoFilterEx, getVulkanAPI, getNodeResidency).
    try std.testing.expect(@offsetOf(vs.API, "getCoreInfo2") < @offsetOf(vs.API, "createVideoFilterEx"));
    try std.testing.expect(@offsetOf(vs.API, "createVideoFilterEx") < @offsetOf(vs.API, "getVulkanAPI"));
    try std.testing.expect(@offsetOf(vs.API, "getVulkanAPI") < @offsetOf(vs.API, "getNodeResidency"));
}

test "f32ToF16Rte matches IEEE-754 RTE across normals, subnormals, ties, overflow, Inf, NaN" {
    // Test every single f16 bit pattern round-trip and midpoint ties.
    for (0..65536) |h_usize| {
        const h: u16 = @intCast(h_usize);
        const hf: f16 = @bitCast(h);
        const f: f32 = @floatCast(hf);
        const got = intr.f32ToF16Rte(f);
        if (std.math.isNan(f)) {
            // Must remain NaN with same sign.
            try std.testing.expect((got & 0x7C00) == 0x7C00 and (got & 0x03FF) != 0);
        } else {
            try std.testing.expectEqual(h, got);
        }
    }

    // Dense sweep around subnormal boundary, normal boundary, ties-to-even, and overflow.
    const special_bits = [_]u32{
        0x0000_0000, 0x8000_0000, // +0, -0
        0x3300_0000, 0x3300_0001, 0x32FF_FFFF, // smallest half subnormal / 2 tie (2^-25)
        0x3380_0000, 0x3380_0001, 0x337F_FFFF, // smallest half subnormal (2^-24)
        0x33C0_0000, 0x33C0_0001, 0x33BF_FFFF, // 1.5 * 2^-24 tie (odd -> rounds up to 2)
        0x387F_E000, 0x387F_F000, 0x387F_F001, // subnormal -> normal boundary
        0x3880_0000, 0x3880_1000, 0x3880_1001, 0x3880_3000, // normal ties (even vs odd mantissa)
        0x3F80_0000, 0x3F80_1000, 0x3F80_1001, 0x3F80_2000, 0x3F80_3000, // around 1.0
        0x477F_E000, 0x477F_EFFF, 0x477F_F000, 0x4780_0000, // 65504 max normal, 65520 tie -> Inf
        0x7F80_0000, 0xFF80_0000, // +Inf, -Inf
        0x7FC0_0000, 0x7F80_0001, 0xFFC0_0001, // NaNs
    };
    for (special_bits) |bits| {
        for ([_]u32{ bits, bits ^ 0x8000_0000 }) |b| {
            const f: f32 = @bitCast(b);
            const expected_h: f16 = @floatCast(f);
            const expected: u16 = @bitCast(expected_h);
            const got = intr.f32ToF16Rte(f);
            if (std.math.isNan(f)) {
                try std.testing.expect((got & 0x7C00) == 0x7C00 and (got & 0x03FF) != 0);
            } else {
                try std.testing.expectEqual(expected, got);
            }
        }
    }

    // Sweep 100,000 evenly-spaced f32 bit patterns covering the entire half range.
    var b: u32 = 0x3280_0000;
    while (b <= 0x4800_0000) : (b += 0x0000_0777) {
        const f: f32 = @bitCast(b);
        const expected: u16 = @bitCast(@as(f16, @floatCast(f)));
        try std.testing.expectEqual(expected, intr.f32ToF16Rte(f));
    }
}

test "roundEven and unsigned->signed widening helpers" {
    try std.testing.expectEqual(@as(f32, 0.0), intr.roundEven(0.5));
    try std.testing.expectEqual(@as(f32, 2.0), intr.roundEven(1.5));
    try std.testing.expectEqual(@as(f32, 2.0), intr.roundEven(2.5));
    try std.testing.expectEqual(@as(f32, 4.0), intr.roundEven(3.5));
    try std.testing.expectEqual(@as(i32, 255), io.u8ToI32(255));
    try std.testing.expectEqual(@as(i32, 65535), io.u16ToI32(65535));
}

test "f32ToF16Rtz exact round-trip and RTZ edge cases" {
    for (0..65536) |i| {
        const h_bits: u16 = @intCast(i);
        const h: f16 = @bitCast(h_bits);
        const f: f32 = @floatCast(h);
        const got = intr.f32ToF16Rtz(f);
        if (std.math.isNan(h)) {
            try std.testing.expect((got & 0x7C00) == 0x7C00 and (got & 0x03FF) != 0);
        } else {
            try std.testing.expectEqual(h_bits, got);
        }
    }
    // RTZ truncation checks: midpoint values must truncate toward zero, finite > 65504 -> 65504 (0x7BFF).
    try std.testing.expectEqual(@as(u16, 0x3C00), intr.f32ToF16Rtz(@bitCast(@as(u32, 0x3F80_1FFF))));
    try std.testing.expectEqual(@as(u16, 0xBC00), intr.f32ToF16Rtz(@bitCast(@as(u32, 0xBF80_1FFF))));
    try std.testing.expectEqual(@as(u16, 0x0000), intr.f32ToF16Rtz(@bitCast(@as(u32, 0x337F_FFFF))));
    try std.testing.expectEqual(@as(u16, 0x0001), intr.f32ToF16Rtz(@bitCast(@as(u32, 0x3380_0000))));
    try std.testing.expectEqual(@as(u16, 0x7BFF), intr.f32ToF16Rtz(65520.0));
    try std.testing.expectEqual(@as(u16, 0xFBFF), intr.f32ToF16Rtz(-1e30));
    try std.testing.expectEqual(@as(u16, 0x7C00), intr.f32ToF16Rtz(std.math.inf(f32)));
    try std.testing.expectEqual(@as(u16, 0xFC00), intr.f32ToF16Rtz(-std.math.inf(f32)));
}

test "unormStore16 32-bit identity matches 64-bit formula exhaustively" {
    var k: u32 = 0;
    while (k <= 1048576) : (k += 1) {
        const x: f32 = @as(f32, @floatFromInt(k)) * (1.0 / 1048576.0);
        const expected: u16 = @intCast((@as(u64, k) * 65535 + 524287) >> 20);
        try std.testing.expectEqual(expected, intr.unormStore16(x));
    }
    try std.testing.expectEqual(@as(u16, 0), intr.unormStore16(-0.5));
    try std.testing.expectEqual(@as(u16, 65535), intr.unormStore16(1.5));
}

test "EEDI3 push constant layouts fit guaranteed 128-byte limit" {
    try std.testing.expect(@sizeOf(shared.eedi3.AuxPush) <= 128);
    try std.testing.expect(@sizeOf(shared.eedi3.InterpPush) <= 128);
    try std.testing.expectEqual(112, @sizeOf(shared.eedi3.AuxPush));
    try std.testing.expectEqual(128, @sizeOf(shared.eedi3.InterpPush));
}

test "NLMeans push constant layouts fit guaranteed 128-byte limit" {
    try std.testing.expect(@sizeOf(shared.nlmeans.SplitPush) <= 128);
    try std.testing.expect(@sizeOf(shared.nlmeans.FusedPush) <= 128);
    try std.testing.expectEqual(120, @sizeOf(shared.nlmeans.SplitPush));
    try std.testing.expectEqual(104, @sizeOf(shared.nlmeans.FusedPush));
}

test "DFTTest push constant layouts fit guaranteed 128-byte limit" {
    try std.testing.expect(@sizeOf(shared.dfttest.FusedPush) <= 128);
    try std.testing.expect(@sizeOf(shared.dfttest.FinalizePush) <= 128);
    try std.testing.expectEqual(128, @sizeOf(shared.dfttest.FusedPush));
    try std.testing.expectEqual(40, @sizeOf(shared.dfttest.FinalizePush));
}

test "BM3D push constant layouts fit guaranteed 128-byte limit" {
    try std.testing.expect(@sizeOf(shared.bm3d.Bm3dPush) <= 128);
    try std.testing.expect(@sizeOf(shared.bm3d.AuxPush) <= 128);
    try std.testing.expectEqual(88, @sizeOf(shared.bm3d.Bm3dPush));
    try std.testing.expectEqual(48, @sizeOf(shared.bm3d.AuxPush));
}

test "BM3D packed 16-bit patch coordinate bounds" {
    const cases = [_]struct { dim: i32, ok: bool }{
        .{ .dim = -1, .ok = false },
        .{ .dim = 0, .ok = false },
        .{ .dim = 7, .ok = false },
        .{ .dim = 8, .ok = true },
        .{ .dim = 65535, .ok = true },
        .{ .dim = 65536, .ok = true },
        .{ .dim = 65543, .ok = true },
        .{ .dim = 65544, .ok = false },
        .{ .dim = std.math.maxInt(i32), .ok = false },
    };
    for (cases) |c| {
        try std.testing.expectEqual(c.ok, shared.bm3d.fitsPackedCoords(c.dim, 16));
        try std.testing.expectEqual(c.ok, shared.bm3d.fitsPackedCoords(16, c.dim));
    }
    // Original plane height of 40,000 is legal even if temporal stacking multiplies it beyond 65,543.
    const orig_h: i32 = 40000;
    try std.testing.expect(shared.bm3d.fitsPackedCoords(16, orig_h));
    try std.testing.expect(!shared.bm3d.fitsPackedCoords(16, orig_h * 6));
}

test "dispatch.tile1D covers groups one-to-one within device limits" {
    const d = shared.dispatch;
    try std.testing.expectError(error.InvalidLimit, d.tile1D(10, 0, 10, 1));
    try std.testing.expectError(error.InvalidLimit, d.tile1D(10, 10, 0, 1));
    try std.testing.expectError(error.InvalidLimit, d.tile1D(10, 10, 10, 0));
    try std.testing.expectError(error.ExceedsDeviceLimits, d.tile1D(100, 7, 7, 1));
    try std.testing.expectError(error.IndexOverflow, d.tile1D(1 << 25, 65535, 65535, 256));

    const zero_grid = try d.tile1D(0, 7, 7, 256);
    try std.testing.expectEqual(@as(u32, 0), zero_grid.x);
    try std.testing.expectEqual(@as(u32, 1), zero_grid.y);

    // Exhaustive 1-to-1 coverage verification on small caps.
    for ([_]u64{ 1, 6, 7, 8, 14, 15, 48, 49 }) |g_total| {
        const grid = try d.tile1D(g_total, 7, 7, 32);
        try std.testing.expect(grid.x <= 7 and grid.y <= 7);
        try std.testing.expect(@as(u64, grid.x) * @as(u64, grid.y) >= g_total);
        var seen: [64]bool = @splat(false);
        var valid_hits: u64 = 0;
        for (0..grid.x) |gx| {
            for (0..grid.y) |gy| {
                const flat: u64 = gx * grid.y + gy;
                if (flat < g_total) {
                    try std.testing.expect(!seen[@intCast(flat)]);
                    seen[@intCast(flat)] = true;
                    valid_hits += 1;
                }
            }
        }
        try std.testing.expectEqual(g_total, valid_hits);
    }

    // Real-world Vulkan 65,535 boundary counts (DFTTest 66,413; BM3D res_i2f 81,000).
    for ([_]u64{ 65534, 65535, 65536, 66413, 81000 }) |g_total| {
        const grid = try d.tile1D(g_total, 65535, 65535, 256);
        try std.testing.expect(grid.x <= 65535 and grid.y <= 65535);
        try std.testing.expect(@as(u64, grid.x) * @as(u64, grid.y) >= g_total);
        if (g_total <= 65535) {
            try std.testing.expectEqual(@as(u32, @intCast(g_total)), grid.x);
            try std.testing.expectEqual(@as(u32, 1), grid.y);
        } else {
            try std.testing.expect(grid.y >= 2);
        }
    }

    // Modeled NNEDI3 indirect dispatch bounds for both group sizes (16 and 32 px/WG).
    for ([_]u32{ 16, 32 }) |wg_px| {
        const max_pixels: u32 = 128 * 96;
        const max_groups = d.ceilDivU64(max_pixels, wg_px);
        const grid = try d.tile1D(max_groups, 7, 65535, wg_px);
        const div_px = try d.indirectDivisor(wg_px, grid.y);
        try std.testing.expectEqual(@as(u32, 0), d.indirectGroupsX(0, div_px));
        for ([_]u32{ 1, wg_px, div_px, div_px + 1, max_pixels - 1, max_pixels }) |npix| {
            const gx = d.indirectGroupsX(npix, div_px);
            try std.testing.expect(gx <= 7);
            try std.testing.expect(@as(u64, gx) * @as(u64, grid.y) * wg_px >= npix);
        }
    }
}

test "Resample push constant layout fits guaranteed 128-byte limit" {
    try std.testing.expect(@sizeOf(shared.resample.Push) <= 128);
    try std.testing.expectEqual(120, @sizeOf(shared.resample.Push));
}

test "FGrain push constant layouts and f32ToU32Threshold exactness" {
    try std.testing.expectEqual(104, @sizeOf(shared.fgrain.PushBinsH));
    try std.testing.expectEqual(48, @sizeOf(shared.fgrain.PushFilterV));
    try std.testing.expectEqual(128, @sizeOf(shared.fgrain.PushExact));
    try std.testing.expectEqual(88, @sizeOf(shared.fgrain.PushLegacy));
    try std.testing.expect(shared.fgrain.fast_sm24k_bytes <= 16384);
    try std.testing.expect(shared.fgrain.fast_sm48k_bytes <= 32768);
    try std.testing.expect(shared.fgrain.exact_sm32k_bytes <= 32768);
    try std.testing.expect(shared.fgrain.exact_smem_bytes <= 49152);

    const max_u32 = std.math.maxInt(u32);
    try std.testing.expectEqual(@as(u32, 0), shared.fgrain.f32ToU32Threshold(0.0));
    try std.testing.expectEqual(@as(u32, 0), shared.fgrain.f32ToU32Threshold(-0.0));
    try std.testing.expectEqual(@as(u32, 0), shared.fgrain.f32ToU32Threshold(-1.0));
    try std.testing.expectEqual(max_u32, shared.fgrain.f32ToU32Threshold(1.0));
    try std.testing.expectEqual(max_u32, shared.fgrain.f32ToU32Threshold(1.5));
    try std.testing.expectEqual(max_u32, shared.fgrain.f32ToU32Threshold(std.math.inf(f32)));
    try std.testing.expectEqual(max_u32, shared.fgrain.f32ToU32Threshold(std.math.nan(f32)));

    // Verify exact boundary: for every sampled threshold c in (0, 1), u(thr) <= c and u(thr + 1) > c.
    const samples = [_]f32{
        0x1p-32,    0x1p-31,    1e-7,                            1e-4,
        0.12345679, 0.5,        @bitCast(@as(u32, 0x3F00_0001)), 0.75,
        0.9,        0.99999994, @bitCast(@as(u32, 0x3F7F_FFFF)),
    };
    for (samples) |c| {
        const thr = shared.fgrain.f32ToU32Threshold(c);
        const u_lo: f32 = @as(f32, @floatFromInt(thr)) * 0x1p-32;
        try std.testing.expect(u_lo <= c);
        if (thr < max_u32) {
            const u_hi: f32 = @as(f32, @floatFromInt(thr + 1)) * 0x1p-32;
            try std.testing.expect(u_hi > c);
        }
    }
}

test "EEDI3 push constant layouts and dilateWord exactness" {
    try std.testing.expectEqual(112, @sizeOf(shared.eedi3.AuxPush));
    try std.testing.expectEqual(128, @sizeOf(shared.eedi3.InterpPush));

    // Exhaustively check dilateWord against CPU buildBmask for all mdis in 1..40 across edge widths.
    var prng = std.Random.DefaultPrng.init(0xEE013);
    const rand = prng.random();
    const widths = [_]u32{ 1, 2, 3, 15, 31, 32, 33, 63, 64, 65, 96, 129, 257 };
    var mask: [257]u8 = undefined;
    var ref_bm: [257]bool = undefined;
    var raw_words: [9]u32 = undefined;

    for (widths) |w| {
        const nwords = (w + 31) >> 5;
        for (0..3) |pat| {
            @memset(mask[0..w], 0);
            if (pat == 0) {
                // Single pixel at start, middle, and end.
                mask[0] = 1;
                mask[w / 2] = 1;
                mask[w - 1] = 1;
            } else if (pat == 1) {
                // Sparse random ~5%.
                for (0..w) |x| {
                    if (rand.intRangeLessThan(u32, 0, 20) == 0) mask[x] = 1;
                }
            } else {
                // Boundary stress around bit 31/32/63/64.
                if (w > 32) mask[32] = 1;
                if (w > 64) mask[63] = 1;
                if (w > 40) mask[40] = 1;
            }
            @memset(raw_words[0..nwords], 0);
            for (0..w) |x| {
                if (mask[x] != 0) raw_words[x >> 5] |= @as(u32, 1) << @as(u5, @truncate(x & 31));
            }
            var mdis: u32 = 1;
            while (mdis <= 40) : (mdis += 1) {
                for (0..w) |x| {
                    const lo: usize = if (x > mdis) x - mdis else 0;
                    const hi: usize = @min(w - 1, x + mdis);
                    var on = false;
                    for (lo..hi + 1) |k| {
                        if (mask[k] != 0) {
                            on = true;
                            break;
                        }
                    }
                    ref_bm[x] = on;
                }
                const rem = w & 31;
                const tail_mask: u32 = if (rem == 0) 0xFFFF_FFFF else (@as(u32, 1) << @as(u5, @truncate(rem))) - 1;
                for (0..nwords) |wi| {
                    const wm2: u32 = if (wi >= 2) raw_words[wi - 2] else 0;
                    const wm1: u32 = if (wi >= 1) raw_words[wi - 1] else 0;
                    const w0: u32 = raw_words[wi];
                    const wp1: u32 = if (wi + 1 < nwords) raw_words[wi + 1] else 0;
                    const wp2: u32 = if (wi + 2 < nwords) raw_words[wi + 2] else 0;
                    var d = shared.eedi3.dilateWord(wm2, wm1, w0, wp1, wp2, mdis);
                    if (wi == nwords - 1) d &= tail_mask;
                    for (0..32) |b| {
                        const x = wi * 32 + b;
                        if (x >= w) break;
                        const got = ((d >> @as(u5, @truncate(b))) & 1) != 0;
                        try std.testing.expectEqual(ref_bm[x], got);
                    }
                }
            }
        }
    }
}

test "SSIMULACRA2 push constants and shared-memory budgets" {
    const sh = shared.ssimulacra2;
    try std.testing.expect(@sizeOf(sh.PrepPush) <= 128);
    try std.testing.expect(@sizeOf(sh.Scale0MegaPush) <= 128);
    try std.testing.expect(@sizeOf(sh.BlurXybPush) <= 128);
    try std.testing.expect(@sizeOf(sh.ScaleStepPush) <= 128);
    try std.testing.expect(@sizeOf(sh.FinalReducePush) <= 128);
    try std.testing.expect(sh.smem_floats * @sizeOf(f32) <= 24 * 1024);
    try std.testing.expectEqual(@as(u64, 864), sh.readback_bytes);
}

test {
    _ = @import("filters/host_alloc.zig");
}
