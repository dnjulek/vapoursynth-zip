//! Shared device math & PRNG helpers for FGrain SPIR-V kernels (Vulkan implementation).

const std = @import("std");
const spirv = std.spirv;
const gpu = @import("gpu");
const bda = gpu.bda;
const intr = gpu.intr;
const sh = @import("shared").fgrain;

pub inline fn wangHash(seed_in: u32) u32 {
    var seed = (seed_in ^ 61) ^ (seed_in >> 16);
    seed *%= 9;
    seed ^= seed >> 4;
    seed *%= 668265261;
    seed ^= seed >> 15;
    return seed;
}

pub inline fn cellSeed(ix: i32, iy: i32, offset: i32) u32 {
    const x: u32 = @bitCast(ix);
    const y: u32 = @bitCast(iy);
    const off: u32 = @bitCast(offset);
    var s: u32 = (((y & 0xFFFF) << 16) +% (x & 0xFFFF)) +% off;
    if (s == 0) s = 1;
    return s;
}

pub const NoisePrng = struct {
    state: u32,

    pub inline fn init(seed: u32) NoisePrng {
        return .{ .state = wangHash(seed) };
    }

    pub inline fn nextU32(self: *NoisePrng) u32 {
        self.state ^= self.state << 13;
        self.state ^= self.state >> 17;
        self.state ^= self.state << 5;
        return self.state;
    }

    pub inline fn uniform01(self: *NoisePrng) f32 {
        // BIT-EXACT: `@as(f32, 4294967295.0) == 0x1p32`, so `* 0x1p-32` is an exact exponent shift
        // identical to `/ 4294967295.0`, replacing a 12-op IEEE FDIV with a single FMUL.
        return @as(f32, @floatFromInt(self.nextU32())) * 0x1p-32;
    }
};

pub inline fn randPoisson(p: *NoisePrng, lam: f32, prod_in: f32) i32 {
    const u = p.uniform01();
    var x: f32 = 0.0;
    if (u > prod_in) {
        var prod = prod_in;
        var sum = prod;
        const cap = @floor(10000.0 * lam);
        while (u > sum and x < cap) {
            x += 1.0;
            prod *= lam / x;
            sum += prod;
        }
    }
    return @intFromFloat(x);
}

pub inline fn randPoissonLazy(p: *NoisePrng, lam_ptr: bda.Ptr(f32), exp_ptr: bda.Ptr(f32), idx: u32) i32 {
    const u = p.uniform01();
    const prod_in = exp_ptr.load(idx);
    var x: f32 = 0.0;
    if (u > prod_in) {
        const lam = lam_ptr.load(idx);
        var prod = prod_in;
        var sum = prod;
        const cap = @floor(10000.0 * lam);
        while (u > sum and x < cap) {
            x += 1.0;
            prod *= lam / x;
            sum += prod;
        }
    }
    return @intFromFloat(x);
}

pub inline fn clampRoundCoord(v: f32, lim: i32) u32 {
    const clamped = @min(@max(v, 0.0), @as(f32, @floatFromInt(lim - 1)));
    // Non-negative pixel coordinate <= 65535: `floor(x + 0.5)` matches `roundf` for all rational cell corners.
    return @intFromFloat(clamped + 0.5);
}

pub inline fn sampleIndex(val: f32) u32 {
    const s = @min(@max(val * 255.1, 0.0), 255.0);
    return @intFromFloat(s);
}

pub fn randPoissonFromU(r_u32: u32, lam: f32, prod_in: f32) i32 {
    const u = @as(f32, @floatFromInt(r_u32)) * 0x1p-32;
    var x: f32 = 0.0;
    if (u > prod_in) {
        var prod = prod_in;
        var sum = prod;
        const cap = @floor(10000.0 * lam);
        while (u > sum and x < cap) {
            x += 1.0;
            prod *= lam / x;
            sum += prod;
        }
    }
    return @intFromFloat(x);
}

inline fn cellRandU32Direct(s_in: u32) u32 {
    const s: u32 = if (s_in == 0) 1 else s_in;
    var p = NoisePrng.init(s);
    return p.nextU32();
}

inline fn cellRandU32(ix: i32, row_seed: u32) u32 {
    return cellRandU32Direct(row_seed +% (@as(u32, @bitCast(ix)) & 0xFFFF));
}

inline fn countCellFromCdf(
    r_u32: u32,
    cdf: @Vector(4, u32),
    idx: u32,
    exp_ptr: bda.Ptr(f32),
    raw_lam_ptr: bda.Ptr(f32),
) i32 {
    return if (r_u32 > cdf[3])
        randPoissonFromU(r_u32, raw_lam_ptr.load(idx), exp_ptr.load(idx))
    else
        (if (r_u32 > cdf[0]) @as(i32, 1) else 0) +
            (if (r_u32 > cdf[1]) @as(i32, 1) else 0) +
            (if (r_u32 > cdf[2]) @as(i32, 1) else 0);
}

pub fn BinsHKernel(
    comptime M: comptime_int,
    comptime s_cov: anytype,
    comptime s_cdf: *addrspace(.shared) [256]@Vector(4, u32),
    comptime s_lam: *addrspace(.shared) [256]f32,
    comptime pc: *addrspace(.push_constant) const sh.PushBinsH,
) type {
    return struct {
        pub fn entry() callconv(.{ .spirv_kernel = .{ .x = sh.fast_threads, .y = 1, .z = 1 } }) void {
            const tid = spirv.local_invocation_id[0];
            const cdf_ptr = bda.Ptr(@Vector(4, u32)){ .addr = pc.level };
            const lam_ptr = bda.Ptr(f32){ .addr = pc.level + 4096 };
            const exp_ptr = bda.Ptr(f32){ .addr = pc.level + 5120 };
            const raw_lam_ptr = bda.Ptr(f32){ .addr = pc.level + 6144 };
            const src_ptr = bda.Ptr(f32){ .addr = pc.src };
            const gain_ptr = bda.Ptr(@Vector(2, f32)){ .addr = pc.gain };
            const tmp_ptr = bda.Ptr(f32){ .addr = pc.tmp };

            // 256 threads load 256 vec4<u32> CDFs + 256 f32 lambdas in 1 LDG.128 + 1 LDG.32 per thread.
            s_cdf[tid] = cdf_ptr.load(tid);
            s_lam[tid] = lam_ptr.load(tid);

            const width = pc.width;
            const height = pc.height;
            const stride_u: u32 = @intCast(pc.stride);
            const bw = pc.bw;
            const bh = pc.bh;
            const jx0 = pc.jx0;
            const jy0 = pc.jy0;
            const bin = pc.bin;
            const reach = pc.reach;
            const neg_inv2s2_log2e = pc.neg_inv2s2_log2e;
            const tile_w: u32 = @intCast(pc.tile_w);

            const x0: i32 = @intCast(spirv.workgroup_id[0] * sh.fast_tile_x);
            const x1: i32 = @min(x0 + @as(i32, sh.fast_tile_x), width) - 1;
            const k0: i32 = @intCast(spirv.workgroup_id[1] * sh.fast_tile_k);

            const jt0: i32 = @max(@as(i32, @intFromFloat(@ceil((@as(f32, @floatFromInt(x0)) - reach) / bin - 0.5))), jx0);
            const jt1: i32 = @min(@as(i32, @intFromFloat(@floor((@as(f32, @floatFromInt(x1)) + reach) / bin - 0.5))), jx0 + bw - 1);
            const nb: u32 = @bitCast(jt1 - jt0 + 1);
            intr.workgroupBarrier();

            const total_bins: u32 = sh.fast_tile_k * nb;
            const seed_u: u32 = @bitCast(pc.seed);
            const m_val: i32 = if (M > 0) M else pc.bin_m;
            const fast_ix = (jt0 * m_val >= 0) and ((jt1 + 1) * m_val <= 65536);
            const step_r: u32 = sh.fast_threads / nb;
            const step_c: u32 = sh.fast_threads - step_r * nb;
            var r: u32 = tid / nb;
            var c: u32 = tid - r * nb;
            var bi: u32 = tid;
            while (bi < total_bins) : (bi += sh.fast_threads) {
                const rk: i32 = k0 + @as(i32, @intCast(r));
                var cov: f32 = 0.0;
                if (rk < bh) {
                    const j_bin = jt0 + @as(i32, @intCast(c));
                    const k_bin = jy0 + rk;
                    const ix0 = j_bin * m_val;
                    const iy0 = k_bin * m_val;
                    var k_sum: i32 = 0;
                    var n_fix_i: u32 = 0;
                    var mu: f32 = 0.0;

                    if (comptime M > 0) {
                        var pxs: [M]u32 = undefined;
                        inline for (0..M) |a| {
                            pxs[a] = clampRoundCoord(pc.ag * @as(f32, @floatFromInt(ix0 + @as(i32, a))), width);
                        }
                        if (comptime M <= 4) {
                            inline for (0..M) |b| {
                                const iy = iy0 + @as(i32, b);
                                const py = clampRoundCoord(pc.ag * @as(f32, @floatFromInt(iy)), height);
                                const row = py * stride_u;
                                const row_seed: u32 = ((@as(u32, @bitCast(iy)) & 0xFFFF) << 16) +% seed_u;
                                const base_seed: u32 = row_seed +% @as(u32, @bitCast(ix0));
                                inline for (0..M) |a| {
                                    const idx = sampleIndex(src_ptr.load(row + pxs[a]));
                                    const cdf = s_cdf[idx];
                                    const s_in: u32 = if (fast_ix) (base_seed +% @as(u32, a)) else (row_seed +% (@as(u32, @bitCast(ix0 + @as(i32, a))) & 0xFFFF));
                                    k_sum += countCellFromCdf(cellRandU32Direct(s_in), cdf, idx, exp_ptr, raw_lam_ptr);
                                    mu += s_lam[idx];
                                    n_fix_i += @intFromBool(idx == 255);
                                }
                            }
                        } else {
                            var b: i32 = 0;
                            while (b < M) : (b += 1) {
                                const iy = iy0 + b;
                                const py = clampRoundCoord(pc.ag * @as(f32, @floatFromInt(iy)), height);
                                const row = py * stride_u;
                                const row_seed: u32 = ((@as(u32, @bitCast(iy)) & 0xFFFF) << 16) +% seed_u;
                                const base_seed: u32 = row_seed +% @as(u32, @bitCast(ix0));
                                inline for (0..M) |a| {
                                    const idx = sampleIndex(src_ptr.load(row + pxs[a]));
                                    const cdf = s_cdf[idx];
                                    const s_in: u32 = if (fast_ix) (base_seed +% @as(u32, a)) else (row_seed +% (@as(u32, @bitCast(ix0 + @as(i32, a))) & 0xFFFF));
                                    k_sum += countCellFromCdf(cellRandU32Direct(s_in), cdf, idx, exp_ptr, raw_lam_ptr);
                                    mu += s_lam[idx];
                                    n_fix_i += @intFromBool(idx == 255);
                                }
                            }
                        }
                    } else {
                        var b: i32 = 0;
                        while (b < m_val) : (b += 1) {
                            const iy = iy0 + b;
                            const py = clampRoundCoord(pc.ag * @as(f32, @floatFromInt(iy)), height);
                            const row = py * stride_u;
                            const row_seed: u32 = ((@as(u32, @bitCast(iy)) & 0xFFFF) << 16) +% seed_u;
                            var a: i32 = 0;
                            while (a < m_val) : (a += 1) {
                                const ix = ix0 + a;
                                const px = clampRoundCoord(pc.ag * @as(f32, @floatFromInt(ix)), width);
                                const idx = sampleIndex(src_ptr.load(row + px));
                                const cdf = s_cdf[idx];
                                k_sum += countCellFromCdf(cellRandU32(ix, row_seed), cdf, idx, exp_ptr, raw_lam_ptr);
                                mu += s_lam[idx];
                                n_fix_i += @intFromBool(idx == 255);
                            }
                        }
                    }
                    const n_fixed: f32 = @floatFromInt(n_fix_i);

                    const raw = 1.0 - intr.exp2(@as(f32, @floatFromInt(k_sum)) * pc.log2_1mq);
                    const mean = 1.0 - intr.exp2(-pc.q * mu * 1.44269504 + n_fixed * pc.log2_1mq);
                    const t = @min(pc.q * (mu + n_fixed) * pc.gain_scale, 255.0);
                    const gi: u32 = @min(@as(u32, @intFromFloat(@max(t, 0.0))), 254);
                    const gv = gain_ptr.load(gi);
                    const g = intr.fma(gv[1], t - @as(f32, @floatFromInt(gi)), gv[0]);
                    cov = mean + g * (raw - mean);
                }
                s_cov[r * tile_w + c] = cov;
                r += step_r;
                c += step_c;
                if (c >= nb) {
                    c -= nb;
                    r += 1;
                }
            }
            intr.workgroupBarrier();

            // Phase 2: 256 threads filter 4 x 128 = 512 outputs, fusing 2 rows (r0, r0+2) per thread
            // so horizontal Gaussian exp2 weights & wsum are computed once for both rows.
            const width_u: u32 = @intCast(width);
            const r0: u32 = tid >> 7; // 0 or 1
            const lx: u32 = tid & 127;
            const x: i32 = x0 + @as(i32, @intCast(lx));
            if (x >= width) return;
            const k_a: i32 = k0 + @as(i32, @intCast(r0));
            if (k_a >= bh) return;
            const k_b: i32 = k_a + 2;
            const has_b = k_b < bh;

            const xf: f32 = @floatFromInt(x);
            const j0: i32 = @max(@as(i32, @intFromFloat(@ceil((xf - reach) / bin - 0.5))), jx0);
            const j1: i32 = @min(@as(i32, @intFromFloat(@floor((xf + reach) / bin - 0.5))), jx0 + bw - 1);
            const row_a = r0 * tile_w;
            const row_b = (r0 + 2) * tile_w;

            var acc_a: f32 = 0.0;
            var acc_b: f32 = 0.0;
            var wsum: f32 = 0.0;
            var d: f32 = (@as(f32, @floatFromInt(j0)) + 0.5) * bin - xf;
            var c_idx: u32 = @bitCast(j0 - jt0);
            var j: i32 = j0;
            while (j <= j1) : ({
                j += 1;
                d += bin;
                c_idx += 1;
            }) {
                const w = intr.exp2(d * d * neg_inv2s2_log2e);
                acc_a += w * s_cov[row_a + c_idx];
                if (has_b) acc_b += w * s_cov[row_b + c_idx];
                wsum += w;
            }
            const inv_w = 1.0 / wsum;
            const xu: u32 = @intCast(x);
            tmp_ptr.store(@as(u32, @intCast(k_a)) * width_u + xu, acc_a * inv_w);
            if (has_b) {
                tmp_ptr.store(@as(u32, @intCast(k_b)) * width_u + xu, acc_b * inv_w);
            }
        }
    };
}
