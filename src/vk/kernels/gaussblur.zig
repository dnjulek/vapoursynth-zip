//! Zig SPIR-V compute kernels for GaussBlur (Vulkan).
//!
//! Exports 20 entry points from one SPIR-V module sharing a single 16 KiB `smem` array:
//! - `gauss_small_{u8,u16,f16,f32}` (`32x8`, `32x32` tile): single-load fused shared-memory
//!   vertical+horizontal pass (`RAD <= 8`, reads each input pixel once instead of `KLEN` times).
//! - `gauss_vert_{u8,u16,f16,f32}` (`32x8`, `32x64` tile): 32-lane coalesced separable vertical
//!   pass (`8` rows/thread, `<= 32` regs) with clamp-free interior and branch-free 3-phase loop.
//! - `gauss_horiz_{u8,u16,f16,f32}` (`32x8`, `128x8` tile): 100% coalesced shared-memory
//!   horizontal pass (`4` strided cols/thread, 0 bank conflicts, `4x` unrolled, `RAD <= 192`)
//!   with coalesced direct fallback for extreme `RAD > 192`.
//! - `gauss_vert_ds2_{u8,u16,f16,f32}` (`32x8`, `32x64` half-res tile): fused `[1,3,3,1]/8`
//!   prefilter + 2x decimation + half-res vertical Gaussian into a padded scratch whose border
//!   samples reproduce the full-res reflect-101 mirror (`sigma >= 6.0` pyramid path).
//! - `gauss_horiz_us2_{u8,u16,f16,f32}` (`32x8`, `64x16` full-res tile): half-res horizontal
//!   Gaussian in bank-free odd-pitch `smem` + separable 4-tap Catmull-Rom 2x2 upsample.
//!
//! All `small`/`vert`/`horiz` paths preserve exact `k = 0 .. KLEN - 1` `sum += v * w` order
//! (exact FIR); the `sigma >= 6.0` 2x pyramid is an approximation (see
//! `shared/gaussblur.zig` for its accuracy) at several times lower GPU cost.

const std = @import("std");
const spirv = std.spirv;
const gpu = @import("gpu");
const bda = gpu.bda;
const intr = gpu.intr;
const io = gpu.io;
const sh = @import("shared").gaussblur;

pub const panic = std.debug.no_panic;

const pc = @extern(*addrspace(.push_constant) const sh.Push, .{
    .name = "pc",
});

extern var smem: [sh.smem_floats]f32 addrspace(.shared);
extern var smem_v4: [sh.smem_floats / 4]@Vector(4, f32) addrspace(.shared);

/// Small-path tap weight `k` (specialization constant `SpecId.w0 + k`, 0.0 beyond `KLEN`): folds to
/// an immediate instead of a per-tap global load (AMD issued `global_load` + `s_waitcnt vmcnt(0)`
/// per tap, serializing the convolution on memory latency).
inline fn smallWeight(comptime k: u32) f32 {
    return spirv.specConst(f32, 0.0, sh.SpecId.w0 + k);
}

fn SmallKernel(comptime fmt: sh.SampleFormat) type {
    return struct {
        /// Fill rows `ly + 8*r` (`r < small_fill_rows`) and cols `lx + 32*c` (`c < 2`) of the
        /// `tile_w x in_h` input tile: all loads first (clamped in-tile addresses, so every load is
        /// unconditional and in flight together), then the guarded `smem` stores.
        inline fn fillTile(comptime interior: bool, lx: u32, ly: u32, gx0: i32, gy0: i32, radi: i32, wi: i32, hi: i32, tile_w: u32, in_h: u32, stride: u32) void {
            const n_r = sh.small_fill_rows;
            var vals: [n_r * 2]f32 = undefined;
            inline for (0..n_r) |r| {
                const ry_c = @min(ly + @as(u32, r) * sh.small_blk_y, in_h - 1);
                const sy: u32 = if (interior) @bitCast(gy0 - radi + @as(i32, @bitCast(ry_c))) else io.mirrorClamp(gy0 - radi + @as(i32, @bitCast(ry_c)), hi);
                inline for (0..2) |c| {
                    const cx_c = @min(lx + @as(u32, c) * sh.small_blk_x, tile_w - 1);
                    const sx: u32 = if (interior) @bitCast(gx0 - radi + @as(i32, @bitCast(cx_c))) else io.mirrorClamp(gx0 - radi + @as(i32, @bitCast(cx_c)), wi);
                    vals[r * 2 + c] = io.loadSample(fmt, pc.src_addr, sy * stride + sx);
                }
            }
            inline for (0..n_r) |r| {
                const ry = ly + @as(u32, r) * sh.small_blk_y;
                inline for (0..2) |c| {
                    const cx = lx + @as(u32, c) * sh.small_blk_x;
                    if (ry < in_h and cx < tile_w) smem[ry * tile_w + cx] = vals[r * 2 + c];
                }
            }
        }

        inline fn vertBand4(job: u32, tile_w: u32, vb_off: u32, klen: u32) void {
            const band = job / tile_w;
            const cx = job - band * tile_w;
            const ry0 = band * 4;
            var p0 = smem[(ry0 + 0) * tile_w + cx];
            var p1 = smem[(ry0 + 1) * tile_w + cx];
            var p2 = smem[(ry0 + 2) * tile_w + cx];
            var v0: f32 = 0.0;
            var v1: f32 = 0.0;
            var v2: f32 = 0.0;
            var v3: f32 = 0.0;
            inline for (0..sh.small_max_klen) |k| {
                if (k < klen) {
                    const p3 = smem[(ry0 + @as(u32, k) + 3) * tile_w + cx];
                    const w = smallWeight(k);
                    v0 = intr.fma(p0, w, v0);
                    v1 = intr.fma(p1, w, v1);
                    v2 = intr.fma(p2, w, v2);
                    v3 = intr.fma(p3, w, v3);
                    p0 = p1;
                    p1 = p2;
                    p2 = p3;
                }
            }
            smem[vb_off + (ry0 + 0) * tile_w + cx] = v0;
            smem[vb_off + (ry0 + 1) * tile_w + cx] = v1;
            smem[vb_off + (ry0 + 2) * tile_w + cx] = v2;
            smem[vb_off + (ry0 + 3) * tile_w + cx] = v3;
        }

        fn entry() callconv(.{ .spirv_kernel = .{ .x = sh.small_blk_x, .y = sh.small_blk_y, .z = 1 } }) void {
            const W = spirv.specConst(u32, 1920, sh.SpecId.width);
            const H = spirv.specConst(u32, 1080, sh.SpecId.height);
            const STRIDE = spirv.specConst(u32, 1920, sh.SpecId.stride);
            const KLEN = spirv.specConst(u32, 5, sh.SpecId.klen);
            const RAD = spirv.specConst(u32, 2, sh.SpecId.radius);

            const lx = spirv.local_invocation_id[0];
            const ly = spirv.local_invocation_id[1];
            const tid = ly * sh.small_blk_x + lx;
            const tile_h: u32 = sh.small_vrt * sh.small_blk_y; // 32
            const gx0: i32 = @bitCast(spirv.workgroup_id[0] * sh.small_blk_x);
            const gy0: i32 = @bitCast(spirv.workgroup_id[1] * tile_h);
            const wi: i32 = @bitCast(W);
            const hi: i32 = @bitCast(H);
            const radi: i32 = @bitCast(RAD);

            const tile_w: u32 = sh.small_blk_x + 2 * RAD;
            const in_h: u32 = tile_h + 2 * RAD;
            const vb_off: u32 = in_h * tile_w;

            // Phase 1: cooperatively load `(32 + 2*RAD) x (32 + 2*RAD)` input tile once into `smem[0..vb_off)`.
            const interior: bool = gx0 >= radi and (gx0 + @as(i32, sh.small_blk_x) + radi) <= wi and
                gy0 >= radi and (gy0 + @as(i32, tile_h) + radi) <= hi;
            if (interior) {
                fillTile(true, lx, ly, gx0, gy0, radi, wi, hi, tile_w, in_h, STRIDE);
            } else {
                fillTile(false, lx, ly, gx0, gy0, radi, wi, hi, tile_w, in_h, STRIDE);
            }
            intr.workgroupBarrier();

            // Phase 2: flattened 4-row rolling-window vertical blur (`8 * tile_w <= 320` jobs across 256 threads).
            const total_jobs = (tile_h / 4) * tile_w;
            vertBand4(tid, tile_w, vb_off, KLEN);
            if (tid + 256 < total_jobs) {
                vertBand4(tid + 256, tile_w, vb_off, KLEN);
            }
            intr.workgroupBarrier();

            // Phase 3: horizontal blur across 4 rows (unrolled taps, immediate weights) -> coalesced dst store.
            const x: u32 = spirv.workgroup_id[0] * sh.small_blk_x + lx;
            if (x >= W) return;

            const row_step = sh.small_blk_y * tile_w;
            const b0 = vb_off + ly * tile_w + lx;
            const b1 = b0 + row_step;
            const b2 = b0 + 2 * row_step;
            const b3 = b0 + 3 * row_step;

            var s0: f32 = 0.0;
            var s1: f32 = 0.0;
            var s2: f32 = 0.0;
            var s3: f32 = 0.0;
            inline for (0..sh.small_max_klen) |k| {
                if (k < KLEN) {
                    const w = smallWeight(k);
                    s0 = intr.fma(smem[b0 + k], w, s0);
                    s1 = intr.fma(smem[b1 + k], w, s1);
                    s2 = intr.fma(smem[b2 + k], w, s2);
                    s3 = intr.fma(smem[b3 + k], w, s3);
                }
            }

            const y0: u32 = spirv.workgroup_id[1] * tile_h + ly;
            if (y0 < H) io.storeSample(fmt, pc.dst_addr, y0 * STRIDE + x, s0);
            const y1 = y0 + sh.small_blk_y;
            if (y1 < H) io.storeSample(fmt, pc.dst_addr, y1 * STRIDE + x, s1);
            const y2 = y0 + 2 * sh.small_blk_y;
            if (y2 < H) io.storeSample(fmt, pc.dst_addr, y2 * STRIDE + x, s2);
            const y3 = y0 + 3 * sh.small_blk_y;
            if (y3 < H) io.storeSample(fmt, pc.dst_addr, y3 * STRIDE + x, s3);
        }
    };
}

/// Shared 8-row rolling-window vertical convolution over `smem[0 .. (64 + 2*RAD) * 32)` (0 bank conflicts).
/// 4x unrolled: 4 LDS + 4 weight loads per 32 FFMAs, exact `k = 0 .. KLEN - 1` summation order.
inline fn convolveVertSmem8(lx: u32, ly: u32, klen: u32, weights: bda.Ptr(f32)) [8]f32 {
    const row0 = ly * 8;
    var p0 = smem[(row0 + 0) * 32 + lx];
    var p1 = smem[(row0 + 1) * 32 + lx];
    var p2 = smem[(row0 + 2) * 32 + lx];
    var p3 = smem[(row0 + 3) * 32 + lx];
    var p4 = smem[(row0 + 4) * 32 + lx];
    var p5 = smem[(row0 + 5) * 32 + lx];
    var p6 = smem[(row0 + 6) * 32 + lx];

    var s0: f32 = 0.0;
    var s1: f32 = 0.0;
    var s2: f32 = 0.0;
    var s3: f32 = 0.0;
    var s4: f32 = 0.0;
    var s5: f32 = 0.0;
    var s6: f32 = 0.0;
    var s7: f32 = 0.0;

    var k: u32 = 0;
    while (k + 4 <= klen) : (k += 4) {
        const p7 = smem[(row0 + k + 7) * 32 + lx];
        const w0 = weights.load(k);
        s0 += p0 * w0;
        s1 += p1 * w0;
        s2 += p2 * w0;
        s3 += p3 * w0;
        s4 += p4 * w0;
        s5 += p5 * w0;
        s6 += p6 * w0;
        s7 += p7 * w0;

        const p8 = smem[(row0 + k + 8) * 32 + lx];
        const w1 = weights.load(k + 1);
        s0 += p1 * w1;
        s1 += p2 * w1;
        s2 += p3 * w1;
        s3 += p4 * w1;
        s4 += p5 * w1;
        s5 += p6 * w1;
        s6 += p7 * w1;
        s7 += p8 * w1;

        const p9 = smem[(row0 + k + 9) * 32 + lx];
        const w2 = weights.load(k + 2);
        s0 += p2 * w2;
        s1 += p3 * w2;
        s2 += p4 * w2;
        s3 += p5 * w2;
        s4 += p6 * w2;
        s5 += p7 * w2;
        s6 += p8 * w2;
        s7 += p9 * w2;

        const p10 = smem[(row0 + k + 10) * 32 + lx];
        const w3 = weights.load(k + 3);
        s0 += p3 * w3;
        s1 += p4 * w3;
        s2 += p5 * w3;
        s3 += p6 * w3;
        s4 += p7 * w3;
        s5 += p8 * w3;
        s6 += p9 * w3;
        s7 += p10 * w3;

        p0 = p4;
        p1 = p5;
        p2 = p6;
        p3 = p7;
        p4 = p8;
        p5 = p9;
        p6 = p10;
    }
    while (k < klen) : (k += 1) {
        const p7 = smem[(row0 + k + 7) * 32 + lx];
        const w = weights.load(k);
        s0 += p0 * w;
        s1 += p1 * w;
        s2 += p2 * w;
        s3 += p3 * w;
        s4 += p4 * w;
        s5 += p5 * w;
        s6 += p6 * w;
        s7 += p7 * w;
        p0 = p1;
        p1 = p2;
        p2 = p3;
        p3 = p4;
        p4 = p5;
        p5 = p6;
        p6 = p7;
    }
    return .{ s0, s1, s2, s3, s4, s5, s6, s7 };
}

fn VertKernel(comptime fmt: sh.SampleFormat) type {
    return struct {
        inline fn shiftWeights(wreg: *[sh.large_rv]f32, new_w: f32) void {
            comptime var j: usize = sh.large_rv - 1;
            inline while (j >= 1) : (j -= 1) {
                wreg[j] = wreg[j - 1];
            }
            wreg[0] = new_w;
        }

        fn entry() callconv(.{ .spirv_kernel = .{ .x = sh.vert_blk_x, .y = sh.vert_blk_y, .z = 1 } }) void {
            const W = spirv.specConst(u32, 1920, sh.SpecId.width);
            const H = spirv.specConst(u32, 1080, sh.SpecId.height);
            const STRIDE = spirv.specConst(u32, 1920, sh.SpecId.stride);
            const KLEN = spirv.specConst(u32, 13, sh.SpecId.klen);
            const RAD = spirv.specConst(u32, 6, sh.SpecId.radius);

            const lx = spirv.local_invocation_id[0];
            const ly = spirv.local_invocation_id[1];
            const x = spirv.workgroup_id[0] * sh.vert_blk_x + lx;
            const gy0 = spirv.workgroup_id[1] * sh.vert_tile_h;
            const hi: i32 = @bitCast(H);
            const radi: i32 = @bitCast(RAD);
            const weights = bda.Ptr(f32){ .addr = pc.weights_addr };
            const dst = bda.Ptr(f32){ .addr = pc.dst_addr };

            if (RAD <= sh.vert_smem_max_radius) {
                // Fast shared-memory vertical pass: cooperatively load `32 x (64 + 2*RAD)` once (~1.4x vs ~4.5x).
                const in_h: u32 = sh.vert_tile_h + 2 * RAD;
                if (x < W) {
                    const interior_y: bool = gy0 >= RAD and (gy0 + sh.vert_tile_h + RAD) <= H;
                    if (interior_y) {
                        const y_start: u32 = gy0 - RAD;
                        var ry: u32 = ly;
                        while (ry < in_h) : (ry += sh.vert_blk_y) {
                            smem[ry * sh.vert_blk_x + lx] = io.loadSample(fmt, pc.src_addr, (y_start + ry) * STRIDE + x);
                        }
                    } else {
                        const gy0i: i32 = @bitCast(gy0);
                        var ry: u32 = ly;
                        while (ry < in_h) : (ry += sh.vert_blk_y) {
                            const sy = io.mirrorClamp(gy0i - radi + @as(i32, @bitCast(ry)), hi);
                            smem[ry * sh.vert_blk_x + lx] = io.loadSample(fmt, pc.src_addr, sy * STRIDE + x);
                        }
                    }
                }
                intr.workgroupBarrier();

                const y0 = gy0 + ly * sh.large_rv;
                if (x >= W or y0 >= H) return;
                const sum = convolveVertSmem8(lx, ly, KLEN, weights);
                inline for (0..sh.large_rv) |jj| {
                    const yy = y0 + @as(u32, @intCast(jj));
                    if (yy < H) {
                        dst.store(yy * STRIDE + x, sum[jj]);
                    }
                }
            } else {
                const y0 = gy0 + ly * sh.large_rv;
                if (x >= W or y0 >= H) return;

                const y0i: i32 = @bitCast(y0);
                var sum: [sh.large_rv]f32 = @splat(0.0);
                var wreg: [sh.large_rv]f32 = @splat(0.0);

                const total_k = KLEN + (sh.large_rv - 1);
                const interior_y: bool = y0 >= RAD and (y0 + sh.large_rv + RAD) <= H;

                if (interior_y and KLEN >= sh.large_rv) {
                    const y_base: u32 = y0 - RAD;
                    var k: u32 = 0;
                    while (k < sh.large_rv - 1) : (k += 1) {
                        shiftWeights(&wreg, weights.load(k));
                        const v = io.loadSample(fmt, pc.src_addr, (y_base + k) * STRIDE + x);
                        inline for (0..sh.large_rv) |jj| {
                            if (jj <= k) sum[jj] += v * wreg[jj];
                        }
                    }
                    while (k < KLEN) : (k += 1) {
                        shiftWeights(&wreg, weights.load(k));
                        const v = io.loadSample(fmt, pc.src_addr, (y_base + k) * STRIDE + x);
                        inline for (0..sh.large_rv) |jj| {
                            sum[jj] += v * wreg[jj];
                        }
                    }
                    while (k < total_k) : (k += 1) {
                        shiftWeights(&wreg, 0.0);
                        const v = io.loadSample(fmt, pc.src_addr, (y_base + k) * STRIDE + x);
                        inline for (0..sh.large_rv) |jj| {
                            if (k < KLEN + @as(u32, @intCast(jj))) sum[jj] += v * wreg[jj];
                        }
                    }
                } else {
                    const kleni: i32 = @bitCast(KLEN);
                    var k: u32 = 0;
                    while (k < total_k) : (k += 1) {
                        shiftWeights(&wreg, if (k < KLEN) weights.load(k) else 0.0);
                        const sy = if (interior_y)
                            (y0 - RAD + k)
                        else
                            io.mirrorClamp(y0i + @as(i32, @bitCast(k)) - radi, hi);
                        const v = io.loadSample(fmt, pc.src_addr, sy * STRIDE + x);
                        const ki: i32 = @bitCast(k);
                        inline for (0..sh.large_rv) |jj| {
                            const kk = ki - @as(i32, @intCast(jj));
                            if (kk >= 0 and kk < kleni) {
                                sum[jj] += v * wreg[jj];
                            }
                        }
                    }
                }

                inline for (0..sh.large_rv) |jj| {
                    const yy = y0 + @as(u32, @intCast(jj));
                    if (yy < H) {
                        dst.store(yy * STRIDE + x, sum[jj]);
                    }
                }
            }
        }
    };
}

/// Packed 4-sample coalesced store at `row_base + x0` (`x0` must be a multiple of 4, `x0 + 4 <= W`).
inline fn storeQuad(comptime fmt: sh.SampleFormat, base_addr: u64, stride: u32, y: u32, x0: u32, s0: f32, s1: f32, s2: f32, s3: f32) void {
    const qidx = (y * stride + x0) >> 2;
    switch (fmt) {
        .u8 => {
            const c0: u32 = @trunc(@min(@max(intr.roundEven(s0), 0.0), 255.0));
            const c1: u32 = @trunc(@min(@max(intr.roundEven(s1), 0.0), 255.0));
            const c2: u32 = @trunc(@min(@max(intr.roundEven(s2), 0.0), 255.0));
            const c3: u32 = @trunc(@min(@max(intr.roundEven(s3), 0.0), 255.0));
            (bda.Ptr(u32){ .addr = base_addr }).store(qidx, c0 | (c1 << 8) | (c2 << 16) | (c3 << 24));
        },
        .u16 => {
            const c0: u64 = @as(u32, @trunc(@min(@max(intr.roundEven(s0), 0.0), 65535.0)));
            const c1: u64 = @as(u32, @trunc(@min(@max(intr.roundEven(s1), 0.0), 65535.0)));
            const c2: u64 = @as(u32, @trunc(@min(@max(intr.roundEven(s2), 0.0), 65535.0)));
            const c3: u64 = @as(u32, @trunc(@min(@max(intr.roundEven(s3), 0.0), 65535.0)));
            (bda.Ptr(u64){ .addr = base_addr }).store(qidx, c0 | (c1 << 16) | (c2 << 32) | (c3 << 48));
        },
        .f16 => {
            const h0: u64 = intr.f32ToF16Rte(s0);
            const h1: u64 = intr.f32ToF16Rte(s1);
            const h2: u64 = intr.f32ToF16Rte(s2);
            const h3: u64 = intr.f32ToF16Rte(s3);
            (bda.Ptr(u64){ .addr = base_addr }).store(qidx, h0 | (h1 << 16) | (h2 << 32) | (h3 << 48));
        },
        .f32 => {
            (bda.Ptr(@Vector(4, f32)){ .addr = base_addr }).store(qidx, .{ s0, s1, s2, s3 });
        },
    }
}

/// Extract aligned 4-float window starting at `pad` (`0..3`, spec-constant folded) from consecutive vec4s `a, b`.
inline fn shiftVec4(a: @Vector(4, f32), b: @Vector(4, f32), pad: u32) @Vector(4, f32) {
    if (pad == 0) return a;
    if (pad == 1) return .{ a[1], a[2], a[3], b[0] };
    if (pad == 2) return .{ a[2], a[3], b[0], b[1] };
    return .{ a[3], b[0], b[1], b[2] };
}

fn HorizKernel(comptime fmt: sh.SampleFormat) type {
    return struct {
        fn entry() callconv(.{ .spirv_kernel = .{ .x = sh.horiz_blk_x, .y = sh.horiz_blk_y, .z = 1 } }) void {
            const W = spirv.specConst(u32, 1920, sh.SpecId.width);
            const H = spirv.specConst(u32, 1080, sh.SpecId.height);
            const STRIDE = spirv.specConst(u32, 1920, sh.SpecId.stride);
            const KLEN = spirv.specConst(u32, 13, sh.SpecId.klen);
            const RAD = spirv.specConst(u32, 6, sh.SpecId.radius);

            const lx = spirv.local_invocation_id[0];
            const ly = spirv.local_invocation_id[1];
            const y = spirv.workgroup_id[1] * sh.horiz_blk_y + ly;
            const gx0 = spirv.workgroup_id[0] * sh.horiz_tile_x;

            const wi: i32 = @bitCast(W);
            const radi: i32 = @bitCast(RAD);
            const weights = bda.Ptr(f32){ .addr = pc.weights_addr };
            const src = bda.Ptr(f32){ .addr = pc.src_addr };

            if (RAD <= sh.horiz_smem_max_radius) {
                // Fast `vec4<f32>` rolling-window shared-memory pass (`128x8` tile, 0 bank conflicts):
                // 1 `LDG.128` -> `STS.128` on load, 1 `LDS.128` per 4 taps (16x fewer LDS), 1 packed `STG` store.
                const rad_v4: u32 = (RAD + 3) >> 2;
                const rad_pad: u32 = rad_v4 << 2;
                const pad_l: u32 = rad_pad - RAD; // 0..3 (spec-constant folded)
                const row_v4: u32 = sh.horiz_blk_x + 2 * rad_v4 + 1; // <= 127 vec4s/row
                const row_sm0: u32 = ly * row_v4;

                if (y < H) {
                    const interior_x: bool = gx0 >= rad_pad and (gx0 + sh.horiz_tile_x + rad_pad + 4) <= W and (STRIDE & 3) == 0;
                    if (interior_x) {
                        const src_v4 = bda.Ptr(@Vector(4, f32)){ .addr = pc.src_addr };
                        const row_base_v4 = (y * STRIDE + (gx0 - rad_pad)) >> 2;
                        var cx: u32 = lx;
                        while (cx < row_v4) : (cx += sh.horiz_blk_x) {
                            smem_v4[row_sm0 + cx] = src_v4.load(row_base_v4 + cx);
                        }
                    } else {
                        const src_row = y * STRIDE;
                        const gx0i: i32 = @bitCast(gx0);
                        const rad_padi: i32 = @bitCast(rad_pad);
                        var cx: u32 = lx;
                        while (cx < row_v4) : (cx += sh.horiz_blk_x) {
                            const x_base = gx0i - rad_padi + @as(i32, @bitCast(cx << 2));
                            const f0 = src.load(src_row + io.mirrorClamp(x_base + 0, wi));
                            const f1 = src.load(src_row + io.mirrorClamp(x_base + 1, wi));
                            const f2 = src.load(src_row + io.mirrorClamp(x_base + 2, wi));
                            const f3 = src.load(src_row + io.mirrorClamp(x_base + 3, wi));
                            smem_v4[row_sm0 + cx] = .{ f0, f1, f2, f3 };
                        }
                    }
                }
                intr.workgroupBarrier();

                if (y >= H) return;
                const x0 = gx0 + (lx << 2);
                if (x0 >= W) return;

                var v_idx: u32 = row_sm0 + lx;
                var raw0 = smem_v4[v_idx];
                var raw1 = smem_v4[v_idx + 1];
                var cur = shiftVec4(raw0, raw1, pad_l);

                var s0: f32 = 0.0;
                var s1: f32 = 0.0;
                var s2: f32 = 0.0;
                var s3: f32 = 0.0;

                var k: u32 = 0;
                while (k + 4 <= KLEN) : (k += 4) {
                    v_idx += 1;
                    raw0 = raw1;
                    raw1 = if (pad_l == 0) smem_v4[v_idx] else smem_v4[v_idx + 1];
                    const nxt = if (pad_l == 0) raw1 else shiftVec4(raw0, raw1, pad_l);

                    const w0 = weights.load(k);
                    s0 += cur[0] * w0;
                    s1 += cur[1] * w0;
                    s2 += cur[2] * w0;
                    s3 += cur[3] * w0;

                    const w1 = weights.load(k + 1);
                    s0 += cur[1] * w1;
                    s1 += cur[2] * w1;
                    s2 += cur[3] * w1;
                    s3 += nxt[0] * w1;

                    const w2 = weights.load(k + 2);
                    s0 += cur[2] * w2;
                    s1 += cur[3] * w2;
                    s2 += nxt[0] * w2;
                    s3 += nxt[1] * w2;

                    const w3 = weights.load(k + 3);
                    s0 += cur[3] * w3;
                    s1 += nxt[0] * w3;
                    s2 += nxt[1] * w3;
                    s3 += nxt[2] * w3;

                    cur = nxt;
                }
                if (k < KLEN) {
                    const nxt = if (pad_l == 0)
                        smem_v4[v_idx + 1]
                    else
                        shiftVec4(raw1, smem_v4[v_idx + 2], pad_l);
                    var q0 = cur[0];
                    var q1 = cur[1];
                    var q2 = cur[2];
                    var q3 = cur[3];
                    var r0 = nxt[0];
                    var r1 = nxt[1];
                    const r2 = nxt[2];
                    while (k < KLEN) : (k += 1) {
                        const w = weights.load(k);
                        s0 += q0 * w;
                        s1 += q1 * w;
                        s2 += q2 * w;
                        s3 += q3 * w;
                        q0 = q1;
                        q1 = q2;
                        q2 = q3;
                        q3 = r0;
                        r0 = r1;
                        r1 = r2;
                    }
                }

                if (x0 + 4 <= W and (STRIDE & 3) == 0) {
                    storeQuad(fmt, pc.dst_addr, STRIDE, y, x0, s0, s1, s2, s3);
                } else {
                    const dst_row = y * STRIDE;
                    io.storeSample(fmt, pc.dst_addr, dst_row + x0, s0);
                    if (x0 + 1 < W) io.storeSample(fmt, pc.dst_addr, dst_row + x0 + 1, s1);
                    if (x0 + 2 < W) io.storeSample(fmt, pc.dst_addr, dst_row + x0 + 2, s2);
                    if (x0 + 3 < W) io.storeSample(fmt, pc.dst_addr, dst_row + x0 + 3, s3);
                }
            } else {
                // Coalesced direct-read fallback for extreme radii (`RAD > 188`, `sigma > 63`).
                if (y >= H) return;
                const row = y * STRIDE;
                inline for (0..sh.horiz_cols) |c| {
                    const x: u32 = gx0 + @as(u32, c) * sh.horiz_blk_x + lx;
                    if (x < W) {
                        const xi: i32 = @bitCast(x);
                        var sum: f32 = 0.0;
                        var k: u32 = 0;
                        while (k < KLEN) : (k += 1) {
                            const sx = io.mirrorClamp(xi + @as(i32, @bitCast(k)) - radi, wi);
                            sum += src.load(row + sx) * weights.load(k);
                        }
                        io.storeSample(fmt, pc.dst_addr, row + x, sum);
                    }
                }
            }
        }
    };
}

/// Coalesced packed 2-sample horizontal store at row `y`, pair index `hx` (full-res cols `2*hx, 2*hx+1`).
inline fn storePair(comptime fmt: sh.SampleFormat, base_addr: u64, stride: u32, y: u32, hx: u32, v0: f32, v1: f32) void {
    switch (fmt) {
        .u8 => {
            const c0 = @min(@max(intr.roundEven(v0), 0.0), 255.0);
            const c1 = @min(@max(intr.roundEven(v1), 0.0), 255.0);
            const q0: u32 = @trunc(c0);
            const q1: u32 = @trunc(c1);
            const packed_v: u16 = @truncate(q0 | (q1 << 8));
            (bda.Ptr(u16){ .addr = base_addr }).store(y * (stride >> 1) + hx, packed_v);
        },
        .u16 => {
            const c0 = @min(@max(intr.roundEven(v0), 0.0), 65535.0);
            const c1 = @min(@max(intr.roundEven(v1), 0.0), 65535.0);
            const q0: u32 = @trunc(c0);
            const q1: u32 = @trunc(c1);
            (bda.Ptr(u32){ .addr = base_addr }).store(y * (stride >> 1) + hx, q0 | (q1 << 16));
        },
        .f16 => {
            const h0: u32 = intr.f32ToF16Rte(v0);
            const h1: u32 = intr.f32ToF16Rte(v1);
            (bda.Ptr(u32){ .addr = base_addr }).store(y * (stride >> 1) + hx, h0 | (h1 << 16));
        },
        .f32 => {
            const ptr = bda.Ptr(f32){ .addr = base_addr };
            const idx = y * stride + (hx << 1);
            ptr.store(idx, v0);
            ptr.store(idx + 1, v1);
        },
    }
}

/// First full-res index of the 4-tap `[1,3,3,1]/8` window of extended half-res sample `i`
/// (`n_half = N / 2`, `N` even). Inside `[0, n_half)` the window is centred on `2i + 0.5` (start
/// `2i - 1`). Outside, the reflect-101 image of `2i + 0.5` is the odd-phase centre `2j + 1.5` with
/// `j = -1 - i` (left/top) or `j = 2*n_half - 2 - i` (right/bottom), window start `2j`. Callers still
/// `mirrorClamp` every index (in-bounds BDA by construction, even for unused padding lanes).
inline fn pyrWin(i: i32, n_half: i32) i32 {
    if (i < 0) return -2 * i - 2;
    if (i >= n_half) return 4 * n_half - 4 - 2 * i;
    return 2 * i - 1;
}

/// `[1,3,3,1]` combination (unnormalized).
inline fn pre4(a: f32, b: f32, c: f32, d: f32) f32 {
    return (a + d) + 3.0 * (b + c);
}

/// Rolling-window vertical accumulation `s[j] += smem_row(sm_row + (k - kb) + j) * w[k]` for
/// `k in [kb, ke)` over the 32-wide `smem` tile (ascending `k`, 4x unrolled like `convolveVertSmem8`).
inline fn convolveVertRange8(lx: u32, sm_row: u32, kb: u32, ke: u32, weights: bda.Ptr(f32), s: *[8]f32) void {
    if (kb >= ke) return;
    var r = sm_row;
    var p0 = smem[(r + 0) * 32 + lx];
    var p1 = smem[(r + 1) * 32 + lx];
    var p2 = smem[(r + 2) * 32 + lx];
    var p3 = smem[(r + 3) * 32 + lx];
    var p4 = smem[(r + 4) * 32 + lx];
    var p5 = smem[(r + 5) * 32 + lx];
    var p6 = smem[(r + 6) * 32 + lx];
    var s0 = s[0];
    var s1 = s[1];
    var s2 = s[2];
    var s3 = s[3];
    var s4 = s[4];
    var s5 = s[5];
    var s6 = s[6];
    var s7 = s[7];

    var k = kb;
    while (k + 4 <= ke) : (k += 4) {
        const p7 = smem[(r + 7) * 32 + lx];
        const p8 = smem[(r + 8) * 32 + lx];
        const p9 = smem[(r + 9) * 32 + lx];
        const p10 = smem[(r + 10) * 32 + lx];
        const w0 = weights.load(k);
        const w1 = weights.load(k + 1);
        const w2 = weights.load(k + 2);
        const w3 = weights.load(k + 3);
        s0 += p0 * w0;
        s1 += p1 * w0;
        s2 += p2 * w0;
        s3 += p3 * w0;
        s4 += p4 * w0;
        s5 += p5 * w0;
        s6 += p6 * w0;
        s7 += p7 * w0;
        s0 += p1 * w1;
        s1 += p2 * w1;
        s2 += p3 * w1;
        s3 += p4 * w1;
        s4 += p5 * w1;
        s5 += p6 * w1;
        s6 += p7 * w1;
        s7 += p8 * w1;
        s0 += p2 * w2;
        s1 += p3 * w2;
        s2 += p4 * w2;
        s3 += p5 * w2;
        s4 += p6 * w2;
        s5 += p7 * w2;
        s6 += p8 * w2;
        s7 += p9 * w2;
        s0 += p3 * w3;
        s1 += p4 * w3;
        s2 += p5 * w3;
        s3 += p6 * w3;
        s4 += p7 * w3;
        s5 += p8 * w3;
        s6 += p9 * w3;
        s7 += p10 * w3;
        p0 = p4;
        p1 = p5;
        p2 = p6;
        p3 = p7;
        p4 = p8;
        p5 = p9;
        p6 = p10;
        r += 4;
    }
    while (k < ke) : (k += 1) {
        const p7 = smem[(r + 7) * 32 + lx];
        const w = weights.load(k);
        s0 += p0 * w;
        s1 += p1 * w;
        s2 += p2 * w;
        s3 += p3 * w;
        s4 += p4 * w;
        s5 += p5 * w;
        s6 += p6 * w;
        s7 += p7 * w;
        p0 = p1;
        p1 = p2;
        p2 = p3;
        p3 = p4;
        p4 = p5;
        p5 = p6;
        p6 = p7;
        r += 1;
    }
    s.* = .{ s0, s1, s2, s3, s4, s5, s6, s7 };
}

fn VertDs2Kernel(comptime fmt: sh.SampleFormat) type {
    return struct {
        /// Full-res samples `2*hx` and `2*hx + 1` of row `y` from one aligned pair load (`stride` even).
        inline fn loadPair(src_addr: u64, stride: u32, y: u32, hx: u32) [2]f32 {
            const idx = y * (stride >> 1) + hx;
            return switch (fmt) {
                .u8 => blk: {
                    const p: u32 = (bda.Ptr(u16){ .addr = src_addr }).load(idx);
                    break :blk .{ @floatFromInt(p & 0xFF), @floatFromInt(p >> 8) };
                },
                .u16 => blk: {
                    const p = (bda.Ptr(u32){ .addr = src_addr }).load(idx);
                    break :blk .{ @floatFromInt(p & 0xFFFF), @floatFromInt(p >> 16) };
                },
                .f16 => blk: {
                    const p = (bda.Ptr(u32){ .addr = src_addr }).load(idx);
                    break :blk .{ intr.unpackHalf(@truncate(p)), intr.unpackHalf(@truncate(p >> 16)) };
                },
                .f32 => blk: {
                    const p = (bda.Ptr(@Vector(2, f32)){ .addr = src_addr }).load(idx);
                    break :blk .{ p[0], p[1] };
                },
            };
        }

        /// Per-thread column state of one scratch column: the 4 mirrored full-res columns of its
        /// `[1,3,3,1]` window, or (`fast`, even phase fully inside the plane) pair index `hx`.
        const Cols = struct {
            fast: bool,
            hx: u32,
            c0: u32,
            c1: u32,
            c2: u32,
            c3: u32,

            inline fn init(ex: i32, hwi: i32, wi: i32) Cols {
                const s = pyrWin(ex, hwi);
                return .{
                    .fast = ex >= 1 and ex <= hwi - 2,
                    .hx = @bitCast(if (ex > 0) ex else 0),
                    .c0 = io.mirrorClamp(s, wi),
                    .c1 = io.mirrorClamp(s + 1, wi),
                    .c2 = io.mirrorClamp(s + 2, wi),
                    .c3 = io.mirrorClamp(s + 3, wi),
                };
            }

            /// Horizontal `[1,3,3,1]` of full-res row `y` (unnormalized) for a `fast` column: 3 aligned
            /// pair loads (`x[2hx-1]`, `x[2hx..2hx+1]`, `x[2hx+2]`).
            inline fn rowFast(self: Cols, src_addr: u64, stride: u32, y: u32) f32 {
                const a = loadPair(src_addr, stride, y, self.hx - 1);
                const b = loadPair(src_addr, stride, y, self.hx);
                const c = loadPair(src_addr, stride, y, self.hx + 1);
                return pre4(a[1], b[0], b[1], c[0]);
            }

            /// Same from the 4 mirrored column indices (any column).
            inline fn row(self: Cols, src_addr: u64, stride: u32, y: u32) f32 {
                const base = y * stride;
                return pre4(
                    io.loadSample(fmt, src_addr, base + self.c0),
                    io.loadSample(fmt, src_addr, base + self.c1),
                    io.loadSample(fmt, src_addr, base + self.c2),
                    io.loadSample(fmt, src_addr, base + self.c3),
                );
            }

            /// Prefiltered sample at extended half-res row `sy` (any phase, all rows mirror-clamped).
            inline fn box(self: Cols, src_addr: u64, stride: u32, sy: i32, hhi: i32, hi: i32) f32 {
                const r = pyrWin(sy, hhi);
                return pre4(
                    self.row(src_addr, stride, io.mirrorClamp(r, hi)),
                    self.row(src_addr, stride, io.mirrorClamp(r + 1, hi)),
                    self.row(src_addr, stride, io.mirrorClamp(r + 2, hi)),
                    self.row(src_addr, stride, io.mirrorClamp(r + 3, hi)),
                ) * (1.0 / 64.0);
            }
        };

        /// Interior-rows fill with contiguous rows per thread: consecutive samples share 2 of their 4
        /// full-res rows, so each one loads 2 new prefiltered rows.
        inline fn fillRolling(comptime fast: bool, cols: Cols, ly: u32, lx: u32, sy0: i32, ch: u32, stride: u32) void {
            const per = (ch + sh.ds2_blk_y - 1) / sh.ds2_blk_y;
            var i = ly * per;
            const i_end = @min(i + per, ch);
            if (i >= i_end) return;
            const rowFn = if (fast) Cols.rowFast else Cols.row;
            var y: u32 = @bitCast(2 * (sy0 + @as(i32, @bitCast(i))) - 1);
            var h0 = rowFn(cols, pc.src_addr, stride, y);
            var h1 = rowFn(cols, pc.src_addr, stride, y + 1);
            while (i < i_end) : (i += 1) {
                const h2 = rowFn(cols, pc.src_addr, stride, y + 2);
                const h3 = rowFn(cols, pc.src_addr, stride, y + 3);
                smem[i * sh.ds2_blk_x + lx] = pre4(h0, h1, h2, h3) * (1.0 / 64.0);
                h0 = h2;
                h1 = h3;
                y += 2;
            }
        }

        /// Fill `smem` rows `[0, ch)` with the prefiltered samples at extended rows `sy0 + i`.
        inline fn fillChunk(cols: Cols, ly: u32, lx: u32, sy0: i32, ch: u32, hhi: i32, hi: i32, stride: u32) void {
            const rows_inside = sy0 >= 1 and sy0 + @as(i32, @bitCast(ch)) - 1 <= hhi - 2;
            if (rows_inside) {
                if (cols.fast) {
                    fillRolling(true, cols, ly, lx, sy0, ch, stride);
                } else {
                    fillRolling(false, cols, ly, lx, sy0, ch, stride);
                }
            } else {
                var i: u32 = ly;
                while (i < ch) : (i += sh.ds2_blk_y) {
                    smem[i * sh.ds2_blk_x + lx] = cols.box(pc.src_addr, stride, sy0 + @as(i32, @bitCast(i)), hhi, hi);
                }
            }
        }

        fn entry() callconv(.{ .spirv_kernel = .{ .x = sh.ds2_blk_x, .y = sh.ds2_blk_y, .z = 1 } }) void {
            const W = spirv.specConst(u32, 1920, sh.SpecId.width);
            const H = spirv.specConst(u32, 1080, sh.SpecId.height);
            const STRIDE = spirv.specConst(u32, 1920, sh.SpecId.stride);
            const KLEN = spirv.specConst(u32, 31, sh.SpecId.klen);
            const RAD = spirv.specConst(u32, 15, sh.SpecId.radius);

            const HW = W >> 1;
            const HH = H >> 1;
            const PW = sh.pyrScratchW(HW, RAD);
            const PH = sh.pyrScratchH(HH);
            const PSTRIDE = sh.pyrScratchStride(HW, RAD);

            const lx = spirv.local_invocation_id[0];
            const ly = spirv.local_invocation_id[1];
            const px = spirv.workgroup_id[0] * sh.ds2_blk_x + lx; // scratch column
            const gy0 = spirv.workgroup_id[1] * sh.ds2_tile_h; // scratch row of the tile
            const hwi: i32 = @bitCast(HW);
            const hhi: i32 = @bitCast(HH);
            const wi: i32 = @bitCast(W);
            const hi: i32 = @bitCast(H);
            const radi: i32 = @bitCast(RAD);
            const ex: i32 = @as(i32, @bitCast(px)) - @as(i32, @bitCast(sh.pyrPadX(RAD))); // extended half-res col
            const cols = Cols.init(ex, hwi, wi);
            const weights = bda.Ptr(f32){ .addr = pc.weights_addr };
            const dst = bda.Ptr(f32){ .addr = pc.dst_addr };

            // The tile's `64` output rows need input rows `[0, 64 + 2*RAD)` (extended row
            // `gy0 - pyr_pad_y - RAD + i`). They are staged in `smem` chunks of <= `ds2_chunk_rows`
            // rows; consecutive chunks overlap by `ds2_rv - 1` rows so every 8-row window of
            // `convolveVertRange8` lies in one chunk, and each thread walks `k` in ascending order.
            const in_h: u32 = sh.ds2_tile_h + 2 * RAD;
            const sy_tile: i32 = @as(i32, @bitCast(gy0)) - @as(i32, sh.pyr_pad_y) - radi;
            const row0 = ly * sh.ds2_rv; // this thread's first output row in the tile
            var sum: [8]f32 = @splat(0.0);
            if (in_h <= sh.ds2_chunk_rows) {
                // `RAD_H <= 32` (spec-constant folded): one chunk, constant-trip `KLEN` loop.
                if (px < PW) fillChunk(cols, ly, lx, sy_tile, in_h, hhi, hi, STRIDE);
                intr.workgroupBarrier();
                sum = convolveVertSmem8(lx, ly, KLEN, weights);
            } else {
                chunkedVert(cols, lx, ly, px < PW, sy_tile, in_h, row0, KLEN, weights, hhi, hi, STRIDE, &sum);
            }

            const py0 = gy0 + row0;
            if (px >= PW) return;
            inline for (0..sh.ds2_rv) |jj| {
                const yy = py0 + @as(u32, @intCast(jj));
                if (yy < PH) dst.store(yy * PSTRIDE + px, sum[jj]);
            }
        }

        inline fn chunkedVert(cols: Cols, lx: u32, ly: u32, active: bool, sy_tile: i32, in_h: u32, row0: u32, klen: u32, weights: bda.Ptr(f32), hhi: i32, hi: i32, stride: u32, sum: *[8]f32) void {
            var cs: u32 = 0;
            while (true) {
                const ch = @min(sh.ds2_chunk_rows, in_h - cs);
                if (active) fillChunk(cols, ly, lx, sy_tile + @as(i32, @bitCast(cs)), ch, hhi, hi, stride);
                intr.workgroupBarrier();
                // k such that rows `row0 + k .. row0 + k + 7` lie in `[cs, cs + ch)`.
                const kb = if (cs > row0) cs - row0 else 0;
                const lim = cs + ch - (sh.ds2_rv - 1);
                const ke = if (lim > row0) @min(klen, lim - row0) else 0;
                convolveVertRange8(lx, row0 + kb - cs, kb, ke, weights, sum);
                if (cs + ch >= in_h) break;
                intr.workgroupBarrier();
                cs += ch - (sh.ds2_rv - 1);
            }
        }
    };
}

fn HorizUs2Kernel(comptime fmt: sh.SampleFormat) type {
    return struct {
        inline fn convolveSmem(base: u32, klen: u32, weights: bda.Ptr(f32)) f32 {
            var s: f32 = 0.0;
            var k: u32 = 0;
            while (k + 4 <= klen) : (k += 4) {
                s += smem[base + k] * weights.load(k);
                s += smem[base + k + 1] * weights.load(k + 1);
                s += smem[base + k + 2] * weights.load(k + 2);
                s += smem[base + k + 3] * weights.load(k + 3);
            }
            while (k < klen) : (k += 1) {
                s += smem[base + k] * weights.load(k);
            }
            return s;
        }

        /// Direct horizontal blur from the padded scratch row `row` starting at scratch column `c`
        /// (clamped to `pw - 1`, only reached by lanes past the plane edge).
        inline fn convolveDirect(src: bda.Ptr(f32), row: u32, c: u32, pw: u32, klen: u32, weights: bda.Ptr(f32)) f32 {
            var s: f32 = 0.0;
            var k: u32 = 0;
            while (k < klen) : (k += 1) {
                s += src.load(row + @min(c + k, pw - 1)) * weights.load(k);
            }
            return s;
        }

        fn entry() callconv(.{ .spirv_kernel = .{ .x = sh.us2_blk_x, .y = sh.us2_blk_y, .z = 1 } }) void {
            const W = spirv.specConst(u32, 1920, sh.SpecId.width);
            const H = spirv.specConst(u32, 1080, sh.SpecId.height);
            const STRIDE = spirv.specConst(u32, 1920, sh.SpecId.stride);
            const KLEN = spirv.specConst(u32, 31, sh.SpecId.klen);
            const RAD = spirv.specConst(u32, 15, sh.SpecId.radius);

            const HW = W >> 1;
            const HH = H >> 1;
            const PW = sh.pyrScratchW(HW, RAD);
            const PH = sh.pyrScratchH(HH);
            const PSTRIDE = sh.pyrScratchStride(HW, RAD);

            const lx = spirv.local_invocation_id[0];
            const ly = spirv.local_invocation_id[1];
            const tid = ly * sh.us2_blk_x + lx; // 0..255
            // Tile origin in output half-res coords. The `12 x 36` blurred tile starts 2 rows/cols before
            // it, i.e. at extended (`-2`-based) coords, which is scratch row `hy0` and, after the `RAD`
            // halo, scratch column `hx0` (`pyrPadX(RAD) = RAD + 2`): no mirroring anywhere.
            const hx0 = spirv.workgroup_id[0] * sh.us2_blk_x;
            const hy0 = spirv.workgroup_id[1] * sh.us2_blk_y;

            const weights = bda.Ptr(f32){ .addr = pc.weights_addr };
            const src = bda.Ptr(f32){ .addr = pc.src_addr };

            // Map each thread to at most 2 cells of the 12x36 horizontally-blurred half-res tile.
            const ry0 = tid / sh.us2_hb_w;
            const rx0 = tid - ry0 * sh.us2_hb_w;
            const idx1 = tid + (sh.us2_blk_x * sh.us2_blk_y);
            const has1 = idx1 < sh.us2_hb_total;
            const ry1 = idx1 / sh.us2_hb_w;
            const rx1 = idx1 - ry1 * sh.us2_hb_w;

            if (RAD <= sh.us2_smem_max_radius) {
                // Step 1: cooperatively load 12 x (36 + 2*RAD) scratch floats into odd-pitch `smem`.
                const in_w = sh.us2_hb_w + 2 * RAD;
                const sm_stride = in_w | 1; // odd pitch -> 0 bank conflicts in Step 2
                var ry: u32 = ly;
                while (ry < sh.us2_hb_h) : (ry += sh.us2_blk_y) {
                    const src_row = @min(hy0 + ry, PH - 1) * PSTRIDE;
                    const sm_row = ry * sm_stride;
                    var cx: u32 = lx;
                    while (cx < in_w) : (cx += sh.us2_blk_x) {
                        smem[sm_row + cx] = src.load(src_row + @min(hx0 + cx, PW - 1));
                    }
                }
                intr.workgroupBarrier();

                // Step 2: compute 12x36 horizontally blurred half-res values in registers, then
                // overwrite `smem[0 .. 12*37)` after a barrier (zero extra smem required).
                const v0 = convolveSmem(ry0 * sm_stride + rx0, KLEN, weights);
                const v1 = if (has1) convolveSmem(ry1 * sm_stride + rx1, KLEN, weights) else 0.0;
                intr.workgroupBarrier();

                smem[ry0 * sh.us2_hb_stride + rx0] = v0;
                if (has1) smem[ry1 * sh.us2_hb_stride + rx1] = v1;
                intr.workgroupBarrier();
            } else {
                // Direct L2-cached horizontal blur fallback for extreme radii (`sigma > 102`).
                smem[ry0 * sh.us2_hb_stride + rx0] = convolveDirect(src, @min(hy0 + ry0, PH - 1) * PSTRIDE, hx0 + rx0, PW, KLEN, weights);
                if (has1) {
                    smem[ry1 * sh.us2_hb_stride + rx1] = convolveDirect(src, @min(hy0 + ry1, PH - 1) * PSTRIDE, hx0 + rx1, PW, KLEN, weights);
                }
                intr.workgroupBarrier();
            }

            // Step 3: separable 4-tap Catmull-Rom 2x2 upsample (`t = 0.75 / 0.25`) -> packed dst stores.
            const hx: u32 = hx0 + lx;
            const hy: u32 = hy0 + ly;
            if (hx >= HW or hy >= HH) return;

            const c0: f32 = -3.0 / 128.0;
            const c1: f32 = 29.0 / 128.0;
            const c2: f32 = 111.0 / 128.0;
            const c3: f32 = -9.0 / 128.0;

            var he: [5]f32 = undefined;
            var ho: [5]f32 = undefined;
            inline for (0..5) |r| {
                const row_off = (ly + @as(u32, r)) * sh.us2_hb_stride + lx;
                const p0 = smem[row_off + 0];
                const p1 = smem[row_off + 1];
                const p2 = smem[row_off + 2];
                const p3 = smem[row_off + 3];
                const p4 = smem[row_off + 4];
                he[r] = c0 * p0 + c1 * p1 + c2 * p2 + c3 * p3;
                ho[r] = c3 * p1 + c2 * p2 + c1 * p3 + c0 * p4;
            }

            const out00 = c0 * he[0] + c1 * he[1] + c2 * he[2] + c3 * he[3];
            const out01 = c0 * ho[0] + c1 * ho[1] + c2 * ho[2] + c3 * ho[3];
            const out10 = c3 * he[1] + c2 * he[2] + c1 * he[3] + c0 * he[4];
            const out11 = c3 * ho[1] + c2 * ho[2] + c1 * ho[3] + c0 * ho[4];

            const y2 = hy << 1;
            storePair(fmt, pc.dst_addr, STRIDE, y2, hx, out00, out01);
            storePair(fmt, pc.dst_addr, STRIDE, y2 + 1, hx, out10, out11);
        }
    };
}

comptime {
    for ([_]sh.SampleFormat{ .u8, .u16, .f16, .f32 }) |fmt| {
        @export(&SmallKernel(fmt).entry, .{ .name = sh.entryName(.small, fmt) });
        @export(&VertKernel(fmt).entry, .{ .name = sh.entryName(.vert, fmt) });
        @export(&HorizKernel(fmt).entry, .{ .name = sh.entryName(.horiz, fmt) });
        @export(&VertDs2Kernel(fmt).entry, .{ .name = sh.entryName(.vert_ds2, fmt) });
        @export(&HorizUs2Kernel(fmt).entry, .{ .name = sh.entryName(.horiz_us2, fmt) });
    }
}
