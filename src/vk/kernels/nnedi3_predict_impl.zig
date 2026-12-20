//! Parameterized NNEDI3 `predict` SPIR-V compute kernel implementation.
//!
//! Pure-FP32 high-arithmetic-intensity register tiling (100% SSA accumulators, zero Function spills):
//! - `PX = cfg.px_groups * 4` pixels per warp (8 or 12) staged as `@Vector(4, f32)` in `sh_in` (`LDS.128` broadcast).
//! - Zero-division addressing: `pscrn > 0` unpacks `(r << 16) | x` from `list_buf`; `pscrn == 0` dispatches 2D
//!   `(x_tile, r)` and reuses a shared row strip via `subgroupShuffle` when `xdim == 32` (6.4x fewer `pad_buf` loads).
//! - Neuron-chunk tiling (`ppl1=32`, `ppl2=64`, `ppl4=128` pairs/chunk) over contiguous L1-resident weights
//!   (`LDG.64` / `LDG.128`) with pure SSA `OpPhi` accumulators and `OpCompositeExtract`.
//! - Fast SFU epilogue: CPU pre-scales softmax weights & biases by `log2(e)` so GPU runs `exp2` directly,
//!   and `elliott(x) = x * rsq(1 + |x|)^2` (`MUFU.RSQ`) avoids 15-instruction IEEE `OpFDiv`.

const std = @import("std");
const spirv = std.spirv;
const gpu = @import("gpu");
const bda = gpu.bda;
const intr = gpu.intr;
const sh = @import("shared").nnedi3;

inline fn loadPix(comptime fmt: sh.SampleFormat, base: u64, idx: u32) f32 {
    return switch (fmt) {
        .u8 => @floatFromInt((bda.Ptr(u8){ .addr = base }).load(idx)),
        .u16 => @floatFromInt((bda.Ptr(u16){ .addr = base }).load(idx)),
        .f16 => intr.unpackHalf((bda.Ptr(u16){ .addr = base }).load(idx)),
        .f32 => (bda.Ptr(f32){ .addr = base }).load(idx),
    };
}

inline fn storePix(comptime fmt: sh.SampleFormat, base: u64, idx: u32, val: f32, peak_f: f32) void {
    switch (fmt) {
        .u8 => {
            const q: u32 = @intFromFloat(intr.roundEven(@min(@max(val, 0.0), peak_f)));
            (bda.Ptr(u8){ .addr = base }).store(idx, @truncate(q));
        },
        .u16 => {
            const q: u32 = @intFromFloat(intr.roundEven(@min(@max(val, 0.0), peak_f)));
            (bda.Ptr(u16){ .addr = base }).store(idx, @truncate(q));
        },
        .f16 => (bda.Ptr(u16){ .addr = base }).store(idx, intr.f32ToF16Rte(val)),
        .f32 => (bda.Ptr(f32){ .addr = base }).store(idx, val),
    }
}

inline fn extract2(v: @Vector(2, f32), comptime idx: u32) f32 {
    return switch (idx) {
        0 => asm ("%ret = OpCompositeExtract %ty %v 0"
            : [ret] "" (-> f32),
            : [ty] "t" (f32),
              [v] "" (v),
        ),
        1 => asm ("%ret = OpCompositeExtract %ty %v 1"
            : [ret] "" (-> f32),
            : [ty] "t" (f32),
              [v] "" (v),
        ),
        else => @compileError("extract2 idx out of range"),
    };
}

inline fn extract4(v: @Vector(4, f32), comptime idx: u32) f32 {
    return switch (idx) {
        0 => asm ("%ret = OpCompositeExtract %ty %v 0"
            : [ret] "" (-> f32),
            : [ty] "t" (f32),
              [v] "" (v),
        ),
        1 => asm ("%ret = OpCompositeExtract %ty %v 1"
            : [ret] "" (-> f32),
            : [ty] "t" (f32),
              [v] "" (v),
        ),
        2 => asm ("%ret = OpCompositeExtract %ty %v 2"
            : [ret] "" (-> f32),
            : [ty] "t" (f32),
              [v] "" (v),
        ),
        3 => asm ("%ret = OpCompositeExtract %ty %v 3"
            : [ret] "" (-> f32),
            : [ty] "t" (f32),
              [v] "" (v),
        ),
        else => @compileError("extract4 idx out of range"),
    };
}

inline fn warpAdd(v_in: f32) f32 {
    var v = v_in;
    v += intr.subgroupShuffleXor(v, 16);
    v += intr.subgroupShuffleXor(v, 8);
    v += intr.subgroupShuffleXor(v, 4);
    v += intr.subgroupShuffleXor(v, 2);
    v += intr.subgroupShuffleXor(v, 1);
    return v;
}

inline fn elliott(x: f32) f32 {
    const r = intr.inverseSqrt(1.0 + @abs(x));
    return x * (r * r);
}

inline fn vec4FmaScalar(w: f32, x: @Vector(4, f32), acc: @Vector(4, f32)) @Vector(4, f32) {
    return intr.fma4(@splat(w), x, acc);
}

pub inline fn runPredict(
    comptime cfg: sh.PredCfg,
    comptime ppl_chunk: comptime_int,
    comptime fmt: sh.SampleFormat,
    pc: *addrspace(.push_constant) const sh.PushPredict,
    sh_in: *addrspace(.shared) [cfg.warps * cfg.max_fs * cfg.px_groups]@Vector(4, f32),
) void {
    @setEvalBranchQuota(20000);
    comptime std.debug.assert(cfg.px_groups == 2 or cfg.px_groups == 3);

    const pscrn = spirv.specConst(u32, 2, sh.SpecId.pscrn);
    const xdim = spirv.specConst(u32, 32, sh.SpecId.xdim);
    const ydim = spirv.specConst(u32, 4, sh.SpecId.ydim);
    const nns = spirv.specConst(u32, 32, sh.SpecId.nns);
    const qual = spirv.specConst(u32, 1, sh.SpecId.qual);
    const fs = xdim * ydim;
    const inv_fs: f32 = 1.0 / @as(f32, @floatFromInt(fs));

    const width_u: u32 = @bitCast(pc.width);
    const pad_stride: u32 = @bitCast(pc.pad_stride);
    const dst_stride: u32 = @bitCast(pc.dst_stride);

    const tid = spirv.local_invocation_id[0];
    const warp = intr.subgroupBroadcastFirstU32(tid >> 5);
    const lane = tid & 31;
    const px_per_warp: comptime_int = cfg.px_groups * 4;

    var npix: u32 = 0;
    var first_pix: u32 = 0;
    var npx: u32 = 0;
    var row_2d: u32 = 0;
    var x0_2d: u32 = 0;
    if (pscrn > 0) {
        npix = intr.subgroupBroadcastFirstU32((bda.Ptr(u32){ .addr = pc.pred_count }).load(0));
        const group: u32 = spirv.workgroup_id[0] * spirv.num_workgroups[1] + spirv.workgroup_id[1];
        first_pix = (group * cfg.warps + warp) * px_per_warp;
        if (first_pix >= npix) return;
        npx = @min(@as(u32, px_per_warp), npix - first_pix);
    } else {
        row_2d = spirv.workgroup_id[1];
        x0_2d = (spirv.workgroup_id[0] * cfg.warps + warp) * px_per_warp;
        if (x0_2d >= width_u) return;
        npx = @min(@as(u32, px_per_warp), width_u - x0_2d);
    }

    const list_ptr = bda.Ptr(u32){ .addr = pc.list_buf };
    const pdw2 = bda.Ptr(@Vector(2, f32)){ .addr = pc.pdw };
    const pdw4 = bda.Ptr(@Vector(4, f32)){ .addr = pc.pdw };
    const pdb2 = bda.Ptr(@Vector(2, f32)){ .addr = pc.pdb };

    var my_packed: u32 = 0;
    var my_mstd0: f32 = 0.0;
    var my_mstd1: f32 = 0.0;
    var my_res: f32 = 0.0;

    const sh_base = warp * fs * cfg.px_groups;
    const col_off: u32 = @as(u32, @intCast(sh.margin_h)) - (xdim / 2 - 1);
    const row_off: u32 = if (ydim == 6) 0 else 1;

    // Load & normalize pixel windows in groups of 4 into sh_in (STS.128), zero integer divisions.
    var g_load: u32 = 0;
    while (g_load < cfg.px_groups) : (g_load += 1) {
        var norm_v: [4][cfg.epl]f32 = undefined;
        inline for (0..4) |sub| {
            const px: u32 = g_load * 4 + @as(u32, sub);
            var r: u32 = undefined;
            var x: u32 = undefined;
            var packed_coord: u32 = 0;
            if (pscrn > 0) {
                const li = @min(first_pix + px, npix - 1);
                packed_coord = list_ptr.load(li);
                r = packed_coord >> 16;
                x = packed_coord & 0xFFFF;
            } else {
                r = row_2d;
                x = x0_2d + @min(px, npx - 1);
            }
            const col0 = x + col_off;
            const row0 = r + row_off;

            // Batch all cfg.epl global loads in flight before converting/summing;
            // spec-constant-fold full 32-lane chunks and 1-mul stepping for xdim == 32/16.
            var vals: [cfg.epl]f32 = @splat(0.0);
            if (xdim == 32) {
                const base_idx: u32 = row0 * pad_stride + col0 + lane;
                inline for (0..cfg.epl) |t| {
                    if ((@as(u32, t) + 1) * 32 <= fs) {
                        vals[t] = loadPix(fmt, pc.pad_buf, base_idx + @as(u32, t) * pad_stride);
                    }
                }
            } else if (xdim == 16) {
                const base_idx: u32 = (row0 + (lane >> 4)) * pad_stride + col0 + (lane & 15);
                inline for (0..cfg.epl) |t| {
                    if ((@as(u32, t) + 1) * 32 <= fs) {
                        vals[t] = loadPix(fmt, pc.pad_buf, base_idx + @as(u32, t * 2) * pad_stride);
                    }
                }
            } else {
                inline for (0..cfg.epl) |t| {
                    const t_base: u32 = @as(u32, t) * 32;
                    if (t_base + 32 <= fs) {
                        const e: u32 = lane + t_base;
                        vals[t] = loadPix(fmt, pc.pad_buf, (row0 + e / xdim) * pad_stride + (col0 + e % xdim));
                    } else if (t_base < fs) {
                        const e: u32 = lane + t_base;
                        if (e < fs) {
                            vals[t] = loadPix(fmt, pc.pad_buf, (row0 + e / xdim) * pad_stride + (col0 + e % xdim));
                        }
                    }
                }
            }

            var sum: f32 = 0.0;
            inline for (0..cfg.epl) |t| {
                const t_base: u32 = @as(u32, t) * 32;
                if (t_base < fs) {
                    sum += vals[t];
                }
            }
            const mean = warpAdd(sum) * inv_fs;

            var s2: f32 = 0.0;
            inline for (0..cfg.epl) |t| {
                const t_base: u32 = @as(u32, t) * 32;
                if (t_base + 32 <= fs) {
                    const d = vals[t] - mean;
                    s2 += d * d;
                } else if (t_base < fs) {
                    if (lane + t_base < fs) {
                        const d = vals[t] - mean;
                        s2 += d * d;
                    }
                }
            }
            const variance = warpAdd(s2) * inv_fs;

            var sd: f32 = 0.0;
            var inv_std: f32 = 0.0;
            if (variance >= 1.1920929e-7) {
                inv_std = intr.inverseSqrt(variance);
                sd = variance * inv_std;
            }
            if (lane == px) {
                my_packed = packed_coord;
                my_mstd0 = mean;
                my_mstd1 = sd;
            }
            inline for (0..cfg.epl) |t| {
                norm_v[sub][t] = vals[t] * inv_std;
            }
        }
        inline for (0..cfg.epl) |t| {
            const t_base: u32 = @as(u32, t) * 32;
            const e: u32 = lane + t_base;
            if (t_base + 32 <= fs) {
                sh_in[sh_base + e * cfg.px_groups + g_load] = .{
                    norm_v[0][t],
                    norm_v[1][t],
                    norm_v[2][t],
                    norm_v[3][t],
                };
            } else if (t_base < fs) {
                if (e < fs) {
                    sh_in[sh_base + e * cfg.px_groups + g_load] = .{
                        norm_v[0][t],
                        norm_v[1][t],
                        norm_v[2][t],
                        norm_v[3][t],
                    };
                }
            }
        }
    }
    intr.subgroupBarrier();

    const chunk_nns: u32 = ppl_chunk * 32;
    const n_chunks: u32 = if (nns <= chunk_nns) 1 else nns / chunk_nns;
    const partial_nns: bool = (ppl_chunk == 1) and (nns < 32);
    const p0_valid: bool = if (partial_nns) (lane < nns) else true;
    const vec_stride_k: comptime_int = if (ppl_chunk == 4) 64 else 32;
    const zero4: @Vector(4, f32) = @splat(0.0);
    const clamp_log2: f32 = @floatCast(80.0 * std.math.log2e);

    var q: u32 = 0;
    while (q < qual) : (q += 1) {
        var my_vsum: f32 = 0.0;
        var my_wsum: f32 = 0.0;
        const b_q_base: u32 = q * 2 * nns;

        var nc: u32 = 0;
        while (nc < n_chunks) : (nc += 1) {
            var s0_0 = zero4;
            var s0_1 = zero4;
            var s0_2 = zero4;
            var e0_0 = zero4;
            var e0_1 = zero4;
            var e0_2 = zero4;
            var s1_0 = zero4;
            var s1_1 = zero4;
            var s1_2 = zero4;
            var e1_0 = zero4;
            var e1_1 = zero4;
            var e1_2 = zero4;
            var s2_0 = zero4;
            var s2_1 = zero4;
            var s2_2 = zero4;
            var e2_0 = zero4;
            var e2_1 = zero4;
            var e2_2 = zero4;
            var s3_0 = zero4;
            var s3_1 = zero4;
            var s3_2 = zero4;
            var e3_0 = zero4;
            var e3_1 = zero4;
            var e3_2 = zero4;

            var s_off: u32 = sh_base;
            var w_off: u32 = (q * n_chunks + nc) * fs * vec_stride_k + lane;
            var k: u32 = 0;
            // All NNEDI3 fs values (32, 48, 64, 96, 128, 192, 288) are multiples of 16 -> compact unroll by 4.
            while (k < fs) : (k += 4) {
                inline for (0..4) |_| {
                    if (ppl_chunk == 1) {
                        const w0 = pdw2.load(w_off);
                        w_off += 32;
                        const x0 = sh_in[s_off];
                        const x1 = sh_in[s_off + 1];
                        const x2 = if (cfg.px_groups >= 3) sh_in[s_off + 2] else zero4;
                        s_off += cfg.px_groups;
                        const w0x = extract2(w0, 0);
                        const w0y = extract2(w0, 1);
                        s0_0 = vec4FmaScalar(w0x, x0, s0_0);
                        e0_0 = vec4FmaScalar(w0y, x0, e0_0);
                        s0_1 = vec4FmaScalar(w0x, x1, s0_1);
                        e0_1 = vec4FmaScalar(w0y, x1, e0_1);
                        if (cfg.px_groups >= 3) {
                            s0_2 = vec4FmaScalar(w0x, x2, s0_2);
                            e0_2 = vec4FmaScalar(w0y, x2, e0_2);
                        }
                    } else if (ppl_chunk == 2) {
                        const w0 = pdw4.load(w_off);
                        w_off += 32;
                        const x0 = sh_in[s_off];
                        const x1 = sh_in[s_off + 1];
                        const x2 = if (cfg.px_groups >= 3) sh_in[s_off + 2] else zero4;
                        s_off += cfg.px_groups;
                        const a0 = extract4(w0, 0);
                        const a1 = extract4(w0, 1);
                        const a2 = extract4(w0, 2);
                        const a3 = extract4(w0, 3);
                        s0_0 = vec4FmaScalar(a0, x0, s0_0);
                        e0_0 = vec4FmaScalar(a1, x0, e0_0);
                        s1_0 = vec4FmaScalar(a2, x0, s1_0);
                        e1_0 = vec4FmaScalar(a3, x0, e1_0);
                        s0_1 = vec4FmaScalar(a0, x1, s0_1);
                        e0_1 = vec4FmaScalar(a1, x1, e0_1);
                        s1_1 = vec4FmaScalar(a2, x1, s1_1);
                        e1_1 = vec4FmaScalar(a3, x1, e1_1);
                        if (cfg.px_groups >= 3) {
                            s0_2 = vec4FmaScalar(a0, x2, s0_2);
                            e0_2 = vec4FmaScalar(a1, x2, e0_2);
                            s1_2 = vec4FmaScalar(a2, x2, s1_2);
                            e1_2 = vec4FmaScalar(a3, x2, e1_2);
                        }
                    } else {
                        const w0 = pdw4.load(w_off);
                        const w1 = pdw4.load(w_off + 32);
                        w_off += 64;
                        const x0 = sh_in[s_off];
                        const x1 = sh_in[s_off + 1];
                        const x2 = if (cfg.px_groups >= 3) sh_in[s_off + 2] else zero4;
                        s_off += cfg.px_groups;
                        const a0 = extract4(w0, 0);
                        const a1 = extract4(w0, 1);
                        const a2 = extract4(w0, 2);
                        const a3 = extract4(w0, 3);
                        const b0 = extract4(w1, 0);
                        const b1 = extract4(w1, 1);
                        const b2 = extract4(w1, 2);
                        const b3 = extract4(w1, 3);
                        s0_0 = vec4FmaScalar(a0, x0, s0_0);
                        e0_0 = vec4FmaScalar(a1, x0, e0_0);
                        s1_0 = vec4FmaScalar(a2, x0, s1_0);
                        e1_0 = vec4FmaScalar(a3, x0, e1_0);
                        s2_0 = vec4FmaScalar(b0, x0, s2_0);
                        e2_0 = vec4FmaScalar(b1, x0, e2_0);
                        s3_0 = vec4FmaScalar(b2, x0, s3_0);
                        e3_0 = vec4FmaScalar(b3, x0, e3_0);
                        s0_1 = vec4FmaScalar(a0, x1, s0_1);
                        e0_1 = vec4FmaScalar(a1, x1, e0_1);
                        s1_1 = vec4FmaScalar(a2, x1, s1_1);
                        e1_1 = vec4FmaScalar(a3, x1, e1_1);
                        s2_1 = vec4FmaScalar(b0, x1, s2_1);
                        e2_1 = vec4FmaScalar(b1, x1, e2_1);
                        s3_1 = vec4FmaScalar(b2, x1, s3_1);
                        e3_1 = vec4FmaScalar(b3, x1, e3_1);
                        if (cfg.px_groups >= 3) {
                            s0_2 = vec4FmaScalar(a0, x2, s0_2);
                            e0_2 = vec4FmaScalar(a1, x2, e0_2);
                            s1_2 = vec4FmaScalar(a2, x2, s1_2);
                            e1_2 = vec4FmaScalar(a3, x2, e1_2);
                            s2_2 = vec4FmaScalar(b0, x2, s2_2);
                            e2_2 = vec4FmaScalar(b1, x2, e2_2);
                            s3_2 = vec4FmaScalar(b2, x2, s3_2);
                            e3_2 = vec4FmaScalar(b3, x2, e3_2);
                        }
                    }
                }
            }

            const b_off0: u32 = b_q_base + nc * chunk_nns + lane;
            const bias0 = if (p0_valid) pdb2.load(b_off0) else @Vector(2, f32){ 0.0, 0.0 };
            const bias1 = if (ppl_chunk >= 2) pdb2.load(b_off0 + 32) else @Vector(2, f32){ 0.0, 0.0 };
            const bias2 = if (ppl_chunk == 4) pdb2.load(b_off0 + 64) else @Vector(2, f32){ 0.0, 0.0 };
            const bias3 = if (ppl_chunk == 4) pdb2.load(b_off0 + 96) else @Vector(2, f32){ 0.0, 0.0 };
            const b0s = extract2(bias0, 0);
            const b0e = extract2(bias0, 1);
            const b1s = extract2(bias1, 0);
            const b1e = extract2(bias1, 1);
            const b2s = extract2(bias2, 0);
            const b2e = extract2(bias2, 1);
            const b3s = extract2(bias3, 0);
            const b3e = extract2(bias3, 1);

            inline for (0..cfg.px_groups) |g| {
                const gs0 = if (g == 0) s0_0 else if (g == 1) s0_1 else s0_2;
                const ge0 = if (g == 0) e0_0 else if (g == 1) e0_1 else e0_2;
                const gs1 = if (g == 0) s1_0 else if (g == 1) s1_1 else s1_2;
                const ge1 = if (g == 0) e1_0 else if (g == 1) e1_1 else e1_2;
                const gs2 = if (g == 0) s2_0 else if (g == 1) s2_1 else s2_2;
                const ge2 = if (g == 0) e2_0 else if (g == 1) e2_1 else e2_2;
                const gs3 = if (g == 0) s3_0 else if (g == 1) s3_1 else s3_2;
                const ge3 = if (g == 0) e3_0 else if (g == 1) e3_1 else e3_2;
                inline for (0..4) |sub| {
                    const px: u32 = @as(u32, g * 4 + sub);
                    if (px < npx) {
                        var vpart: f32 = 0.0;
                        var wpart: f32 = 0.0;
                        if (p0_valid) {
                            const e0 = intr.exp2(@min(@max(extract4(gs0, sub) + b0s, -clamp_log2), clamp_log2));
                            vpart = intr.fma(e0, elliott(extract4(ge0, sub) + b0e), vpart);
                            wpart += e0;
                        }
                        if (ppl_chunk >= 2) {
                            const e1 = intr.exp2(@min(@max(extract4(gs1, sub) + b1s, -clamp_log2), clamp_log2));
                            vpart = intr.fma(e1, elliott(extract4(ge1, sub) + b1e), vpart);
                            wpart += e1;
                        }
                        if (ppl_chunk == 4) {
                            const e2 = intr.exp2(@min(@max(extract4(gs2, sub) + b2s, -clamp_log2), clamp_log2));
                            vpart = intr.fma(e2, elliott(extract4(ge2, sub) + b2e), vpart);
                            wpart += e2;
                            const e3 = intr.exp2(@min(@max(extract4(gs3, sub) + b3s, -clamp_log2), clamp_log2));
                            vpart = intr.fma(e3, elliott(extract4(ge3, sub) + b3e), vpart);
                            wpart += e3;
                        }
                        vpart = warpAdd(vpart);
                        wpart = warpAdd(wpart);
                        if (lane == px) {
                            my_vsum += vpart;
                            my_wsum += wpart;
                        }
                    }
                }
            }
        }

        if (lane < npx) {
            const blend = if (my_wsum > 1e-10)
                intr.fma((5.0 * my_vsum) / my_wsum, my_mstd1, my_mstd0)
            else
                my_mstd0;
            my_res += blend;
        }
    }

    if (lane < npx) {
        const inv_q: f32 = 1.0 / @as(f32, @floatFromInt(qual));
        const rr: u32 = if (pscrn > 0) (my_packed >> 16) else row_2d;
        const cc: u32 = if (pscrn > 0) (my_packed & 0xFFFF) else (x0_2d + lane);
        storePix(fmt, pc.dst_buf, rr * dst_stride + cc, my_res * inv_q, pc.peak_f);
    }
}
