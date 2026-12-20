//! Comptime-radius implementation of the fused 3D-RDFT/filter/IRDFT SPIR-V compute kernel
//! for `DFTTest` (Vulkan).
//!
//! Architecture:
//! - Separable 1D spatial window + pre-scaled `temporal_analysis[tw]` (loaded once per row).
//! - Vectorized `smem_v2: @Vector(2, f32)` (`LDS.64`/`STS.64`) with XOR bank-swizzle (`0` bank conflicts,
//!   exact `256` vec2s = `2,048 B`/tile -> `8,192 B`/WG constant across `tb = 3, 5, 7`).
//! - `radius == 0` (`tbsize=1`): pure in-register 2D RDFT -> filter -> IRDFT (`9.2 KiB` smem, `4` warps/WG).
//! - `radius >= 1` (`tbsize=3,5,7`): **RDFT_t-first + Y-first complex DFT** decomposition!
//!   1. Row-by-row load + in-place real temporal DFT (`rdft3`/`rdft5`/`rdft7`) splits `tw` real slices into
//!      `1` real DC slice `Z_0` + `radius` complex conjugate-pair slices `Z_1..Z_radius`.
//!   2. `center_spec: [18]f32` is held in `(lane_id = ky = 0..15, j = kx = 0..8)` layout across ALL 16 lanes
//!      (`18` regs instead of `32` regs, 100% lane utilization for `Z_0` filtering and mate folding).
//!   3. Each `Z_k` (`k = 1..radius`) runs `dft16` along Y **in-place (zero preceding transpose!)**, then ONE
//!      XOR-swizzled transpose + `dft16` along X (`16/16` lanes), comptime-branch-free 16-lane filtering
//!      (skipping `wfreq` completely for default `twin = 7` via `zmean_mode == 1`), and 9-bin mate exchange!
//! - Bit-exact `psd <= sigma` early-out in `applyFilter` skips `OpFDiv`/`pow`/`sqrt` on ~80% of bins.
//! - Direct windowed `i32` fixed-point `atomicAddDeviceI32` into `width * height` accumulator (`12.4–24.9 MB`).

const std = @import("std");
const spirv = std.spirv;
const gpu = @import("gpu");
const bda = gpu.bda;
const intr = gpu.intr;
const io = gpu.io;
const sh = @import("shared").dfttest;
const codelets = @import("dfttest_codelets.zig");

const pc = @extern(*addrspace(.push_constant) const sh.FusedPush, .{
    .name = "pc",
});

inline fn loadRaw(src_fmt: u32, base_addr: u64, idx: u32) f32 {
    return if (src_fmt == sh.src_fmt_u8)
        io.loadSample(.u8, base_addr, idx)
    else if (src_fmt == sh.src_fmt_u16)
        io.loadSample(.u16, base_addr, idx)
    else
        io.loadSample(.f32, base_addr, idx);
}

inline fn mirrorCoord(g: u32, offset: u32, dim: u32) u32 {
    return if (g < offset)
        offset - g
    else if (g >= offset + dim)
        offset + 2 * dim - 2 - g
    else
        g - offset;
}

inline fn f32ToI32SatRte(x: f32) i32 {
    const r = intr.roundEven(x);
    return @intFromFloat(@min(@max(r, -2147483520.0), 2147483520.0));
}

inline fn applyFilter(
    re: *f32,
    im: *f32,
    filter_type: u32,
    sigma: f32,
    sigma2: f32,
    pmin: f32,
    pmax: f32,
    beta: f32,
) void {
    // Single-exit structured `if` chain (no early `return`s inside nested loops so Zig 0.17's
    // SPIR-V CFG structurizer does not emit `OpSelect` state-machine cascades).
    if (filter_type == 2) {
        re.* *= sigma;
        im.* *= sigma;
    } else {
        const psd = re.* * re.* + im.* * im.*;
        if (filter_type == 1) {
            if (psd < sigma) {
                re.* = 0.0;
                im.* = 0.0;
            }
        } else if (filter_type == 0) {
            // BIT-EXACT: (psd - sigma)/(psd + 1e-15) <= 0 iff psd <= sigma; skips OpFDiv on ~80% of bins.
            if (psd <= sigma) {
                re.* = 0.0;
                im.* = 0.0;
            } else {
                const mult = (psd - sigma) / (psd + 1e-15);
                re.* *= mult;
                im.* *= mult;
            }
        } else if (filter_type == 5) {
            if (psd <= sigma) {
                re.* = 0.0;
                im.* = 0.0;
            } else {
                const mult = intr.pow((psd - sigma) / (psd + 1e-15), beta);
                re.* *= mult;
                im.* *= mult;
            }
        } else if (filter_type == 6) {
            if (psd <= sigma) {
                re.* = 0.0;
                im.* = 0.0;
            } else {
                const mult = @sqrt((psd - sigma) / (psd + 1e-15));
                re.* *= mult;
                im.* *= mult;
            }
        } else {
            const mult: f32 = if (filter_type == 3)
                (if (psd >= pmin and psd <= pmax) sigma else sigma2)
            else
                sigma * @sqrt(psd * (pmax / ((psd + pmin) * (psd + pmax) + 1e-15)));
            re.* *= mult;
            im.* *= mult;
        }
    }
}

/// Center-slice IDFT twiddle `e^{+i 2*pi * kt * radius / tw}` for conjugate pair `(kt, tw - kt)`.
fn centerTwiddle(comptime radius: comptime_int, comptime kt: comptime_int) struct { re: f32, im: f32 } {
    return switch (radius) {
        1 => switch (kt) {
            1 => .{ .re = -0.5, .im = 0.866025403784438646763723170752936183471402627 },
            else => unreachable,
        },
        2 => switch (kt) {
            1 => .{ .re = -0.809016994374947424102293417182819058860154590, .im = 0.587785252292473129168705954639072768597652438 },
            2 => .{ .re = 0.309016994374947424102293417182819058860154590, .im = -0.951056516295153572116439333379382143405698634 },
            else => unreachable,
        },
        3 => switch (kt) {
            1 => .{ .re = -0.900968867902419126236102319507445051165919162, .im = 0.433883739117558120475768332848358754609990728 },
            2 => .{ .re = 0.623489801858733530525004884004239810632274731, .im = -0.781831482468029808708444526674057750232334519 },
            3 => .{ .re = -0.222520933956314404288902564496794759466355569, .im = 0.974927912181823607018131682993931217232785801 },
            else => unreachable,
        },
        else => @compileError("unsupported radius"),
    };
}

inline fn loadSmemF32(smem: anytype, v2_idx: u32, comp: u32) f32 {
    const p: *addrspace(.shared) @Vector(2, f32) = &smem.*[v2_idx];
    return asm (
        \\%ep = OpInBoundsAccessChain %pf32 %p %comp
        \\%ret = OpLoad %f32t %ep
        : [ret] "" (-> f32),
        : [pf32] "t" (*addrspace(.shared) f32),
          [f32t] "t" (f32),
          [p] "" (p),
          [comp] "" (comp),
    );
}

/// Real 16x16 transpose via 8x17 `vec2<f32>` (136 vec2s <= 144, 0 bank conflicts, 8 STS.64 with constant immediate offsets).
inline fn transposeReal16(smem: anytype, tb_v2: u32, lane_id: u32, buf: anytype) void {
    inline for (0..8) |k| {
        smem.*[tb_v2 + @as(u32, k) * sh.transpose_stride + lane_id] = .{ buf[k * 2], buf[k * 2 + 1] };
    }
    intr.subgroupBarrier();
    const row_k: u32 = lane_id >> 1;
    const comp: u32 = lane_id & 1;
    inline for (0..16) |c| {
        buf[c] = loadSmemF32(smem, tb_v2 + row_k * sh.transpose_stride + @as(u32, c), comp);
    }
    intr.subgroupBarrier();
}

/// Process one complex conjugate-pair temporal slice `kt in 1..radius` (input `buf` has `lane_id = x, j = y`):
/// 1. `dft16` along Y in-place (ZERO preceding transpose!).
/// 2. ONE stride-17 `vec2<f32>` transpose (constant SASS immediate offsets, 0 bank conflicts) -> `lane_id = ky, j = x`.
/// 3. `dft16` along X -> `buf[kx] = G_kt(ky = lane_id, kx = j)`.
/// 4. Comptime-branch-free 16-lane filtering across all `kx = 0..15`.
/// 5. 9-bin conjugate-mate exchange via `smem_v2` and accumulation into 16-lane `center_spec[0..17]`.
inline fn processComplexPair(
    comptime radius: comptime_int,
    comptime kt: comptime_int,
    smem: anytype,
    tb_v2: u32,
    lane_id: u32,
    buf: *[32]f32,
    center_spec: *[32]f32,
    gf: f32,
    zmean_mode: u32,
    filter_type: u32,
    sigma_is_scalar: u32,
    sigma_scalar: f32,
    sigma2: f32,
    pmin: f32,
    pmax: f32,
    beta: f32,
    wfreq_v2: bda.Ptr(@Vector(2, f32)),
    sigma_arr: bda.Ptr(f32),
) void {
    const tw: comptime_int = 2 * radius + 1;

    // 1. 1D complex DFT along Y directly in-place (`lane_id = x`, `j = y`, all 16 lanes active).
    codelets.dft16(buf, 0);

    // 2. ONE stride-17 16x16 complex transpose so `lane_id = ky (0..15)`, `j = x (0..15)`.
    inline for (0..16) |j| {
        smem.*[tb_v2 + @as(u32, j) * sh.transpose_stride + lane_id] = .{ buf[j * 2], buf[j * 2 + 1] };
    }
    intr.subgroupBarrier();
    inline for (0..16) |j| {
        const v = smem.*[tb_v2 + lane_id * sh.transpose_stride + @as(u32, j)];
        buf[j * 2] = v[0];
        buf[j * 2 + 1] = v[1];
    }
    intr.subgroupBarrier();

    // 3. 1D complex DFT along X (all 16 lanes active) -> `buf[kx] = G_kt(ky = lane_id, kx = j)`.
    codelets.dft16(buf, 0);

    // 4. Spectral filter across all 16 lanes (`flip_x`, `kx_tab`, `t_tab` are all comptime constants!).
    const mate_y: u32 = (16 - lane_id) & 15;
    inline for (0..16) |j| {
        const flip_x: bool = comptime (j > 8);
        const kx_tab: u32 = comptime if (flip_x) (16 - j) else j;
        const t_tab: u32 = comptime if (flip_x) (tw - kt) else kt;
        const ky_tab: u32 = if (comptime flip_x) mate_y else lane_id;
        const bin_idx: u32 = @as(u32, t_tab * 144 + kx_tab) + ky_tab * 9;

        var re = buf[j * 2];
        var im = buf[j * 2 + 1];

        var val1: f32 = 0.0;
        var val2: f32 = 0.0;
        if (zmean_mode == 2) {
            const wf = wfreq_v2.load(bin_idx);
            val1 = gf * wf[0];
            val2 = if (comptime flip_x) -(gf * wf[1]) else (gf * wf[1]);
            re -= val1;
            im -= val2;
        }

        const sigma: f32 = if (sigma_is_scalar != 0) sigma_scalar else sigma_arr.load(bin_idx);
        applyFilter(&re, &im, filter_type, sigma, sigma2, pmin, pmax, beta);

        if (zmean_mode == 2) {
            re += val1;
            im += val2;
        }

        buf[j * 2] = re;
        buf[j * 2 + 1] = im;
    }

    // 5. 9-bin conjugate-mate exchange via smem_v2 (`9` STS.64 + `9` LDS.64) -> fold into 16-lane `center_spec[0..17]`.
    // For output `kx = k in 0..8`, mate is at `(mate_y, (16 - k) & 15)`.
    inline for (0..9) |k| {
        const mate_kx: comptime_int = (16 - k) & 15;
        smem.*[tb_v2 + lane_id * 9 + @as(u32, k)] = .{ buf[mate_kx * 2], buf[mate_kx * 2 + 1] };
    }
    intr.subgroupBarrier();

    const twid = comptime centerTwiddle(radius, kt);
    inline for (0..9) |k| {
        const a_re = buf[k * 2];
        const a_im = buf[k * 2 + 1];
        const bv = smem.*[tb_v2 + mate_y * 9 + @as(u32, k)];
        center_spec[k * 2] += twid.re * (a_re + bv[0]) - twid.im * (a_im + bv[1]);
        center_spec[k * 2 + 1] += twid.re * (a_im - bv[1]) + twid.im * (a_re - bv[0]);
    }
    intr.subgroupBarrier();
}

pub inline fn run(comptime radius: comptime_int, comptime smem: anytype) void {
    @setEvalBranchQuota(80000);
    const tw: comptime_int = 2 * radius + 1;
    const cfg = comptime sh.radiusConfig(radius);

    const block_step: u32 = spirv.specConst(u32, 4, 0);
    const filter_type: u32 = spirv.specConst(u32, 0, 1);
    const zmean_mode: u32 = spirv.specConst(u32, 1, 2); // 0=off, 1=t0-only (twin=7), 2=full 3D
    const sigma_is_scalar: u32 = spirv.specConst(u32, 1, 3);
    const src_fmt: u32 = spirv.specConst(u32, 0, 4);
    const wfreq_off: u32 = spirv.specConst(u32, 0, 5);
    const sigma_off: u32 = spirv.specConst(u32, 0, 6);
    const temporal_synth_fp: f32 = @bitCast(spirv.specConst(u32, @bitCast(@as(f32, 1.0)), 7));
    const sigma_scalar: f32 = @bitCast(spirv.specConst(u32, @bitCast(@as(f32, 8.0)), 8));
    const sigma2: f32 = @bitCast(spirv.specConst(u32, @bitCast(@as(f32, 8.0)), 9));
    const pmin: f32 = @bitCast(spirv.specConst(u32, @bitCast(@as(f32, 0.0)), 10));
    const pmax: f32 = @bitCast(spirv.specConst(u32, @bitCast(@as(f32, 500.0)), 11));
    const beta: f32 = @bitCast(spirv.specConst(u32, @bitCast(@as(f32, 1.0)), 12));

    const tid: u32 = spirv.local_invocation_id[0];
    const warp_id: u32 = tid >> 5;
    const sub: u32 = (tid & 31) >> 4;
    const lane_id: u32 = tid & 15;
    const tb_v2: u32 = (warp_id * 2 + sub) * cfg.tile_smem_v2;

    const spatial_win = bda.Ptr(f32){ .addr = pc.tables_addr };
    const spatial_win4 = bda.Ptr(@Vector(4, f32)){ .addr = pc.tables_addr };
    const temporal_analysis = bda.Ptr(f32){ .addr = pc.tables_addr + 16 * 4 };
    const wfreq_v2 = bda.Ptr(@Vector(2, f32)){ .addr = pc.tables_addr + @as(u64, wfreq_off << 2) };
    const sigma_arr = bda.Ptr(f32){ .addr = pc.tables_addr + @as(u64, sigma_off << 2) };

    const w_col: f32 = spatial_win.load(lane_id);

    const hn: u32 = pc.hn;
    const vn: u32 = pc.vn;
    const num_blocks: u32 = hn * vn;

    const group: u32 = spirv.workgroup_id[0] * spirv.num_workgroups[1] + spirv.workgroup_id[1];
    const block_id: u32 = (group * cfg.warps_per_block + warp_id) * sh.tiles_per_warp + sub;
    const tile_valid: bool = block_id < num_blocks;
    const safe_block_id: u32 = if (tile_valid) block_id else 0;

    const ix: u32 = safe_block_id % hn;
    const iy: u32 = safe_block_id / hn;

    const width: u32 = pc.width;
    const height: u32 = pc.height;
    const offset_x: u32 = pc.offset_x;
    const offset_y: u32 = pc.offset_y;

    const gx: u32 = ix * block_step + lane_id;
    const sx: u32 = mirrorCoord(gx, offset_x, width);
    const gy0: u32 = iy * block_step;
    const inside_y: bool = (gy0 >= offset_y and gy0 + 16 <= offset_y + height);

    var work: [32]f32 = undefined;

    if (comptime radius == 0) {
        const st: u32 = pc.stride0;
        const saddr: u64 = pc.src0;
        const wt_col: f32 = w_col * temporal_analysis.load(0);
        const sw0 = spatial_win4.load(0);
        const sw1 = spatial_win4.load(1);
        const sw2 = spatial_win4.load(2);
        const sw3 = spatial_win4.load(3);
        const sw_arr: [16]f32 = .{
            sw0[0], sw0[1], sw0[2], sw0[3],
            sw1[0], sw1[1], sw1[2], sw1[3],
            sw2[0], sw2[1], sw2[2], sw2[3],
            sw3[0], sw3[1], sw3[2], sw3[3],
        };
        if (inside_y) {
            const sy0: u32 = gy0 - offset_y;
            var idx: u32 = sy0 * st + sx;
            var raw: [16]f32 = undefined;
            inline for (0..16) |j| {
                raw[j] = loadRaw(src_fmt, saddr, idx);
                if (j + 1 < 16) idx += st;
            }
            inline for (0..16) |j| {
                work[j] = raw[j] * (wt_col * sw_arr[j]);
            }
        } else {
            inline for (0..16) |j| {
                const sy: u32 = mirrorCoord(gy0 + @as(u32, j), offset_y, height);
                const idx: u32 = sy * st + sx;
                work[j] = loadRaw(src_fmt, saddr, idx) * (wt_col * sw_arr[j]);
            }
        }

        transposeReal16(smem, tb_v2, lane_id, &work);
        codelets.rdft16(&work, 0);

        inline for (0..9) |j| {
            smem.*[tb_v2 + lane_id * 9 + @as(u32, j)] = .{ work[j * 2], work[j * 2 + 1] };
        }
        intr.subgroupBarrier();
        if (lane_id < 9) {
            inline for (0..16) |j| {
                const v = smem.*[tb_v2 + @as(u32, j) * 9 + lane_id];
                work[j * 2] = v[0];
                work[j * 2 + 1] = v[1];
            }
            codelets.dft16(&work, 0);
        }

        var gf: f32 = 0.0;
        if (zmean_mode != 0) {
            const gf_local: f32 = if (lane_id == 0) work[0] / wfreq_v2.load(0)[0] else 0.0;
            const gf0 = intr.subgroupBroadcast(gf_local, 0);
            const gf1 = intr.subgroupBroadcast(gf_local, 16);
            gf = if (sub == 0) gf0 else gf1;
        }

        if (lane_id < 9) {
            inline for (0..16) |j| {
                var re = work[j * 2];
                var im = work[j * 2 + 1];
                var val1: f32 = 0.0;
                var val2: f32 = 0.0;
                const bin_idx: u32 = @as(u32, j) * 9 + lane_id;
                if (zmean_mode != 0) {
                    const wf = wfreq_v2.load(bin_idx);
                    val1 = gf * wf[0];
                    val2 = gf * wf[1];
                    re -= val1;
                    im -= val2;
                }
                const sigma: f32 = if (sigma_is_scalar != 0) sigma_scalar else sigma_arr.load(bin_idx);
                applyFilter(&re, &im, filter_type, sigma, sigma2, pmin, pmax, beta);
                if (zmean_mode != 0) {
                    re += val1;
                    im += val2;
                }
                work[j * 2] = re;
                work[j * 2 + 1] = im;
            }
            codelets.idft16(&work, 0);
            inline for (0..16) |j| {
                smem.*[tb_v2 + @as(u32, j) * 9 + lane_id] = .{ work[j * 2], work[j * 2 + 1] };
            }
        }
    } else {
        // Radius >= 1 (`tbsize=3,5,7`): RDFT_t-first load into Z_0 (real) + Z_1..Z_radius (complex).
        var wt_cols: [tw]f32 = undefined;
        inline for (0..tw) |t| wt_cols[t] = w_col * temporal_analysis.load(@as(u32, t));
        const sw0 = spatial_win4.load(0);
        const sw1 = spatial_win4.load(1);
        const sw2 = spatial_win4.load(2);
        const sw3 = spatial_win4.load(3);
        const sw_arr: [16]f32 = .{
            sw0[0], sw0[1], sw0[2], sw0[3],
            sw1[0], sw1[1], sw1[2], sw1[3],
            sw2[0], sw2[1], sw2[2], sw2[3],
            sw3[0], sw3[1], sw3[2], sw3[3],
        };

        var z1: [32]f32 = undefined;
        var z2: if (radius >= 2) [32]f32 else [1]f32 = undefined;
        var z3: if (radius >= 3) [32]f32 else [1]f32 = undefined;

        const rdftRow = struct {
            inline fn apply(
                comptime j: comptime_int,
                x: [tw]f32,
                work_p: *[32]f32,
                z1_p: *[32]f32,
                z2_p: anytype,
                z3_p: anytype,
            ) void {
                if (comptime radius == 1) {
                    const s1 = x[1] + x[2];
                    const d1 = x[1] - x[2];
                    work_p[j] = x[0] + s1;
                    z1_p[j * 2] = x[0] - 0.5 * s1;
                    z1_p[j * 2 + 1] = -0.866025403784438646763723170752936183471402627 * d1;
                } else if (comptime radius == 2) {
                    const C1: f32 = -0.809016994374947424102293417182819058860154590;
                    const C2: f32 = 0.309016994374947424102293417182819058860154590;
                    const S1: f32 = 0.587785252292473129168705954639072768597652438;
                    const S2: f32 = 0.951056516295153572116439333379382143405698634;
                    const s1 = x[1] + x[4];
                    const d1 = x[1] - x[4];
                    const s2 = x[2] + x[3];
                    const d2 = x[2] - x[3];
                    work_p[j] = x[0] + s1 + s2;
                    z1_p[j * 2] = x[0] + C2 * s1 + C1 * s2;
                    z1_p[j * 2 + 1] = -S2 * d1 - S1 * d2;
                    z2_p[j * 2] = x[0] + C1 * s1 + C2 * s2;
                    z2_p[j * 2 + 1] = -S1 * d1 + S2 * d2;
                } else {
                    const CA: f32 = 0.623489801858733530525004884004239810632274731;
                    const CB: f32 = -0.222520933956314404288902564496794759466355569;
                    const CC: f32 = -0.900968867902419126236102319507445051165919162;
                    const SA: f32 = 0.781831482468029808708444526674057750232334519;
                    const SB: f32 = 0.974927912181823607018131682993931217232785801;
                    const SC: f32 = 0.433883739117558120475768332848358754609990728;
                    const s1 = x[1] + x[6];
                    const d1 = x[1] - x[6];
                    const s2 = x[2] + x[5];
                    const d2 = x[2] - x[5];
                    const s3 = x[3] + x[4];
                    const d3 = x[3] - x[4];
                    work_p[j] = x[0] + s1 + s2 + s3;
                    z1_p[j * 2] = x[0] + CA * s1 + CB * s2 + CC * s3;
                    z1_p[j * 2 + 1] = -SA * d1 - SB * d2 - SC * d3;
                    z2_p[j * 2] = x[0] + CB * s1 + CC * s2 + CA * s3;
                    z2_p[j * 2 + 1] = -SB * d1 + SC * d2 + SA * d3;
                    z3_p[j * 2] = x[0] + CC * s1 + CA * s2 + CB * s3;
                    z3_p[j * 2 + 1] = -SC * d1 + SA * d2 - SB * d3;
                }
            }
        }.apply;

        if (inside_y) {
            const sy0: u32 = gy0 - offset_y;
            var idxs: [tw]u32 = undefined;
            inline for (0..tw) |t| idxs[t] = sy0 * pc.getStride(t) + sx;
            // Batch 4 rows in flight (12 loads for r=1) with incremental stride stepping (tw muls total instead of 16*tw).
            inline for (0..4) |jg| {
                var raw4: [4][tw]f32 = undefined;
                inline for (0..4) |jr| {
                    inline for (0..tw) |t| {
                        raw4[jr][t] = loadRaw(src_fmt, pc.getSrc(t), idxs[t]);
                        if (jg * 4 + jr + 1 < 16) idxs[t] += pc.getStride(t);
                    }
                }
                inline for (0..4) |jr| {
                    const j = jg * 4 + jr;
                    const sw_j = sw_arr[j];
                    var x: [tw]f32 = undefined;
                    inline for (0..tw) |t| x[t] = raw4[jr][t] * (wt_cols[t] * sw_j);
                    rdftRow(j, x, &work, &z1, &z2, &z3);
                }
            }
        } else {
            inline for (0..16) |j| {
                const sy: u32 = mirrorCoord(gy0 + @as(u32, j), offset_y, height);
                const sw_j: f32 = sw_arr[j];
                var x: [tw]f32 = undefined;
                inline for (0..tw) |t| {
                    const idx: u32 = sy * pc.getStride(t) + sx;
                    x[t] = loadRaw(src_fmt, pc.getSrc(t), idx) * (wt_cols[t] * sw_j);
                }
                rdftRow(j, x, &work, &z1, &z2, &z3);
            }
        }

        // Step A: Process real DC temporal slice `Z_0` (in `work[0..15]`) -> 16-lane `center_spec[0..17]` (`lane_id = ky, k = kx = 0..8`).
        transposeReal16(smem, tb_v2, lane_id, &work);
        codelets.rdft16(&work, 0);

        inline for (0..9) |j| {
            smem.*[tb_v2 + lane_id * 9 + @as(u32, j)] = .{ work[j * 2], work[j * 2 + 1] };
        }
        intr.subgroupBarrier();
        if (lane_id < 9) {
            inline for (0..16) |j| {
                const v = smem.*[tb_v2 + @as(u32, j) * 9 + lane_id];
                work[j * 2] = v[0];
                work[j * 2 + 1] = v[1];
            }
            codelets.dft16(&work, 0);
            inline for (0..16) |j| {
                smem.*[tb_v2 + @as(u32, j) * 9 + lane_id] = .{ work[j * 2], work[j * 2 + 1] };
            }
        }
        intr.subgroupBarrier();

        var gf: f32 = 0.0;
        if (zmean_mode != 0) {
            const gf_local: f32 = if (lane_id == 0) smem.*[tb_v2][0] / wfreq_v2.load(0)[0] else 0.0;
            const gf0 = intr.subgroupBroadcast(gf_local, 0);
            const gf1 = intr.subgroupBroadcast(gf_local, 16);
            gf = if (sub == 0) gf0 else gf1;
        }

        // All 16 lanes (`lane_id = ky`) filter 9 `kx` bins of `Z_0` into `work[0..17]` (reuses `work`, 18 live floats!).
        const row_bin_base: u32 = lane_id * 9;
        inline for (0..9) |k| {
            const v = smem.*[tb_v2 + row_bin_base + @as(u32, k)];
            var re = v[0];
            var im = v[1];
            var val1: f32 = 0.0;
            var val2: f32 = 0.0;
            const bin_idx: u32 = row_bin_base + @as(u32, k);
            if (zmean_mode != 0) {
                const wf = wfreq_v2.load(bin_idx);
                val1 = gf * wf[0];
                val2 = gf * wf[1];
                re -= val1;
                im -= val2;
            }
            const sigma: f32 = if (sigma_is_scalar != 0) sigma_scalar else sigma_arr.load(bin_idx);
            applyFilter(&re, &im, filter_type, sigma, sigma2, pmin, pmax, beta);
            if (zmean_mode != 0) {
                re += val1;
                im += val2;
            }
            work[k * 2] = re;
            work[k * 2 + 1] = im;
        }
        intr.subgroupBarrier();

        // Step B: Process complex conjugate-pair slices `Z_1..Z_radius` (Y-first, 1 transpose each, 100% 16-lane).
        processComplexPair(radius, 1, smem, tb_v2, lane_id, &z1, &work, gf, zmean_mode, filter_type, sigma_is_scalar, sigma_scalar, sigma2, pmin, pmax, beta, wfreq_v2, sigma_arr);
        if (comptime radius >= 2) {
            processComplexPair(radius, 2, smem, tb_v2, lane_id, &z2, &work, gf, zmean_mode, filter_type, sigma_is_scalar, sigma_scalar, sigma2, pmin, pmax, beta, wfreq_v2, sigma_arr);
        }
        if (comptime radius >= 3) {
            processComplexPair(radius, 3, smem, tb_v2, lane_id, &z3, &work, gf, zmean_mode, filter_type, sigma_is_scalar, sigma_scalar, sigma2, pmin, pmax, beta, wfreq_v2, sigma_arr);
        }

        // Transpose `work[0..17]` (`lane_id = ky, k = kx`) -> `lane_id = kx < 9, j = ky` for `idft16` along Y.
        inline for (0..9) |k| {
            smem.*[tb_v2 + lane_id * 9 + @as(u32, k)] = .{ work[k * 2], work[k * 2 + 1] };
        }
        intr.subgroupBarrier();
        if (lane_id < 9) {
            inline for (0..16) |j| {
                const v = smem.*[tb_v2 + @as(u32, j) * 9 + lane_id];
                work[j * 2] = v[0];
                work[j * 2 + 1] = v[1];
            }
            codelets.idft16(&work, 0);
            inline for (0..16) |j| {
                smem.*[tb_v2 + @as(u32, j) * 9 + lane_id] = .{ work[j * 2], work[j * 2 + 1] };
            }
        }
    }

    // 7. 2D inverse IRDFT along X + XOR-swizzled real transpose + direct windowed i32 atomicAdd synthesis.
    intr.subgroupBarrier();
    inline for (0..9) |j| {
        const v = smem.*[tb_v2 + lane_id * 9 + @as(u32, j)];
        work[j * 2] = v[0];
        work[j * 2 + 1] = v[1];
    }
    intr.subgroupBarrier();

    codelets.irdft16(&work, 0);

    // Transpose (row=lane_id, col=j) -> (col=lane_id, row=j) via 8x17 vec2 (0 bank conflicts, immediate offsets).
    inline for (0..8) |k| {
        const s0: comptime_int = if (k == 0) 0 else 16 - k * 2;
        const s1: comptime_int = 16 - (k * 2 + 1);
        smem.*[tb_v2 + @as(u32, k) * sh.transpose_stride + lane_id] = .{ work[s0], work[s1] };
    }
    intr.subgroupBarrier();

    if (tile_valid and gx >= offset_x and gx < offset_x + width) {
        const ox: u32 = gx - offset_x;
        const w_col_synth: f32 = w_col * temporal_synth_fp;
        const acc_stride: u32 = pc.acc_stride;
        const col_k: u32 = lane_id >> 1;
        const comp: u32 = lane_id & 1;
        const sw0 = spatial_win4.load(0);
        const sw1 = spatial_win4.load(1);
        const sw2 = spatial_win4.load(2);
        const sw3 = spatial_win4.load(3);
        const sw_arr: [16]f32 = .{
            sw0[0], sw0[1], sw0[2], sw0[3],
            sw1[0], sw1[1], sw1[2], sw1[3],
            sw2[0], sw2[1], sw2[2], sw2[3],
            sw3[0], sw3[1], sw3[2], sw3[3],
        };
        if (inside_y) {
            var idx: u32 = (gy0 - offset_y) * acc_stride + ox;
            inline for (0..16) |j| {
                const sample: f32 = loadSmemF32(smem, tb_v2 + col_k * sh.transpose_stride + @as(u32, j), comp);
                const wv: f32 = w_col_synth * sw_arr[j];
                _ = intr.atomicAddDeviceI32(pc.dst_addr + (@as(u64, idx) << 2), f32ToI32SatRte(sample * wv));
                if (j + 1 < 16) idx += acc_stride;
            }
        } else {
            inline for (0..16) |j| {
                const gy: u32 = gy0 + @as(u32, j);
                if (gy >= offset_y and gy < offset_y + height) {
                    const oy: u32 = gy - offset_y;
                    const idx: u32 = oy * acc_stride + ox;
                    const sample: f32 = loadSmemF32(smem, tb_v2 + col_k * sh.transpose_stride + @as(u32, j), comp);
                    const wv: f32 = w_col_synth * sw_arr[j];
                    _ = intr.atomicAddDeviceI32(pc.dst_addr + (@as(u64, idx) << 2), f32ToI32SatRte(sample * wv));
                }
            }
        }
    }
}
