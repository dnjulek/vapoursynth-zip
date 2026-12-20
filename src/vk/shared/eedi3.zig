//! Shared host/GPU push-constant structs and tier constants for `EEDI3` / `EEDI3H`.

pub const mdis_max: u32 = 40;
pub const nrad_max: u32 = 3;

/// Workgroup sizes and band-split limits for `vcheck` (1024 threads for 1-SM/band MLP; 256 fallback).
pub const vc_wg_hi: u32 = 1024;
pub const vc_wg_lo: u32 = 256;
pub const vc_smem_max_w: u32 = 2040;
/// Max plane width for parallel band-split `vcheck` using the 31.875 KiB `smem_vc_u16` buffer
/// (`<= 32 KiB` total module LDS so AMD RDNA GPUs enable fast `vcheck_1024` + band-split) as a
/// 2-row `d2p` ping-pong ring (8160 for u8/u16/f16 = 2*8160*2 B, 4080 for f32 = 2*4080*4 B).
pub const vc_band_max_w_u16: u32 = 8160;
pub const vc_band_max_w_f32: u32 = 4080;
pub const vc_max_bands: u32 = 48;
pub const vc_default_warmup: u32 = 3;

/// Tier definitions for `interp` (non-hp) and `interp_hp` (hp).
/// Each tier lives in its own SPIR-V module so `Workgroup` shared memory never sums across tiers.
pub const Tier = struct {
    max_mdis: u32,
    lws: u32,
    bx: u32,
    run: u32,
    is_hp: bool,

    pub fn maxTp(self: Tier) u32 {
        return if (self.is_hp) 4 * self.max_mdis + 1 else 2 * self.max_mdis + 1;
    }

    pub fn pcSlots(self: Tier) u32 {
        return if (self.is_hp) self.maxTp() + 8 else self.maxTp() + 4;
    }

    pub fn cstFloats(self: Tier) u32 {
        return self.bx * self.maxTp();
    }

    /// Max columns cached in `smem_r` (and `smem_hp` for half-pel) (`vec4<f32>` 4-row stencil) per `BX` tile.
    pub fn cacheCols(self: Tier) u32 {
        return self.bx + 4 * self.max_mdis + 2 * nrad_max;
    }

    /// Total static workgroup shared memory bytes for this tier.
    pub fn smemBytes(self: Tier) u32 {
        const cache_arrays: u32 = if (self.is_hp) 2 else 1;
        return 2 * self.pcSlots() * 4 + self.cstFloats() * 4 + cache_arrays * self.cacheCols() * 16;
    }
};

pub const tier_nh_m20: Tier = .{ .max_mdis = 20, .lws = 128, .bx = 48, .run = 16, .is_hp = false };
pub const tier_nh_m20_wide: Tier = .{ .max_mdis = 20, .lws = 128, .bx = 96, .run = 16, .is_hp = false };
pub const tier_nh_m40: Tier = .{ .max_mdis = 40, .lws = 128, .bx = 48, .run = 16, .is_hp = false };
pub const tier_hp_m20: Tier = .{ .max_mdis = 20, .lws = 128, .bx = 48, .run = 16, .is_hp = true };
pub const tier_hp_m20_wide: Tier = .{ .max_mdis = 20, .lws = 256, .bx = 96, .run = 16, .is_hp = true };
pub const tier_hp_m40: Tier = .{ .max_mdis = 40, .lws = 192, .bx = 36, .run = 18, .is_hp = true };

/// Unified 112-byte push-constant block shared by all auxiliary kernels in `eedi3_aux.zig`
/// (`pad_src`, `pad_hp`, `copy_kept`, `transpose`, `vcheck`, `vcheck_fixup`).
pub const AuxPush = extern struct {
    addr0: u64 = 0,
    addr1: u64 = 0,
    addr2: u64 = 0,
    addr3: u64 = 0,
    addr4: u64 = 0,
    addr5: u64 = 0,
    addr6: u64 = 0,
    p0: u32 = 0,
    p1: u32 = 0,
    p2: u32 = 0,
    p3: u32 = 0,
    p4: u32 = 0,
    p5: u32 = 0,
    p6: u32 = 0,
    p7: u32 = 0,
    p8: u32 = 0,
    p9: u32 = 0,
    f0: f32 = 0,
    f1: f32 = 0,
    f2: f32 = 0,
    f3: f32 = 0,

    pub fn padSrc(out_addr: u64, src_addr: u64, w: u32, src_stride: u32, pstride: u32, pad: u32, src_h: u32) AuxPush {
        return .{
            .addr0 = out_addr,
            .addr1 = src_addr,
            .p0 = w,
            .p1 = src_stride,
            .p2 = pstride,
            .p3 = pad,
            .p4 = src_h,
        };
    }

    pub fn padHp(hpout_addr: u64, srcpad_addr: u64, pstride: u32, src_h: u32, pad: u32, w: u32) AuxPush {
        return .{
            .addr0 = hpout_addr,
            .addr1 = srcpad_addr,
            .p0 = pstride,
            .p1 = src_h,
            .p2 = pad,
            .p3 = w,
        };
    }

    pub fn copyKept(
        dst_addr: u64,
        src_addr: u64,
        dst2_addr: u64,
        w: u32,
        src_stride: u32,
        dst_stride: u32,
        dst2_stride: u32,
        dh: bool,
        field: u32,
        dst_h: u32,
        dual: bool,
    ) AuxPush {
        return .{
            .addr0 = dst_addr,
            .addr1 = src_addr,
            .addr2 = dst2_addr,
            .p0 = w,
            .p1 = src_stride,
            .p2 = dst_stride,
            .p3 = dst2_stride,
            .p4 = if (dh) 1 else 0,
            .p5 = field,
            .p6 = dst_h,
            .p7 = if (dual) 1 else 0,
        };
    }

    pub fn transpose(out_addr: u64, in_addr: u64, in_w: u32, in_h: u32, in_stride: u32, out_stride: u32) AuxPush {
        return .{
            .addr0 = out_addr,
            .addr1 = in_addr,
            .p0 = in_w,
            .p1 = in_h,
            .p2 = in_stride,
            .p3 = out_stride,
        };
    }

    pub fn prepBmask(
        bmask_addr: u64,
        row_active_addr: u64,
        mclip_addr: u64,
        w: u32,
        mclip_stride: u32,
        mclip_w: u32,
        mclip_h: u32,
        mdis: u32,
        dh: bool,
        field: u32,
        sw: u32,
        sh_s: u32,
    ) AuxPush {
        return .{
            .addr0 = bmask_addr,
            .addr1 = row_active_addr,
            .addr2 = mclip_addr,
            .p0 = w,
            .p1 = mclip_stride,
            .p2 = mclip_w,
            .p3 = mclip_h,
            .p4 = mdis,
            .p5 = (if (dh) @as(u32, 1) else 0) | ((field & 1) << 1) | ((sw & 3) << 2) | ((sh_s & 3) << 4),
        };
    }

    pub fn sortRows(row_order_addr: u64, row_active_addr: u64, n_interp: u32, w: u32) AuxPush {
        return .{
            .addr0 = row_order_addr,
            .addr1 = row_active_addr,
            .p0 = n_interp,
            .p1 = w,
        };
    }

    pub fn vcheck(
        out_addr: u64,
        dst_addr: u64,
        src_addr: u64,
        scp_addr: u64,
        dmap_addr: u64,
        rowidx_addr: u64,
        spec_addr: u64,
        w: u32,
        dst_h: u32,
        src_stride: u32,
        dst_stride: u32,
        out_stride: u32,
        scp_stride: u32,
        dmap_stride: u32,
        field: u32,
        band_h: u32,
        num_bands: u32,
        warmup: u32,
        rcp0: f32,
        rcp1: f32,
        rcp2: f32,
        vthresh2: f32,
    ) AuxPush {
        return .{
            .addr0 = out_addr,
            .addr1 = dst_addr,
            .addr2 = src_addr,
            .addr3 = scp_addr,
            .addr4 = dmap_addr,
            .addr5 = rowidx_addr,
            .addr6 = spec_addr,
            .p0 = w,
            .p1 = dst_h,
            .p2 = src_stride,
            .p3 = dst_stride,
            .p4 = out_stride,
            .p5 = scp_stride,
            .p6 = dmap_stride,
            .p7 = field,
            .p8 = band_h,
            .p9 = (num_bands << 16) | (warmup & 0xFFFF),
            .f0 = rcp0,
            .f1 = rcp1,
            .f2 = rcp2,
            .f3 = vthresh2,
        };
    }
};

pub const InterpPush = extern struct {
    dst_addr: u64,
    dst2_addr: u64,
    srcpad_addr: u64,
    hpsrcpad_addr: u64,
    rowidx_addr: u64,
    dsty_addr: u64,
    pbackt_addr: u64,
    dmap_addr: u64,
    bmask_addr: u64 = 0,
    row_order_addr: u64 = 0,
    w: u32,
    dst_stride: u32,
    dst2_stride: u32,
    dmap_stride: u32,
    pstride: u32,
    pad: u32,
    mdis: u32,
    /// bits 0..1: SampleFormat (0=u8, 1=u16, 2=f16, 3=f32); bit 2: dual (vcheck > 0)
    flags: u32,
    alpha: f32,
    beta: f32,
    gamma: f32,
    one_minus_ab: f32,
};

/// 1D horizontal morphological dilation of 32-bit bitmask word `w0` by radius `r` (`1 <= r <= 40`),
/// given 2-word left/right neighbors `(wm2, wm1, w0, wp1, wp2)`. Exact O(log r) bitwise equivalent
/// of CPU `buildBmask` (`bmask[x] = OR_{|k - x| <= r} mask[k]`).
pub inline fn dilateWord(wm2: u32, wm1: u32, w0: u32, wp1: u32, wp2: u32, r: u32) u32 {
    var l2 = wm2;
    var l1 = wm1;
    var l0 = w0;
    var r0 = w0;
    var r1 = wp1;
    var r2 = wp2;

    var covered: u32 = 1;
    const target: u32 = r + 1;
    while (covered < target) {
        const rem = target - covered;
        const s: u32 = @min(covered, rem);
        const su: u5 = @truncate(s);
        const inv_su: u5 = @truncate(32 - s);

        l0 = l0 | (l0 << su) | (l1 >> inv_su);
        l1 = l1 | (l1 << su) | (l2 >> inv_su);
        l2 = l2 | (l2 << su);

        r0 = r0 | (r0 >> su) | (r1 << inv_su);
        r1 = r1 | (r1 >> su) | (r2 << inv_su);
        r2 = r2 | (r2 >> su);

        covered += s;
    }
    return l0 | r0;
}
