//! Native Vulkan 1.4 `EEDI3` / `EEDI3H` filters (Vulkan), edge-directed interpolation.
//!
//! - Registers `clip:vnode:gpu; ... sclip:vnode:gpu:opt;` -> `clip:vnode:gpu;` with `ffGPUOutput`.
//! - Zero-copy vertical execution: `pad_src`, `copy_kept`, `interp`, and `vcheck` read/write
//!   VapourSynth's GPU planes directly via BDA with no intermediate D2D plane copies.
//! - Runs chroma planes 1 and 2 in parallel inside one command buffer using two scratch slots.
//! - Uses tiered per-`mdis` SPIR-V modules (`<=20` and `21..40`) for both full-pel and half-pel.

const std = @import("std");
const math = std.math;
const vk = @import("vulkan");
const vapoursynth = @import("vapoursynth");
const vs = vapoursynth.vapoursynth4;
const vsh = vapoursynth.vshelper;
const ZAPI = vapoursynth.ZAPI;

const vkctx = @import("../vkctx.zig");
const vkutil = @import("../vkutil.zig");
const io = @import("gpu").io;
const sh = @import("shared").eedi3;

const allocator = std.heap.c_allocator;

const spv_aux = @embedFile("spv_eedi3_aux");
const spv_transpose = @embedFile("spv_eedi3_transpose");
const spv_mask = @embedFile("spv_eedi3_mask");
const spv_nh_m20 = @embedFile("spv_eedi3_interp_m20");
const spv_nh_m20_wide = @embedFile("spv_eedi3_interp_m20_wide");
const spv_nh_m40 = @embedFile("spv_eedi3_interp_m40");
const spv_hp_m20 = @embedFile("spv_eedi3_interp_hp_m20");
const spv_hp_m20_wide = @embedFile("spv_eedi3_interp_hp_m20_wide");
const spv_hp_m40 = @embedFile("spv_eedi3_interp_hp_m40");

const max_cfg = 2;

const PlaneConfig = struct {
    /// Working width (vertical: plane width; horizontal: plane height).
    w: u32,
    /// Working source height (vertical: src plane height; horizontal: src plane width).
    src_h: u32,
    /// Working destination height (vertical: dst plane height; horizontal: dst plane width).
    dst_h: u32,
    /// Padded row stride in floats (`>= 2*pad + w`, aligned to 8).
    pstride: u32,
    /// Scratch row stride in elements (`alignUp(w, 16)`).
    t_stride: u32,
    /// Max interpolated rows across field 0/1: `(dst_h + 1) / 2`.
    n_interp_max: u32,
    /// Max padded rows across field 0/1 (`ceil(src_h / 2)` when `compact_pad`, else `src_h`).
    pad_h_max: u32,
    /// When `!dh and src_h > 1`, pad only the retained field rows (`1 - field`).
    compact_pad: bool,
    /// Horizontal-only original dimensions.
    in_w: u32,
    in_h: u32,
    out_w: u32,
};

const ScratchLayout = struct {
    total_bytes: u64 = 0,
    slot_srcpad: [3]u64 = .{ 0, 0, 0 },
    slot_hpsrcpad: [3]u64 = .{ 0, 0, 0 },
    slot_pbackt: [3]u64 = .{ 0, 0, 0 },
    dmap: [3]u64 = .{ 0, 0, 0 },
    dst_tmp: [3]u64 = .{ 0, 0, 0 },
    t_src: [3]u64 = .{ 0, 0, 0 },
    t_dst: [3]u64 = .{ 0, 0, 0 },
    t_dst2: [3]u64 = .{ 0, 0, 0 },
    t_scp: [3]u64 = .{ 0, 0, 0 },
    t_mask: u64 = 0,
    bmask: [max_cfg]u64 = .{ 0, 0 },
    row_active: [max_cfg]u64 = .{ 0, 0 },
    row_order: [max_cfg]u64 = .{ 0, 0 },
    vc_spec: [3]u64 = .{ 0, 0, 0 },
};

const Data = struct {
    node: ?*vs.Node = null,
    sclip: ?*vs.Node = null,
    mclip: ?*vs.Node = null,
    vi: vs.VideoInfo = undefined,

    ctx: ?*vkctx.VkCtx = null,
    pool: ?vkutil.ExecPool = null,

    layout_aux: vk.PipelineLayout = .null,
    layout_interp: vk.PipelineLayout = .null,
    pipe_pad_src: vk.Pipeline = .null,
    pipe_pad_hp: vk.Pipeline = .null,
    pipe_copy: vk.Pipeline = .null,
    pipe_interp: vk.Pipeline = .null,
    pipe_vcheck: vk.Pipeline = .null,
    pipe_vcheck_fixup: vk.Pipeline = .null,
    pipe_transpose: vk.Pipeline = .null,
    pipe_transpose_mask: vk.Pipeline = .null,
    pipe_prep_bmask: vk.Pipeline = .null,
    pipe_sort_rows: vk.Pipeline = .null,

    tables_buf: ?vkutil.FilterBuffer = null,
    rowidx_off: [max_cfg][2]u64 = .{ .{ 0, 0 }, .{ 0, 0 } },
    pad_rowidx_off: [max_cfg][2]u64 = .{ .{ 0, 0 }, .{ 0, 0 } },
    dsty_off: [max_cfg][2]u64 = .{ .{ 0, 0 }, .{ 0, 0 } },

    horizontal: bool = false,
    self_sclip: bool = false,
    self_mclip: bool = false,
    hp: bool = false,
    fmt: io.SampleFormat = .f32,
    bytes: u32 = 4,
    mclip_fmt: io.SampleFormat = .u8,
    mclip_bytes: u32 = 1,
    field: u8 = 0,
    dh: bool = false,
    mdis: u8 = 20,
    nrad: u8 = 2,
    alpha: f32 = 0,
    beta: f32 = 0,
    gamma: f32 = 0,
    one_minus_ab: f32 = 0,
    vcheck: u8 = 2,
    rcp0: f32 = 0,
    rcp1: f32 = 0,
    rcp2: f32 = 0,
    vthresh2: f32 = 0,
    tpitch: u32 = 0,
    pad: u32 = 0,

    configs: [max_cfg]PlaneConfig = undefined,
    n_cfg: usize = 0,
    plane_cfg: [3]usize = .{ 0, 0, 0 },
    vc_max_bands: [3]u32 = .{ 1, 1, 1 },
    vc_warmup: u32 = sh.vc_default_warmup,
    use_vc_bands: bool = false,
    scratch: ScratchLayout = .{},

    fn deinit(self: *Data, vsapi: *const vs.API) void {
        const drained = if (self.pool) |p| p.drainForTeardown() else true;
        if (drained) {
            if (self.tables_buf) |*b| b.deinit();
            if (self.ctx) |ctx| {
                ctx.destroyPipeline(self.pipe_pad_src);
                ctx.destroyPipeline(self.pipe_pad_hp);
                ctx.destroyPipeline(self.pipe_copy);
                ctx.destroyPipeline(self.pipe_interp);
                ctx.destroyPipeline(self.pipe_vcheck);
                ctx.destroyPipeline(self.pipe_vcheck_fixup);
                ctx.destroyPipeline(self.pipe_transpose);
                ctx.destroyPipeline(self.pipe_transpose_mask);
                ctx.destroyPipeline(self.pipe_prep_bmask);
                ctx.destroyPipeline(self.pipe_sort_rows);
                ctx.destroyPipelineLayout(self.layout_aux);
                ctx.destroyPipelineLayout(self.layout_interp);
                vkctx.release(ctx);
            }
            if (self.pool) |p| p.free();
        }
        if (self.node) |n| vsapi.freeNode.?(n);
        if (self.sclip) |sc| vsapi.freeNode.?(sc);
        if (self.mclip) |mc| vsapi.freeNode.?(mc);
    }
};

fn reflectRow(y: i32, h: i32) u32 {
    if (h == 1) return 0;
    var r = y;
    while (r < 0 or r >= h) {
        if (r < 0) r = -r;
        if (r >= h) r = 2 * (h - 1) - r;
    }
    return @intCast(r);
}

fn stencilRow(yy: i32, sh_i: i32, dh: bool) i32 {
    return @intCast(if (dh) reflectRow(yy, 2 * sh_i) / 2 else reflectRow(yy, sh_i));
}

fn padSrcEntry(fmt: io.SampleFormat) [:0]const u8 {
    return switch (fmt) {
        inline else => |f| "pad_src_" ++ @tagName(f),
    };
}

fn copyKeptEntry(fmt: io.SampleFormat) [:0]const u8 {
    return switch (fmt) {
        .u8 => "copy_kept_b1",
        .u16, .f16 => "copy_kept_b2",
        .f32 => "copy_kept_b4",
    };
}

fn transposeEntry(fmt: io.SampleFormat) [:0]const u8 {
    return switch (fmt) {
        .u8 => "transpose_b1",
        .u16, .f16 => "transpose_b2",
        .f32 => "transpose_b4",
    };
}

fn prepBmaskEntry(fmt: io.SampleFormat) [:0]const u8 {
    return switch (fmt) {
        inline else => |f| "prep_bmask_" ++ @tagName(f),
    };
}

fn vcheckEntry(fmt: io.SampleFormat, use_hi: bool) [:0]const u8 {
    return switch (fmt) {
        inline else => |f| if (use_hi) "vcheck_" ++ @tagName(f) ++ "_1024" else "vcheck_" ++ @tagName(f) ++ "_256",
    };
}

fn vcheckFixupEntry(fmt: io.SampleFormat) [:0]const u8 {
    return switch (fmt) {
        inline else => |f| "vcheck_fixup_" ++ @tagName(f) ++ "_1024",
    };
}

fn pbacktBytes(w: u32, n_interp_max: u32, tpitch: u32, hp: bool) error{Overflow}!u64 {
    // Full-pel packs 4 backtrack steps/byte (2 bits/step); half-pel packs 2 steps/byte (4 bits/step).
    const pb_rows: u64 = if (hp) @max(@as(u64, w) >> 1, 1) else @max((@as(u64, w) + 2) >> 2, 1);
    const pb_pitch = try vkutil.alignUpChecked(try std.math.mul(u64, pb_rows, tpitch), 16);
    return std.math.mul(u64, n_interp_max, pb_pitch);
}

const DstTargets = struct {
    dst1_base: u64,
    dst1_stride: u32,
    dst2_base: u64,
    dst2_stride: u32,
};

fn resolveDstTargets(
    d: *const Data,
    cfg: *const PlaneConfig,
    p: usize,
    scratch_base: u64,
    out_addr: u64,
    out_stride: u32,
) DstTargets {
    const dual = d.vcheck > 0;
    return .{
        .dst1_base = if (d.horizontal)
            scratch_base + d.scratch.t_dst[p]
        else if (dual)
            scratch_base + d.scratch.dst_tmp[p]
        else
            out_addr,
        .dst1_stride = if (d.horizontal or dual) cfg.t_stride else out_stride,
        .dst2_base = if (!dual)
            0
        else if (d.horizontal)
            scratch_base + d.scratch.t_dst2[p]
        else
            out_addr,
        .dst2_stride = if (!dual) 0 else if (d.horizontal) cfg.t_stride else out_stride,
    };
}

const VcBandPlan = struct {
    band_h: u32,
    num_bands: u32,
};

fn computeVcBands(d: *const Data, p: usize, n_interp: u32) VcBandPlan {
    if (!d.use_vc_bands or n_interp <= 64) return .{ .band_h = 0, .num_bands = 1 };
    const cfg = &d.configs[d.plane_cfg[p]];
    const vc_band_max_w: u32 = if (d.fmt == .f32) sh.vc_band_max_w_f32 else sh.vc_band_max_w_u16;
    if (cfg.w > vc_band_max_w) return .{ .band_h = 0, .num_bands = 1 };
    const max_b = d.vc_max_bands[p];
    if (max_b <= 1) return .{ .band_h = 0, .num_bands = 1 };
    const n_rows: u32 = n_interp - 2;
    const min_band_h: u32 = 20;
    const raw_b: u32 = @min(max_b, @max(n_rows / min_band_h, 1));
    if (raw_b <= 1) return .{ .band_h = 0, .num_bands = 1 };
    const band_h = vkutil.ceilDiv(n_rows, raw_b);
    const num_bands = vkutil.ceilDiv(n_rows, band_h);
    if (num_bands <= 1) return .{ .band_h = 0, .num_bands = 1 };
    return .{ .band_h = band_h, .num_bands = num_bands };
}

fn interpEntry(hp: bool, masked: bool, nrad: u8) [:0]const u8 {
    if (hp) {
        if (masked) {
            return switch (nrad) {
                0 => "interp_hp_m_n0",
                1 => "interp_hp_m_n1",
                2 => "interp_hp_m_n2",
                else => "interp_hp_m_n3",
            };
        }
        return switch (nrad) {
            0 => "interp_hp_n0",
            1 => "interp_hp_n1",
            2 => "interp_hp_n2",
            else => "interp_hp_n3",
        };
    }
    if (masked) {
        return switch (nrad) {
            0 => "interp_m_n0",
            1 => "interp_m_n1",
            2 => "interp_m_n2",
            else => "interp_m_n3",
        };
    }
    return switch (nrad) {
        0 => "interp_n0",
        1 => "interp_n1",
        2 => "interp_n2",
        else => "interp_n3",
    };
}

fn dispatchPrep(
    d: *const Data,
    cmd: vk.CommandBuffer,
    num_planes: usize,
    scratch_base: u64,
    in_addr: *const [3]u64,
    in_stride: *const [3]u32,
    out_addr: *const [3]u64,
    out_stride: *const [3]u32,
    scp_addr: *const [3]u64,
    scp_stride: *const [3]u32,
    have_scp: bool,
    mclip_addr: u64,
    mclip_stride: u32,
    have_mclip: bool,
    field: u8,
) void {
    const ctx = d.ctx.?;
    const dev = ctx.dev;
    const dual: bool = d.vcheck > 0;

    // 1. Horizontal input transpose (src -> t_src, scp -> t_scp, mclip -> t_mask) for all planes.
    if (d.horizontal) {
        dev.cmdBindPipeline(cmd, .compute, d.pipe_transpose);
        for (0..num_planes) |p| {
            const cfg = &d.configs[d.plane_cfg[p]];
            const push = sh.AuxPush.transpose(
                scratch_base + d.scratch.t_src[p],
                in_addr[p],
                cfg.in_w,
                cfg.in_h,
                in_stride[p],
                cfg.t_stride,
            );
            vkutil.pushConstants(ctx, cmd, d.layout_aux, push);
            dev.cmdDispatch(cmd, vkutil.ceilDiv(cfg.in_w, 16), vkutil.ceilDiv(cfg.in_h, 16), 1);

            if (have_scp and !d.self_sclip) {
                const scp_push = sh.AuxPush.transpose(
                    scratch_base + d.scratch.t_scp[p],
                    scp_addr[p],
                    cfg.out_w,
                    cfg.in_h,
                    scp_stride[p],
                    cfg.t_stride,
                );
                vkutil.pushConstants(ctx, cmd, d.layout_aux, scp_push);
                dev.cmdDispatch(cmd, vkutil.ceilDiv(cfg.out_w, 16), vkutil.ceilDiv(cfg.in_h, 16), 1);
            }
        }
        if (have_mclip and !d.self_mclip) {
            if (d.mclip_bytes != d.bytes) {
                dev.cmdBindPipeline(cmd, .compute, d.pipe_transpose_mask);
            }
            const cfg0 = &d.configs[d.plane_cfg[0]];
            const m_push = sh.AuxPush.transpose(
                scratch_base + d.scratch.t_mask,
                mclip_addr,
                cfg0.in_w,
                cfg0.in_h,
                mclip_stride,
                cfg0.t_stride,
            );
            vkutil.pushConstants(ctx, cmd, d.layout_aux, m_push);
            dev.cmdDispatch(cmd, vkutil.ceilDiv(cfg0.in_w, 16), vkutil.ceilDiv(cfg0.in_h, 16), 1);
        }
        vkutil.cmdComputeBarrier(ctx, cmd);
    }

    // 2. pad_src + copy_kept + prep_bmask for all planes in parallel (zero extra barriers for prep_bmask).
    const kept: u32 = 1 - @as(u32, field);
    dev.cmdBindPipeline(cmd, .compute, d.pipe_pad_src);
    for (0..num_planes) |p| {
        const cfg = &d.configs[d.plane_cfg[p]];
        const pw: u32 = 2 * d.pad + cfg.w;
        const base_src: u64 = if (d.horizontal) scratch_base + d.scratch.t_src[p] else in_addr[p];
        const base_stride: u32 = if (d.horizontal) cfg.t_stride else in_stride[p];
        const pad_h: u32 = if (cfg.compact_pad) (cfg.src_h - kept + 1) / 2 else cfg.src_h;
        const src_base: u64 = if (cfg.compact_pad)
            base_src + @as(u64, kept) * @as(u64, base_stride) * d.bytes
        else
            base_src;
        const s_stride: u32 = if (cfg.compact_pad) base_stride * 2 else base_stride;
        const push = sh.AuxPush.padSrc(
            scratch_base + d.scratch.slot_srcpad[p],
            src_base,
            cfg.w,
            s_stride,
            cfg.pstride,
            d.pad,
            pad_h,
        );
        vkutil.pushConstants(ctx, cmd, d.layout_aux, push);
        dev.cmdDispatch(cmd, vkutil.ceilDiv(pw, 16), vkutil.ceilDiv(pad_h, 8), 1);
    }

    dev.cmdBindPipeline(cmd, .compute, d.pipe_copy);
    for (0..num_planes) |p| {
        const cfg = &d.configs[d.plane_cfg[p]];
        const n_kept: u32 = if (cfg.dst_h > kept) (cfg.dst_h - kept + 1) / 2 else 0;
        if (n_kept == 0) continue;
        const src_base: u64 = if (d.horizontal) scratch_base + d.scratch.t_src[p] else in_addr[p];
        const s_stride: u32 = if (d.horizontal) cfg.t_stride else in_stride[p];
        const tgt = resolveDstTargets(d, cfg, p, scratch_base, out_addr[p], out_stride[p]);

        const push = sh.AuxPush.copyKept(
            tgt.dst1_base,
            src_base,
            tgt.dst2_base,
            cfg.w,
            s_stride,
            tgt.dst1_stride,
            tgt.dst2_stride,
            d.dh,
            field,
            cfg.dst_h,
            dual,
        );
        vkutil.pushConstants(ctx, cmd, d.layout_aux, push);
        dev.cmdDispatch(cmd, vkutil.ceilDiv(cfg.w, 16), vkutil.ceilDiv(n_kept, 8), 1);
    }

    if (have_mclip) {
        const cfg0 = &d.configs[d.plane_cfg[0]];
        const m_base: u64 = if (d.horizontal)
            (if (d.self_mclip) scratch_base + d.scratch.t_src[0] else scratch_base + d.scratch.t_mask)
        else
            mclip_addr;
        const m_stride: u32 = if (d.horizontal) cfg0.t_stride else mclip_stride;
        const sub_w: u32 = @intCast(d.vi.format.subSamplingW);
        const sub_h: u32 = @intCast(d.vi.format.subSamplingH);
        dev.cmdBindPipeline(cmd, .compute, d.pipe_prep_bmask);
        for (0..d.n_cfg) |ci| {
            const cfg = &d.configs[ci];
            const n_interp: u32 = if (cfg.dst_h > field) (cfg.dst_h - field + 1) / 2 else 0;
            if (n_interp == 0) continue;
            const sw_eff: u32 = if (ci == 0) 0 else if (d.horizontal) sub_h else sub_w;
            const sh_eff: u32 = if (ci == 0) 0 else if (d.horizontal) sub_w else sub_h;
            const push = sh.AuxPush.prepBmask(
                scratch_base + d.scratch.bmask[ci],
                scratch_base + d.scratch.row_active[ci],
                m_base,
                cfg.w,
                m_stride,
                cfg0.w,
                cfg0.src_h,
                d.mdis,
                d.dh,
                field,
                sw_eff,
                sh_eff,
            );
            vkutil.pushConstants(ctx, cmd, d.layout_aux, push);
            dev.cmdDispatch(cmd, 1, n_interp, 1);
        }
    }

    vkutil.cmdComputeBarrier(ctx, cmd);

    // 3. pad_hp (half-pel) + sort_rows (heaviest-first LPT row scheduling for mclip) in parallel.
    if (d.hp) {
        dev.cmdBindPipeline(cmd, .compute, d.pipe_pad_hp);
        for (0..num_planes) |p| {
            const cfg = &d.configs[d.plane_cfg[p]];
            const pw: u32 = 2 * d.pad + cfg.w;
            const pad_h: u32 = if (cfg.compact_pad) (cfg.src_h - kept + 1) / 2 else cfg.src_h;
            const push = sh.AuxPush.padHp(
                scratch_base + d.scratch.slot_hpsrcpad[p],
                scratch_base + d.scratch.slot_srcpad[p],
                cfg.pstride,
                pad_h,
                d.pad,
                cfg.w,
            );
            vkutil.pushConstants(ctx, cmd, d.layout_aux, push);
            dev.cmdDispatch(cmd, vkutil.ceilDiv(pw, 16), vkutil.ceilDiv(pad_h, 8), 1);
        }
    }
    if (have_mclip) {
        dev.cmdBindPipeline(cmd, .compute, d.pipe_sort_rows);
        for (0..d.n_cfg) |ci| {
            const cfg = &d.configs[ci];
            const n_interp: u32 = if (cfg.dst_h > field) (cfg.dst_h - field + 1) / 2 else 0;
            if (n_interp == 0) continue;
            const push = sh.AuxPush.sortRows(
                scratch_base + d.scratch.row_order[ci],
                scratch_base + d.scratch.row_active[ci],
                n_interp,
                cfg.w,
            );
            vkutil.pushConstants(ctx, cmd, d.layout_aux, push);
            dev.cmdDispatch(cmd, 1, 1, 1);
        }
    }
    if (d.hp or have_mclip) {
        vkutil.cmdComputeBarrier(ctx, cmd);
    }
}

fn dispatchInterp(
    d: *const Data,
    cmd: vk.CommandBuffer,
    planes: []const usize,
    scratch_base: u64,
    out_addr: *const [3]u64,
    out_stride: *const [3]u32,
    field: u8,
) void {
    const ctx = d.ctx.?;
    const dev = ctx.dev;
    const fb: usize = field & 1;
    const dual: bool = d.vcheck > 0;
    const interp_flags: u32 = @as(u32, @backingInt(d.fmt)) | (if (dual) @as(u32, 4) else 0);
    const tbl_addr = d.tables_buf.?.address;

    dev.cmdBindPipeline(cmd, .compute, d.pipe_interp);
    for (planes) |p| {
        const ci = d.plane_cfg[p];
        const cfg = &d.configs[ci];
        const n_interp: u32 = if (cfg.dst_h > field) (cfg.dst_h - field + 1) / 2 else 0;
        if (n_interp == 0) continue;

        const tgt = resolveDstTargets(d, cfg, p, scratch_base, out_addr[p], out_stride[p]);
        const push = sh.InterpPush{
            .dst_addr = tgt.dst1_base,
            .dst2_addr = tgt.dst2_base,
            .srcpad_addr = scratch_base + d.scratch.slot_srcpad[p],
            .hpsrcpad_addr = if (d.hp) scratch_base + d.scratch.slot_hpsrcpad[p] else 0,
            .rowidx_addr = tbl_addr + d.pad_rowidx_off[ci][fb],
            .dsty_addr = tbl_addr + d.dsty_off[ci][fb],
            .pbackt_addr = scratch_base + d.scratch.slot_pbackt[p],
            .dmap_addr = scratch_base + d.scratch.dmap[p],
            .bmask_addr = if (d.mclip != null) scratch_base + d.scratch.bmask[ci] else 0,
            .row_order_addr = if (d.mclip != null) scratch_base + d.scratch.row_order[ci] else 0,
            .w = cfg.w,
            .dst_stride = tgt.dst1_stride,
            .dst2_stride = tgt.dst2_stride,
            .dmap_stride = cfg.w,
            .pstride = cfg.pstride,
            .pad = d.pad,
            .mdis = d.mdis,
            .flags = interp_flags,
            .alpha = d.alpha,
            .beta = d.beta,
            .gamma = d.gamma,
            .one_minus_ab = d.one_minus_ab,
        };
        vkutil.pushConstants(ctx, cmd, d.layout_interp, push);
        dev.cmdDispatch(cmd, 1, n_interp, 1);
    }
}

fn dispatchVcheckPass(
    comptime is_fixup: bool,
    d: *const Data,
    cmd: vk.CommandBuffer,
    planes: []const usize,
    scratch_base: u64,
    in_addr: *const [3]u64,
    in_stride: *const [3]u32,
    out_addr: *const [3]u64,
    out_stride: *const [3]u32,
    scp_addr: *const [3]u64,
    scp_stride: *const [3]u32,
    have_scp: bool,
    field: u8,
) bool {
    const ctx = d.ctx.?;
    const dev = ctx.dev;
    const fb: usize = field & 1;
    var need_fixup = false;
    dev.cmdBindPipeline(cmd, .compute, if (is_fixup) d.pipe_vcheck_fixup else d.pipe_vcheck);
    for (planes) |p| {
        const ci = d.plane_cfg[p];
        const cfg = &d.configs[ci];
        const n_interp: u32 = if (cfg.dst_h > field) (cfg.dst_h - field + 1) / 2 else 0;
        const plan = computeVcBands(d, p, n_interp);
        if (is_fixup and plan.num_bands <= 1) continue;
        if (!is_fixup and plan.num_bands > 1) need_fixup = true;

        const v_out_addr: u64 = if (d.horizontal) scratch_base + d.scratch.t_dst2[p] else out_addr[p];
        const v_out_stride: u32 = if (d.horizontal) cfg.t_stride else out_stride[p];
        const v_dst_addr: u64 = if (d.horizontal) scratch_base + d.scratch.t_dst[p] else scratch_base + d.scratch.dst_tmp[p];
        const v_src_addr: u64 = if (d.horizontal) scratch_base + d.scratch.t_src[p] else in_addr[p];
        const v_src_stride: u32 = if (d.horizontal) cfg.t_stride else in_stride[p];
        const v_scp_addr: u64 = if (!have_scp) 0 else if (d.horizontal) scratch_base + d.scratch.t_scp[p] else scp_addr[p];
        const v_scp_stride: u32 = if (!have_scp) 0 else if (d.horizontal) cfg.t_stride else scp_stride[p];
        const v_spec_addr: u64 = if (is_fixup or plan.num_bands > 1) scratch_base + d.scratch.vc_spec[p] else 0;

        const push = sh.AuxPush.vcheck(
            v_out_addr,
            v_dst_addr,
            v_src_addr,
            v_scp_addr,
            scratch_base + d.scratch.dmap[p],
            d.tables_buf.?.address + d.rowidx_off[ci][fb],
            v_spec_addr,
            cfg.w,
            cfg.dst_h,
            v_src_stride,
            cfg.t_stride,
            v_out_stride,
            v_scp_stride,
            cfg.w,
            field,
            plan.band_h,
            plan.num_bands,
            d.vc_warmup,
            d.rcp0,
            d.rcp1,
            d.rcp2,
            d.vthresh2,
        );
        vkutil.pushConstants(ctx, cmd, d.layout_aux, push);
        dev.cmdDispatch(cmd, if (is_fixup) 1 else plan.num_bands, 1, 1);
    }
    return need_fixup;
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
    const src_n: c_int = if (d.field > 1) @divTrunc(n, 2) else n;

    // `sclip` is requested at `n` and `mclip` at `src_n`; only alias the fetched frame when both
    // indices match (already enforced for `field > 1` by length mismatch, guarded explicitly here).
    const same_mclip_sclip = d.vcheck > 0 and d.sclip != null and d.mclip == d.sclip and n == src_n;
    if (activation_reason == .Initial) {
        zapi.requestFrameFilter(src_n, d.node);
        if (d.vcheck > 0 and d.sclip != null and d.sclip != d.node) {
            zapi.requestFrameFilter(n, d.sclip);
        }
        if (d.mclip != null and !d.self_mclip and !same_mclip_sclip) {
            zapi.requestFrameFilter(src_n, d.mclip);
        }
        return null;
    }
    if (activation_reason != .AllFramesReady) return null;

    const src = zapi.getFrameFilter(src_n, d.node) orelse return null;
    defer zapi.freeFrame(src);

    const self_sclip = d.self_sclip;
    const scp_frame: ?*const vs.Frame = if (d.vcheck > 0 and d.sclip != null) blk: {
        if (self_sclip) break :blk src;
        break :blk zapi.getFrameFilter(n, d.sclip) orelse return null;
    } else null;
    defer if (scp_frame != null and !self_sclip) zapi.freeFrame(scp_frame.?);

    const mcp_frame: ?*const vs.Frame = if (d.mclip != null) blk: {
        if (d.self_mclip) break :blk src;
        if (same_mclip_sclip) break :blk scp_frame.?;
        break :blk zapi.getFrameFilter(src_n, d.mclip) orelse return null;
    } else null;
    defer if (mcp_frame != null and !d.self_mclip and !same_mclip_sclip) zapi.freeFrame(mcp_frame.?);

    const ctx = d.ctx.?;
    const dst_f = ctx.vkapi.newGPUVideoFrame.?(&d.vi.format, d.vi.width, d.vi.height, src, core).?;
    var keep_dst = false;
    defer if (!keep_dst) zapi.freeFrame(dst_f);

    const dst_props = zapi.initZMap(zapi.getFramePropertiesRW(dst_f).?);
    var field: u8 = d.field & 1;
    switch (dst_props.getReservedProp(.FieldBased) orelse .PROGRESSIVE) {
        .BOTTOM => field = 0,
        .TOP => field = 1,
        else => {},
    }
    if (d.field > 1) field = @as(u8, @intCast(n & 1)) ^ field;

    const num_planes: usize = @intCast(d.vi.format.numPlanes);
    const bps: usize = d.bytes;
    var in_addr: [3]u64 = @splat(0);
    var out_addr: [3]u64 = @splat(0);
    var scp_addr: [3]u64 = @splat(0);
    var in_stride: [3]u32 = @splat(0);
    var out_stride: [3]u32 = @splat(0);
    var scp_stride: [3]u32 = @splat(0);

    for (0..num_planes) |p| {
        const pi: c_int = @intCast(p);
        const sp = vkutil.resolveGpuPlane(ctx, zapi, src, pi, bps);
        const dp = vkutil.resolveGpuPlane(ctx, zapi, dst_f, pi, bps);
        in_addr[p] = sp.addr;
        out_addr[p] = dp.addr;
        in_stride[p] = sp.stride_elems;
        out_stride[p] = dp.stride_elems;

        if (scp_frame) |sf| {
            const scpp = vkutil.resolveGpuPlane(ctx, zapi, sf, pi, bps);
            scp_addr[p] = scpp.addr;
            scp_stride[p] = scpp.stride_elems;
        }
    }

    var mclip_addr: u64 = 0;
    var mclip_stride: u32 = 0;
    if (mcp_frame) |mf| {
        const mp = vkutil.resolveGpuPlane(ctx, zapi, mf, 0, d.mclip_bytes);
        mclip_addr = mp.addr;
        mclip_stride = mp.stride_elems;
    }

    var rec = d.pool.?.acquire() catch |err| {
        ctx.logCore(.Critical, "EEDI3: gpuExecAcquire failed: {}", .{err});
        vkutil.setFrameError(zapi, "EEDI3: failed to begin GPU execution");
        return null;
    };
    defer rec.abandon();

    rec.readsFrame(src);
    if (scp_frame) |sf| {
        if (sf != src) rec.readsFrame(sf);
    }
    if (mcp_frame) |mf| {
        if (mf != src and mf != scp_frame) rec.readsFrame(mf);
    }
    for (0..num_planes) |p| {
        rec.writesPlane(dst_f, @intCast(p));
    }

    const scratch = vkutil.FrameScratch.createDeviceLocal(ctx, d.scratch.total_bytes) catch {
        vkutil.setFrameError(zapi, "EEDI3: failed to allocate scratch GPU buffer");
        return null;
    };
    rec.usesBuffer(scratch.handle);

    const have_scp = scp_frame != null;
    const have_mclip = mcp_frame != null;
    const all_planes = [_]usize{ 0, 1, 2 };
    const plane0 = [_]usize{0};
    const chroma_planes = [_]usize{ 1, 2 };

    dispatchPrep(
        d,
        rec.cmd,
        num_planes,
        scratch.address,
        &in_addr,
        &in_stride,
        &out_addr,
        &out_stride,
        &scp_addr,
        &scp_stride,
        have_scp,
        mclip_addr,
        mclip_stride,
        have_mclip,
        field,
    );

    const dev = ctx.dev;
    if (d.vcheck == 0) {
        // No vcheck: dispatch interp for all planes together without inter-plane barriers.
        dispatchInterp(d, rec.cmd, all_planes[0..num_planes], scratch.address, &out_addr, &out_stride, field);
    } else if (d.use_vc_bands) {
        // Parallel band-split vcheck: run all interp together (eliminating Y tail-wave SM underutilization),
        // then parallel vcheck across all bands/planes (~48 WGs), then exact early-exit fixup.
        dispatchInterp(d, rec.cmd, all_planes[0..num_planes], scratch.address, &out_addr, &out_stride, field);
        vkutil.cmdComputeBarrier(ctx, rec.cmd);
        const need_fixup = dispatchVcheckPass(false, d, rec.cmd, all_planes[0..num_planes], scratch.address, &in_addr, &in_stride, &out_addr, &out_stride, &scp_addr, &scp_stride, have_scp, field);
        if (need_fixup) {
            vkutil.cmdComputeBarrier(ctx, rec.cmd);
            _ = dispatchVcheckPass(true, d, rec.cmd, all_planes[0..num_planes], scratch.address, &in_addr, &in_stride, &out_addr, &out_stride, &scp_addr, &scp_stride, have_scp, field);
        }
    } else if (num_planes == 1 or d.hp) {
        // Gray or heavy half-pel without band-split: run all interp together, then all vcheck in parallel.
        dispatchInterp(d, rec.cmd, all_planes[0..num_planes], scratch.address, &out_addr, &out_stride, field);
        vkutil.cmdComputeBarrier(ctx, rec.cmd);
        _ = dispatchVcheckPass(false, d, rec.cmd, all_planes[0..num_planes], scratch.address, &in_addr, &in_stride, &out_addr, &out_stride, &scp_addr, &scp_stride, have_scp, field);
    } else {
        // Fallback multi-plane full-pel (wide frames or low-WG devices): overlap 1-WG vcheck(Y) with chroma interp(U, V).
        const tail = chroma_planes[0..(num_planes - 1)];
        dispatchInterp(d, rec.cmd, &plane0, scratch.address, &out_addr, &out_stride, field);
        vkutil.cmdComputeBarrier(ctx, rec.cmd);
        _ = dispatchVcheckPass(false, d, rec.cmd, &plane0, scratch.address, &in_addr, &in_stride, &out_addr, &out_stride, &scp_addr, &scp_stride, have_scp, field);
        dispatchInterp(d, rec.cmd, tail, scratch.address, &out_addr, &out_stride, field);
        vkutil.cmdComputeBarrier(ctx, rec.cmd);
        _ = dispatchVcheckPass(false, d, rec.cmd, tail, scratch.address, &in_addr, &in_stride, &out_addr, &out_stride, &scp_addr, &scp_stride, have_scp, field);
    }

    if (d.horizontal) {
        vkutil.cmdComputeBarrier(ctx, rec.cmd);
        dev.cmdBindPipeline(rec.cmd, .compute, d.pipe_transpose);
        for (0..num_planes) |p| {
            const cfg = &d.configs[d.plane_cfg[p]];
            const res_base: u64 = if (d.vcheck > 0) scratch.address + d.scratch.t_dst2[p] else scratch.address + d.scratch.t_dst[p];
            const push = sh.AuxPush.transpose(
                out_addr[p],
                res_base,
                cfg.w,
                cfg.dst_h,
                cfg.t_stride,
                out_stride[p],
            );
            vkutil.pushConstants(ctx, rec.cmd, d.layout_aux, push);
            dev.cmdDispatch(rec.cmd, vkutil.ceilDiv(cfg.w, 16), vkutil.ceilDiv(cfg.dst_h, 16), 1);
        }
    }

    _ = rec.submit() catch |err| {
        ctx.logCore(.Critical, "EEDI3: gpuExecSubmit failed: {}", .{err});
        vkutil.setFrameError(zapi, "EEDI3: GPU submission failed");
        return null;
    };

    dst_props.setReservedProp(.FieldBased, .PROGRESSIVE);
    if (d.field > 1) {
        var dn = dst_props.getReservedProp(.DurationNum);
        var dd = dst_props.getReservedProp(.DurationDen);
        if (dn != null and dd != null) {
            vsh.muldivRational(&dn.?, &dd.?, 1, 2);
            dst_props.setReservedProp(.DurationNum, dn.?);
            dst_props.setReservedProp(.DurationDen, dd.?);
        }
    }

    keep_dst = true;
    return dst_f;
}

fn free(instance_data: ?*anyopaque, _: ?*vs.Core, vsapi: ?*const vs.API) callconv(.c) void {
    const d: *Data = @ptrCast(@alignCast(instance_data));
    d.deinit(vsapi.?);
    allocator.destroy(d);
}

pub fn createEEDI3(
    in: ?*const vs.Map,
    out: ?*vs.Map,
    user_data: ?*anyopaque,
    core: ?*vs.Core,
    vsapi: ?*const vs.API,
) callconv(.c) void {
    createImpl(in, out, user_data, core, vsapi, false);
}

pub fn createEEDI3H(
    in: ?*const vs.Map,
    out: ?*vs.Map,
    user_data: ?*anyopaque,
    core: ?*vs.Core,
    vsapi: ?*const vs.API,
) callconv(.c) void {
    createImpl(in, out, user_data, core, vsapi, true);
}

fn createImpl(
    in: ?*const vs.Map,
    out: ?*vs.Map,
    _: ?*anyopaque,
    core: ?*vs.Core,
    vsapi: ?*const vs.API,
    horizontal: bool,
) void {
    const zapi = ZAPI.init(vsapi, core, null);
    const map_in = zapi.initZMap(in);
    const map_out = zapi.initZMap(out);

    var d: Data = .{ .horizontal = horizontal };
    var keep = false;
    defer if (!keep) d.deinit(zapi.vsapi);

    d.node, const vi_in = map_in.getNodeVi("clip").?;
    d.vi = vi_in.*;

    const vcheck = map_in.get(i32, "vcheck") orelse 2;
    d.sclip = if (vcheck > 0) map_in.getNode("sclip") else null;
    d.mclip = map_in.getNode("mclip");

    const fmt = vkutil.validateStandardFormat(&d.vi) orelse {
        return map_out.setError("EEDI3: input bitdepth must be 8/16 (integer), 16 (half) or 32 (float), Gray/YUV/RGB.");
    };
    d.fmt = fmt;
    d.bytes = fmt.bytesPerSample();

    // Gray-only `mclip` (8/16-bit int, f16, or f32). For subsampled chroma planes, `prep_bmask`
    // spatially OR-downsamples each `2^sw x 2^sh` luma block onto the chroma grid.
    if (d.mclip) |mc| {
        const mvi = zapi.getVideoInfo(mc);
        if (mvi.format.colorFamily != .Gray) {
            return map_out.setError("EEDI3: mclip must be Gray.");
        }
        const mfmt = vkutil.validateStandardFormat(mvi) orelse {
            return map_out.setError("EEDI3: mclip bitdepth must be 8/16 (integer), 16 (half) or 32 (float).");
        };
        if (mvi.width != vi_in.width or mvi.height != vi_in.height) {
            return map_out.setError("EEDI3: mclip's dimensions don't match.");
        }
        if (mvi.numFrames != vi_in.numFrames) {
            return map_out.setError("EEDI3: mclip's number of frames doesn't match.");
        }
        if (!vkutil.checkVideoInfoFitsU32(mvi)) {
            return map_out.setError("EEDI3: mclip exceeds 4 GiB addressing limit.");
        }
        d.mclip_fmt = mfmt;
        d.mclip_bytes = mfmt.bytesPerSample();
        d.self_mclip = mc == d.node;
    }

    const field = map_in.get(i32, "field") orelse 0;
    const mdis = map_in.get(i32, "mdis") orelse 20;
    const nrad = map_in.get(i32, "nrad") orelse 2;
    d.alpha = map_in.get(f32, "alpha") orelse 0.2;
    d.beta = map_in.get(f32, "beta") orelse 0.25;
    d.gamma = map_in.get(f32, "gamma") orelse 20.0;
    d.dh = map_in.get(bool, "dh") orelse false;
    d.hp = map_in.get(bool, "hp") orelse false;

    const interp_axis: i32 = if (horizontal) d.vi.width else d.vi.height;

    if (field < 0 or field > 3) return map_out.setError("EEDI3: field must be 0..3.");
    if (d.dh and field > 1) return map_out.setError("EEDI3: field must be 0 or 1 when dh=True.");
    if (!d.dh and (interp_axis & 1) != 0) return map_out.setError("EEDI3: interpolated axis must be mod 2 when dh=False.");
    if (!(d.alpha >= 0 and d.alpha <= 1)) return map_out.setError("EEDI3: alpha 0..1.");
    if (!(d.beta >= 0 and d.beta <= 1)) return map_out.setError("EEDI3: beta 0..1.");
    if (d.alpha + d.beta > 1) return map_out.setError("EEDI3: alpha+beta must be <= 1.");
    if (!math.isFinite(d.gamma) or d.gamma < 0) return map_out.setError("EEDI3: gamma must be a finite value >= 0.");
    if (nrad < 0 or nrad > sh.nrad_max) return map_out.setError("EEDI3: nrad 0..3.");
    if (mdis < 1 or mdis > sh.mdis_max) return map_out.setError("EEDI3: mdis 1..40.");
    if (vcheck < 0 or vcheck > 3) return map_out.setError("EEDI3: vcheck 0..3.");

    if (field > 1) {
        if (d.vi.numFrames > math.maxInt(i32) / 2) return map_out.setError("EEDI3: clip too long.");
        d.vi.numFrames *= 2;
        vsh.muldivRational(&d.vi.fpsNum, &d.vi.fpsDen, 2, 1);
    }
    if (d.dh) {
        if (horizontal) {
            if (d.vi.width > math.maxInt(i32) / 2) return map_out.setError("EEDI3: frame too large.");
            d.vi.width *= 2;
        } else {
            if (d.vi.height > math.maxInt(i32) / 2) return map_out.setError("EEDI3: frame too large.");
            d.vi.height *= 2;
        }
    }
    if (!vkutil.checkVideoInfoFitsU32(&d.vi)) {
        return map_out.setError("EEDI3: plane exceeds 4 GiB addressing limit.");
    }

    if (d.sclip) |sc| {
        const svi = zapi.getVideoInfo(sc);
        if (!svi.isSame(&d.vi) or svi.numFrames != d.vi.numFrames) {
            return map_out.setError("EEDI3: sclip's format/dimensions/length must match the output.");
        }
    }
    d.self_sclip = vcheck > 0 and d.sclip != null and d.sclip == d.node;

    d.field = @intCast(field);
    d.mdis = @intCast(mdis);
    d.nrad = @intCast(nrad);
    d.vcheck = @intCast(vcheck);
    d.one_minus_ab = 1.0 - d.alpha - d.beta;
    d.alpha /= 3.0;
    d.beta /= 255.0;
    d.gamma /= 255.0;

    const vthresh0 = (map_in.get(f32, "vthresh0") orelse 32.0) / 255.0;
    const vthresh1 = (map_in.get(f32, "vthresh1") orelse 64.0) / 255.0;
    d.vthresh2 = map_in.get(f32, "vthresh2") orelse 4.0;
    if (!math.isFinite(vthresh0) or !math.isFinite(vthresh1) or !math.isFinite(d.vthresh2)) {
        return map_out.setError("EEDI3: vthresh* must be finite.");
    }
    if (vcheck > 0 and (vthresh0 <= 0 or vthresh1 <= 0 or d.vthresh2 <= 0)) {
        return map_out.setError("EEDI3: vthresh* must be > 0.");
    }
    d.rcp0 = 1.0 / vthresh0;
    d.rcp1 = 1.0 / vthresh1;
    d.rcp2 = 1.0 / d.vthresh2;
    if (vcheck > 0 and (!math.isFinite(d.rcp0) or !math.isFinite(d.rcp1) or !math.isFinite(d.rcp2))) {
        return map_out.setError("EEDI3: vthresh* too small (its reciprocal overflows).");
    }

    d.tpitch = @intCast(if (d.hp) 4 * mdis + 1 else 2 * mdis + 1);
    d.pad = @intCast(3 * mdis + nrad + 2);

    const num_planes: usize = @intCast(d.vi.format.numPlanes);
    for (0..num_planes) |p| {
        const sw: u5 = if (p == 0) 0 else @intCast(d.vi.format.subSamplingW);
        const sh_s: u5 = if (p == 0) 0 else @intCast(d.vi.format.subSamplingH);
        const in_w: u32 = @as(u32, @intCast(vi_in.width)) >> sw;
        const in_h: u32 = @as(u32, @intCast(vi_in.height)) >> sh_s;
        const out_w: u32 = @as(u32, @intCast(d.vi.width)) >> sw;
        const out_h: u32 = @as(u32, @intCast(d.vi.height)) >> sh_s;

        const w: u32 = if (horizontal) in_h else in_w;
        const src_h: u32 = if (horizontal) in_w else in_h;
        const dst_h: u32 = if (horizontal) out_w else out_h;
        const pw = std.math.add(u32, 2 * d.pad, w) catch return map_out.setError("EEDI3: frame too large.");
        const pstride = vkutil.alignUpU32(pw, 8) catch return map_out.setError("EEDI3: frame too large.");
        const t_stride = vkutil.alignUpU32(w, 16) catch return map_out.setError("EEDI3: frame too large.");
        const n_interp_max: u32 = (dst_h + 1) / 2;
        const compact_pad = !d.dh and src_h > 1;
        const pad_h_max: u32 = if (compact_pad) (src_h + 1) / 2 else src_h;

        if (n_interp_max > 65535 or
            vkutil.ceilDiv(pw, 16) > 65535 or
            vkutil.ceilDiv(@max(src_h, dst_h), 8) > 65535)
        {
            return map_out.setError("EEDI3: frame dimensions exceed Vulkan dispatch limits.");
        }

        const cfg = PlaneConfig{
            .w = w,
            .src_h = src_h,
            .dst_h = dst_h,
            .pstride = pstride,
            .t_stride = t_stride,
            .n_interp_max = n_interp_max,
            .pad_h_max = pad_h_max,
            .compact_pad = compact_pad,
            .in_w = in_w,
            .in_h = in_h,
            .out_w = out_w,
        };
        var ci: usize = 0;
        while (ci < d.n_cfg) : (ci += 1) {
            if (std.meta.eql(cfg, d.configs[ci])) break;
        }
        if (ci == d.n_cfg) {
            d.configs[ci] = cfg;
            d.n_cfg += 1;
        }
        d.plane_cfg[p] = ci;
    }

    // Initialize Vulkan context early so capabilities inform band-split & scratch layout.
    const ctx = vkctx.acquire(core.?, vsapi.?) catch |err| {
        vkutil.logCore(vsapi.?, core.?, .Critical, "EEDI3: Vulkan init failed: {}", .{err});
        return vkutil.setCreateError(map_out, "EEDI3: failed to initialize Vulkan context");
    };
    d.ctx = ctx;

    const wide_tier: sh.Tier = if (d.hp) sh.tier_hp_m20_wide else sh.tier_nh_m20_wide;
    const wide_supported = d.mdis <= 20 and
        ctx.caps.max_wg_invocations >= wide_tier.lws and
        ctx.caps.max_shared_mem >= wide_tier.smemBytes();

    const use_wide: bool = blk: {
        if (!wide_supported) break :blk false;
        const cu = ctx.caps.compute_units;
        if (cu == 0) break :blk false;
        var max_w: u32 = 1;
        for (0..num_planes) |p| {
            const cfg = &d.configs[d.plane_cfg[p]];
            if (cfg.w > max_w) max_w = cfg.w;
        }
        var equiv_rows: u64 = 0;
        for (0..num_planes) |p| {
            const cfg = &d.configs[d.plane_cfg[p]];
            equiv_rows += (@as(u64, cfg.n_interp_max) * cfg.w + max_w - 1) / max_w;
        }
        if (d.hp) {
            // `tier_hp_m20_wide` uses 256 threads / 37.6 KiB smem (2 WGs/SM): only wins when all
            // row work fits in 1 wave (`equiv_rows <= 2 * cu`); larger grids spill into extra waves.
            break :blk equiv_rows <= @as(u64, cu) * 2;
        }
        // `tier_nh_m20_wide` keeps LWS=128 (`BX=96, RUN=16`, 126/128 active threads in cost,
        // half the `smem_r` staging passes, 0 extra ALU). Measured 2026-12-11, narrow/wide ms
        // ratio, EEDI3 / EEDI3H:
        // - Blackwell wins at every size: 1080p YUV420P16 5060 (GB206, 30 SMs) 1.14x / 1.15x,
        //   5070 Ti (GB203, 70 SMs) 1.13x / 1.17x, 5090 (GB202) 1.10x / 1.10x; 720p, 540p and
        //   GRAY16 270 rows 1.05-1.18x on the 5060 and 1.11-1.14x on the 5070 Ti.
        // - Other NVIDIA only wins when the rows fit in well under one wave: 3090 (82 SMs)
        //   GRAY16 1920x540 (270 rows) 1.09x, but 1080p 0.99x / 0.98x and 720p/540p ~1.00x;
        //   3070 Ti (48 SMs) loses everywhere (1080p 0.99x / 0.97x, 540p 0.97x, 270 rows 0.89x);
        //   4090 1080p 1.00x / 0.98x; 4060 Ti 0.98x / 0.94x; 2060 0.75x / 0.84x.
        //   `equiv_rows <= 4 * cu` matches all of these.
        // - Non-NVIDIA (unmeasured at these sizes) keeps the original ~2-wave rule
        //   (`equiv_rows <= 10 * cu`, i.e. BX=48 at 5 WGs/SM otherwise).
        if (ctx.caps.isNvBlackwell()) break :blk true;
        const max_rows_per_cu: u64 = if (ctx.caps.vendor_id == 0x10de) 4 else 10;
        break :blk equiv_rows <= @as(u64, cu) * max_rows_per_cu;
    };

    const tier: sh.Tier = if (d.hp)
        (if (use_wide) sh.tier_hp_m20_wide else if (d.mdis <= 20) sh.tier_hp_m20 else sh.tier_hp_m40)
    else
        (if (use_wide) sh.tier_nh_m20_wide else if (d.mdis <= 20) sh.tier_nh_m20 else sh.tier_nh_m40);

    const req_wg = @max(tier.lws, sh.vc_wg_lo);
    if (ctx.caps.max_wg_invocations < req_wg) {
        return map_out.setError("EEDI3: device max workgroup invocations too small.");
    }
    if (ctx.caps.max_shared_mem < tier.smemBytes()) {
        return map_out.setError("EEDI3: device shared memory too small for selected mdis.");
    }
    const vc_hi_smem: u32 = 32656;
    const use_vc_hi = ctx.caps.max_wg_invocations >= sh.vc_wg_hi and ctx.caps.max_shared_mem >= vc_hi_smem;

    // Configure per-plane vcheck band budget (targeting ~1 full GPU wave across planes).
    const vc_band_max_w: u32 = if (d.fmt == .f32) sh.vc_band_max_w_f32 else sh.vc_band_max_w_u16;
    const target_bands: u32 = if (ctx.caps.compute_units > 0)
        @max(ctx.caps.compute_units, 12)
    else
        sh.vc_max_bands;
    var any_banded = false;
    if (d.vcheck > 0 and use_vc_hi) {
        for (0..num_planes) |p| {
            const cfg = &d.configs[d.plane_cfg[p]];
            if (cfg.w <= vc_band_max_w and cfg.n_interp_max > 64) {
                const max_b: u32 = if (num_planes == 1)
                    target_bands
                else if (d.configs[d.plane_cfg[0]].w > d.configs[d.plane_cfg[1]].w)
                    (if (p == 0) target_bands / 2 else @max(target_bands / 4, 1))
                else
                    @max(target_bands / 3, 1);
                d.vc_max_bands[p] = max_b;
                any_banded = true;
            }
        }
    }
    d.use_vc_bands = any_banded;

    // Compute per-frame scratch layout and verify every sub-buffer stays under 4 GiB (u32 BDA offsets).
    const have_scp = d.sclip != null and d.vcheck > 0;
    const layoutScratch = struct {
        fn build(dat: *Data, np: usize, horiz: bool, has_scp: bool) !void {
            var arena: vkutil.ScratchArena = .{};
            for (0..np) |p| {
                const cfg = &dat.configs[dat.plane_cfg[p]];
                const srcpad_bytes = try std.math.mul(u64, @as(u64, cfg.pstride) * cfg.pad_h_max, 4);
                dat.scratch.slot_srcpad[p] = try arena.alloc(srcpad_bytes);
                if (dat.hp) dat.scratch.slot_hpsrcpad[p] = try arena.alloc(srcpad_bytes);
            }
            // Alias chroma pbackt onto Y's pbackt only on the sequential fallback path (where interp(Y) finishes before interp(U,V)).
            if (dat.vcheck > 0 and np > 1 and !dat.hp and !dat.use_vc_bands) {
                const cfg0 = &dat.configs[dat.plane_cfg[0]];
                dat.scratch.slot_pbackt[0] = try arena.alloc(try pbacktBytes(cfg0.w, cfg0.n_interp_max, dat.tpitch, false));
                var chroma_arena: vkutil.ScratchArena = .{ .cursor = dat.scratch.slot_pbackt[0] };
                for (1..np) |p| {
                    const cfg = &dat.configs[dat.plane_cfg[p]];
                    dat.scratch.slot_pbackt[p] = try chroma_arena.alloc(try pbacktBytes(cfg.w, cfg.n_interp_max, dat.tpitch, false));
                }
                arena.cursor = @max(arena.cursor, chroma_arena.cursor);
            } else {
                for (0..np) |p| {
                    const cfg = &dat.configs[dat.plane_cfg[p]];
                    dat.scratch.slot_pbackt[p] = try arena.alloc(try pbacktBytes(cfg.w, cfg.n_interp_max, dat.tpitch, dat.hp));
                }
            }
            for (0..np) |p| {
                const cfg = &dat.configs[dat.plane_cfg[p]];
                dat.scratch.dmap[p] = try arena.alloc(try std.math.mul(u64, cfg.n_interp_max, cfg.w));
                if (dat.vc_max_bands[p] > 1) {
                    dat.scratch.vc_spec[p] = try arena.alloc(try std.math.mul(u64, @as(u64, dat.vc_max_bands[p] - 1) * cfg.w, dat.bytes));
                }
                if (horiz) {
                    const tsrc_bytes = try std.math.mul(u64, @as(u64, cfg.t_stride) * cfg.src_h, dat.bytes);
                    const tdst_bytes = try std.math.mul(u64, @as(u64, cfg.t_stride) * cfg.dst_h, dat.bytes);
                    dat.scratch.t_src[p] = try arena.alloc(tsrc_bytes);
                    dat.scratch.t_dst[p] = try arena.alloc(tdst_bytes);
                    if (dat.vcheck > 0) {
                        dat.scratch.t_dst2[p] = try arena.alloc(tdst_bytes);
                        if (has_scp) {
                            dat.scratch.t_scp[p] = if (dat.self_sclip) dat.scratch.t_src[p] else try arena.alloc(tdst_bytes);
                        }
                    }
                } else if (dat.vcheck > 0) {
                    const dst_tmp_bytes = try std.math.mul(u64, @as(u64, cfg.t_stride) * cfg.dst_h, dat.bytes);
                    dat.scratch.dst_tmp[p] = try arena.alloc(dst_tmp_bytes);
                }
            }
            if (dat.mclip != null) {
                if (horiz and !dat.self_mclip) {
                    const cfg0 = &dat.configs[dat.plane_cfg[0]];
                    const tmask_bytes = try std.math.mul(u64, @as(u64, cfg0.t_stride) * cfg0.src_h, dat.mclip_bytes);
                    dat.scratch.t_mask = try arena.alloc(tmask_bytes);
                }
                for (0..dat.n_cfg) |ci| {
                    const cfg = &dat.configs[ci];
                    const nwords: u64 = (cfg.w + 31) >> 5;
                    const bm_bytes = try std.math.mul(u64, @as(u64, cfg.n_interp_max) * nwords, 4);
                    const meta_bytes = try std.math.mul(u64, cfg.n_interp_max, 4);
                    dat.scratch.bmask[ci] = try arena.alloc(bm_bytes);
                    dat.scratch.row_active[ci] = try arena.alloc(meta_bytes);
                    dat.scratch.row_order[ci] = try arena.alloc(meta_bytes);
                }
            }
            dat.scratch.total_bytes = arena.totalBytes();
        }
    }.build;
    layoutScratch(&d, num_planes, horizontal, have_scp) catch return map_out.setError("EEDI3: frame too large.");

    const spv_interp: []const u8 = if (d.hp)
        (if (use_wide) spv_hp_m20_wide else if (d.mdis <= 20) spv_hp_m20 else spv_hp_m40)
    else
        (if (use_wide) spv_nh_m20_wide else if (d.mdis <= 20) spv_nh_m20 else spv_nh_m40);

    d.layout_aux = ctx.createPushOnlyLayout(@sizeOf(sh.AuxPush)) catch {
        return map_out.setError("EEDI3: failed to create auxiliary pipeline layout.");
    };
    d.layout_interp = ctx.createPushOnlyLayout(@sizeOf(sh.InterpPush)) catch {
        return map_out.setError("EEDI3: failed to create interp pipeline layout.");
    };

    d.pipe_pad_src = ctx.createComputePipeline(.{
        .spv = spv_aux,
        .entry = padSrcEntry(d.fmt),
        .layout = d.layout_aux,
        .debug_label = "eedi3_pad_src",
    }) catch {
        return map_out.setError("EEDI3: failed to create pad_src pipeline.");
    };
    if (d.hp) {
        d.pipe_pad_hp = ctx.createComputePipeline(.{
            .spv = spv_aux,
            .entry = "pad_hp",
            .layout = d.layout_aux,
            .debug_label = "eedi3_pad_hp",
        }) catch {
            return map_out.setError("EEDI3: failed to create pad_hp pipeline.");
        };
    }
    d.pipe_copy = ctx.createComputePipeline(.{
        .spv = spv_aux,
        .entry = copyKeptEntry(d.fmt),
        .layout = d.layout_aux,
        .debug_label = "eedi3_copy_kept",
    }) catch {
        return map_out.setError("EEDI3: failed to create copy_kept pipeline.");
    };
    const InterpSpec = extern struct { mdis: u32, fmt: u32, defer_pb: u32 };
    const interp_spec = InterpSpec{
        .mdis = d.mdis,
        .fmt = @backingInt(d.fmt),
        // On AMD RDNA, global_store_byte before workgroupBarrier() triggers a full vscnt(0) drain
        // every DP step; buffering backtrack bytes in consumed smem_cst rows removes all DP vscnt(0) stalls.
        .defer_pb = @intFromBool(ctx.caps.vendor_id == 0x1002),
    };
    const mdis_spec_info = vkutil.specInfo(InterpSpec, &interp_spec);
    d.pipe_interp = ctx.createComputePipeline(.{
        .spv = spv_interp,
        .entry = interpEntry(d.hp, d.mclip != null, d.nrad),
        .layout = d.layout_interp,
        .spec_info = &mdis_spec_info,
        .debug_label = if (d.hp) "eedi3_interp_hp" else "eedi3_interp",
    }) catch {
        return map_out.setError("EEDI3: failed to create interp pipeline.");
    };
    if (d.vcheck > 0) {
        const VcSpec = extern struct { vmode: u32, use_scp: u32, hp: u32 };
        const vc_spec = VcSpec{
            .vmode = d.vcheck,
            .use_scp = @intFromBool(have_scp),
            .hp = @intFromBool(d.hp),
        };
        const vc_spec_info = vkutil.specInfo(VcSpec, &vc_spec);
        d.pipe_vcheck = ctx.createComputePipeline(.{
            .spv = spv_aux,
            .entry = vcheckEntry(d.fmt, use_vc_hi),
            .layout = d.layout_aux,
            .spec_info = &vc_spec_info,
            .wg_invocations = if (use_vc_hi) sh.vc_wg_hi else sh.vc_wg_lo,
            .debug_label = "eedi3_vcheck",
        }) catch {
            return map_out.setError("EEDI3: failed to create vcheck pipeline.");
        };
        if (d.use_vc_bands) {
            d.pipe_vcheck_fixup = ctx.createComputePipeline(.{
                .spv = spv_aux,
                .entry = vcheckFixupEntry(d.fmt),
                .layout = d.layout_aux,
                .spec_info = &vc_spec_info,
                .wg_invocations = sh.vc_wg_hi,
                .debug_label = "eedi3_vcheck_fixup",
            }) catch {
                return map_out.setError("EEDI3: failed to create vcheck_fixup pipeline.");
            };
        }
    }
    if (horizontal) {
        d.pipe_transpose = ctx.createComputePipeline(.{
            .spv = spv_transpose,
            .entry = transposeEntry(d.fmt),
            .layout = d.layout_aux,
            .debug_label = "eedi3_transpose",
        }) catch {
            return map_out.setError("EEDI3: failed to create transpose pipeline.");
        };
        if (d.mclip != null and !d.self_mclip and d.mclip_bytes != d.bytes) {
            d.pipe_transpose_mask = ctx.createComputePipeline(.{
                .spv = spv_transpose,
                .entry = transposeEntry(d.mclip_fmt),
                .layout = d.layout_aux,
                .debug_label = "eedi3_transpose_mask",
            }) catch {
                return map_out.setError("EEDI3: failed to create mask transpose pipeline.");
            };
        }
    }
    if (d.mclip != null) {
        d.pipe_prep_bmask = ctx.createComputePipeline(.{
            .spv = spv_mask,
            .entry = prepBmaskEntry(d.mclip_fmt),
            .layout = d.layout_aux,
            .debug_label = "eedi3_prep_bmask",
        }) catch {
            return map_out.setError("EEDI3: failed to create prep_bmask pipeline.");
        };
        d.pipe_sort_rows = ctx.createComputePipeline(.{
            .spv = spv_mask,
            .entry = "sort_rows",
            .layout = d.layout_aux,
            .debug_label = "eedi3_sort_rows",
        }) catch {
            return map_out.setError("EEDI3: failed to create sort_rows pipeline.");
        };
    }

    // Build and upload static rowidx / dsty lookup tables into one FilterBuffer.
    var table_bytes: std.ArrayList(u8) = .empty;
    defer table_bytes.deinit(allocator);
    for (0..d.n_cfg) |ci| {
        const cfg = &d.configs[ci];
        const sh_i: i32 = @intCast(cfg.src_h);
        for (0..2) |fb| {
            const f_u: u32 = @intCast(fb);
            const n_i: u32 = if (cfg.dst_h > f_u) (cfg.dst_h - f_u + 1) / 2 else 0;

            while ((table_bytes.items.len & 15) != 0) table_bytes.append(allocator, 0) catch return map_out.setError("EEDI3: out of memory.");
            d.rowidx_off[ci][fb] = table_bytes.items.len;
            var off: u32 = 0;
            var iy: i32 = @intCast(fb);
            while (off < n_i) : (off += 1) {
                const rows = [4]i32{
                    stencilRow(iy - 3, sh_i, d.dh),
                    stencilRow(iy - 1, sh_i, d.dh),
                    stencilRow(iy + 1, sh_i, d.dh),
                    stencilRow(iy + 3, sh_i, d.dh),
                };
                table_bytes.appendSlice(allocator, std.mem.asBytes(&rows)) catch return map_out.setError("EEDI3: out of memory.");
                iy += 2;
            }

            if (cfg.compact_pad) {
                while ((table_bytes.items.len & 15) != 0) table_bytes.append(allocator, 0) catch return map_out.setError("EEDI3: out of memory.");
                d.pad_rowidx_off[ci][fb] = table_bytes.items.len;
                off = 0;
                iy = @intCast(fb);
                while (off < n_i) : (off += 1) {
                    const rows = [4]i32{
                        stencilRow(iy - 3, sh_i, false) >> 1,
                        stencilRow(iy - 1, sh_i, false) >> 1,
                        stencilRow(iy + 1, sh_i, false) >> 1,
                        stencilRow(iy + 3, sh_i, false) >> 1,
                    };
                    table_bytes.appendSlice(allocator, std.mem.asBytes(&rows)) catch return map_out.setError("EEDI3: out of memory.");
                    iy += 2;
                }
            } else {
                d.pad_rowidx_off[ci][fb] = d.rowidx_off[ci][fb];
            }

            while ((table_bytes.items.len & 15) != 0) table_bytes.append(allocator, 0) catch return map_out.setError("EEDI3: out of memory.");
            d.dsty_off[ci][fb] = table_bytes.items.len;
            off = 0;
            iy = @intCast(fb);
            while (off < n_i) : (off += 1) {
                table_bytes.appendSlice(allocator, std.mem.asBytes(&iy)) catch return map_out.setError("EEDI3: out of memory.");
                iy += 2;
            }
        }
    }

    d.pool = vkutil.ExecPool.init(ctx, .compute) catch {
        return vkutil.setCreateError(map_out, "EEDI3: failed to create GPU execution pool");
    };
    d.tables_buf = vkutil.FilterBuffer.createStatic(ctx, &d.pool.?, table_bytes.items) catch {
        return vkutil.setCreateError(map_out, "EEDI3: failed to upload stencil lookup tables");
    };

    var dep_buf: [3]vs.FilterDependency = undefined;
    dep_buf[0] = .{
        .source = d.node,
        .requestPattern = if (d.field > 1) .General else .StrictSpatial,
    };
    var ndeps: usize = 1;
    if (d.sclip) |sc| {
        if (sc != d.node) {
            dep_buf[ndeps] = .{ .source = sc, .requestPattern = .StrictSpatial };
            ndeps += 1;
        }
    }
    // Gray-only `mclip` (8/16-bit int, f16, or f32). For subsampled chroma planes, `prep_bmask`
    // spatially OR-downsamples each `2^sw x 2^sh` luma block onto the chroma grid.
    if (d.mclip) |mc| {
        if (mc != d.node and mc != d.sclip) {
            dep_buf[ndeps] = .{
                .source = mc,
                .requestPattern = if (d.field > 1) .General else .StrictSpatial,
            };
            ndeps += 1;
        }
    }

    const data = allocator.create(Data) catch {
        return map_out.setError("EEDI3: out of memory.");
    };
    data.* = d;
    keep = true;

    zapi.createVideoFilterEx(
        out,
        if (horizontal) "EEDI3H" else "EEDI3",
        &data.vi,
        getFrame,
        free,
        .Parallel,
        .{ .gpu_output = true },
        dep_buf[0..ndeps],
        data,
    );
}
