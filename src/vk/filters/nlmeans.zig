//! Native Vulkan 1.4 `NLMeans` filter (Vulkan)
//! (KNLMeansCL spatio-temporal non-local means).
//!
//! - Registers `clip:vnode:gpu; ... rclip:vnode:gpu:opt;` -> `clip:vnode:gpu;`.
//! - Temporal windows read directly from VapourSynth's GPU-resident frame cache via `gpuExecReadsFrame`.
//! - Unprocessed planes (`channels="Y"` / `"UV"`) are aliased zero-copy via `newVideoFrame2`.
//! - Uses `nlmFused` (24 KiB / 48 KiB smem tiers) when the tile fits, falling back to the
//!   Q-batched 3-kernel path (`nlm_weight` + `nlm_acc` + `nlm_finish`) for large `a` or `vszip_NLMEANS_FUSED=0`.

const std = @import("std");
const math = std.math;
const vk = @import("vulkan");
const vapoursynth = @import("vapoursynth");
const vs = vapoursynth.vapoursynth4;
const ZAPI = vapoursynth.ZAPI;

const vkctx = @import("../vkctx.zig");
const vkutil = @import("../vkutil.zig");
const io = @import("gpu").io;
const sh = @import("shared").nlmeans;
const host_alloc = @import("host_alloc.zig");
const Variant = host_alloc.NlmVariant;

const allocator = std.heap.c_allocator;

const spv_split = @embedFile("spv_nlmeans_split");
const spv_fused_32x8_16k = @embedFile("spv_nlmeans_fused_32x8_16k");
const spv_fused_32x8_24k = @embedFile("spv_nlmeans_fused_32x8_24k");
const spv_fused_32x8_48k = @embedFile("spv_nlmeans_fused_32x8_48k");
const spv_fused_16x8_24k = @embedFile("spv_nlmeans_fused_16x8_24k");

const nlm_qb_small: u32 = 16;
const nlm_qb_large: u32 = 4;

const FusedChoice = enum {
    none,
    t32x8_16k,
    t32x8_24k,
    t32x8_48k,
    t16x8_24k,
};

const ScratchLayout = struct {
    total_bytes: u64 = 0,
    u1_off: u64 = 0,
    u1r_off: u64 = 0,
    u2_off: u64 = 0,
    u4a_off: u64 = 0,
    u5_off: u64 = 0,
};

const Data = struct {
    node: ?*vs.Node = null,
    ref_node: ?*vs.Node = null,
    vi: vs.VideoInfo = undefined,

    ctx: ?*vkctx.VkCtx = null,
    pool: ?vkutil.ExecPool = null,

    layout_split: vk.PipelineLayout = .null,
    layout_fused: vk.PipelineLayout = .null,
    pipe_pad_decode: vk.Pipeline = .null,
    pipe_weight: vk.Pipeline = .null,
    pipe_acc: vk.Pipeline = .null,
    pipe_finish: vk.Pipeline = .null,
    pipe_fused: vk.Pipeline = .null,

    tables_buf: ?vkutil.FilterBuffer = null,
    wq_off: u64 = 0,
    aq_off: u64 = 0,

    has_ref: bool = false,
    d: u8 = 1,
    a: u8 = 2,
    s: u8 = 4,
    h: f32 = 1.2,
    h2_inv_norm: f32 = 0,
    wref: f32 = 1.0,
    wmode: u8 = 0,

    ref: u8 = sh.ref_luma,
    chans: u8 = 1,
    plane0: u8 = 0,
    process: [3]bool = .{ false, false, false },
    all_processed: bool = false,

    fmt: io.SampleFormat = .f32,
    bytes: u32 = 4,

    w: u32 = 0,
    h_: u32 = 0,
    pad: u32 = 0,
    pstride: u32 = 0,
    ph: u32 = 0,
    u1_layer: u32 = 0,
    u1_plane: u32 = 0,

    qb: u32 = nlm_qb_small,
    fused: bool = false,
    /// 0 = f32 u1 scratch, 1 = push-const 1c direct (d<=1, !has_ref), 2 = SrcEntry BDA table direct.
    direct_mode: u8 = 0,
    fblk_x: u32 = 32,
    fblk_y: u32 = 8,
    fvrt: u32 = 4,

    variants: []Variant = &.{},
    scratch: ScratchLayout = .{},

    fn deinit(self: *Data, vsapi: *const vs.API) void {
        const drained = if (self.pool) |p| p.drainForTeardown() else true;
        if (drained) {
            if (self.tables_buf) |*b| b.deinit();
            if (self.ctx) |ctx| {
                ctx.destroyPipeline(self.pipe_pad_decode);
                ctx.destroyPipeline(self.pipe_weight);
                ctx.destroyPipeline(self.pipe_acc);
                ctx.destroyPipeline(self.pipe_finish);
                ctx.destroyPipeline(self.pipe_fused);
                ctx.destroyPipelineLayout(self.layout_split);
                ctx.destroyPipelineLayout(self.layout_fused);
                vkctx.release(ctx);
            }
            if (self.pool) |p| p.free();
        }
        if (self.variants.len > 0) host_alloc.freeNlmVariants(allocator, self.variants);
        if (self.node) |n| vsapi.freeNode.?(n);
        if (self.ref_node) |rn| vsapi.freeNode.?(rn);
    }
};

fn padDecodeEntry(fmt: io.SampleFormat) [:0]const u8 {
    return switch (fmt) {
        inline else => |f| "nlm_pad_decode_" ++ @tagName(f),
    };
}

fn dispatchFused(d: *const Data, ctx: *const vkctx.VkCtx, cmd: vk.CommandBuffer, push: sh.FusedPush) void {
    ctx.dev.cmdBindPipeline(cmd, .compute, d.pipe_fused);
    vkutil.pushConstants(ctx, cmd, d.layout_fused, push);
    ctx.dev.cmdDispatch(cmd, vkutil.ceilDiv(d.w, d.fblk_x), vkutil.ceilDiv(d.h_, d.fblk_y * d.fvrt), 1);
}

fn dispatchPadDecode(d: *const Data, ctx: *const vkctx.VkCtx, cmd: vk.CommandBuffer, dst_addr: u64, src_addr: u64, stride: u32, gx: u32, gy: u32) void {
    vkutil.pushConstants(ctx, cmd, d.layout_split, sh.SplitPush{
        .u1_addr = dst_addr,
        .out0_addr = src_addr,
        .w = d.w,
        .h = d.h_,
        .stride = stride,
        .pstride = d.pstride,
        .ph = d.ph,
        .pad = d.pad,
    });
    ctx.dev.cmdDispatch(cmd, gx, gy, 1);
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

    const dd: i32 = @intCast(d.d);
    const ni: i32 = @intCast(n);
    const nf: i32 = @intCast(d.vi.numFrames);
    const m: i32 = @min(dd, ni);
    const k_start: i32 = -m;
    const k_end: i32 = m;

    if (activation_reason == .Initial) {
        var prev_idx: c_int = -1;
        var k: i32 = k_start;
        while (k <= k_end) : (k += 1) {
            const idx: c_int = @intCast(@min(@max(ni + k, 0), nf - 1));
            if (idx == prev_idx) continue;
            prev_idx = idx;
            zapi.requestFrameFilter(idx, d.node);
            if (d.ref_node) |rn| zapi.requestFrameFilter(idx, rn);
        }
        return null;
    }
    if (activation_reason != .AllFramesReady) return null;

    const count: usize = @intCast(k_end - k_start + 1);
    var frames_buf: [33]*const vs.Frame = undefined;
    var rframes_buf: [33]*const vs.Frame = undefined;
    var unique_frames: [33]*const vs.Frame = undefined;
    var unique_rframes: [33]*const vs.Frame = undefined;
    var n_uniq: usize = 0;
    var n_runiq: usize = 0;
    defer {
        for (unique_frames[0..n_uniq]) |f| zapi.freeFrame(f);
        for (unique_rframes[0..n_runiq]) |f| zapi.freeFrame(f);
    }

    var prev_idx: c_int = -1;
    var fi: usize = 0;
    var k: i32 = k_start;
    while (k <= k_end) : ({
        k += 1;
        fi += 1;
    }) {
        const idx: c_int = @intCast(@min(@max(ni + k, 0), nf - 1));
        if (fi > 0 and idx == prev_idx) {
            frames_buf[fi] = frames_buf[fi - 1];
            if (d.ref_node != null) rframes_buf[fi] = rframes_buf[fi - 1];
            continue;
        }
        prev_idx = idx;
        const f = zapi.getFrameFilter(idx, d.node) orelse return null;
        frames_buf[fi] = f;
        unique_frames[n_uniq] = f;
        n_uniq += 1;
        if (d.ref_node) |rn| {
            const rf = zapi.getFrameFilter(idx, rn) orelse return null;
            rframes_buf[fi] = rf;
            unique_rframes[n_runiq] = rf;
            n_runiq += 1;
        }
    }

    const ctx = d.ctx.?;
    const center_frame = frames_buf[@as(usize, @intCast(-k_start))];
    const dst_f = vkutil.allocOutputFrame(
        ctx,
        vsapi.?,
        core,
        &d.vi,
        center_frame,
        d.process,
        d.all_processed,
    );
    var keep_dst = false;
    defer if (!keep_dst) zapi.freeFrame(dst_f);

    const C: usize = d.chans;
    const plane0: usize = d.plane0;
    const bps: usize = d.bytes;

    // Resolve BDA addresses & strides for output planes and all temporal window planes.
    var out_addr: [3]u64 = @splat(0);
    var out_stride: u32 = 0;
    for (0..C) |c| {
        const pi: c_int = @intCast(plane0 + c);
        const dp = vkutil.resolveGpuPlane(ctx, zapi, dst_f, pi, bps);
        if (c == 0) out_stride = dp.stride_elems;
        out_addr[c] = dp.addr;
    }

    var in_addr: [33 * 3]u64 = undefined;
    var in_stride: [33 * 3]u32 = undefined;
    var ref_addr: [33 * 3]u64 = undefined;
    var ref_stride: [33 * 3]u32 = undefined;
    for (0..count) |f_i| {
        for (0..C) |c| {
            const pi: c_int = @intCast(plane0 + c);
            const sp = vkutil.resolveGpuPlane(ctx, zapi, frames_buf[f_i], pi, bps);
            in_addr[f_i * C + c] = sp.addr;
            in_stride[f_i * C + c] = sp.stride_elems;

            if (d.has_ref) {
                const rp = vkutil.resolveGpuPlane(ctx, zapi, rframes_buf[f_i], pi, bps);
                ref_addr[f_i * C + c] = rp.addr;
                ref_stride[f_i * C + c] = rp.stride_elems;
            }
        }
    }

    var rec = d.pool.?.acquire() catch |err| {
        ctx.logCore(.Critical, "NLMeans: gpuExecAcquire failed: {}", .{err});
        vkutil.setFrameError(zapi, "NLMeans: failed to begin GPU execution");
        return null;
    };
    defer rec.abandon();

    for (unique_frames[0..n_uniq]) |f| rec.readsFrame(f);
    for (unique_rframes[0..n_runiq]) |f| rec.readsFrame(f);
    for (0..C) |c| rec.writesPlane(dst_f, @intCast(plane0 + c));

    const dev = ctx.dev;
    const v = &d.variants[@intCast(k_end)];
    const aq_addr: u64 = d.tables_buf.?.address + d.aq_off;

    if (d.direct_mode == 1) {
        // Direct GPU-plane push-constant path (d <= 1, chans == 1, !has_ref): zero FrameScratch,
        // zero nlm_pad_decode dispatches, and 2x-4x smaller L1/L2 cache footprint.
        const center: i32 = @intCast(d.d);
        var layer_addr: [3]u64 = @splat(in_addr[0]);
        var layer_stride: [3]u32 = @splat(in_stride[0]);
        for (0..count) |f_i| {
            const t_layer: usize = @intCast(center + k_start + @as(i32, @intCast(f_i)));
            layer_addr[t_layer] = in_addr[f_i];
            layer_stride[t_layer] = in_stride[f_i];
        }
        dispatchFused(d, ctx, rec.cmd, .{
            .u1w_addr = layer_addr[0],
            .u1_addr = layer_addr[1],
            .aq_addr = aq_addr,
            .out0_addr = out_addr[0],
            .out1_addr = layer_addr[2],
            .out2_addr = 0,
            .w = d.w,
            .h = d.h_,
            .out_stride = out_stride,
            .pstride = layer_stride[0],
            .ph = layer_stride[1],
            .pad = layer_stride[2],
            .u1_layer = 0,
            .u1_plane = 0,
            .q_base = v.q_base,
            .q_cnt = v.q_cnt,
            .fmt = @backingInt(d.fmt),
            .h2_inv_norm = d.h2_inv_norm,
            .wref = d.wref,
        });
    } else if (d.direct_mode == 2) {
        // Direct GPU-plane SrcEntry BDA table path (all d, all chans 1/2/3, and rclip):
        // uploads tiny SrcEntry table inline via cmdUpdateBuffer (<= 3.1 KiB) with zero nlm_pad_decode.
        const layers: usize = 2 * @as(usize, d.d) + 1;
        const per_clip_entries: usize = layers * C;
        const total_entries: usize = if (d.has_ref) 2 * per_clip_entries else per_clip_entries;
        var host_tbl: [2 * 33 * 3]sh.SrcEntry = undefined;
        // Initialize every slot to valid frame 0 so unused boundary layers (when n < d) are safe.
        for (0..layers) |t_l| {
            for (0..C) |c| {
                host_tbl[t_l * C + c] = .{ .addr = in_addr[c], .stride = in_stride[c] };
                if (d.has_ref) {
                    host_tbl[per_clip_entries + t_l * C + c] = .{ .addr = ref_addr[c], .stride = ref_stride[c] };
                }
            }
        }
        const center: i32 = @intCast(d.d);
        for (0..count) |f_i| {
            const t_layer: usize = @intCast(center + k_start + @as(i32, @intCast(f_i)));
            for (0..C) |c| {
                host_tbl[t_layer * C + c] = .{ .addr = in_addr[f_i * C + c], .stride = in_stride[f_i * C + c] };
                if (d.has_ref) {
                    host_tbl[per_clip_entries + t_layer * C + c] = .{ .addr = ref_addr[f_i * C + c], .stride = ref_stride[f_i * C + c] };
                }
            }
        }
        const tbl_bytes = std.mem.sliceAsBytes(host_tbl[0..total_entries]);
        const scratch = vkutil.FrameScratch.createDeviceLocal(ctx, d.scratch.total_bytes) catch {
            vkutil.setFrameError(zapi, "NLMeans: failed to allocate SrcEntry scratch buffer");
            return null;
        };
        rec.usesBuffer(scratch.handle);
        dev.cmdUpdateBuffer(rec.cmd, scratch.buffer, 0, tbl_bytes.len, tbl_bytes.ptr);
        vkutil.cmdTransferToComputeBarrier(ctx, rec.cmd);

        const src_tbl_addr: u64 = scratch.address;
        const ref_tbl_addr: u64 = if (d.has_ref)
            scratch.address + @as(u64, per_clip_entries) * @sizeOf(sh.SrcEntry)
        else
            src_tbl_addr;

        dispatchFused(d, ctx, rec.cmd, .{
            .u1w_addr = ref_tbl_addr,
            .u1_addr = src_tbl_addr,
            .aq_addr = aq_addr,
            .out0_addr = out_addr[0],
            .out1_addr = out_addr[1],
            .out2_addr = out_addr[2],
            .w = d.w,
            .h = d.h_,
            .out_stride = out_stride,
            .pstride = 0,
            .ph = 0,
            .pad = 0,
            .u1_layer = 0,
            .u1_plane = 0,
            .q_base = v.q_base,
            .q_cnt = v.q_cnt,
            .fmt = @backingInt(d.fmt),
            .h2_inv_norm = d.h2_inv_norm,
            .wref = d.wref,
        });
    } else {
        const scratch = vkutil.FrameScratch.createDeviceLocal(ctx, d.scratch.total_bytes) catch {
            vkutil.setFrameError(zapi, "NLMeans: failed to allocate scratch GPU buffer");
            return null;
        };
        rec.usesBuffer(scratch.handle);

        const u1_base: u64 = scratch.address + d.scratch.u1_off;
        const u1r_base: u64 = if (d.has_ref) scratch.address + d.scratch.u1r_off else u1_base;
        const layer_bytes: u64 = @as(u64, d.u1_layer) * 4;
        const plane_bytes: u64 = @as(u64, d.u1_plane) * 4;
        const gx_pad = vkutil.ceilDiv(d.pstride, 16);
        const gy_pad = vkutil.ceilDiv(d.ph, 8);

        // 1. Decode + zero-pad every needed temporal layer into f32 u1 (and u1r if has_ref) in parallel.
        dev.cmdBindPipeline(rec.cmd, .compute, d.pipe_pad_decode);
        const center: i32 = @intCast(d.d);
        for (0..count) |f_i| {
            const t_layer: usize = @intCast(center + k_start + @as(i32, @intCast(f_i)));
            for (0..C) |c| {
                const layer_off = @as(u64, c) * plane_bytes + @as(u64, t_layer) * layer_bytes;
                dispatchPadDecode(d, ctx, rec.cmd, u1_base + layer_off, in_addr[f_i * C + c], in_stride[f_i * C + c], gx_pad, gy_pad);
                if (d.has_ref) {
                    dispatchPadDecode(d, ctx, rec.cmd, u1r_base + layer_off, ref_addr[f_i * C + c], ref_stride[f_i * C + c], gx_pad, gy_pad);
                }
            }
        }
        vkutil.cmdComputeBarrier(ctx, rec.cmd);

        // 2. Run fused single-launch kernel or Q-batched split pipeline.
        const wq_addr: u64 = d.tables_buf.?.address + d.wq_off;

        if (d.fused) {
            dispatchFused(d, ctx, rec.cmd, .{
                .u1w_addr = u1r_base,
                .u1_addr = u1_base,
                .aq_addr = aq_addr,
                .out0_addr = out_addr[0],
                .out1_addr = out_addr[1],
                .out2_addr = out_addr[2],
                .w = d.w,
                .h = d.h_,
                .out_stride = out_stride,
                .pstride = d.pstride,
                .ph = d.ph,
                .pad = d.pad,
                .u1_layer = d.u1_layer,
                .u1_plane = d.u1_plane,
                .q_base = v.q_base,
                .q_cnt = v.q_cnt,
                .fmt = @backingInt(d.fmt),
                .h2_inv_norm = d.h2_inv_norm,
                .wref = d.wref,
            });
        } else {
            const u2_base: u64 = scratch.address + d.scratch.u2_off;
            const u4a_base: u64 = scratch.address + d.scratch.u4a_off;
            const u5_base: u64 = scratch.address + d.scratch.u5_off;
            const gx = vkutil.ceilDiv(d.w, sh.split_blk_x);
            const gy_pix = vkutil.ceilDiv(d.h_, sh.split_blk_y);
            const gy_w = vkutil.ceilDiv(d.h_, sh.split_vrt * sh.split_blk_y);
            const qb: usize = d.qb;
            var q0: usize = 0;
            var bi: usize = 0;
            while (q0 < v.q_cnt) : ({
                q0 += qb;
                bi += 1;
            }) {
                const nb: u32 = @intCast(@min(qb, @as(usize, v.q_cnt) - q0));
                const p0: u32 = v.w_boff[bi];
                const p1: u32 = v.w_boff[bi + 1];

                if (bi > 0) vkutil.cmdComputeBarrier(ctx, rec.cmd);
                dev.cmdBindPipeline(rec.cmd, .compute, d.pipe_weight);
                const wpush = sh.SplitPush{
                    .u1_addr = u1r_base,
                    .u4a_addr = u4a_base,
                    .q_addr = wq_addr,
                    .w = d.w,
                    .h = d.h_,
                    .stride = d.w,
                    .pstride = d.pstride,
                    .ph = d.ph,
                    .pad = d.pad,
                    .u1_layer = d.u1_layer,
                    .u1_plane = d.u1_plane,
                    .p0 = v.w_base + p0,
                    .h2_inv_norm = d.h2_inv_norm,
                };
                vkutil.pushConstants(ctx, rec.cmd, d.layout_split, wpush);
                dev.cmdDispatch(rec.cmd, gx, gy_w, p1 - p0);

                vkutil.cmdComputeBarrier(ctx, rec.cmd);
                dev.cmdBindPipeline(rec.cmd, .compute, d.pipe_acc);
                const apush = sh.SplitPush{
                    .u1_addr = u1_base,
                    .u2_addr = u2_base,
                    .u4a_addr = u4a_base,
                    .u5_addr = u5_base,
                    .q_addr = aq_addr,
                    .w = d.w,
                    .h = d.h_,
                    .stride = d.w,
                    .pstride = d.pstride,
                    .ph = d.ph,
                    .pad = d.pad,
                    .u1_layer = d.u1_layer,
                    .u1_plane = d.u1_plane,
                    .p0 = v.q_base + @as(u32, @intCast(q0)),
                    .p1 = nb,
                    .p2 = if (q0 == 0) 1 else 0,
                };
                vkutil.pushConstants(ctx, rec.cmd, d.layout_split, apush);
                dev.cmdDispatch(rec.cmd, gx, gy_pix, 1);
            }

            vkutil.cmdComputeBarrier(ctx, rec.cmd);
            dev.cmdBindPipeline(rec.cmd, .compute, d.pipe_finish);
            const fpush = sh.SplitPush{
                .u1_addr = u1_base,
                .u2_addr = u2_base,
                .u5_addr = u5_base,
                .out0_addr = out_addr[0],
                .out1_addr = out_addr[1],
                .out2_addr = out_addr[2],
                .w = d.w,
                .h = d.h_,
                .stride = d.w,
                .out_stride = out_stride,
                .pstride = d.pstride,
                .ph = d.ph,
                .pad = d.pad,
                .u1_layer = d.u1_layer,
                .u1_plane = d.u1_plane,
                .p0 = @backingInt(d.fmt),
                .wref = d.wref,
            };
            vkutil.pushConstants(ctx, rec.cmd, d.layout_split, fpush);
            dev.cmdDispatch(rec.cmd, gx, gy_pix, 1);
        }
    }

    _ = rec.submit() catch |err| {
        ctx.logCore(.Critical, "NLMeans: gpuExecSubmit failed: {}", .{err});
        vkutil.setFrameError(zapi, "NLMeans: GPU submission failed");
        return null;
    };

    keep_dst = true;
    return dst_f;
}

fn free(instance_data: ?*anyopaque, _: ?*vs.Core, vsapi: ?*const vs.API) callconv(.c) void {
    const d: *Data = @ptrCast(@alignCast(instance_data));
    d.deinit(vsapi.?);
    allocator.destroy(d);
}

pub fn create(
    in: ?*const vs.Map,
    out: ?*vs.Map,
    _: ?*anyopaque,
    core: ?*vs.Core,
    vsapi: ?*const vs.API,
) callconv(.c) void {
    const zapi = ZAPI.init(vsapi, core, null);
    const map_in = zapi.initZMap(in);
    const map_out = zapi.initZMap(out);

    var d: Data = .{};
    var keep = false;
    defer if (!keep) d.deinit(zapi.vsapi);

    d.node, const vi_in = map_in.getNodeVi("clip").?;
    d.vi = vi_in.*;

    const fmt = vkutil.sampleFormatFromVs(d.vi.format) orelse {
        return map_out.setError("NLMeans: input bitdepth must be 8/16 (integer), 16 (half) or 32 (float).");
    };
    if (!d.vi.isConstant()) {
        return map_out.setError("NLMeans: clip must have constant dimensions.");
    }
    if (d.vi.width > 8192 or d.vi.height > 8192) {
        return map_out.setError("NLMeans: 8192x8192 is the highest supported resolution.");
    }
    d.fmt = fmt;
    d.bytes = fmt.bytesPerSample();

    const dd = map_in.get(i32, "d") orelse 1;
    const a = map_in.get(i32, "a") orelse 2;
    const ss = map_in.get(i32, "s") orelse 4;
    d.h = map_in.get(f32, "h") orelse 1.2;
    const wmode = map_in.get(i32, "wmode") orelse 0;
    d.wref = map_in.get(f32, "wref") orelse 1.0;
    const chstr = map_in.get([]const u8, "channels") orelse "auto";

    if (dd < 0 or dd > 16) return map_out.setError("NLMeans: d must be 0..16.");
    if (map_in.getNodeVi("rclip")) |rv| {
        if (rv[0] == d.node) {
            zapi.freeNode(rv[0]);
        } else {
            d.ref_node = rv[0];
            d.has_ref = true;
            const rvi = rv[1];
            if (!rvi.isSame(&d.vi) or rvi.numFrames != d.vi.numFrames) {
                return map_out.setError("NLMeans: 'rclip' must match the source clip's format, dimensions and frame count.");
            }
        }
    }
    if (a < 1 or a > 64) return map_out.setError("NLMeans: a must be 1..64.");
    if (ss < 0 or ss > 8) return map_out.setError("NLMeans: s must be 0..8.");
    if (!math.isFinite(d.h) or d.h <= 0) return map_out.setError("NLMeans: h must be > 0.");
    if (wmode < 0 or wmode > 3) return map_out.setError("NLMeans: wmode must be 0..3.");
    if (!math.isFinite(d.wref) or d.wref < 0) return map_out.setError("NLMeans: wref must be >= 0.");

    const s_size: f32 = @floatFromInt((2 * ss + 1) * (2 * ss + 1));
    const base_h2: f32 = (255.0 * 255.0) / (3.0 * d.h * d.h * s_size);
    d.h2_inv_norm = if (wmode == 0) base_h2 * @as(f32, @floatCast(math.log2e)) else base_h2;
    if (!math.isFinite(d.h2_inv_norm)) {
        return map_out.setError("NLMeans: h too small (the weight normalization overflows to inf).");
    }
    if (d.wref * 0x1p-23 == 0) {
        return map_out.setError("NLMeans: wref must be > 0 (wref=0 gives NaN where every patch weight underflows).");
    }
    if (d.wref > 1.0e6) {
        return map_out.setError("NLMeans: wref too large (must be <= 1e6).");
    }

    const eq = std.ascii.eqlIgnoreCase;
    switch (d.vi.format.colorFamily) {
        .Gray => {
            if (!(eq(chstr, "Y") or eq(chstr, "auto"))) {
                return map_out.setError("NLMeans: 'channels' must be 'Y' with Gray.");
            }
            d.ref = sh.ref_luma;
            d.chans = 1;
            d.plane0 = 0;
        },
        .YUV => {
            if (eq(chstr, "YUV")) {
                if (d.vi.format.subSamplingW != 0 or d.vi.format.subSamplingH != 0) {
                    return map_out.setError("NLMeans: 'channels'='YUV' requires 4:4:4 (the joint patch distance needs one pixel lattice; run 'Y' and 'UV' passes for subsampled formats).");
                }
                d.ref = sh.ref_yuv;
                d.chans = 3;
                d.plane0 = 0;
            } else if (eq(chstr, "Y") or eq(chstr, "auto")) {
                d.ref = sh.ref_luma;
                d.chans = 1;
                d.plane0 = 0;
            } else if (eq(chstr, "UV")) {
                d.ref = sh.ref_chroma;
                d.chans = 2;
                d.plane0 = 1;
            } else {
                return map_out.setError("NLMeans: 'channels' must be 'YUV', 'Y' or 'UV' with YUV.");
            }
        },
        .RGB => {
            if (!(eq(chstr, "RGB") or eq(chstr, "auto"))) {
                return map_out.setError("NLMeans: 'channels' must be 'RGB' with RGB.");
            }
            d.ref = sh.ref_rgb;
            d.chans = 3;
            d.plane0 = 0;
        },
        else => return map_out.setError("NLMeans: unsupported color family."),
    }

    const sw: u5 = @intCast(d.vi.format.subSamplingW);
    const sh_s: u5 = @intCast(d.vi.format.subSamplingH);
    if (d.ref == sh.ref_chroma) {
        d.w = @as(u32, @intCast(d.vi.width)) >> sw;
        d.h_ = @as(u32, @intCast(d.vi.height)) >> sh_s;
    } else {
        d.w = @intCast(d.vi.width);
        d.h_ = @intCast(d.vi.height);
    }
    if (2 * a + 1 > @as(i32, @intCast(d.w)) or 2 * a + 1 > @as(i32, @intCast(d.h_))) {
        return map_out.setError("NLMeans: research window (2*a+1) larger than the frame.");
    }

    const num_planes: usize = @intCast(d.vi.format.numPlanes);
    for (0..d.chans) |c| d.process[d.plane0 + c] = true;
    d.all_processed = d.chans == num_planes;

    d.d = @intCast(dd);
    d.a = @intCast(a);
    d.s = @intCast(ss);
    d.wmode = @intCast(wmode);
    d.pad = @intCast(a);
    d.pstride = std.mem.alignForward(u32, d.w + 2 * d.pad, 8);
    d.ph = d.h_ + 2 * d.pad;
    d.qb = if (@as(u64, d.w) * @as(u64, d.h_) <= 1920 * 1152) nlm_qb_small else nlm_qb_large;

    const layers: u64 = 2 * @as(u64, d.d) + 1;

    // Acquire Vulkan context first so fused tier selection checks actual device limits.
    const ctx = vkctx.acquire(core.?, vsapi.?) catch |err| {
        vkutil.logCore(vsapi.?, core.?, .Critical, "NLMeans: Vulkan init failed: {}", .{err});
        return vkutil.setCreateError(map_out, "NLMeans: failed to initialize Vulkan context");
    };
    d.ctx = ctx;

    const want_fused = d.a <= 8;
    var fused_choice: FusedChoice = .none;
    var spec_data: sh.SpecData = .{
        .nlm_s = d.s,
        .nlm_d = d.d,
        .nlm_ref = d.ref,
        .nlm_chans = d.chans,
        .wmode = d.wmode,
        .fa = d.a,
    };

    if (want_fused) {
        const cands = [_]struct { choice: FusedChoice, tier: sh.FusedTier }{
            .{ .choice = .t32x8_16k, .tier = sh.tier_32x8_16k },
            .{ .choice = .t32x8_24k, .tier = sh.tier_32x8_24k },
            .{ .choice = .t32x8_48k, .tier = sh.tier_32x8_48k },
            .{ .choice = .t16x8_24k, .tier = sh.tier_16x8_24k },
        };
        for (cands) |cand| {
            const fth: u32 = cand.tier.vrt * cand.tier.blk_y;
            const fnt: u32 = cand.tier.blk_x * cand.tier.blk_y;
            if (fnt > ctx.caps.max_wg_invocations) continue;
            if (@as(u64, cand.tier.smem_floats) * 4 > ctx.caps.max_shared_mem) continue;
            const frw: u32 = cand.tier.blk_x + d.a;
            const frh: u32 = fth + d.a;
            const fdw: u32 = (frw + 2 * @as(u32, d.s)) | 1;
            const fdh: u32 = frh + 2 * @as(u32, d.s);
            const fhsw: u32 = frw | 1;
            const dist_sz: u32 = fdh * fdw;
            const hsum_sz: u32 = fdh * fhsw;
            // `wr` aliases `smem[0..]` (over dead `dist`) and temporal passes keep weights in registers.
            const need_floats: u32 = dist_sz + hsum_sz;
            if (need_floats <= cand.tier.smem_floats) {
                fused_choice = cand.choice;
                d.fused = true;
                d.fblk_x = cand.tier.blk_x;
                d.fblk_y = cand.tier.blk_y;
                d.fvrt = cand.tier.vrt;
                spec_data.fdw = fdw;
                spec_data.fhsw = fhsw;
                spec_data.frw = frw;
                spec_data.off_hsum = dist_sz;
                break;
            }
        }
    }

    if (d.fused) {
        const peak_sq: f32 = switch (d.fmt) {
            .u8 => 255.0 * 255.0,
            .u16 => 65535.0 * 65535.0,
            .f16, .f32 => 1.0,
        };
        // Fold constant reference scale factor (3.0 for Luma, 1.5 for Chroma UV) out of per-pixel distance.
        const ref_scale: f32 = if (d.ref == sh.ref_luma) 3.0 else if (d.ref == sh.ref_chroma) 1.5 else 1.0;
        const scaled_h2: f32 = (d.h2_inv_norm * ref_scale) / peak_sq;
        if (math.isFinite(scaled_h2) and scaled_h2 >= 1e-30) {
            d.direct_mode = if (!d.has_ref and d.chans == 1 and d.d <= 1) 1 else 2;
            d.h2_inv_norm = scaled_h2;
        }
    }
    spec_data.direct_mode = d.direct_mode;
    spec_data.src_fmt = @backingInt(d.fmt);

    // Build per-frame scratch layout (SrcEntry table for direct_mode==2, or u1/u1r/u2/u4a/u5 for fallback/split).
    if (d.direct_mode == 2) {
        const per_clip_entries: u64 = layers * @as(u64, d.chans);
        const total_entries: u64 = if (d.has_ref) 2 * per_clip_entries else per_clip_entries;
        d.scratch.total_bytes = @max(vkutil.alignUpChecked(total_entries * @sizeOf(sh.SrcEntry), 256) catch 256, 256);
    } else if (d.direct_mode == 0) {
        const u1_layer64 = std.math.mul(u64, d.pstride, d.ph) catch return map_out.setError("NLMeans: frame too large.");
        const u1_plane64 = std.math.mul(u64, u1_layer64, layers) catch return map_out.setError("NLMeans: frame too large.");
        const u1_total_elems = std.math.mul(u64, u1_plane64, d.chans) catch return map_out.setError("NLMeans: frame too large.");
        const u1_bytes = std.math.mul(u64, u1_total_elems, 4) catch return map_out.setError("NLMeans: frame too large.");
        if (u1_bytes >= (@as(u64, 1) << 32)) {
            return map_out.setError("NLMeans: temporal window buffer exceeds 4 GiB limit.");
        }
        d.u1_layer = @intCast(u1_layer64);
        d.u1_plane = @intCast(u1_plane64);

        var arena: vkutil.ScratchArena = .{};
        d.scratch.u1_off = arena.alloc(u1_bytes) catch return map_out.setError("NLMeans: frame too large.");
        if (d.has_ref) {
            d.scratch.u1r_off = arena.alloc(u1_bytes) catch return map_out.setError("NLMeans: frame too large.");
        }
        if (!d.fused) {
            const npix: u64 = @as(u64, d.w) * @as(u64, d.h_);
            const slots: u64 = if (d.d == 0) d.qb else 2 * @as(u64, d.qb);
            const u2_bytes = std.math.mul(u64, npix, (@as(u64, d.chans) + 1) * 4) catch return map_out.setError("NLMeans: frame too large.");
            const u4a_bytes = std.math.mul(u64, npix, slots * 4) catch return map_out.setError("NLMeans: frame too large.");
            const u5_bytes = std.math.mul(u64, npix, 4) catch return map_out.setError("NLMeans: frame too large.");
            d.scratch.u2_off = arena.alloc(u2_bytes) catch return map_out.setError("NLMeans: frame too large.");
            d.scratch.u4a_off = arena.alloc(u4a_bytes) catch return map_out.setError("NLMeans: frame too large.");
            d.scratch.u5_off = arena.alloc(u5_bytes) catch return map_out.setError("NLMeans: frame too large.");
        }
        d.scratch.total_bytes = arena.totalBytes();
    }

    // Build wq / aq sweep tables across variants m = 0..d and upload into one FilterBuffer.
    const sweep = host_alloc.buildNlmSweepTables(allocator, dd, a, ss, d.qb) catch
        return map_out.setError("NLMeans: out of memory.");
    var wq_list = sweep.wq;
    defer wq_list.deinit(allocator);
    var aq_list = sweep.aq;
    defer aq_list.deinit(allocator);
    d.variants = sweep.variants;

    var table_bytes: std.ArrayList(u8) = .empty;
    defer table_bytes.deinit(allocator);
    d.wq_off = 0;
    table_bytes.appendSlice(allocator, std.mem.sliceAsBytes(wq_list.items)) catch return map_out.setError("NLMeans: out of memory.");
    while ((table_bytes.items.len & 15) != 0) table_bytes.append(allocator, 0) catch return map_out.setError("NLMeans: out of memory.");
    d.aq_off = table_bytes.items.len;
    table_bytes.appendSlice(allocator, std.mem.sliceAsBytes(aq_list.items)) catch return map_out.setError("NLMeans: out of memory.");

    d.pool = vkutil.ExecPool.init(ctx, .compute) catch {
        return vkutil.setCreateError(map_out, "NLMeans: failed to create GPU execution pool");
    };
    d.tables_buf = vkutil.FilterBuffer.createStatic(ctx, &d.pool.?, table_bytes.items) catch {
        return vkutil.setCreateError(map_out, "NLMeans: failed to upload offset tables");
    };

    // Create pipelines.
    if (d.direct_mode == 0) {
        d.layout_split = ctx.createPushOnlyLayout(@sizeOf(sh.SplitPush)) catch {
            return map_out.setError("NLMeans: failed to create split pipeline layout.");
        };
        d.pipe_pad_decode = ctx.createComputePipeline(.{
            .spv = spv_split,
            .entry = padDecodeEntry(d.fmt),
            .layout = d.layout_split,
            .debug_label = "nlm_pad_decode",
        }) catch {
            return map_out.setError("NLMeans: failed to create pad_decode pipeline.");
        };
    }

    const spec_info = vkutil.specInfo(sh.SpecData, &spec_data);

    if (d.fused) {
        const spv_f: []const u8 = switch (fused_choice) {
            .t32x8_16k => spv_fused_32x8_16k,
            .t32x8_24k => spv_fused_32x8_24k,
            .t32x8_48k => spv_fused_32x8_48k,
            .t16x8_24k => spv_fused_16x8_24k,
            .none => unreachable,
        };
        d.layout_fused = ctx.createPushOnlyLayout(@sizeOf(sh.FusedPush)) catch {
            return map_out.setError("NLMeans: failed to create fused pipeline layout.");
        };
        d.pipe_fused = ctx.createComputePipeline(.{
            .spv = spv_f,
            .entry = "nlm_fused",
            .layout = d.layout_fused,
            .spec_info = &spec_info,
            .debug_label = "nlm_fused",
        }) catch {
            return map_out.setError("NLMeans: failed to create fused pipeline.");
        };
    } else {
        d.pipe_weight = ctx.createComputePipeline(.{
            .spv = spv_split,
            .entry = "nlm_weight",
            .layout = d.layout_split,
            .spec_info = &spec_info,
            .debug_label = "nlm_weight",
        }) catch {
            return map_out.setError("NLMeans: failed to create weight pipeline.");
        };
        d.pipe_acc = ctx.createComputePipeline(.{
            .spv = spv_split,
            .entry = "nlm_acc",
            .layout = d.layout_split,
            .spec_info = &spec_info,
            .debug_label = "nlm_acc",
        }) catch {
            return map_out.setError("NLMeans: failed to create acc pipeline.");
        };
        d.pipe_finish = ctx.createComputePipeline(.{
            .spv = spv_split,
            .entry = "nlm_finish",
            .layout = d.layout_split,
            .spec_info = &spec_info,
            .debug_label = "nlm_finish",
        }) catch {
            return map_out.setError("NLMeans: failed to create finish pipeline.");
        };
    }

    const rp: vs.RequestPattern = if (d.d > 0) .General else .StrictSpatial;
    var dep = [_]vs.FilterDependency{
        .{ .source = d.node, .requestPattern = rp },
        .{ .source = d.ref_node, .requestPattern = rp },
    };
    const deps = if (d.has_ref) dep[0..2] else dep[0..1];

    const data = allocator.create(Data) catch {
        return map_out.setError("NLMeans: out of memory.");
    };
    data.* = d;
    keep = true;

    zapi.createVideoFilterEx(
        out,
        "NLMeans",
        &data.vi,
        getFrame,
        free,
        .Parallel,
        .{ .gpu_output = true },
        deps,
        data,
    );
}
