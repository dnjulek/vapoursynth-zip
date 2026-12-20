//! Native Vulkan 1.4 NNEDI3 filter (Vulkan).
//!
//! - Supports 8..16-bit integer, 16-bit half, and 32-bit float (Gray/YUV/RGB).
//! - Unprocessed planes (`dh=False`) are aliased zero-copy via `newVideoFrame2`.
//! - All processed planes execute in a single Vulkan command buffer:
//!   inline `cmdUpdateBuffer` (`{0,1,1,0}` × 3 planes) overlapped with `pad` (parallel across planes) ->
//!   barrier -> `prescreen` (2D shared tile + subgroup compaction + indirect count) -> barrier ->
//!   `predict` (indirect dispatch when `pscrn > 0`, 2D zero-div dispatch when `pscrn == 0`; per-`fs` smem tiers).

const std = @import("std");
const vk = @import("vulkan");
const vapoursynth = @import("vapoursynth");
const vs = vapoursynth.vapoursynth4;
const vsh = vapoursynth.vshelper;
const ZAPI = vapoursynth.ZAPI;

const vkctx = @import("../vkctx.zig");
const vkutil = @import("../vkutil.zig");
const dispatch = @import("shared").dispatch;
const sh = @import("shared").nnedi3;
const host_alloc = @import("host_alloc.zig");
const Model = host_alloc.Nnedi3Model;

const allocator = std.heap.c_allocator;
const spv_pad_ps = @embedFile("spv_nnedi3_pad_ps");
const spv_predict_s = @embedFile("spv_nnedi3_predict_s");
const spv_predict_m = @embedFile("spv_nnedi3_predict_m");
const spv_predict_l = @embedFile("spv_nnedi3_predict_l");

const NNEDI3_XDIM = [7]u32{ 8, 16, 32, 48, 8, 16, 32 };
const NNEDI3_YDIM = [7]u32{ 6, 6, 6, 6, 4, 4, 4 };
const NNEDI3_NNS = [5]u32{ 16, 32, 64, 128, 256 };

const PrescreenerOld = struct {
    kernel_l0: [4][48]f32,
    bias_l0: [4]f32,
    kernel_l1: [4][4]f32,
    bias_l1: [4]f32,
    kernel_l2: [4][8]f32,
    bias_l2: [4]f32,
};

const PrescreenerNew = struct {
    kernel_l0: [4][64]f32,
    bias_l0: [4]f32,
    kernel_l1: [4][4]f32,
    bias_l1: [4]f32,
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

fn subtractMeanModel(m: *Model) !void {
    const fs: usize = m.xdim * m.ydim;
    const nns: usize = m.nns;

    const softmax_means = try allocator.alloc(f64, nns);
    defer allocator.free(softmax_means);
    const elliott_means = try allocator.alloc(f64, nns);
    defer allocator.free(elliott_means);
    const mean_filter = try allocator.alloc(f64, fs);
    defer allocator.free(mean_filter);

    const one_pass = struct {
        fn run(softmax: []f32, ell: []f32, softmax_bias: []f32, fs_: usize, nns_: usize, sm_means: []f64, el_means: []f64, mf: []f64) void {
            @memset(mf, 0.0);
            for (0..nns_) |nn| {
                sm_means[nn] = vecMean(softmax[nn * fs_ ..][0..fs_]);
                el_means[nn] = vecMean(ell[nn * fs_ ..][0..fs_]);
                for (0..fs_) |k| mf[k] += softmax[nn * fs_ + k] - sm_means[nn];
            }
            for (0..fs_) |k| mf[k] /= @as(f64, @floatFromInt(nns_));
            const mean_bias = vecMean(softmax_bias);
            for (0..nns_) |nn| {
                for (0..fs_) |k| {
                    softmax[nn * fs_ + k] -= @floatCast(sm_means[nn] + mf[k]);
                    ell[nn * fs_ + k] -= @floatCast(el_means[nn]);
                }
                softmax_bias[nn] -= @floatCast(mean_bias);
            }
        }
    }.run;

    one_pass(m.softmax_q1, m.elliott_q1, m.softmax_bias_q1, fs, nns, softmax_means, elliott_means, mean_filter);
    if (m.softmax_q2.len > 0) {
        one_pass(m.softmax_q2, m.elliott_q2, m.softmax_bias_q2, fs, nns, softmax_means, elliott_means, mean_filter);
    }
}

fn readWeights(weights_bin: []const u8, nsize: usize, nns_sel: usize, etype: usize, qual: usize, ps_old: *PrescreenerOld, ps_new: *[3]PrescreenerNew, model: *Model) !void {
    const n_floats = weights_bin.len / 4;
    var ptr: usize = 0;
    const read = struct {
        fn go(wb: []const u8, p: *usize, dst: []f32) void {
            for (dst) |*out| {
                const off = p.* * 4;
                out.* = @bitCast(std.mem.readInt(u32, wb[off..][0..4], .little));
                p.* += 1;
            }
        }
    }.go;

    for (0..4) |n| read(weights_bin, &ptr, &ps_old.kernel_l0[n]);
    read(weights_bin, &ptr, &ps_old.bias_l0);
    for (0..4) |n| read(weights_bin, &ptr, &ps_old.kernel_l1[n]);
    read(weights_bin, &ptr, &ps_old.bias_l1);
    for (0..4) |n| read(weights_bin, &ptr, &ps_old.kernel_l2[n]);
    read(weights_bin, &ptr, &ps_old.bias_l2);

    for (0..3) |i| {
        var l0s: [4 * 64]f32 = undefined;
        var l1s: [4 * 4]f32 = undefined;
        read(weights_bin, &ptr, &l0s);
        read(weights_bin, &ptr, &ps_new[i].bias_l0);
        read(weights_bin, &ptr, &l1s);
        read(weights_bin, &ptr, &ps_new[i].bias_l1);
        for (0..4) |n| {
            for (0..64) |k| ps_new[i].kernel_l0[n][k] = l0s[(k / 8) * 32 + n * 8 + k % 8];
            for (0..4) |k| ps_new[i].kernel_l1[n][k] = l1s[k * 4 + n];
        }
    }

    for (0..2) |m_| {
        for (0..5) |i| {
            for (0..7) |j| {
                const nns: usize = NNEDI3_NNS[i];
                const fs: usize = NNEDI3_XDIM[j] * NNEDI3_YDIM[j];
                if (m_ == etype and i == nns_sel and j == nsize) {
                    var loaded = try Model.init(allocator, NNEDI3_XDIM[j], NNEDI3_YDIM[j], @intCast(nns), qual);
                    errdefer loaded.deinit(allocator);
                    read(weights_bin, &ptr, loaded.softmax_q1);
                    read(weights_bin, &ptr, loaded.elliott_q1);
                    read(weights_bin, &ptr, loaded.softmax_bias_q1);
                    read(weights_bin, &ptr, loaded.elliott_bias_q1);
                    if (qual >= 2) {
                        read(weights_bin, &ptr, loaded.softmax_q2);
                        read(weights_bin, &ptr, loaded.elliott_q2);
                        read(weights_bin, &ptr, loaded.softmax_bias_q2);
                        read(weights_bin, &ptr, loaded.elliott_bias_q2);
                    } else {
                        ptr += 2 * nns * fs + 2 * nns;
                    }
                    model.* = loaded;
                } else {
                    ptr += 4 * nns * fs + 4 * nns;
                }
            }
        }
    }
    std.debug.assert(ptr == n_floats);
}

const Geom = struct {
    process: bool = false,
    w: i32 = 0,
    h: i32 = 0,
    rows: i32 = 0,
    pad_stride: i32 = 0,
    pad_h: i32 = 0,
    pad_off: u64 = 0,
    list_off: u64 = 0,
    ind_off: u64 = 0,
    cnt_off: u64 = 0,
    ind_rows: u32 = 1,
    ps_div_px: u32 = 1,
};

const Data = struct {
    node: ?*vs.Node = null,
    vi_in: vs.VideoInfo = undefined,
    vi_out: vs.VideoInfo = undefined,
    ctx: ?*vkctx.VkCtx = null,
    pool: ?vkutil.ExecPool = null,

    fmt: sh.SampleFormat = .f32,
    field: i32 = 0,
    dh: bool = false,
    pscrn: i32 = 2,
    peak_f: f32 = 0,
    process: [3]bool = @splat(false),
    all_processed: bool = false,
    geom: [3]Geom = .{ .{}, .{}, .{} },
    scratch_bytes: u64 = 0,
    ctrl_off: u64 = 0,
    pred_wg_px: u32 = 0,

    layout_pad_ps: vk.PipelineLayout = .null,
    layout_predict: vk.PipelineLayout = .null,
    pipe_pad: vk.Pipeline = .null,
    pipe_prescreen: vk.Pipeline = .null,
    pipe_predict: vk.Pipeline = .null,

    buf_psw: ?vkutil.FilterBuffer = null,
    buf_pdw: ?vkutil.FilterBuffer = null,
    buf_pdb: ?vkutil.FilterBuffer = null,

    fn deinit(self: *Data, vsapi: *const vs.API) void {
        const drained = if (self.pool) |p| p.drainForTeardown() else true;
        if (drained) {
            if (self.ctx) |ctx| {
                ctx.destroyPipeline(self.pipe_predict);
                ctx.destroyPipeline(self.pipe_prescreen);
                ctx.destroyPipeline(self.pipe_pad);
                ctx.destroyPipelineLayout(self.layout_predict);
                ctx.destroyPipelineLayout(self.layout_pad_ps);
                if (self.buf_pdb) |*b| b.deinit();
                if (self.buf_pdw) |*b| b.deinit();
                if (self.buf_psw) |*b| b.deinit();
                vkctx.release(ctx);
            }
            if (self.pool) |p| p.free();
        }
        if (self.node) |n| vsapi.freeNode.?(n);
    }
};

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

    const sn: c_int = if (d.field > 1) @divTrunc(n, 2) else n;

    if (activation_reason == .Initial) {
        zapi.requestFrameFilter(sn, d.node);
        return null;
    }
    if (activation_reason != .AllFramesReady) return null;

    const src = zapi.getFrameFilter(sn, d.node) orelse return null;
    defer zapi.freeFrame(src);

    const ctx = d.ctx.?;
    const dst_f = vkutil.allocOutputFrame(ctx, vsapi.?, core, &d.vi_out, src, d.process, d.dh or d.all_processed);
    var keep_dst = false;
    defer if (!keep_dst) zapi.freeFrame(dst_f);

    const props = zapi.initZMap(zapi.getFramePropertiesRO(src));
    const default_parity: i32 = if (d.field == 0 or d.field == 2) 1 else 0;
    var parity: i32 = undefined;
    if (d.dh) {
        parity = if (props.getReservedProp(.Field)) |f| @intFromBool(f != 0) else default_parity;
    } else if (d.field > 1) {
        parity = switch (props.getReservedProp(.FieldBased) orelse .PROGRESSIVE) {
            .BOTTOM => 1,
            .TOP => 0,
            .PROGRESSIVE => default_parity,
        };
        if (@mod(n, 2) == 1) parity = 1 - parity;
    } else {
        parity = if (d.field == 0) 1 else 0;
    }
    parity = if (parity != 0) 1 else 0;
    const fp: i32 = 1 - parity;

    const num_planes: usize = @intCast(d.vi_in.format.numPlanes);
    const bps: usize = d.fmt.bytesPerSample();
    var in_addr: [3]u64 = @splat(0);
    var out_addr: [3]u64 = @splat(0);
    var in_sb: [3]usize = @splat(0);
    var out_sb: [3]usize = @splat(0);

    for (0..num_planes) |p| {
        const gm = d.geom[p];
        if (!gm.process) continue;
        const pi: c_int = @intCast(p);
        const sp = vkutil.resolveGpuPlane(ctx, zapi, src, pi, bps);
        const dp = vkutil.resolveGpuPlane(ctx, zapi, dst_f, pi, bps);
        in_addr[p] = sp.addr;
        out_addr[p] = dp.addr;
        in_sb[p] = sp.stride_bytes;
        out_sb[p] = dp.stride_bytes;
    }

    var rec = d.pool.?.acquire() catch |err| {
        ctx.logCore(.Critical, "NNEDI3: gpuExecAcquire failed: {}", .{err});
        vkutil.setFrameError(zapi, "NNEDI3: failed to begin GPU execution");
        return null;
    };
    defer rec.abandon();

    rec.readsFrame(src);
    for (0..num_planes) |p| {
        if (d.geom[p].process) rec.writesPlane(dst_f, @intCast(p));
    }

    const scratch = vkutil.FrameScratch.createDeviceLocal(ctx, d.scratch_bytes) catch {
        vkutil.setFrameError(zapi, "NNEDI3: failed to allocate scratch GPU buffer");
        return null;
    };
    rec.usesBuffer(scratch.handle);

    const dev = ctx.dev;

    // 1. Initialize {indirect_x=0, y=ind_rows, z=1, pred_count=0} for all 3 planes in one inline update
    // (overlaps with `pad`, which doesn't touch the control block; synced together before `prescreen`).
    if (d.pscrn > 0) {
        const init_ctrl = [12]u32{
            0, d.geom[0].ind_rows, 1, 0,
            0, d.geom[1].ind_rows, 1, 0,
            0, d.geom[2].ind_rows, 1, 0,
        };
        dev.cmdUpdateBuffer(rec.cmd, scratch.buffer, d.ctrl_off, @sizeOf(@TypeOf(init_ctrl)), @ptrCast(&init_ctrl));
    }

    // 2. Pad + copy kept field rows across all processed planes in parallel.
    dev.cmdBindPipeline(rec.cmd, .compute, d.pipe_pad);
    for (0..num_planes) |p| {
        const gm = d.geom[p];
        if (!gm.process) continue;
        const in_stride_elems: usize = in_sb[p] / bps;
        const out_stride_elems: usize = out_sb[p] / bps;
        const fstart_bytes: u64 = if (d.dh) 0 else @as(u64, @intCast(parity)) * in_sb[p];
        const fpitch_elems: i32 = @intCast(in_stride_elems * (if (d.dh) @as(usize, 1) else 2));
        const out_field_stride: i32 = @intCast(out_stride_elems * 2);

        const push = sh.PushPadPs{
            .pad_buf = scratch.address + gm.pad_off,
            .field_or_dst = in_addr[p] + fstart_bytes,
            .kept_or_psw = out_addr[p] + @as(u64, @intCast(parity)) * out_sb[p],
            .list_buf = 0,
            .pred_count = 0,
            .width = gm.w,
            .rows = gm.rows,
            .stride_a = fpitch_elems,
            .stride_b = gm.pad_stride,
            .stride_c = out_field_stride,
            .fp = fp,
            .peak_f = d.peak_f,
        };
        vkutil.pushConstants(ctx, rec.cmd, d.layout_pad_ps, push);
        const pad_w: u32 = @intCast(gm.w + sh.margin_h * 2);
        const pad_h: u32 = @intCast(gm.pad_h);
        dev.cmdDispatch(rec.cmd, vkutil.ceilDiv(pad_w, sh.pad_blk_x), vkutil.ceilDiv(pad_h, sh.pad_blk_y), 1);
    }

    const pred_wg_px: u32 = d.pred_wg_px;

    // 3. Optional prescreener across all processed planes in parallel (2D shared tile + indirect count).
    if (d.pscrn > 0) {
        vkutil.cmdTransferAndComputeBarrier(ctx, rec.cmd);
        dev.cmdBindPipeline(rec.cmd, .compute, d.pipe_prescreen);
        const px_per_thread: u32 = if (d.pscrn == 1) 1 else 4;
        for (0..num_planes) |p| {
            const gm = d.geom[p];
            if (!gm.process) continue;
            const out_stride_elems: usize = out_sb[p] / bps;
            const out_field_stride: i32 = @intCast(out_stride_elems * 2);
            const push = sh.PushPadPs{
                .pad_buf = scratch.address + gm.pad_off,
                .field_or_dst = out_addr[p] + @as(u64, @intCast(1 - parity)) * out_sb[p],
                .kept_or_psw = d.buf_psw.?.address,
                .list_buf = scratch.address + gm.list_off,
                .pred_count = scratch.address + gm.cnt_off,
                .width = gm.w,
                .rows = gm.rows,
                .stride_a = gm.pad_stride,
                .stride_b = out_field_stride,
                .stride_c = 0,
                .fp = 0,
                .peak_f = d.peak_f,
                .wg_px = gm.ps_div_px,
            };
            vkutil.pushConstants(ctx, rec.cmd, d.layout_pad_ps, push);
            dev.cmdDispatch(
                rec.cmd,
                vkutil.ceilDiv(@intCast(gm.w), sh.ps_blk_x * px_per_thread),
                vkutil.ceilDiv(@intCast(gm.rows), sh.ps_blk_y),
                1,
            );
        }
        vkutil.cmdComputeToIndirectBarrier(ctx, rec.cmd);
    } else {
        vkutil.cmdComputeBarrier(ctx, rec.cmd);
    }

    // 4. Predictor across all processed planes in parallel (indirect when prescreening).
    dev.cmdBindPipeline(rec.cmd, .compute, d.pipe_predict);
    for (0..num_planes) |p| {
        const gm = d.geom[p];
        if (!gm.process) continue;
        const out_stride_elems: usize = out_sb[p] / bps;
        const out_field_stride: i32 = @intCast(out_stride_elems * 2);
        const push = sh.PushPredict{
            .dst_buf = out_addr[p] + @as(u64, @intCast(1 - parity)) * out_sb[p],
            .pad_buf = scratch.address + gm.pad_off,
            .pdw = d.buf_pdw.?.address,
            .pdb = d.buf_pdb.?.address,
            .list_buf = if (d.pscrn > 0) scratch.address + gm.list_off else 0,
            .pred_count = if (d.pscrn > 0) scratch.address + gm.cnt_off else 0,
            .width = gm.w,
            .rows = gm.rows,
            .pad_stride = gm.pad_stride,
            .dst_stride = out_field_stride,
            .peak_f = d.peak_f,
        };
        vkutil.pushConstants(ctx, rec.cmd, d.layout_predict, push);
        if (d.pscrn > 0) {
            dev.cmdDispatchIndirect(rec.cmd, scratch.buffer, gm.ind_off);
        } else {
            dev.cmdDispatch(rec.cmd, vkutil.ceilDiv(@intCast(gm.w), pred_wg_px), @intCast(gm.rows), 1);
        }
    }

    _ = rec.submit() catch |err| {
        ctx.logCore(.Critical, "NNEDI3: gpuExecSubmit failed: {}", .{err});
        vkutil.setFrameError(zapi, "NNEDI3: GPU execution submission failed");
        return null;
    };

    const wprops = zapi.initZMap(zapi.getFramePropertiesRW(dst_f));
    wprops.setReservedProp(.FieldBased, .PROGRESSIVE);
    wprops.deleteReservedProp(.Field);
    if (d.field > 1) {
        const dur_num = wprops.getReservedProp(.DurationNum);
        const dur_den = wprops.getReservedProp(.DurationDen);
        if (dur_num != null and dur_den != null) {
            var num_v = dur_num.?;
            var den_v = dur_den.?;
            vsh.muldivRational(&num_v, &den_v, 1, 2);
            wprops.setReservedProp(.DurationNum, num_v);
            wprops.setReservedProp(.DurationDen, den_v);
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

pub fn createWithWeights(
    in: ?*const vs.Map,
    out: ?*vs.Map,
    core: ?*vs.Core,
    vsapi: ?*const vs.API,
    weights_bin: []const u8,
) void {
    var d: Data = .{};
    var keep = false;
    defer if (!keep) d.deinit(vsapi.?);

    const zapi = ZAPI.init(vsapi, core, null);
    const map_in = zapi.initZMap(in);
    const map_out = zapi.initZMap(out);

    d.node, const vi_ptr = map_in.getNodeVi("clip").?;

    d.vi_in = vi_ptr.*;
    d.vi_out = vi_ptr.*;
    const vf = d.vi_in.format;
    const bits: i32 = vf.bitsPerSample;
    const depth_ok = (vf.sampleType == .Integer and bits >= 8 and bits <= 16) or
        (vf.sampleType == .Float and (bits == 16 or bits == 32));
    if (!depth_ok or !d.vi_in.isConstant()) {
        return map_out.setError("NNEDI3: only constant format 8-16 bit integer and 16/32 bit float input supported.");
    }
    const is_float = vf.sampleType == .Float;
    d.fmt = if (is_float and bits == 32)
        .f32
    else if (is_float)
        .f16
    else if (bits == 8)
        .u8
    else
        .u16;
    const peak: i32 = if (is_float) 0 else (@as(i32, 1) << @intCast(bits)) - 1;
    d.peak_f = @floatFromInt(peak);

    d.field = map_in.get(i32, "field") orelse 0;
    if (d.field < 0 or d.field > 3) return map_out.setError("NNEDI3: field must be 0, 1, 2, or 3.");
    d.dh = map_in.get(bool, "dh") orelse false;
    if (d.dh and d.field > 1) return map_out.setError("NNEDI3: field must be 0 or 1 when dh=True.");

    const num_planes: usize = @intCast(vf.numPlanes);
    const planes = vkutil.parsePlanes(map_in, num_planes) catch |err| {
        return map_out.setError(switch (err) {
            error.OutOfRange => "NNEDI3: plane index out of range.",
            error.Duplicate => "NNEDI3: plane specified twice.",
        });
    };
    d.process = planes.process;
    d.all_processed = planes.all_processed;
    if (d.dh and !d.all_processed) {
        return map_out.setError("NNEDI3: every plane must be processed when dh=True (unselected planes would be left uninitialized).");
    }

    const nsize = map_in.get(i32, "nsize") orelse 6;
    const nns_sel = map_in.get(i32, "nns") orelse 1;
    const qual = map_in.get(i32, "qual") orelse 1;
    const etype = map_in.get(i32, "etype") orelse 0;
    d.pscrn = map_in.get(i32, "pscrn") orelse 2;
    if (nsize < 0 or nsize > 6) return map_out.setError("NNEDI3: nsize must be between 0 and 6 (inclusive).");
    if (nns_sel < 0 or nns_sel > 4) return map_out.setError("NNEDI3: nns must be between 0 and 4 (inclusive).");
    if (qual < 1 or qual > 2) return map_out.setError("NNEDI3: qual must be 1 or 2.");
    if (etype < 0 or etype > 1) return map_out.setError("NNEDI3: etype must be 0 or 1.");
    if (d.pscrn < 0 or d.pscrn > 4) return map_out.setError("NNEDI3: pscrn must be between 0 and 4 (inclusive).");

    if (!d.dh) {
        for (0..num_planes) |pi| {
            const ph = d.vi_in.height >> @intCast(if (pi > 0) vf.subSamplingH else 0);
            if (d.process[pi] and (ph & 1) != 0) {
                return map_out.setError("NNEDI3: plane's height must be mod 2 when dh=False.");
            }
        }
    }

    if (d.field > 1) {
        if (d.vi_out.numFrames > std.math.maxInt(i32) / 2) return map_out.setError("NNEDI3: resulting clip is too long.");
        d.vi_out.numFrames *= 2;
        var fn_ = d.vi_out.fpsNum;
        var fd_ = d.vi_out.fpsDen;
        vsh.muldivRational(&fn_, &fd_, 2, 1);
        d.vi_out.fpsNum = fn_;
        d.vi_out.fpsDen = fd_;
    }
    if (d.dh) {
        if (d.vi_out.height > std.math.maxInt(i32) / 2) return map_out.setError("NNEDI3: frame too large.");
        d.vi_out.height *= 2;
    }
    if (!vkutil.checkVideoInfoFitsU32(&d.vi_out)) {
        return map_out.setError("NNEDI3: plane exceeds 4 GiB addressing limit.");
    }

    var ps_old: PrescreenerOld = undefined;
    var ps_new: [3]PrescreenerNew = undefined;
    var model: Model = undefined;
    readWeights(weights_bin, @intCast(nsize), @intCast(nns_sel), @intCast(etype), @intCast(qual), &ps_old, &ps_new, &model) catch
        return map_out.setError("NNEDI3: out of memory.");
    defer model.deinit(allocator);

    const pixel_half: f64 = if (is_float) 0.5 else @as(f64, @floatFromInt(peak)) / 2.0;
    if (d.pscrn == 1) {
        subtractMeanPs(PrescreenerOld, &ps_old, pixel_half);
    } else if (d.pscrn >= 2) {
        subtractMeanPs(PrescreenerNew, &ps_new[@intCast(d.pscrn - 2)], pixel_half);
    }
    subtractMeanModel(&model) catch return map_out.setError("NNEDI3: out of memory.");

    // Pack prescreener weights.
    var ps_blob: []f32 = &.{};
    defer if (ps_blob.len > 0) allocator.free(ps_blob);
    if (d.pscrn == 1) {
        ps_blob = allocator.alloc(f32, @sizeOf(PrescreenerOld) / 4) catch return map_out.setError("NNEDI3: out of memory.");
        var w: usize = 0;
        for (0..48) |k| for (0..4) |n| {
            ps_blob[w] = ps_old.kernel_l0[n][k];
            w += 1;
        };
        for (ps_old.bias_l0) |v| {
            ps_blob[w] = v;
            w += 1;
        }
        for (0..4) |n| for (ps_old.kernel_l1[n]) |v| {
            ps_blob[w] = v;
            w += 1;
        };
        for (ps_old.bias_l1) |v| {
            ps_blob[w] = v;
            w += 1;
        }
        for (0..4) |n| for (ps_old.kernel_l2[n]) |v| {
            ps_blob[w] = v;
            w += 1;
        };
        for (ps_old.bias_l2) |v| {
            ps_blob[w] = v;
            w += 1;
        }
    } else if (d.pscrn >= 2) {
        const ps = &ps_new[@intCast(d.pscrn - 2)];
        ps_blob = allocator.alloc(f32, @sizeOf(PrescreenerNew) / 4) catch return map_out.setError("NNEDI3: out of memory.");
        var w: usize = 0;
        for (0..64) |k| for (0..4) |n| {
            ps_blob[w] = ps.kernel_l0[n][k];
            w += 1;
        };
        for (ps.bias_l0) |v| {
            ps_blob[w] = v;
            w += 1;
        }
        for (0..4) |n| for (ps.kernel_l1[n]) |v| {
            ps_blob[w] = v;
            w += 1;
        };
        for (ps.bias_l1) |v| {
            ps_blob[w] = v;
            w += 1;
        }
    }

    // Pack predictor biases & f32 weights (`[qual][fs][nns][2]`).
    const fs: usize = model.xdim * model.ydim;
    const N: usize = model.nns;
    const numQ: usize = @intCast(qual);
    const pdb = allocator.alloc(f32, numQ * 4 * N) catch return map_out.setError("NNEDI3: out of memory.");
    defer allocator.free(pdb);
    for (0..numQ) |q| {
        const sm = if (q != 0) model.softmax_q2 else model.softmax_q1;
        const el = if (q != 0) model.elliott_q2 else model.elliott_q1;
        const smB = if (q != 0) model.softmax_bias_q2 else model.softmax_bias_q1;
        const elB = if (q != 0) model.elliott_bias_q2 else model.elliott_bias_q1;
        const log2e: f64 = std.math.log2e;
        for (0..N) |pn| {
            pdb[(q * 2 * N + pn) * 2 + 0] = @floatCast(@as(f64, smB[pn]) * log2e);
            pdb[(q * 2 * N + pn) * 2 + 1] = elB[pn];
            var sm_sum: f64 = 0.0;
            var el_sum: f64 = 0.0;
            for (0..fs) |k| {
                sm_sum += @as(f64, sm[pn * fs + k]) * log2e;
                el_sum += el[pn * fs + k];
            }
            pdb[(q * 2 * N + N + pn) * 2 + 0] = @floatCast(sm_sum);
            pdb[(q * 2 * N + N + pn) * 2 + 1] = @floatCast(el_sum);
        }
    }

    const ppl_tier: sh.PplTier = if (N >= 128) .ppl4 else if (N >= 64) .ppl2 else .ppl1;
    const ppl_chunk: usize = switch (ppl_tier) {
        .ppl1 => 1,
        .ppl2 => 2,
        .ppl4 => 4,
    };
    const chunk_nns: usize = ppl_chunk * 32;
    const n_chunks: usize = @max(N / chunk_nns, 1);
    const pdw = allocator.alloc(f32, numQ * n_chunks * fs * chunk_nns * 2) catch return map_out.setError("NNEDI3: out of memory.");
    defer allocator.free(pdw);
    @memset(pdw, 0.0);
    const log2e_f: f32 = @floatCast(std.math.log2e);
    for (0..numQ) |q| {
        const sm = if (q != 0) model.softmax_q2 else model.softmax_q1;
        const el = if (q != 0) model.elliott_q2 else model.elliott_q1;
        for (0..n_chunks) |nc| {
            for (0..fs) |k| {
                const k_base = ((q * n_chunks + nc) * fs + k) * chunk_nns * 2;
                if (ppl_tier == .ppl1) {
                    for (0..32) |lane| {
                        const pn = nc * 32 + lane;
                        if (pn < N) {
                            pdw[k_base + lane * 2 + 0] = sm[pn * fs + k] * log2e_f;
                            pdw[k_base + lane * 2 + 1] = el[pn * fs + k];
                        }
                    }
                } else {
                    const pairs: usize = ppl_chunk / 2;
                    for (0..pairs) |pair| {
                        for (0..32) |lane| {
                            const pn0 = nc * chunk_nns + pair * 64 + lane;
                            const pn1 = pn0 + 32;
                            const out_i = k_base + (pair * 32 + lane) * 4;
                            pdw[out_i + 0] = sm[pn0 * fs + k] * log2e_f;
                            pdw[out_i + 1] = el[pn0 * fs + k];
                            pdw[out_i + 2] = sm[pn1 * fs + k] * log2e_f;
                            pdw[out_i + 3] = el[pn1 * fs + k];
                        }
                    }
                }
            }
        }
    }

    // Geometry per plane (single combined scratch buffer: pad + optional list + 48B indirect/count block).
    const subW: u5 = @intCast(vf.subSamplingW);
    const subH: u5 = @intCast(vf.subSamplingH);
    const bps: u64 = d.fmt.bytesPerSample();
    var cursor: u64 = 0;
    var any_proc = false;
    for (0..num_planes) |pi| {
        const g = &d.geom[pi];
        g.process = d.process[pi];
        g.w = if (pi == 0) d.vi_out.width else d.vi_out.width >> subW;
        g.h = if (pi == 0) d.vi_out.height else d.vi_out.height >> subH;
        if (!g.process) continue;
        any_proc = true;
        g.rows = @divTrunc(g.h, 2);
        if (g.rows < 1 or g.w < 1 or g.w >= 65536 or g.rows >= 65536) {
            return map_out.setError("NNEDI3: plane geometry out of range.");
        }
        g.pad_stride = @intCast(std.mem.alignForward(u32, @intCast(g.w + sh.margin_h * 2), 16));
        g.pad_h = g.rows + sh.margin_v * 2;
        g.pad_off = cursor;
        const pb = @as(u64, @intCast(g.pad_stride)) * @as(u64, @intCast(g.pad_h)) * bps;
        cursor += std.mem.alignForward(u64, pb, 256);
    }
    if (!any_proc) return map_out.setError("NNEDI3: no planes to process.");
    if (d.pscrn > 0) {
        for (0..num_planes) |pi| {
            const g = &d.geom[pi];
            if (!g.process) continue;
            g.list_off = cursor;
            const lb = @as(u64, @intCast(g.w)) * @as(u64, @intCast(g.rows)) * 4;
            cursor += std.mem.alignForward(u64, lb, 256);
        }
        d.ctrl_off = cursor;
        for (0..num_planes) |pi| {
            const g = &d.geom[pi];
            g.ind_off = d.ctrl_off + @as(u64, pi) * 16;
            g.cnt_off = g.ind_off + 12;
        }
        cursor += 48;
    }
    d.scratch_bytes = @max(cursor, 256);

    const ctx = vkctx.acquire(zapi.core, zapi.vsapi) catch |err| {
        vkutil.logCore(zapi.vsapi, zapi.core, .Critical, "NNEDI3: Vulkan init failed: {}", .{err});
        return vkutil.setCreateError(map_out, "NNEDI3: Vulkan device initialization failed");
    };
    d.ctx = ctx;

    if (ctx.caps.min_subgroup_size > 32 or ctx.caps.max_subgroup_size < 32) {
        return map_out.setError("NNEDI3: Vulkan device does not support subgroup size 32.");
    }

    d.pool = vkutil.ExecPool.init(ctx, .compute) catch {
        return vkutil.setCreateError(map_out, "NNEDI3: failed to create GPU exec pool");
    };

    {
        var up = vkutil.StaticUploader.init(ctx, &d.pool.?);
        defer up.deinit();
        if (d.pscrn > 0) {
            d.buf_psw = up.upload(std.mem.sliceAsBytes(ps_blob)) catch {
                return vkutil.setCreateError(map_out, "NNEDI3: failed to allocate prescreener weights GPU buffer");
            };
        }
        d.buf_pdw = up.upload(std.mem.sliceAsBytes(pdw)) catch {
            return vkutil.setCreateError(map_out, "NNEDI3: failed to allocate predictor weights GPU buffer");
        };
        d.buf_pdb = up.upload(std.mem.sliceAsBytes(pdb)) catch {
            return vkutil.setCreateError(map_out, "NNEDI3: failed to allocate predictor bias GPU buffer");
        };
        up.finish() catch {
            return vkutil.setCreateError(map_out, "NNEDI3: failed to upload weights to GPU");
        };
    }

    const pred_cfg = sh.selectPredCfg(@intCast(fs));
    d.pred_wg_px = pred_cfg.wgPx();
    if (ctx.caps.max_shared_mem < pred_cfg.smemBytes()) {
        return map_out.setError("NNEDI3: device shared memory too small for selected nsize.");
    }
    if (d.pscrn > 0) {
        const wg_px = pred_cfg.wgPx();
        for (0..num_planes) |pi| {
            const g = &d.geom[pi];
            if (!g.process) continue;
            const max_pixels: u64 = @as(u64, @intCast(g.w)) * @as(u64, @intCast(g.rows));
            const max_groups: u64 = dispatch.ceilDivU64(max_pixels, wg_px);
            const grid = dispatch.tile1D(
                max_groups,
                ctx.caps.max_compute_work_group_count[0],
                ctx.caps.max_compute_work_group_count[1],
                wg_px,
            ) catch return map_out.setError("NNEDI3: indirect dispatch exceeds Vulkan compute workgroup limits.");
            g.ind_rows = grid.y;
            g.ps_div_px = dispatch.indirectDivisor(wg_px, grid.y) catch
                return map_out.setError("NNEDI3: indirect dispatch divisor overflow.");
            if (@import("builtin").mode == .debug and g.ind_rows > 1) {
                std.log.warn("NNEDI3 multi-row indirect dispatch: plane={d} rows={d} div_px={d}", .{ pi, g.ind_rows, g.ps_div_px });
            }
        }
    }
    const spv_predict = if (fs <= sh.pred_tier_s.max_fs)
        spv_predict_s
    else if (fs <= sh.pred_tier_m.max_fs)
        spv_predict_m
    else
        spv_predict_l;

    d.layout_pad_ps = ctx.createPushOnlyLayout(@sizeOf(sh.PushPadPs)) catch {
        return map_out.setError("NNEDI3: failed to create pad/prescreen pipeline layout.");
    };
    d.layout_predict = ctx.createPushOnlyLayout(@sizeOf(sh.PushPredict)) catch {
        return map_out.setError("NNEDI3: failed to create predict pipeline layout.");
    };

    const spec_data = sh.SpecData{
        .pscrn = @intCast(d.pscrn),
        .xdim = model.xdim,
        .ydim = model.ydim,
        .nns = model.nns,
        .qual = @intCast(qual),
    };
    const spec_info = vkutil.specInfo(sh.SpecData, &spec_data);

    d.pipe_pad = ctx.createComputePipeline(.{
        .spv = spv_pad_ps,
        .entry = sh.padPsEntryRuntime(.pad, d.fmt),
        .layout = d.layout_pad_ps,
        .debug_label = "NNEDI3",
    }) catch {
        return map_out.setError("NNEDI3: failed to build pad pipeline.");
    };

    if (d.pscrn > 0) {
        d.pipe_prescreen = ctx.createComputePipeline(.{
            .spv = spv_pad_ps,
            .entry = sh.padPsEntryRuntime(.prescreen, d.fmt),
            .layout = d.layout_pad_ps,
            .spec_info = &spec_info,
            .required_subgroup_size = 32,
            .debug_label = "NNEDI3",
        }) catch {
            return map_out.setError("NNEDI3: failed to build prescreen pipeline.");
        };
    }

    d.pipe_predict = ctx.createComputePipeline(.{
        .spv = spv_predict,
        .entry = sh.predictEntryRuntime(ppl_tier, d.fmt),
        .layout = d.layout_predict,
        .spec_info = &spec_info,
        .required_subgroup_size = 32,
        .debug_label = "NNEDI3",
    }) catch {
        return map_out.setError("NNEDI3: failed to build predict pipeline.");
    };

    const data = allocator.create(Data) catch return map_out.setError("NNEDI3: out of memory.");
    data.* = d;
    keep = true;

    var dep = [_]vs.FilterDependency{
        .{ .source = data.node, .requestPattern = if (data.field > 1) .General else .StrictSpatial },
    };
    zapi.createVideoFilterEx(out, "NNEDI3", &data.vi_out, getFrame, free, .Parallel, .{ .gpu_output = true }, &dep, data);
}
