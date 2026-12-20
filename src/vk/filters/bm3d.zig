//! Native Vulkan 1.4 `BM3D` filter (32-bit float spatio-temporal block-matching & 3D collaborative filtering).
//!
//! - `BM3D`: 32-bit float spatio-temporal block-matching & 3D collaborative filtering.
//!   Reads temporal/ref GPU frames directly via `SrcEntry` BDA table (zero `d_src` copy),
//!   accumulates with 100% deterministic hardware `i32` fixed-point `atomicAddDeviceI32`,
//!   and for `radius > 0` writes directly into the stacked GPU output frame in-place (zero `d_res` scratch).
//! - `VAggregate`: native `vnode:gpu` temporal aggregator over `2*r + 1` stacked GPU frames,
//!   aliasing unprocessed planes zero-copy from `src`.
//! - `BM3Dv2`: for `radius == 0`, runs `BM3D` directly; for `radius > 0`, runs a fused single-submit
//!   `.ParallelRequests` filter with an internal fixed-size LRU `AccCache` pool of device-local `i32`
//!   accumulator buffers (falling back to composed `BM3D` + GPU `VAggregate` if VRAM budget is too tight).

const std = @import("std");
const math = std.math;
const vk = @import("vulkan");
const vapoursynth = @import("vapoursynth");
const vs = vapoursynth.vapoursynth4;
const vsvk = vapoursynth.vsvulkan4;
const ZAPI = vapoursynth.ZAPI;

const vkctx = @import("../vkctx.zig");
const vkutil = @import("../vkutil.zig");
const dispatch = @import("shared").dispatch;
const sh = @import("shared").bm3d;

const allocator = std.heap.c_allocator;
const threaded_io = vkctx.threaded_io;

const spv_bm3d = @embedFile("spv_bm3d");
const spv_aux = @embedFile("spv_bm3d_aux");

const MAX_RADIUS: i32 = @intCast(sh.max_radius);
const MAX_TW: usize = sh.max_tw;

const BmError = enum(u32) {
    ssd = sh.bm_err_ssd,
    sad = sh.bm_err_sad,
    zssd = sh.bm_err_zssd,
    zsad = sh.bm_err_zsad,
    ssd_norm = sh.bm_err_ssd_norm,

    fn parse(s: []const u8) ?BmError {
        if (std.ascii.eqlIgnoreCase(s, "ssd")) return .ssd;
        if (std.ascii.eqlIgnoreCase(s, "sad")) return .sad;
        if (std.ascii.eqlIgnoreCase(s, "zssd")) return .zssd;
        if (std.ascii.eqlIgnoreCase(s, "zsad")) return .zsad;
        if (std.ascii.eqlIgnoreCase(s, "ssd/norm")) return .ssd_norm;
        return null;
    }
};

const Transform = enum(u32) {
    dct = sh.xform_dct,
    haar = sh.xform_haar,
    wht = sh.xform_wht,
    bior1_5 = sh.xform_bior1_5,

    fn parse(s: []const u8) ?Transform {
        if (std.ascii.eqlIgnoreCase(s, "dct")) return .dct;
        if (std.ascii.eqlIgnoreCase(s, "haar")) return .haar;
        if (std.ascii.eqlIgnoreCase(s, "wht")) return .wht;
        if (std.ascii.eqlIgnoreCase(s, "bior1.5")) return .bior1_5;
        return null;
    }
};

fn aggZ(i: usize, n: i32, nframes: i32, radius: i32) u32 {
    const z: i32 = @min(@max(2 * radius - @as(i32, @intCast(i)), n - nframes + 1 + radius), n + radius);
    return @intCast(z);
}

const Bm3dSpecData = extern struct {
    temporal: u32,
    chroma: u32,
    final_pass: u32,
    bm_error: u32,
    t2d: u32,
    t1d: u32,
};

const Entry = struct {
    w: u32 = 0,
    h: u32 = 0,
    res_stride_r0: u32 = 0,
    n_planes: u32 = 1,
    planes: [3]u8 = .{ 0, 0, 0 },
    sigma: [3]f32 = .{ 0, 0, 0 },
    block_step: u32 = 8,
    bm_range: u32 = 9,
    ps_num: u32 = 2,
    ps_range: u32 = 4,
    bm_error: BmError = .ssd,
    t2d: Transform = .dct,
    t1d: Transform = .dct,
    pipe_idx: usize = 0,
    tbl_off: u64 = 0,
    res_off_r0: [3]u64 = .{ 0, 0, 0 },
    res_bytes_r0: u64 = 0,
};

const AccSlot = struct {
    key: i32 = -1,
    buf: ?*vsvk.GPUBuffer = null,
    vk_buf: vk.Buffer = .null,
    addr: u64 = 0,
    refs: u32 = 0,
    stamp: u64 = 0,
    ready: bool = false,
};

const AccCache = struct {
    mutex: std.Io.Mutex = .init,
    cond: std.Io.Condition = .init,
    slots: []AccSlot = &.{},
    clock: u64 = 0,
    slot_bytes: u64 = 0,
    plane_off: [3]u64 = .{ 0, 0, 0 },
    plane_stride: [3]u32 = .{ 0, 0, 0 },

    fn init(num_slots: usize, slot_bytes: u64, plane_off: [3]u64, plane_stride: [3]u32) !AccCache {
        const slots = try allocator.alloc(AccSlot, num_slots);
        @memset(slots, AccSlot{});
        return .{
            .slots = slots,
            .slot_bytes = slot_bytes,
            .plane_off = plane_off,
            .plane_stride = plane_stride,
        };
    }

    fn deinit(self: *AccCache, vkapi: *const vsvk.API) void {
        for (self.slots) |*s| {
            if (s.buf) |b| vkapi.destroyGPUBuffer.?(b);
        }
        if (self.slots.len > 0) allocator.free(self.slots);
        self.slots = &.{};
    }

    fn acquire(self: *AccCache, keys: []const i32, idx: []usize, load: []bool) void {
        self.mutex.lockUncancelable(threaded_io);
        defer self.mutex.unlock(threaded_io);

        outer: while (true) {
            for (keys) |k| {
                for (self.slots) |*s| {
                    if (s.key == k and !s.ready) {
                        self.cond.waitUncancelable(threaded_io, &self.mutex);
                        continue :outer;
                    }
                }
            }

            var hit_slot: [MAX_TW]?usize = @splat(null);
            var n_miss: usize = 0;
            for (keys, 0..) |k, ki| {
                for (self.slots, 0..) |*s, si| {
                    if (s.key == k and s.ready) {
                        hit_slot[ki] = si;
                        break;
                    }
                }
                if (hit_slot[ki] == null) n_miss += 1;
            }

            var n_free: usize = 0;
            for (self.slots, 0..) |*s, si| {
                if (s.refs != 0) continue;
                var is_hit = false;
                for (0..keys.len) |ki| {
                    if (hit_slot[ki] == si) {
                        is_hit = true;
                        break;
                    }
                }
                if (!is_hit) n_free += 1;
            }
            if (n_free < n_miss) {
                self.cond.waitUncancelable(threaded_io, &self.mutex);
                continue :outer;
            }

            for (0..keys.len) |ki| {
                if (hit_slot[ki]) |si| {
                    self.clock += 1;
                    self.slots[si].refs += 1;
                    self.slots[si].stamp = self.clock;
                    idx[ki] = si;
                    load[ki] = false;
                }
            }

            for (keys, 0..) |k, ki| {
                if (hit_slot[ki] != null) continue;
                var victim: usize = 0;
                var have_victim = false;
                for (self.slots, 0..) |*s, si| {
                    if (s.refs != 0) continue;
                    if (!have_victim or s.stamp < self.slots[victim].stamp) {
                        victim = si;
                        have_victim = true;
                    }
                }
                self.clock += 1;
                self.slots[victim].key = k;
                self.slots[victim].ready = false;
                self.slots[victim].refs = 1;
                self.slots[victim].stamp = self.clock;
                idx[ki] = victim;
                load[ki] = true;
            }
            return;
        }
    }

    fn publish(self: *AccCache, si: usize) void {
        self.mutex.lockUncancelable(threaded_io);
        self.slots[si].ready = true;
        self.mutex.unlock(threaded_io);
        self.cond.broadcast(threaded_io);
    }

    fn abandon(self: *AccCache, si: usize) void {
        self.mutex.lockUncancelable(threaded_io);
        if (!self.slots[si].ready) self.slots[si].key = -1;
        self.mutex.unlock(threaded_io);
        self.cond.broadcast(threaded_io);
    }

    fn release(self: *AccCache, idx: []const usize) void {
        self.mutex.lockUncancelable(threaded_io);
        for (idx) |si| self.slots[si].refs -= 1;
        self.mutex.unlock(threaded_io);
        self.cond.broadcast(threaded_io);
    }
};

const Data = struct {
    node: ?*vs.Node = null,
    ref_node: ?*vs.Node = null,
    vi: vs.VideoInfo = undefined,
    vi_out: vs.VideoInfo = undefined,

    ctx: ?*vkctx.VkCtx = null,
    pool: ?vkutil.ExecPool = null,

    layout_bm3d: vk.PipelineLayout = .null,
    layout_aux: vk.PipelineLayout = .null,
    pipes_bm3d: [3]vk.Pipeline = .{ .null, .null, .null },
    n_pipes: usize = 0,
    pipe_agg: vk.Pipeline = .null,
    pipe_i2f: vk.Pipeline = .null,
    pipe_vagg: vk.Pipeline = .null,
    acc_cache: AccCache = .{},

    radius: u32 = 0,
    tw: u32 = 1,
    final: bool = false,
    self_ref: bool = false,
    zero_init: bool = true,
    raw_i32: bool = false,
    process: [3]bool = .{ false, false, false },
    all_processed: bool = false,

    fp_scale: f32 = 1.0,
    fp_inv_scale: f32 = 1.0,

    n_entries: usize = 0,
    entries: [3]Entry = .{ .{}, .{}, .{} },
    scratch_bytes: u64 = 0,
    tbl_total_bytes: u64 = 0,

    fn deinit(self: *Data, vsapi: *const vs.API) void {
        const drained = if (self.pool) |p| p.drainForTeardown() else true;
        if (drained) {
            if (self.ctx) |ctx| {
                self.acc_cache.deinit(ctx.vkapi);
                for (0..self.n_pipes) |i| ctx.destroyPipeline(self.pipes_bm3d[i]);
                ctx.destroyPipeline(self.pipe_agg);
                ctx.destroyPipeline(self.pipe_i2f);
                ctx.destroyPipeline(self.pipe_vagg);
                ctx.destroyPipelineLayout(self.layout_bm3d);
                ctx.destroyPipelineLayout(self.layout_aux);
                vkctx.release(ctx);
            }
            if (self.pool) |p| p.free();
        }
        if (self.node) |n| vsapi.freeNode.?(n);
        if (self.ref_node) |rn| vsapi.freeNode.?(rn);
    }
};

fn bufBarrier(
    buf: vk.Buffer,
    size: u64,
    src_stage: vk.PipelineStageFlags2,
    src_access: vk.AccessFlags2,
    dst_stage: vk.PipelineStageFlags2,
    dst_access: vk.AccessFlags2,
) vk.BufferMemoryBarrier2 {
    return .{
        .src_stage_mask = src_stage,
        .src_access_mask = src_access,
        .dst_stage_mask = dst_stage,
        .dst_access_mask = dst_access,
        .src_queue_family_index = vk.QUEUE_FAMILY_IGNORED,
        .dst_queue_family_index = vk.QUEUE_FAMILY_IGNORED,
        .buffer = buf,
        .offset = 0,
        .size = size,
    };
}

fn cmdBuffersBarrier(
    ctx: *const vkctx.VkCtx,
    cmd: vk.CommandBuffer,
    barriers: []const vk.BufferMemoryBarrier2,
) void {
    const dep = vk.DependencyInfo{
        .buffer_memory_barrier_count = @intCast(barriers.len),
        .p_buffer_memory_barriers = barriers.ptr,
    };
    ctx.dev.cmdPipelineBarrier2(cmd, &dep);
}

fn dispatchBm3dEntry(
    d: *const Data,
    ctx: *const vkctx.VkCtx,
    cmd: vk.CommandBuffer,
    e: *const Entry,
    tbl_base: u64,
    res_addrs: [3]u64,
    res_strides: [3]u32,
) void {
    ctx.dev.cmdBindPipeline(cmd, .compute, d.pipes_bm3d[e.pipe_idx]);
    const push = sh.Bm3dPush{
        .src_table_addr = tbl_base + e.tbl_off,
        .res0_addr = res_addrs[0],
        .res1_addr = res_addrs[1],
        .res2_addr = res_addrs[2],
        .width = e.w,
        .height = e.h,
        .res_stride0 = res_strides[0],
        .res_stride1 = res_strides[1],
        .res_stride2 = res_strides[2],
        .radius = d.radius,
        .block_step = e.block_step,
        .bm_range = e.bm_range,
        .ps_num = e.ps_num,
        .ps_range = e.ps_range,
        .sigma0 = e.sigma[0],
        .sigma1 = e.sigma[1],
        .sigma2 = e.sigma[2],
        .fp_scale = d.fp_scale,
    };
    vkutil.pushConstants(ctx, cmd, d.layout_bm3d, push);
    const groups_x = vkutil.ceilDiv(e.w, 4 * e.block_step);
    ctx.dev.cmdDispatch(cmd, vkutil.ceilDiv(groups_x, sh.warps), vkutil.ceilDiv(e.h, e.block_step), 1);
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

    const r: i32 = @intCast(d.radius);
    const ni: i32 = @intCast(n);
    const nf: i32 = d.vi.numFrames;

    if (activation_reason == .Initial) {
        var i: i32 = @max(ni - r, 0);
        const end: i32 = @min(ni + r, nf - 1);
        while (i <= end) : (i += 1) {
            zapi.requestFrameFilter(@intCast(i), d.node);
            if (d.ref_node) |rn| {
                if (!d.self_ref) zapi.requestFrameFilter(@intCast(i), rn);
            }
        }
        return null;
    }
    if (activation_reason != .AllFramesReady) return null;

    const tw: usize = d.tw;
    const n_clips: usize = if (d.final) 2 else 1;
    var frames: [2][MAX_TW]*const vs.Frame = undefined;
    var unique_f: [2 * MAX_TW]*const vs.Frame = undefined;
    var n_uniq: usize = 0;
    defer for (unique_f[0..n_uniq]) |f| zapi.freeFrame(f);

    var prev_idx: c_int = -1;
    for (0..tw) |t| {
        const idx: c_int = @intCast(@min(@max(ni - r + @as(i32, @intCast(t)), 0), nf - 1));
        if (t > 0 and idx == prev_idx) {
            frames[0][t] = frames[0][t - 1];
            if (d.final) frames[1][t] = frames[1][t - 1];
            continue;
        }
        prev_idx = idx;
        const src_f = zapi.getFrameFilter(idx, d.node) orelse return null;
        unique_f[n_uniq] = src_f;
        n_uniq += 1;
        if (d.final) {
            frames[1][t] = src_f;
            if (d.self_ref) {
                frames[0][t] = src_f;
            } else {
                const ref_f = zapi.getFrameFilter(idx, d.ref_node) orelse return null;
                frames[0][t] = ref_f;
                unique_f[n_uniq] = ref_f;
                n_uniq += 1;
            }
        } else {
            frames[0][t] = src_f;
        }
    }

    const ctx = d.ctx.?;
    const center_frame = frames[n_clips - 1][d.radius];
    const dst_f: *vs.Frame = if (d.radius == 0)
        vkutil.allocOutputFrame(ctx, vsapi.?, core, &d.vi_out, center_frame, d.process, d.all_processed)
    else
        ctx.vkapi.newGPUVideoFrame.?(&d.vi_out.format, d.vi_out.width, d.vi_out.height, center_frame, core).?;
    var keep_dst = false;
    defer if (!keep_dst) zapi.freeFrame(dst_f);

    if (d.radius > 0) {
        const props = zapi.initZMap(zapi.getFramePropertiesRW(dst_f).?);
        props.setInt("BM3D_V_radius", @intCast(d.radius), .Replace);
        props.setIntArray("BM3D_V_process", &[_]i64{
            @intFromBool(d.process[0]), @intFromBool(d.process[1]), @intFromBool(d.process[2]),
        });
    }

    const num_planes: usize = @intCast(d.vi.format.numPlanes);
    var out_addr: [3]u64 = .{ 0, 0, 0 };
    var out_buf: [3]vk.Buffer = .{ .null, .null, .null };
    var out_stride: [3]u32 = .{ 0, 0, 0 };
    var out_fill_bytes: [3]u64 = .{ 0, 0, 0 };
    var i2f_grid: [3]dispatch.Grid2D = .{ .{ .x = 0, .y = 1 }, .{ .x = 0, .y = 1 }, .{ .x = 0, .y = 1 } };
    for (0..num_planes) |p| {
        if (!d.process[p] and (d.radius == 0 or !d.zero_init)) continue;
        const pi: c_int = @intCast(p);
        const ph: usize = @intCast(zapi.getFrameHeight(dst_f, pi));
        const op = vkutil.resolveGpuPlane(ctx, zapi, dst_f, pi, 4);
        out_addr[p] = op.addr;
        out_buf[p] = op.buffer;
        out_stride[p] = op.stride_elems;
        out_fill_bytes[p] = @as(u64, op.stride_bytes) * @as(u64, ph);
        if (d.radius > 0 and !d.raw_i32 and d.process[p]) {
            const count: u64 = out_fill_bytes[p] / 4;
            i2f_grid[p] = dispatch.tile1D(
                dispatch.ceilDivU64(count, 256),
                ctx.caps.max_compute_work_group_count[0],
                ctx.caps.max_compute_work_group_count[1],
                256,
            ) catch {
                zapi.setFilterError("BM3D: conversion dispatch exceeds Vulkan compute workgroup limits.");
                return null;
            };
        }
    }

    // Build SrcEntry table for all entries on the stack (max 2 * 3 * 33 = 198 entries = 3,168 bytes).
    var host_tbl: [2 * 3 * MAX_TW]sh.SrcEntry = undefined;
    var tbl_len: usize = 0;
    for (0..d.n_entries) |ei| {
        const e = &d.entries[ei];
        for (0..n_clips) |c| {
            for (0..e.n_planes) |i| {
                const pl: c_int = @intCast(e.planes[i]);
                for (0..tw) |t| {
                    const sp = vkutil.resolveGpuPlane(ctx, zapi, frames[c][t], pl, 4);
                    host_tbl[tbl_len] = .{ .addr = sp.addr, .stride = sp.stride_elems };
                    tbl_len += 1;
                }
            }
        }
    }

    var rec = d.pool.?.acquire() catch |err| {
        ctx.logCore(.Critical, "BM3D: gpuExecAcquire failed: {}", .{err});
        vkutil.setFrameError(zapi, "BM3D: failed to begin GPU execution");
        return null;
    };
    defer rec.abandon();

    for (unique_f[0..n_uniq]) |f| rec.readsFrame(f);
    for (0..num_planes) |p| {
        if (d.process[p] or (d.radius > 0 and d.zero_init)) {
            rec.writesPlane(dst_f, @intCast(p));
        }
    }

    const scratch = vkutil.FrameScratch.createDeviceLocal(ctx, d.scratch_bytes) catch {
        vkutil.setFrameError(zapi, "BM3D: failed to allocate scratch GPU buffer");
        return null;
    };
    rec.usesBuffer(scratch.handle);

    const dev = ctx.dev;

    // 1. Upload SrcEntry table and zero i32 accumulators (scratch for radius=0, stacked dst_f for radius>0).
    const tbl_bytes = std.mem.sliceAsBytes(host_tbl[0..tbl_len]);
    dev.cmdUpdateBuffer(rec.cmd, scratch.buffer, 0, tbl_bytes.len, tbl_bytes.ptr);

    if (d.radius == 0) {
        const res_start = d.tbl_total_bytes;
        const res_len = d.scratch_bytes - res_start;
        dev.cmdFillBuffer(rec.cmd, scratch.buffer, res_start, res_len, 0);
    } else {
        for (0..num_planes) |p| {
            if (d.process[p] or d.zero_init) {
                dev.cmdFillBuffer(rec.cmd, out_buf[p], 0, out_fill_bytes[p], 0);
            }
        }
    }
    vkutil.cmdTransferToComputeBarrier(ctx, rec.cmd);

    // 2. Dispatch BM3D collaborative filtering kernel for each entry.
    for (0..d.n_entries) |ei| {
        const e = &d.entries[ei];
        var res_addrs: [3]u64 = .{ 0, 0, 0 };
        var res_strides: [3]u32 = .{ 0, 0, 0 };
        if (d.radius == 0) {
            for (0..e.n_planes) |i| {
                res_addrs[i] = scratch.address + e.res_off_r0[i];
                res_strides[i] = e.res_stride_r0;
            }
        } else {
            for (0..e.n_planes) |i| {
                const pl = e.planes[i];
                res_addrs[i] = out_addr[pl];
                res_strides[i] = out_stride[pl];
            }
        }
        dispatchBm3dEntry(d, ctx, rec.cmd, e, scratch.address, res_addrs, res_strides);
    }

    // 3. Finalize: `aggregate` (radius == 0) or in-place `res_i2f` (radius > 0).
    if (d.radius == 0) {
        vkutil.cmdComputeBarrier(ctx, rec.cmd);
        dev.cmdBindPipeline(rec.cmd, .compute, d.pipe_agg);
        for (0..d.n_entries) |ei| {
            const e = &d.entries[ei];
            for (0..e.n_planes) |i| {
                const pl = e.planes[i];
                if (!d.process[pl]) continue;
                const push = sh.AuxPush{
                    .dst_addr = out_addr[pl],
                    .src_addr = scratch.address + e.res_off_r0[i],
                    .width = e.w,
                    .height = e.h,
                    .dst_stride = out_stride[pl],
                    .src_stride = e.res_stride_r0,
                    .count_or_tw = 0,
                    .fp_inv_scale = d.fp_inv_scale,
                };
                vkutil.pushConstants(ctx, rec.cmd, d.layout_aux, push);
                dev.cmdDispatch(rec.cmd, vkutil.ceilDiv(e.w, 128), vkutil.ceilDiv(e.h, 8), 1);
            }
        }
    } else if (!d.raw_i32) {
        vkutil.cmdComputeRWBarrier(ctx, rec.cmd);
        dev.cmdBindPipeline(rec.cmd, .compute, d.pipe_i2f);
        for (0..num_planes) |p| {
            if (!d.process[p]) continue;
            const count: u32 = @intCast(out_fill_bytes[p] / 4);
            const push = sh.AuxPush{
                .dst_addr = out_addr[p],
                .src_addr = 0,
                .width = 0,
                .height = 0,
                .dst_stride = 0,
                .src_stride = 0,
                .count_or_tw = count,
                .fp_inv_scale = d.fp_inv_scale,
            };
            vkutil.pushConstants(ctx, rec.cmd, d.layout_aux, push);
            if (@import("builtin").mode == .debug and i2f_grid[p].y > 1) {
                std.log.warn("BM3D multi-row res_i2f dispatch: plane={d} grid={d}x{d}", .{ p, i2f_grid[p].x, i2f_grid[p].y });
            }
            dev.cmdDispatch(rec.cmd, i2f_grid[p].x, i2f_grid[p].y, 1);
        }
    }

    _ = rec.submit() catch |err| {
        ctx.logCore(.Critical, "BM3D: gpuExecSubmit failed: {}", .{err});
        vkutil.setFrameError(zapi, "BM3D: GPU submission failed");
        return null;
    };

    keep_dst = true;
    return dst_f;
}

fn ensureSlotBuffer(ctx: *const vkctx.VkCtx, slot: *AccSlot, slot_bytes: u64) bool {
    if (slot.buf != null) return true;
    const s = vkutil.FrameScratch.createDeviceLocal(ctx, slot_bytes) catch return false;
    slot.buf = s.handle;
    slot.vk_buf = s.buffer;
    slot.addr = s.address;
    return true;
}

fn fusedGetFrame(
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

    const r: i32 = @intCast(d.radius);
    const ni: i32 = @intCast(n);
    const nf: i32 = d.vi.numFrames;

    if (activation_reason == .Initial) {
        var i: i32 = @max(ni - 2 * r, 0);
        const end: i32 = @min(ni + 2 * r, nf - 1);
        while (i <= end) : (i += 1) {
            zapi.requestFrameFilter(@intCast(i), d.node);
            if (d.ref_node) |rn| {
                if (!d.self_ref) zapi.requestFrameFilter(@intCast(i), rn);
            }
        }
        return null;
    }
    if (activation_reason != .AllFramesReady) return null;

    const tw: usize = d.tw;
    var uniq_k: [MAX_TW]i32 = undefined;
    var t_to_uniq: [MAX_TW]usize = undefined;
    var n_uniq_k: usize = 0;
    for (0..tw) |t| {
        const k: i32 = @min(@max(ni - r + @as(i32, @intCast(t)), 0), nf - 1);
        if (n_uniq_k > 0 and uniq_k[n_uniq_k - 1] == k) {
            t_to_uniq[t] = n_uniq_k - 1;
        } else {
            t_to_uniq[t] = n_uniq_k;
            uniq_k[n_uniq_k] = k;
            n_uniq_k += 1;
        }
    }

    var slot_idx: [MAX_TW]usize = undefined;
    var slot_load: [MAX_TW]bool = undefined;
    var slot_pub: [MAX_TW]bool = @splat(false);
    d.acc_cache.acquire(uniq_k[0..n_uniq_k], slot_idx[0..n_uniq_k], slot_load[0..n_uniq_k]);
    defer {
        for (0..n_uniq_k) |ui| {
            if (slot_load[ui] and !slot_pub[ui]) d.acc_cache.abandon(slot_idx[ui]);
        }
        d.acc_cache.release(slot_idx[0..n_uniq_k]);
    }

    const ctx = d.ctx.?;
    var n_miss: usize = 0;
    for (0..n_uniq_k) |ui| {
        if (!slot_load[ui]) continue;
        if (!ensureSlotBuffer(ctx, &d.acc_cache.slots[slot_idx[ui]], d.acc_cache.slot_bytes)) {
            vkutil.setFrameError(zapi, "BM3Dv2: failed to allocate accumulator GPU buffer");
            return null;
        }
        n_miss += 1;
    }

    // Fetch each needed source (and ref) frame at most once across `[lo .. hi]`.
    const MAX_WIN: usize = 2 * MAX_TW - 1; // 65
    const lo: i32 = @max(ni - 2 * r, 0);
    const hi: i32 = @min(ni + 2 * r, nf - 1);
    const win_len: usize = @intCast(hi - lo + 1);
    var src_win: [MAX_WIN]?*const vs.Frame = @splat(null);
    var ref_win: [MAX_WIN]?*const vs.Frame = @splat(null);
    var read_f: [2 * MAX_WIN]*const vs.Frame = undefined;
    var n_read_f: usize = 0;
    defer {
        for (0..win_len) |wi| {
            if (src_win[wi]) |f| zapi.freeFrame(f);
            if (ref_win[wi]) |f| zapi.freeFrame(f);
        }
    }

    // Fetch center frame `n` for zero-copy plane aliasing & frame properties.
    const center_wi: usize = @intCast(ni - lo);
    const src_f = zapi.getFrameFilter(n, d.node) orelse return null;
    src_win[center_wi] = src_f;

    // Fetch only input frames actually read by missing `bm3d(k)` slots.
    if (n_miss > 0) {
        var read_src_mask: [MAX_WIN]bool = @splat(false);
        for (0..n_uniq_k) |ui| {
            if (!slot_load[ui]) continue;
            const k = uniq_k[ui];
            for (0..tw) |t| {
                const idx: i32 = @min(@max(k - r + @as(i32, @intCast(t)), 0), nf - 1);
                const wi: usize = @intCast(idx - lo);
                if (!read_src_mask[wi]) {
                    read_src_mask[wi] = true;
                    const sf = src_win[wi] orelse blk: {
                        const got = zapi.getFrameFilter(@intCast(idx), d.node) orelse return null;
                        src_win[wi] = got;
                        break :blk got;
                    };
                    read_f[n_read_f] = sf;
                    n_read_f += 1;
                    if (d.final and !d.self_ref) {
                        const rf = zapi.getFrameFilter(@intCast(idx), d.ref_node) orelse return null;
                        ref_win[wi] = rf;
                        read_f[n_read_f] = rf;
                        n_read_f += 1;
                    }
                }
            }
        }
    }

    const dst_f = vkutil.allocOutputFrame(
        ctx,
        vsapi.?,
        core,
        &d.vi,
        src_f,
        d.process,
        d.all_processed,
    );
    var keep_dst = false;
    defer if (!keep_dst) zapi.freeFrame(dst_f);

    const num_planes: usize = @intCast(d.vi.format.numPlanes);
    var host_vagg: [3 * MAX_TW]sh.VaggEntry = undefined;
    var vagg_off: [3]u64 = .{ 0, 0, 0 };
    var vagg_len: usize = 0;
    var out_addr: [3]u64 = .{ 0, 0, 0 };
    var out_stride: [3]u32 = .{ 0, 0, 0 };
    var pw: [3]u32 = .{ 0, 0, 0 };
    var ph: [3]u32 = .{ 0, 0, 0 };

    for (0..num_planes) |p| {
        if (!d.process[p]) continue;
        const pi: c_int = @intCast(p);
        pw[p] = @intCast(zapi.getFrameWidth(dst_f, pi));
        ph[p] = @intCast(zapi.getFrameHeight(dst_f, pi));
        const dp = vkutil.resolveGpuPlane(ctx, zapi, dst_f, pi, 4);
        out_addr[p] = dp.addr;
        out_stride[p] = dp.stride_elems;

        vagg_off[p] = vagg_len * @sizeOf(sh.VaggEntry);
        for (0..tw) |t| {
            const s = &d.acc_cache.slots[slot_idx[t_to_uniq[t]]];
            host_vagg[vagg_len] = .{
                .addr = s.addr + d.acc_cache.plane_off[p],
                .stride = d.acc_cache.plane_stride[p],
                .z = aggZ(t, ni, nf, r),
            };
            vagg_len += 1;
        }
    }

    var rec = d.pool.?.acquire() catch |err| {
        ctx.logCore(.Critical, "BM3Dv2: gpuExecAcquire failed: {}", .{err});
        vkutil.setFrameError(zapi, "BM3Dv2: failed to begin GPU execution");
        return null;
    };
    defer rec.abandon();

    for (read_f[0..n_read_f]) |f| rec.readsFrame(f);
    for (0..num_planes) |p| {
        if (d.process[p]) rec.writesPlane(dst_f, @intCast(p));
    }

    const vagg_bytes = std.mem.sliceAsBytes(host_vagg[0..vagg_len]);
    const vagg_scratch_sz: u64 = @max(std.mem.alignForward(usize, vagg_bytes.len, 256), 256);
    const total_scratch_sz: u64 = @as(u64, n_miss) * d.tbl_total_bytes + vagg_scratch_sz;
    const scratch = vkutil.FrameScratch.createDeviceLocal(ctx, total_scratch_sz) catch {
        vkutil.setFrameError(zapi, "BM3Dv2: failed to allocate scratch GPU buffer");
        return null;
    };
    rec.usesBuffer(scratch.handle);

    const dev = ctx.dev;
    const vagg_tbl_base: u64 = @as(u64, n_miss) * d.tbl_total_bytes;
    dev.cmdUpdateBuffer(rec.cmd, scratch.buffer, vagg_tbl_base, vagg_bytes.len, vagg_bytes.ptr);

    if (n_miss > 0) {
        const n_clips: usize = if (d.final) 2 else 1;
        var miss_idx: usize = 0;
        var host_tbl: [2 * 3 * MAX_TW]sh.SrcEntry = undefined;
        var miss_ui: [MAX_TW]usize = undefined;

        for (0..n_uniq_k) |ui| {
            if (!slot_load[ui]) continue;
            const k = uniq_k[ui];
            var tbl_len: usize = 0;
            for (0..d.n_entries) |ei| {
                const e = &d.entries[ei];
                for (0..n_clips) |c| {
                    for (0..e.n_planes) |i| {
                        const pl: c_int = @intCast(e.planes[i]);
                        for (0..tw) |t| {
                            const idx: i32 = @min(@max(k - r + @as(i32, @intCast(t)), 0), nf - 1);
                            const wi: usize = @intCast(idx - lo);
                            const f: *const vs.Frame = if (d.final and c == 0 and !d.self_ref)
                                ref_win[wi].?
                            else
                                src_win[wi].?;
                            const sp = vkutil.resolveGpuPlane(ctx, zapi, f, pl, 4);
                            host_tbl[tbl_len] = .{ .addr = sp.addr, .stride = sp.stride_elems };
                            tbl_len += 1;
                        }
                    }
                }
            }
            const tbl_bytes = std.mem.sliceAsBytes(host_tbl[0..tbl_len]);
            dev.cmdUpdateBuffer(rec.cmd, scratch.buffer, @as(u64, miss_idx) * d.tbl_total_bytes, tbl_bytes.len, tbl_bytes.ptr);
            miss_ui[miss_idx] = ui;
            miss_idx += 1;
        }

        var pre_fill: [MAX_TW]vk.BufferMemoryBarrier2 = undefined;
        for (0..n_miss) |mi| {
            const s = &d.acc_cache.slots[slot_idx[miss_ui[mi]]];
            pre_fill[mi] = bufBarrier(
                s.vk_buf,
                d.acc_cache.slot_bytes,
                .{ .compute_shader = true, .all_transfer = true },
                .{ .shader_storage_read = true, .shader_storage_write = true, .transfer_write = true },
                .{ .all_transfer = true },
                .{ .transfer_write = true },
            );
        }
        cmdBuffersBarrier(ctx, rec.cmd, pre_fill[0..n_miss]);
        for (0..n_miss) |mi| {
            const s = &d.acc_cache.slots[slot_idx[miss_ui[mi]]];
            dev.cmdFillBuffer(rec.cmd, s.vk_buf, 0, d.acc_cache.slot_bytes, 0);
        }
        var post_fill: [MAX_TW + 1]vk.BufferMemoryBarrier2 = undefined;
        post_fill[0] = bufBarrier(
            scratch.buffer,
            total_scratch_sz,
            .{ .all_transfer = true },
            .{ .transfer_write = true },
            .{ .compute_shader = true },
            .{ .shader_storage_read = true },
        );
        for (0..n_miss) |mi| {
            const s = &d.acc_cache.slots[slot_idx[miss_ui[mi]]];
            post_fill[1 + mi] = bufBarrier(
                s.vk_buf,
                d.acc_cache.slot_bytes,
                .{ .all_transfer = true },
                .{ .transfer_write = true },
                .{ .compute_shader = true },
                .{ .shader_storage_read = true, .shader_storage_write = true },
            );
        }
        cmdBuffersBarrier(ctx, rec.cmd, post_fill[0 .. 1 + n_miss]);

        for (0..n_miss) |mi| {
            const s = &d.acc_cache.slots[slot_idx[miss_ui[mi]]];
            const tbl_base: u64 = scratch.address + @as(u64, mi) * d.tbl_total_bytes;
            for (0..d.n_entries) |ei| {
                const e = &d.entries[ei];
                var res_addrs: [3]u64 = .{ 0, 0, 0 };
                var res_strides: [3]u32 = .{ 0, 0, 0 };
                for (0..e.n_planes) |i| {
                    const pl = e.planes[i];
                    if (!d.process[pl]) continue;
                    res_addrs[i] = s.addr + d.acc_cache.plane_off[pl];
                    res_strides[i] = d.acc_cache.plane_stride[pl];
                }
                dispatchBm3dEntry(d, ctx, rec.cmd, e, tbl_base, res_addrs, res_strides);
            }
        }
        var post_bm3d: [MAX_TW]vk.BufferMemoryBarrier2 = undefined;
        for (0..n_miss) |mi| {
            const s = &d.acc_cache.slots[slot_idx[miss_ui[mi]]];
            post_bm3d[mi] = bufBarrier(
                s.vk_buf,
                d.acc_cache.slot_bytes,
                .{ .compute_shader = true },
                .{ .shader_storage_write = true },
                .{ .compute_shader = true },
                .{ .shader_storage_read = true },
            );
        }
        cmdBuffersBarrier(ctx, rec.cmd, post_bm3d[0..n_miss]);
    } else {
        const scratch_b = [_]vk.BufferMemoryBarrier2{bufBarrier(
            scratch.buffer,
            total_scratch_sz,
            .{ .all_transfer = true },
            .{ .transfer_write = true },
            .{ .compute_shader = true },
            .{ .shader_storage_read = true },
        )};
        cmdBuffersBarrier(ctx, rec.cmd, &scratch_b);
    }

    dev.cmdBindPipeline(rec.cmd, .compute, d.pipe_vagg);
    for (0..num_planes) |p| {
        if (!d.process[p]) continue;
        const push = sh.AuxPush{
            .dst_addr = out_addr[p],
            .src_addr = scratch.address + vagg_tbl_base + vagg_off[p],
            .width = pw[p],
            .height = ph[p],
            .dst_stride = out_stride[p],
            .src_stride = 0,
            .count_or_tw = d.tw,
            .fp_inv_scale = 0.0,
        };
        vkutil.pushConstants(ctx, rec.cmd, d.layout_aux, push);
        dev.cmdDispatch(rec.cmd, vkutil.ceilDiv(pw[p], 128), vkutil.ceilDiv(ph[p], 8), 1);
    }

    _ = rec.submit() catch |err| {
        ctx.logCore(.Critical, "BM3Dv2: gpuExecSubmit failed: {}", .{err});
        vkutil.setFrameError(zapi, "BM3Dv2: GPU submission failed");
        return null;
    };

    for (0..n_uniq_k) |ui| {
        if (slot_load[ui]) {
            d.acc_cache.publish(slot_idx[ui]);
            slot_pub[ui] = true;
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

inline fn failCreate(map_out: anytype, msg: [:0]const u8) bool {
    map_out.setError(msg);
    return false;
}

fn planeActive(raw_sigma: f32) bool {
    return !(raw_sigma < math.floatEps(f32));
}

fn makeEntry(
    pw: i32,
    ph: i32,
    n_planes: u32,
    planes: [3]u8,
    sigma: [3]f32,
    block_step: i32,
    bm_range: i32,
    ps_num: i32,
    ps_range: i32,
    bm_error: BmError,
    t2d: Transform,
    t1d: Transform,
    tbl_off: u64,
) Entry {
    const w: u32 = @intCast(pw);
    const h: u32 = @intCast(ph);
    const res_st: u32 = std.mem.alignForward(u32, w, 16);
    return .{
        .w = w,
        .h = h,
        .res_stride_r0 = res_st,
        .n_planes = n_planes,
        .planes = planes,
        .sigma = sigma,
        .block_step = @intCast(block_step),
        .bm_range = @intCast(bm_range),
        .ps_num = @intCast(ps_num),
        .ps_range = @intCast(ps_range),
        .bm_error = bm_error,
        .t2d = t2d,
        .t1d = t1d,
        .tbl_off = tbl_off,
        .res_bytes_r0 = @as(u64, res_st) * @as(u64, h) * 2 * 4,
    };
}

fn createBm3dImpl(
    in: ?*const vs.Map,
    out: ?*vs.Map,
    core: ?*vs.Core,
    vsapi: ?*const vs.API,
    raw_i32: bool,
    try_fused: bool,
) bool {
    var d: Data = .{ .raw_i32 = raw_i32 };
    var keep = false;
    defer if (!keep) d.deinit(vsapi.?);

    const zapi = ZAPI.init(vsapi, core, null);
    const map_in = zapi.initZMap(in);
    const map_out = zapi.initZMap(out);

    d.node, const vi_ptr = map_in.getNodeVi("clip").?;

    d.vi = vi_ptr.*;
    const fmt = d.vi.format;
    if (d.vi.width <= 0 or d.vi.height <= 0 or fmt.sampleType != .Float or fmt.bitsPerSample != 32) {
        return failCreate(map_out, "BM3D: only constant format 32 bit float input supported.");
    }

    if (map_in.getNode("ref")) |rn| {
        d.ref_node = rn;
        d.self_ref = (rn == d.node);
        const rvi = zapi.getVideoInfo(rn);
        if (!rvi.format.isSame(&fmt)) {
            return failCreate(map_out, "BM3D: \"ref\" must be of the same format as \"clip\".");
        }
        if (rvi.width != d.vi.width or rvi.height != d.vi.height) {
            return failCreate(map_out, "BM3D: \"ref\" must be of the same dimensions as \"clip\".");
        }
        if (rvi.numFrames != d.vi.numFrames) {
            return failCreate(map_out, "BM3D: \"ref\" must be of the same number of frames as \"clip\".");
        }
        d.final = true;
    }

    var sigma = vkutil.perPlane(f32, map_in, "sigma", 3.0);
    for (sigma) |sv| {
        if (!(sv >= 0) or !math.isFinite(sv)) return failCreate(map_out, "BM3D: \"sigma\" must be a finite value >= 0.");
    }
    for (0..3) |i| d.process[i] = planeActive(sigma[i]);

    // Exact f32 of stepwise C++ product (matches BM3DCUDA).
    // Disabled planes receive exact +0.0 as the device skip sentinel so the kernel never
    // re-thresholds the scaled sigma against FLT_EPSILON.
    const sigma_factor: f32 = if (d.final)
        @bitCast(@as(u32, 0x3e40c0c1))
    else
        @bitCast(@as(u32, 0x3f021bb6));
    for (0..3) |i| {
        sigma[i] = if (d.process[i]) sigma[i] * sigma_factor else 0.0;
    }

    const block_step = vkutil.perPlane(i32, map_in, "block_step", 8);
    for (block_step) |v| {
        if (v <= 0 or v > 8) return failCreate(map_out, "BM3D: \"block_step\" must be in range [1, 8].");
    }
    const bm_range = vkutil.perPlane(i32, map_in, "bm_range", 9);
    for (bm_range) |v| {
        if (v <= 0) return failCreate(map_out, "BM3D: \"bm_range\" must be positive.");
        if (v > 64) return failCreate(map_out, "BM3D: \"bm_range\" must be <= 64.");
    }
    const ps_num = vkutil.perPlane(i32, map_in, "ps_num", 2);
    for (ps_num) |v| {
        if (v <= 0 or v > 8) return failCreate(map_out, "BM3D: \"ps_num\" must be in range [1, 8].");
    }
    const ps_range = vkutil.perPlane(i32, map_in, "ps_range", 4);
    for (ps_range) |v| {
        if (v <= 0) return failCreate(map_out, "BM3D: \"ps_range\" must be positive.");
        if (v > 64) return failCreate(map_out, "BM3D: \"ps_range\" must be <= 64.");
    }

    const radius = map_in.get(i32, "radius") orelse 0;
    if (radius < 0) return failCreate(map_out, "BM3D: \"radius\" must be non-negative.");
    if (radius > MAX_RADIUS) return failCreate(map_out, "BM3D: \"radius\" must be <= 16.");
    d.radius = @intCast(radius);
    d.tw = @intCast(2 * radius + 1);

    const chroma = map_in.get(bool, "chroma") orelse false;
    if (chroma and (fmt.colorFamily != .YUV or fmt.subSamplingW != 0 or fmt.subSamplingH != 0)) {
        return failCreate(map_out, "BM3D: clip format must be YUV444 when \"chroma\" is true.");
    }

    d.zero_init = map_in.get(bool, "zero_init") orelse true;
    if (!d.zero_init and d.radius > 0 and
        !(d.process[0] and (fmt.numPlanes < 2 or (d.process[1] and d.process[2]))))
    {
        return failCreate(map_out, "BM3D: zero_init=False would leave the unprocessed planes of the stacked output uninitialized.");
    }

    const extractor_exp = map_in.get(i32, "extractor_exp") orelse 0;
    if (extractor_exp < 0 or extractor_exp > 10) {
        return failCreate(map_out, "BM3D: \"extractor_exp\" must be 0..10.");
    }

    var bm_error: [3]BmError = .{ .ssd, .ssd, .ssd };
    var t2d: [3]Transform = .{ .dct, .dct, .dct };
    var t1d: [3]Transform = .{ .dct, .dct, .dct };
    for (0..3) |i| {
        if (map_in.getAt([]const u8, "bm_error_s", i)) |sv| {
            bm_error[i] = BmError.parse(sv) orelse return failCreate(map_out, "BM3D: invalid \"bm_error_s\".");
        } else if (i > 0) bm_error[i] = bm_error[i - 1];
        if (map_in.getAt([]const u8, "transform_2d_s", i)) |sv| {
            t2d[i] = Transform.parse(sv) orelse return failCreate(map_out, "BM3D: invalid \"transform_2d_s\".");
        } else if (i > 0) t2d[i] = t2d[i - 1];
        if (map_in.getAt([]const u8, "transform_1d_s", i)) |sv| {
            t1d[i] = Transform.parse(sv) orelse return failCreate(map_out, "BM3D: invalid \"transform_1d_s\".");
        } else if (i > 0) t1d[i] = t1d[i - 1];
    }

    const num_planes: usize = @intCast(fmt.numPlanes);
    var any_proc = false;
    d.all_processed = true;
    for (0..num_planes) |i| {
        if (d.process[i]) any_proc = true else d.all_processed = false;
    }
    if (!any_proc) return failCreate(map_out, "BM3D: all planes have sigma < FLT_EPSILON (nothing to process).");

    const sub_w: u5 = @intCast(fmt.subSamplingW);
    const sub_h: u5 = @intCast(fmt.subSamplingH);
    const n_clips: u64 = if (d.final) 2 else 1;

    var tbl_off: u64 = 0;
    var min_bs: i32 = 8;
    var max_bmr: i32 = 0;

    if (chroma) {
        if (d.vi.width < 8 or d.vi.height < 8) return failCreate(map_out, "BM3D: every processed plane must be at least 8x8.");
        if (!sh.fitsPackedCoords(d.vi.width, d.vi.height))
            return failCreate(map_out, "BM3D: processed plane exceeds 16-bit patch coordinate limit (max 65543).");
        d.entries[0] = makeEntry(
            d.vi.width,
            d.vi.height,
            3,
            .{ 0, 1, 2 },
            sigma,
            block_step[0],
            bm_range[0],
            ps_num[0],
            ps_range[0],
            bm_error[0],
            t2d[0],
            t1d[0],
            0,
        );
        tbl_off = n_clips * 3 * d.tw * @sizeOf(sh.SrcEntry);
        min_bs = @min(min_bs, block_step[0]);
        max_bmr = @max(max_bmr, bm_range[0]);
        d.n_entries = 1;
    } else {
        for (0..num_planes) |p| {
            if (!d.process[p]) continue;
            const pw: i32 = if (p == 0) d.vi.width else d.vi.width >> sub_w;
            const ph: i32 = if (p == 0) d.vi.height else d.vi.height >> sub_h;
            if (pw < 8 or ph < 8) return failCreate(map_out, "BM3D: every processed plane must be at least 8x8.");
            if (!sh.fitsPackedCoords(pw, ph))
                return failCreate(map_out, "BM3D: processed plane exceeds 16-bit patch coordinate limit (max 65543).");
            d.entries[d.n_entries] = makeEntry(
                pw,
                ph,
                1,
                .{ @intCast(p), 0, 0 },
                .{ sigma[p], sigma[p], sigma[p] },
                block_step[p],
                bm_range[p],
                ps_num[p],
                ps_range[p],
                bm_error[p],
                t2d[p],
                t1d[p],
                tbl_off,
            );
            tbl_off += n_clips * d.tw * @sizeOf(sh.SrcEntry);
            min_bs = @min(min_bs, block_step[p]);
            max_bmr = @max(max_bmr, bm_range[p]);
            d.n_entries += 1;
        }
    }

    d.vi_out = d.vi;
    if (d.radius > 0) {
        const mult: i64 = 2 * @as(i64, d.tw);
        if (@as(i64, d.vi.height) * mult > math.maxInt(i32)) {
            return failCreate(map_out, "BM3D: clip too tall for the stacked output.");
        }
        d.vi_out.height = @intCast(@as(i64, d.vi.height) * mult);
    }
    if (!vkutil.checkVideoInfoFitsU32(&d.vi_out)) {
        return failCreate(map_out, "BM3D: plane exceeds 4 GiB addressing limit.");
    }

    // Align scratch buffer: [SrcEntry tables (256B aligned)] + [radius==0 i32 accumulators].
    d.tbl_total_bytes = std.mem.alignForward(u64, tbl_off, 256);
    d.scratch_bytes = d.tbl_total_bytes;
    if (d.radius == 0) {
        for (0..d.n_entries) |ei| {
            const e = &d.entries[ei];
            for (0..e.n_planes) |i| {
                if (!d.process[e.planes[i]]) continue;
                d.scratch_bytes = std.mem.alignForward(u64, d.scratch_bytes, 256);
                e.res_off_r0[i] = d.scratch_bytes;
                d.scratch_bytes += e.res_bytes_r0;
            }
        }
    }
    if (d.scratch_bytes == 0) d.scratch_bytes = 256;

    // Power-of-2 fixed-point scale for hardware i32 atomic_add (exact inverse multiply).
    var fp_exp: i32 = if (min_bs >= 8) 23 else if (min_bs >= 4) 21 else if (min_bs >= 2) 19 else 18;
    if (max_bmr > 16) fp_exp -= 2;
    d.fp_scale = math.ldexp(@as(f32, 1.0), fp_exp);
    d.fp_inv_scale = math.ldexp(@as(f32, 1.0), -fp_exp);

    const ctx = vkctx.acquire(core.?, vsapi.?) catch {
        vkutil.setCreateError(map_out, "BM3D: failed to initialize Vulkan context");
        return false;
    };
    d.ctx = ctx;

    if (ctx.caps.max_shared_mem < sh.total_smem_bytes) {
        return failCreate(map_out, "BM3D: Vulkan device has insufficient compute shared memory.");
    }
    if (ctx.caps.min_subgroup_size > 32 or ctx.caps.max_subgroup_size < 32) {
        return failCreate(map_out, "BM3D: Vulkan device does not support 32-lane compute subgroups.");
    }

    // Decide whether BM3Dv2(radius > 0) can use an internal fixed-size accumulator pool (avoids
    // VapourSynth frame-cache churn & WDDM per-frame allocations on large stacked frames).
    var use_fused = false;
    if (try_fused and d.radius > 0) {
        var plane_off: [3]u64 = .{ 0, 0, 0 };
        var plane_stride: [3]u32 = .{ 0, 0, 0 };
        var slot_bytes: u64 = 0;
        var fits_u32 = true;
        for (0..num_planes) |p| {
            if (!d.process[p]) continue;
            const pw: u32 = @intCast(if (p == 0) d.vi.width else d.vi.width >> sub_w);
            const ph: u32 = @intCast(if (p == 0) d.vi.height else d.vi.height >> sub_h);
            const st: u32 = std.mem.alignForward(u32, pw, 16);
            const stacked_h: usize = @as(usize, ph) * 2 * @as(usize, d.tw);
            if (!vkutil.checkPlaneFitsU32(@as(usize, st) * 4, stacked_h)) {
                fits_u32 = false;
                break;
            }
            slot_bytes = std.mem.alignForward(u64, slot_bytes, 256);
            plane_off[p] = slot_bytes;
            plane_stride[p] = st;
            slot_bytes += @as(u64, st) * @as(u64, @intCast(stacked_h)) * 4;
        }
        if (fits_u32 and slot_bytes > 0) {
            var cinfo: vsvk.CoreInfo = .{};
            var errbuf: [256]u8 = @splat(0);
            const budget: u64 = if (ctx.vkapi.getVulkanCoreInfo.?(core, &cinfo, &errbuf, errbuf.len) == 0) blk: {
                if (cinfo.limit > 0) break :blk @intCast(cinfo.limit);
                if (cinfo.budget > 0) break :blk @intCast(cinfo.budget);
                if (cinfo.deviceMemory > 0) break :blk @intCast(cinfo.deviceMemory);
                break :blk 0;
            } else 0;
            // Each slot holds `bm3d(k)` stacked over all `tw` targets (`tw * 2` i32 planes per processed
            // plane: 50 MB at r1, 83 MB at r2 for 1080p GRAYS), so the pool dominates VRAM. `tw + 2` (one request's
            // `tw` keys plus two; requests beyond that wait in `acquire` instead of evicting) was
            // speed-neutral to slightly faster than the former `min(tw + 8, 16)` on RTX 3070 Ti / 4080 / 5060 /
            // 5090 (0.99-1.05x, GPU-resident chains), while cutting per-instance VRAM by ~40% (r2: 1.5 -> 0.9 GB)
            // and removing the VRAM cliff that 2-4 chained temporal instances hit on 8 GB cards.
            const num_slots: usize = @as(usize, d.tw) + 2;
            const cap_bytes: u64 = if (budget > 0) budget / 4 else 1024 * 1024 * 1024;
            const max_by_vram: usize = @intCast(@min(cap_bytes / slot_bytes, 64));
            if (max_by_vram >= num_slots) {
                d.acc_cache = AccCache.init(num_slots, slot_bytes, plane_off, plane_stride) catch return failCreate(map_out, "BM3Dv2: out of memory.");
                use_fused = true;
                d.vi_out = d.vi;
            }
        }
    }

    d.pool = vkutil.ExecPool.init(ctx, .compute) catch {
        vkutil.setCreateError(map_out, "BM3D: failed to create GPU exec pool");
        return false;
    };
    d.layout_bm3d = ctx.createPushOnlyLayout(@sizeOf(sh.Bm3dPush)) catch return failCreate(map_out, "BM3D: failed to create bm3d pipeline layout.");
    d.layout_aux = ctx.createPushOnlyLayout(@sizeOf(sh.AuxPush)) catch return failCreate(map_out, "BM3D: failed to create aux pipeline layout.");

    // Deduplicate BM3D pipelines by (bm_error, t2d, t1d) across entries.
    var pipe_specs: [3]Bm3dSpecData = undefined;
    for (0..d.n_entries) |ei| {
        const e = &d.entries[ei];
        const spec_data = Bm3dSpecData{
            .temporal = @intFromBool(d.radius > 0),
            .chroma = @intFromBool(chroma),
            .final_pass = @intFromBool(d.final),
            .bm_error = @backingInt(e.bm_error),
            .t2d = @backingInt(e.t2d),
            .t1d = @backingInt(e.t1d),
        };
        var found: ?usize = null;
        for (0..d.n_pipes) |pi| {
            if (std.meta.eql(pipe_specs[pi], spec_data)) {
                found = pi;
                break;
            }
        }
        if (found) |pi| {
            e.pipe_idx = pi;
            continue;
        }
        const spec_info = vkutil.specInfo(Bm3dSpecData, &spec_data);
        d.pipes_bm3d[d.n_pipes] = ctx.createComputePipeline(.{
            .spv = spv_bm3d,
            .entry = "bm3d",
            .layout = d.layout_bm3d,
            .spec_info = &spec_info,
            .required_subgroup_size = 32,
            .debug_label = "bm3d",
        }) catch return failCreate(map_out, "BM3D: failed to create bm3d compute pipeline.");
        pipe_specs[d.n_pipes] = spec_data;
        e.pipe_idx = d.n_pipes;
        d.n_pipes += 1;
    }

    if (d.radius == 0) {
        d.pipe_agg = ctx.createComputePipeline(.{
            .spv = spv_aux,
            .entry = "aggregate",
            .layout = d.layout_aux,
            .debug_label = "bm3d_aggregate",
        }) catch return failCreate(map_out, "BM3D: failed to create aggregate compute pipeline.");
    } else if (use_fused) {
        d.pipe_vagg = ctx.createComputePipeline(.{
            .spv = spv_aux,
            .entry = "vaggregate_i32_vec4",
            .layout = d.layout_aux,
            .debug_label = "bm3d_vaggregate_i32_vec4",
        }) catch return failCreate(map_out, "BM3Dv2: failed to create vaggregate compute pipeline.");
    } else if (!d.raw_i32) {
        d.pipe_i2f = ctx.createComputePipeline(.{
            .spv = spv_aux,
            .entry = "res_i2f",
            .layout = d.layout_aux,
            .debug_label = "bm3d_res_i2f",
        }) catch return failCreate(map_out, "BM3D: failed to create res_i2f compute pipeline.");
    }

    const data = allocator.create(Data) catch return failCreate(map_out, "BM3D: out of memory.");
    data.* = d;
    keep = true;

    var dep_buf: [2]vs.FilterDependency = undefined;
    var ndeps: usize = 0;
    const rp: vs.RequestPattern = if (data.radius > 0) .General else .StrictSpatial;
    dep_buf[ndeps] = .{ .source = data.node, .requestPattern = rp };
    ndeps += 1;
    if (data.ref_node) |rn| {
        if (!data.self_ref) {
            dep_buf[ndeps] = .{ .source = rn, .requestPattern = rp };
            ndeps += 1;
        }
    }
    const name: [:0]const u8 = if (use_fused) "BM3Dv2" else "BM3D";
    const gf: vs.FilterGetFrame = if (use_fused) &fusedGetFrame else &getFrame;
    const fm: vs.FilterMode = if (use_fused) .ParallelRequests else .Parallel;
    zapi.createVideoFilterEx(out, name, &data.vi_out, gf, free, fm, .{ .gpu_output = true }, dep_buf[0..ndeps], data);
    return use_fused;
}

// --- Native GPU VAggregate ---------------------------------------------------

const AggData = struct {
    node: ?*vs.Node = null,
    src_node: ?*vs.Node = null,
    src_vi: vs.VideoInfo = undefined,

    ctx: ?*vkctx.VkCtx = null,
    pool: ?vkutil.ExecPool = null,
    layout_aux: vk.PipelineLayout = .null,
    pipe_vagg: vk.Pipeline = .null,

    radius: u32 = 0,
    tw: u32 = 1,
    process: [3]bool = .{ false, false, false },
    all_processed: bool = false,

    fn deinit(self: *AggData, vsapi: *const vs.API) void {
        const drained = if (self.pool) |p| p.drainForTeardown() else true;
        if (drained) {
            if (self.ctx) |ctx| {
                ctx.destroyPipeline(self.pipe_vagg);
                ctx.destroyPipelineLayout(self.layout_aux);
                vkctx.release(ctx);
            }
            if (self.pool) |p| p.free();
        }
        if (self.node) |n| vsapi.freeNode.?(n);
        if (self.src_node) |sn| vsapi.freeNode.?(sn);
    }
};

fn aggGetFrame(
    n: c_int,
    activation_reason: vs.ActivationReason,
    instance_data: ?*anyopaque,
    _: ?*?*anyopaque,
    frame_ctx: ?*vs.FrameContext,
    core: ?*vs.Core,
    vsapi: ?*const vs.API,
) callconv(.c) ?*const vs.Frame {
    const d: *AggData = @ptrCast(@alignCast(instance_data));
    const zapi = ZAPI.init(vsapi, core, frame_ctx);

    const r: i32 = @intCast(d.radius);
    const ni: i32 = @intCast(n);
    const nf: i32 = d.src_vi.numFrames;

    if (activation_reason == .Initial) {
        var i: i32 = @max(ni - r, 0);
        const end: i32 = @min(ni + r, nf - 1);
        while (i <= end) : (i += 1) zapi.requestFrameFilter(@intCast(i), d.node);
        zapi.requestFrameFilter(n, d.src_node);
        return null;
    }
    if (activation_reason != .AllFramesReady) return null;

    const src_f = zapi.getFrameFilter(n, d.src_node) orelse return null;
    defer zapi.freeFrame(src_f);

    const tw: usize = d.tw;
    var stack: [MAX_TW]*const vs.Frame = undefined;
    var unique_s: [MAX_TW]*const vs.Frame = undefined;
    var n_uniq: usize = 0;
    defer for (unique_s[0..n_uniq]) |f| zapi.freeFrame(f);

    var prev_idx: c_int = -1;
    for (0..tw) |i| {
        const idx: c_int = @intCast(@min(@max(ni - r + @as(i32, @intCast(i)), 0), nf - 1));
        if (i > 0 and idx == prev_idx) {
            stack[i] = stack[i - 1];
            continue;
        }
        prev_idx = idx;
        const sf = zapi.getFrameFilter(idx, d.node) orelse return null;
        stack[i] = sf;
        unique_s[n_uniq] = sf;
        n_uniq += 1;
    }

    const ctx = d.ctx.?;
    const dst_f = vkutil.allocOutputFrame(
        ctx,
        vsapi.?,
        core,
        &d.src_vi,
        src_f,
        d.process,
        d.all_processed,
    );
    var keep_dst = false;
    defer if (!keep_dst) zapi.freeFrame(dst_f);

    const num_planes: usize = @intCast(d.src_vi.format.numPlanes);
    var host_tbl: [3 * MAX_TW]sh.VaggEntry = undefined;
    var tbl_off: [3]u64 = .{ 0, 0, 0 };
    var tbl_len: usize = 0;
    var out_addr: [3]u64 = .{ 0, 0, 0 };
    var out_stride: [3]u32 = .{ 0, 0, 0 };
    var pw: [3]u32 = .{ 0, 0, 0 };
    var ph: [3]u32 = .{ 0, 0, 0 };

    for (0..num_planes) |p| {
        if (!d.process[p]) continue;
        const pi: c_int = @intCast(p);
        pw[p] = @intCast(zapi.getFrameWidth(dst_f, pi));
        ph[p] = @intCast(zapi.getFrameHeight(dst_f, pi));
        const dp = vkutil.resolveGpuPlane(ctx, zapi, dst_f, pi, 4);
        out_addr[p] = dp.addr;
        out_stride[p] = dp.stride_elems;

        tbl_off[p] = tbl_len * @sizeOf(sh.VaggEntry);
        for (0..tw) |t| {
            const sp = vkutil.resolveGpuPlane(ctx, zapi, stack[t], pi, 4);
            host_tbl[tbl_len] = .{
                .addr = sp.addr,
                .stride = sp.stride_elems,
                .z = aggZ(t, ni, nf, r),
            };
            tbl_len += 1;
        }
    }

    var rec = d.pool.?.acquire() catch |err| {
        ctx.logCore(.Critical, "VAggregate: gpuExecAcquire failed: {}", .{err});
        vkutil.setFrameError(zapi, "VAggregate: failed to begin GPU execution");
        return null;
    };
    defer rec.abandon();

    for (unique_s[0..n_uniq]) |f| rec.readsFrame(f);
    for (0..num_planes) |p| {
        if (d.process[p]) rec.writesPlane(dst_f, @intCast(p));
    }

    const tbl_bytes = std.mem.sliceAsBytes(host_tbl[0..tbl_len]);
    const scratch_sz: u64 = @max(std.mem.alignForward(usize, tbl_bytes.len, 256), 256);
    const scratch = vkutil.FrameScratch.createDeviceLocal(ctx, scratch_sz) catch {
        vkutil.setFrameError(zapi, "VAggregate: failed to allocate scratch GPU buffer");
        return null;
    };
    rec.usesBuffer(scratch.handle);

    const dev = ctx.dev;
    dev.cmdUpdateBuffer(rec.cmd, scratch.buffer, 0, tbl_bytes.len, tbl_bytes.ptr);
    vkutil.cmdTransferToComputeBarrier(ctx, rec.cmd);

    dev.cmdBindPipeline(rec.cmd, .compute, d.pipe_vagg);
    for (0..num_planes) |p| {
        if (!d.process[p]) continue;
        const push = sh.AuxPush{
            .dst_addr = out_addr[p],
            .src_addr = scratch.address + tbl_off[p],
            .width = pw[p],
            .height = ph[p],
            .dst_stride = out_stride[p],
            .src_stride = 0,
            .count_or_tw = d.tw,
            .fp_inv_scale = 0.0,
        };
        vkutil.pushConstants(ctx, rec.cmd, d.layout_aux, push);
        dev.cmdDispatch(rec.cmd, vkutil.ceilDiv(pw[p], 32), vkutil.ceilDiv(ph[p], 8), 1);
    }

    _ = rec.submit() catch |err| {
        ctx.logCore(.Critical, "VAggregate: gpuExecSubmit failed: {}", .{err});
        vkutil.setFrameError(zapi, "VAggregate: GPU submission failed");
        return null;
    };

    keep_dst = true;
    return dst_f;
}

fn aggFree(instance_data: ?*anyopaque, _: ?*vs.Core, vsapi: ?*const vs.API) callconv(.c) void {
    const d: *AggData = @ptrCast(@alignCast(instance_data));
    d.deinit(vsapi.?);
    allocator.destroy(d);
}

fn createVAggregateImpl(in: ?*const vs.Map, out: ?*vs.Map, core: ?*vs.Core, vsapi: ?*const vs.API, raw_i32: bool) void {
    var d: AggData = .{};
    var keep = false;
    defer if (!keep) d.deinit(vsapi.?);

    const zapi = ZAPI.init(vsapi, core, null);
    const map_in = zapi.initZMap(in);
    const map_out = zapi.initZMap(out);

    d.node, const vi_ptr = map_in.getNodeVi("clip").?;
    d.src_node, const src_vi_ptr = map_in.getNodeVi("src").?;

    const vi = vi_ptr.*;
    d.src_vi = src_vi_ptr.*;

    if (d.src_vi.height <= 0 or d.src_vi.format.sampleType != .Float or d.src_vi.format.bitsPerSample != 32) {
        return map_out.setError("VAggregate: \"src\" must be 32 bit float.");
    }
    if (!vi.format.isSame(&d.src_vi.format) or vi.numFrames != d.src_vi.numFrames) {
        return map_out.setError("VAggregate: \"clip\" must have the same format and frame count as \"src\".");
    }
    const ratio = @divTrunc(vi.height, d.src_vi.height);
    if (ratio < 6 or @rem(ratio - 2, 4) != 0 or @rem(vi.height, d.src_vi.height) != 0 or
        vi.width != d.src_vi.width)
    {
        return map_out.setError("VAggregate: \"clip\" is not a BM3D stacked clip of \"src\" (radius >= 1).");
    }
    const radius = @divTrunc(ratio - 2, 4);
    if (radius > MAX_RADIUS) return map_out.setError("VAggregate: radius too large.");
    if (!vkutil.checkVideoInfoFitsU32(&vi)) {
        return map_out.setError("VAggregate: plane exceeds 4 GiB addressing limit.");
    }
    d.radius = @intCast(radius);
    d.tw = @intCast(2 * radius + 1);

    var i: usize = 0;
    while (map_in.getAt(i32, "planes", i)) |pl| : (i += 1) {
        if (pl < 0 or pl > 2) return map_out.setError("VAggregate: \"planes\" must be 0..2.");
        if (pl >= d.src_vi.format.numPlanes) return map_out.setError("VAggregate: plane index out of range.");
        d.process[@intCast(pl)] = true;
    }

    d.all_processed = true;
    for (0..@intCast(d.src_vi.format.numPlanes)) |p| {
        if (!d.process[p]) d.all_processed = false;
    }

    const ctx = vkctx.acquire(core.?, vsapi.?) catch return vkutil.setCreateError(map_out, "VAggregate: failed to initialize Vulkan context");
    d.ctx = ctx;

    d.pool = vkutil.ExecPool.init(ctx, .compute) catch return vkutil.setCreateError(map_out, "VAggregate: failed to create GPU exec pool");
    d.layout_aux = ctx.createPushOnlyLayout(@sizeOf(sh.AuxPush)) catch return map_out.setError("VAggregate: failed to create pipeline layout.");
    d.pipe_vagg = ctx.createComputePipeline(.{
        .spv = spv_aux,
        .entry = if (raw_i32) "vaggregate_i32" else "vaggregate",
        .layout = d.layout_aux,
        .debug_label = if (raw_i32) "bm3d_vaggregate_i32" else "bm3d_vaggregate",
    }) catch return map_out.setError("VAggregate: failed to create vaggregate compute pipeline.");

    const data = allocator.create(AggData) catch return map_out.setError("VAggregate: out of memory.");
    data.* = d;
    keep = true;

    var deps = [_]vs.FilterDependency{
        .{ .source = data.node, .requestPattern = .General },
        .{ .source = data.src_node, .requestPattern = .StrictSpatial },
    };
    zapi.createVideoFilterEx(out, "VAggregate", &data.src_vi, aggGetFrame, aggFree, .Parallel, .{ .gpu_output = true }, &deps, data);
}

// --- Unified BM3D (internally aggregated via fused AccCache or internal VAggregate fallback) ---

pub fn create(in: ?*const vs.Map, out: ?*vs.Map, _: ?*anyopaque, core: ?*vs.Core, vsapi: ?*const vs.API) callconv(.c) void {
    const zapi = ZAPI.init(vsapi, core, null);
    const map_in = zapi.initZMap(in);
    const map_out = zapi.initZMap(out);

    const sigma = vkutil.perPlane(f32, map_in, "sigma", 3.0);
    var proc: [3]bool = undefined;
    for (sigma, 0..) |sv, i| {
        if (!(sv >= 0) or !math.isFinite(sv)) return map_out.setError("BM3D: \"sigma\" must be a finite value >= 0.");
        proc[i] = planeActive(sv);
    }

    const src, const src_vi = map_in.getNodeVi("clip").?;
    defer zapi.freeNode(src);

    var skip = true;
    for (0..@intCast(src_vi.format.numPlanes)) |i| {
        if (proc[i]) skip = false;
    }
    if (skip) {
        _ = map_out.setNode("clip", src, .Replace);
        return;
    }

    const radius = map_in.get(i32, "radius") orelse 0;
    const bm3d_ret_raw = vsapi.?.createMap.?();
    defer vsapi.?.freeMap.?(bm3d_ret_raw);
    const used_fused = createBm3dImpl(in, bm3d_ret_raw, core, vsapi, radius > 0, radius > 0);
    const bm3d_ret = zapi.initZMap(bm3d_ret_raw);
    if (bm3d_ret.getError()) |msg| {
        return map_out.setError(msg);
    }

    if (radius == 0 or used_fused) {
        const node = bm3d_ret.getNode("clip");
        defer zapi.freeNode(node);
        _ = map_out.setNode("clip", node, .Replace);
        return;
    }

    const agg_args_raw = vsapi.?.createMap.?();
    defer vsapi.?.freeMap.?(agg_args_raw);
    const agg_args = zapi.initZMap(agg_args_raw);
    const bm3d_node = bm3d_ret.getNode("clip");
    _ = agg_args.consumeNode("clip", bm3d_node, .Replace);
    _ = agg_args.setNode("src", src, .Replace);
    for (0..@intCast(src_vi.format.numPlanes)) |i| {
        if (proc[i]) agg_args.setInt("planes", @intCast(i), .Append);
    }

    createVAggregateImpl(agg_args_raw, out, core, vsapi, true);
}
