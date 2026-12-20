//! Native Vulkan 1.4 DebandPlacebo filter (libplacebo radial debanding + dithering).
//!
//! - Registers `clip:vnode:gpu;` -> `clip:vnode:gpu;` with `ffGPUOutput`.
//! - `planes=[]` returns the input frame zero-copy without a GPU submission.
//! - Skipped planes are aliased zero-copy via `newVideoFrame2`.
//! - Uniform per-plane settings fuse same-dimension planes into a single `grid.z` dispatch
//!   (1 dispatch for YUV444/RGB, 2 dispatches in 1 command buffer for YUV420/YUV422).

const std = @import("std");
const math = std.math;
const vk = @import("vulkan");
const vapoursynth = @import("vapoursynth");
const vs = vapoursynth.vapoursynth4;
const ZAPI = vapoursynth.ZAPI;

const vkctx = @import("../vkctx.zig");
const vkutil = @import("../vkutil.zig");
const sh = @import("shared").deband;

const allocator = std.heap.c_allocator;
const spv_bytes = @embedFile("spv_deband");
const spv_lds = @embedFile("spv_deband_lds");
const spv_lds_u16 = @embedFile("spv_deband_lds_u16");

const dlut_sizeb = 6;
const dlut_size = 1 << dlut_sizeb;
const dlut_len = dlut_size * dlut_size;

// MSVC/UCRT rand() LCG (blue-noise unseeded tie-breaks, matching libplacebo).
const CrtRand = struct {
    state: u32 = 1,
    fn next(self: *CrtRand) u32 {
        self.state = self.state *% 214013 +% 2531011;
        return (self.state >> 16) & 0x7fff;
    }
};

// CRT exp/log so void-and-cluster ties get exact double bits for deterministic void-and-cluster ties.
const libm = struct {
    extern "c" fn exp(x: f64) f64;
    extern "c" fn log(x: f64) f64;
};

const u64_max_f: f64 = 18446744073709551616.0;
const bn_radius = dlut_size / 2 - 1;
const bn_middle = bn_radius | (bn_radius << dlut_sizeb);
const bn_gsize = bn_radius * 2 + 1;
const bn_gsize2 = bn_gsize * bn_gsize;

fn bnXY(x: usize, y: usize) usize {
    return x | (y << dlut_sizeb);
}

const BnCtx = struct {
    gauss: [dlut_len]u64,
    randomat: [dlut_len]u32,
    calcmat: [dlut_len]bool,
    gaussmat: [dlut_len]u64,
    unimat: [dlut_len]u32,
    rng: CrtRand,
};

fn bnMakegauss(k: *BnCtx) void {
    @memset(&k.gauss, 0);
    const sigma = -libm.log(1.5 / u64_max_f * @as(f64, bn_gsize2)) / @as(f64, bn_radius);
    var gy: usize = 0;
    while (gy <= bn_radius) : (gy += 1) {
        var gx: usize = 0;
        while (gx <= gy) : (gx += 1) {
            const cx: i64 = @as(i64, @intCast(gx)) - bn_radius;
            const cy: i64 = @as(i64, @intCast(gy)) - bn_radius;
            const sq: f64 = @floatFromInt(cx * cx + cy * cy);
            const e = libm.exp(-@sqrt(sq) * sigma);
            const v: u64 = @intFromFloat(e / @as(f64, bn_gsize2) * u64_max_f);
            const g1 = bn_gsize - 1;
            k.gauss[bnXY(gx, gy)] = v;
            k.gauss[bnXY(gy, gx)] = v;
            k.gauss[bnXY(gx, g1 - gy)] = v;
            k.gauss[bnXY(gy, g1 - gx)] = v;
            k.gauss[bnXY(g1 - gx, gy)] = v;
            k.gauss[bnXY(g1 - gy, gx)] = v;
            k.gauss[bnXY(g1 - gx, g1 - gy)] = v;
            k.gauss[bnXY(g1 - gy, g1 - gx)] = v;
        }
    }
}

fn bnSetbit(k: *BnCtx, c: usize) void {
    if (k.calcmat[c]) return;
    k.calcmat[c] = true;
    var m: usize = 0;
    var g: usize = (bn_middle + dlut_len - c) & (dlut_len - 1);
    while (g < dlut_len) : (g += 1) {
        k.gaussmat[m] += k.gauss[g];
        m += 1;
    }
    g = 0;
    while (m < dlut_len) : (m += 1) {
        k.gaussmat[m] += k.gauss[g];
        g += 1;
    }
}

fn bnGetmin(k: *BnCtx) usize {
    var min: u64 = math.maxInt(u64);
    var resnum: u32 = 0;
    for (0..dlut_len) |c| {
        if (k.calcmat[c]) continue;
        const total = k.gaussmat[c];
        if (total <= min) {
            if (total != min) {
                min = total;
                resnum = 0;
            }
            k.randomat[resnum] = @intCast(c);
            resnum += 1;
        }
    }
    if (resnum == 1) return k.randomat[0];
    if (resnum == dlut_len) return dlut_len / 2;
    return k.randomat[k.rng.next() % resnum];
}

fn generateBlueNoise(data: []f32) !void {
    const k = try allocator.create(BnCtx);
    defer allocator.destroy(k);
    k.rng = .{};
    @memset(&k.calcmat, false);
    @memset(&k.gaussmat, 0);
    bnMakegauss(k);
    for (0..dlut_len) |c| {
        const r = bnGetmin(k);
        bnSetbit(k, r);
        k.unimat[r] = @intCast(c);
    }
    for (0..dlut_size) |y| {
        for (0..dlut_size) |x| {
            data[x + y * dlut_size] = @as(f32, @floatFromInt(k.unimat[bnXY(x, y)])) / @as(f32, dlut_len);
        }
    }
}

fn generateBayer(data: []f32) void {
    data[0] = 0;
    var sz: usize = 1;
    while (sz < dlut_size) : (sz *= 2) {
        for (0..sz) |y| {
            for (0..sz) |x| {
                const pos = y * dlut_size + x;
                const offs = [3]usize{ sz * dlut_size + sz, sz, sz * dlut_size };
                for (offs, 1..) |off, i| {
                    const inc = @as(f64, @floatFromInt(i)) / (4.0 * @as(f64, @floatFromInt(sz * sz)));
                    data[pos + off] = @floatCast(@as(f64, data[pos]) + inc);
                }
            }
        }
    }
}

const Data = struct {
    node: ?*vs.Node = null,
    vi: *const vs.VideoInfo = undefined,
    ctx: ?*vkctx.VkCtx = null,
    pool: ?vkutil.ExecPool = null,
    layout: vk.PipelineLayout = .null,

    fmt: sh.SampleFormat = .f32,
    pw: [3]u32 = @splat(0),
    ph: [3]u32 = @splat(0),
    process: [3]bool = @splat(false),
    all_processed: bool = true,
    rank_plane: [3]usize = @splat(0),
    n_proc: usize = 0,

    threshold_s: [3]f32 = @splat(0),
    radius: [3]f32 = @splat(0),
    grain_s: [3]f32 = @splat(0),

    fused: bool = false,
    same_dim: bool = false,
    y_plus_uv: bool = false,
    dither_on: bool = false,
    /// Dispatch tile (pixels per workgroup): `tile_x x blk_y` (0-smem) or `lds_tile_w x lds_tile_h`.
    tile_w: u32 = sh.tile_x,
    tile_h: u32 = sh.blk_y,

    pipe_plane: [3]vk.Pipeline = @splat(.null),
    pipe_fused: vk.Pipeline = .null,
    n_pipe: usize = 0,
    plane_pipe: [3]usize = @splat(0),

    dlut_buf: ?vkutil.FilterBuffer = null,

    fn deinit(self: *Data, vsapi: *const vs.API) void {
        const drained = if (self.pool) |p| p.drainForTeardown() else true;
        if (drained) {
            if (self.ctx) |ctx| {
                for (self.pipe_plane[0..self.n_pipe]) |p| ctx.destroyPipeline(p);
                ctx.destroyPipeline(self.pipe_fused);
                if (self.dlut_buf) |*b| b.deinit();
                ctx.destroyPipelineLayout(self.layout);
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

    if (activation_reason == .Initial) {
        zapi.requestFrameFilter(n, d.node);
        return null;
    }
    if (activation_reason != .AllFramesReady) return null;

    const src = zapi.getFrameFilter(n, d.node) orelse return null;
    defer zapi.freeFrame(src);

    const ctx = d.ctx.?;
    const dst = vkutil.allocOutputFrame(ctx, vsapi.?, core, d.vi, src, d.process, d.all_processed);
    var keep_dst = false;
    defer if (!keep_dst) zapi.freeFrame(dst);

    var rec = d.pool.?.acquire() catch |err| {
        ctx.logCore(.Critical, "DebandPlacebo: gpuExecAcquire failed: {}", .{err});
        vkutil.setFrameError(zapi, "DebandPlacebo: failed to begin GPU execution");
        return null;
    };
    defer rec.abandon();

    rec.readsFrame(src);

    const dlut_addr: u64 = if (d.dlut_buf) |b| b.address else 0;
    const zbase: u32 = @intCast(@mod(@as(i64, n) * @as(i64, @intCast(d.n_proc)), 256));
    const bps: usize = d.fmt.bytesPerSample();

    var in_addr: [3]u64 = @splat(0);
    var out_addr: [3]u64 = @splat(0);
    var p_stride: [3]u32 = @splat(0);
    for (0..d.n_proc) |r| {
        const p = d.rank_plane[r];
        const pi: c_int = @intCast(p);
        rec.writesPlane(dst, pi);

        const src_p = vkutil.resolveGpuPlane(ctx, zapi, src, pi, bps);
        const dst_p = vkutil.resolveGpuPlane(ctx, zapi, dst, pi, bps);
        in_addr[p] = src_p.addr;
        out_addr[p] = dst_p.addr;
        p_stride[p] = src_p.stride_elems;
    }

    const dev = ctx.dev;
    if (d.fused and d.same_dim and d.n_proc > 1) {
        const p0 = d.rank_plane[0];
        const p1 = d.rank_plane[1];
        const p2 = if (d.n_proc > 2) d.rank_plane[2] else p0;
        const push = sh.Push{
            .src0 = in_addr[p0],
            .src1 = in_addr[p1],
            .src2 = in_addr[p2],
            .dst0 = out_addr[p0],
            .dst1 = out_addr[p1],
            .dst2 = out_addr[p2],
            .dlut = dlut_addr,
            .width = d.pw[p0],
            .height = d.ph[p0],
            .stride = p_stride[p0],
            .threshold = d.threshold_s[p0],
            .radius = d.radius[p0],
            .grain = d.grain_s[p0],
            .zbase = zbase,
            .z_off = 0,
            .dither_z0 = @intFromBool(d.dither_on),
            .thresh_div3 = d.threshold_s[p0] / 3.0,
        };
        dev.cmdBindPipeline(rec.cmd, .compute, d.pipe_fused);
        vkutil.pushConstants(ctx, rec.cmd, d.layout, push);
        dev.cmdDispatch(
            rec.cmd,
            vkutil.ceilDiv(d.pw[p0], d.tile_w),
            vkutil.ceilDiv(d.ph[p0], d.tile_h),
            @intCast(d.n_proc),
        );
    } else if (d.fused and d.y_plus_uv) {
        const p0 = d.rank_plane[0];
        const p1 = d.rank_plane[1];
        const p2 = d.rank_plane[2];

        const push0 = sh.Push{
            .src0 = in_addr[p0],
            .src1 = 0,
            .src2 = 0,
            .dst0 = out_addr[p0],
            .dst1 = 0,
            .dst2 = 0,
            .dlut = dlut_addr,
            .width = d.pw[p0],
            .height = d.ph[p0],
            .stride = p_stride[p0],
            .threshold = d.threshold_s[p0],
            .radius = d.radius[p0],
            .grain = d.grain_s[p0],
            .zbase = zbase,
            .z_off = 0,
            .dither_z0 = @intFromBool(d.dither_on),
            .thresh_div3 = d.threshold_s[p0] / 3.0,
        };
        dev.cmdBindPipeline(rec.cmd, .compute, d.pipe_plane[0]);
        vkutil.pushConstants(ctx, rec.cmd, d.layout, push0);
        dev.cmdDispatch(
            rec.cmd,
            vkutil.ceilDiv(d.pw[p0], d.tile_w),
            vkutil.ceilDiv(d.ph[p0], d.tile_h),
            1,
        );

        const push1 = sh.Push{
            .src0 = in_addr[p1],
            .src1 = in_addr[p2],
            .src2 = in_addr[p1],
            .dst0 = out_addr[p1],
            .dst1 = out_addr[p2],
            .dst2 = out_addr[p1],
            .dlut = dlut_addr,
            .width = d.pw[p1],
            .height = d.ph[p1],
            .stride = p_stride[p1],
            .threshold = d.threshold_s[p0],
            .radius = d.radius[p0],
            .grain = d.grain_s[p0],
            .zbase = zbase,
            .z_off = 1,
            .dither_z0 = 0,
            .thresh_div3 = d.threshold_s[p0] / 3.0,
        };
        dev.cmdBindPipeline(rec.cmd, .compute, d.pipe_fused);
        vkutil.pushConstants(ctx, rec.cmd, d.layout, push1);
        dev.cmdDispatch(
            rec.cmd,
            vkutil.ceilDiv(d.pw[p1], d.tile_w),
            vkutil.ceilDiv(d.ph[p1], d.tile_h),
            2,
        );
    } else {
        for (0..d.n_proc) |r| {
            const p = d.rank_plane[r];
            const push = sh.Push{
                .src0 = in_addr[p],
                .src1 = 0,
                .src2 = 0,
                .dst0 = out_addr[p],
                .dst1 = 0,
                .dst2 = 0,
                .dlut = dlut_addr,
                .width = d.pw[p],
                .height = d.ph[p],
                .stride = p_stride[p],
                .threshold = d.threshold_s[p],
                .radius = d.radius[p],
                .grain = d.grain_s[p],
                .zbase = (zbase + @as(u32, @intCast(r))) & 0xFF,
                .z_off = 0,
                .dither_z0 = @intFromBool(r == 0 and d.dither_on),
                .thresh_div3 = d.threshold_s[p] / 3.0,
            };
            dev.cmdBindPipeline(rec.cmd, .compute, d.pipe_plane[d.plane_pipe[p]]);
            vkutil.pushConstants(ctx, rec.cmd, d.layout, push);
            dev.cmdDispatch(
                rec.cmd,
                vkutil.ceilDiv(d.pw[p], d.tile_w),
                vkutil.ceilDiv(d.ph[p], d.tile_h),
                1,
            );
        }
    }

    _ = rec.submit() catch |err| {
        ctx.logCore(.Critical, "DebandPlacebo: gpuExecSubmit failed: {}", .{err});
        vkutil.setFrameError(zapi, "DebandPlacebo: GPU execution submission failed");
        return null;
    };

    keep_dst = true;
    return dst;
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
    var d: Data = .{};
    var keep = false;
    defer if (!keep) d.deinit(vsapi.?);

    const zapi = ZAPI.init(vsapi, core, null);
    const map_in = zapi.initZMap(in);
    const map_out = zapi.initZMap(out);

    d.node, d.vi = map_in.getNodeVi("clip").?;

    d.fmt = vkutil.validateStandardFormat(d.vi) orelse {
        return map_out.setError("DebandPlacebo: input bitdepth must be 8/16 (integer), 16 (half) or 32 (float), Gray/YUV/RGB.");
    };
    if (!vkutil.checkVideoInfoFitsU32(d.vi)) {
        return map_out.setError("DebandPlacebo: plane exceeds 4 GiB addressing limit.");
    }

    const iter_i = vkutil.perPlane(i32, map_in, "iterations", 1);
    const threshold = vkutil.perPlane(f32, map_in, "threshold", 3.0);
    d.radius = vkutil.perPlane(f32, map_in, "radius", 16.0);
    const grain = vkutil.perPlane(f32, map_in, "grain", 4.0);
    var iterations: [3]u32 = undefined;
    for (0..3) |i| {
        if (iter_i[i] < 0 or iter_i[i] > sh.max_iterations) {
            return map_out.setError("DebandPlacebo: iterations must be 0..32.");
        }
        iterations[i] = @intCast(iter_i[i]);
        if (!math.isFinite(threshold[i]) or threshold[i] < 0.0) {
            return map_out.setError("DebandPlacebo: threshold must be a finite value >= 0.");
        }
        if (!math.isFinite(d.radius[i]) or d.radius[i] < 0.0) {
            return map_out.setError("DebandPlacebo: radius must be a finite value >= 0.");
        }
        if (!math.isFinite(grain[i]) or grain[i] < 0.0) {
            return map_out.setError("DebandPlacebo: grain must be a finite value >= 0.");
        }
    }

    const num_planes: usize = @intCast(d.vi.format.numPlanes);
    const planes = vkutil.parsePlanes(map_in, num_planes) catch |err| {
        return map_out.setError(switch (err) {
            error.OutOfRange => "DebandPlacebo: plane index out of range.",
            error.Duplicate => "DebandPlacebo: plane specified twice.",
        });
    };
    const sel = planes.process;

    d.dither_on = (map_in.get(bool, "dither") orelse true) and (d.fmt == .u8);
    const dither_algo_i = map_in.get(i32, "dither_algo") orelse 0;
    if (dither_algo_i < 0 or dither_algo_i > 3) {
        return map_out.setError("DebandPlacebo: dither_algo must be 0..3 (blue noise / bayer / ordered fixed / white noise).");
    }
    const dmode: u32 = @intCast(dither_algo_i);

    const sub_w: u5 = @intCast(d.vi.format.subSamplingW);
    const sub_h: u5 = @intCast(d.vi.format.subSamplingH);
    for (0..num_planes) |p| {
        d.pw[p] = @intCast(if (p == 0) d.vi.width else d.vi.width >> sub_w);
        d.ph[p] = @intCast(if (p == 0) d.vi.height else d.vi.height >> sub_h);
        if (sel[p]) {
            d.process[p] = true;
            d.rank_plane[d.n_proc] = p;
            d.n_proc += 1;
        } else {
            d.all_processed = false;
        }
    }
    if (d.n_proc == 0) {
        _ = map_out.setNode("clip", d.node, .Replace);
        return;
    }

    var grain_on: [3]bool = undefined;
    for (0..3) |i| {
        d.threshold_s[i] = threshold[i] / 1000.0;
        d.grain_s[i] = grain[i] / 1000.0;
        grain_on[i] = grain[i] > 0.0;
    }

    d.fused = d.n_proc > 1;
    if (d.fused) {
        const p0 = d.rank_plane[0];
        for (1..d.n_proc) |r| {
            const p = d.rank_plane[r];
            if (iterations[p] != iterations[p0] or
                threshold[p] != threshold[p0] or
                d.radius[p] != d.radius[p0] or
                grain[p] != grain[p0])
            {
                d.fused = false;
                break;
            }
        }
    }

    d.same_dim = d.n_proc <= 1;
    if (d.n_proc > 1) {
        d.same_dim = true;
        const p0 = d.rank_plane[0];
        for (1..d.n_proc) |r| {
            const p = d.rank_plane[r];
            if (d.pw[p] != d.pw[p0] or d.ph[p] != d.ph[p0]) {
                d.same_dim = false;
                break;
            }
        }
    }
    d.y_plus_uv = (d.n_proc == 3) and !d.same_dim and
        (d.pw[d.rank_plane[1]] == d.pw[d.rank_plane[2]] and d.ph[d.rank_plane[1]] == d.ph[d.rank_plane[2]]);

    const ctx = vkctx.acquire(zapi.core, zapi.vsapi) catch |err| {
        vkutil.logCore(zapi.vsapi, zapi.core, .Critical, "DebandPlacebo: Vulkan init failed: {}", .{err});
        return vkutil.setCreateError(map_out, "DebandPlacebo: Vulkan device initialization failed");
    };
    d.ctx = ctx;

    d.pool = vkutil.ExecPool.init(ctx, .compute) catch {
        return vkutil.setCreateError(map_out, "DebandPlacebo: failed to create GPU exec pool");
    };

    const lds_bytes: usize = sh.lds_floats * (if (d.fmt == .f32) @as(usize, @sizeOf(f32)) else @sizeOf(u16));
    var lds_fits = sh.ldsSupports(d.fmt) and ctx.caps.max_shared_mem >= lds_bytes;
    var max_reach: f32 = 0.0;
    for (0..d.n_proc) |r| {
        const p = d.rank_plane[r];
        const reach = @as(f32, @floatFromInt(iterations[p])) * d.radius[p];
        if (reach > sh.lds_max_reach) lds_fits = false;
        max_reach = @max(max_reach, reach);
    }
    // Auto (RX 6600, 1080p, 64x64 wave-uniform tile): f32 r8 0.182 -> 0.154 ms, r12 0.253 -> 0.152 ms,
    // r16 0.307 -> 0.152 ms, it2 r8 0.391 -> 0.236 ms; u16 (8 KiB tile) r16 0.162 -> 0.140 ms (r12 tied).
    // Turing: see `sh.lds_auto_min_reach_turing` (fused r16 g6 on the 2080 Ti: u16 0.134 -> 0.083
    // ms, f32 0.171 -> 0.100 ms; 2060: u16 0.231 -> 0.148, f32 0.276 -> 0.151).
    const lds_auto = if (ctx.caps.vendor_id == 0x1002)
        (d.fmt == .f32 and max_reach >= sh.lds_auto_min_reach) or (d.fmt != .f32 and max_reach >= sh.lds_auto_min_reach_u16)
    else if (ctx.caps.isNvTuring())
        max_reach >= sh.lds_auto_min_reach_turing
    else
        false;
    const use_lds = lds_fits and lds_auto;
    d.tile_w = if (use_lds) sh.lds_tile_w else sh.tile_x;
    d.tile_h = if (use_lds) sh.lds_tile_h else sh.blk_y;

    const lds_spv = if (d.fmt == .f32) spv_lds else spv_lds_u16;
    const shader_spv = if (use_lds) lds_spv else spv_bytes;
    d.layout = ctx.createPushOnlyLayout(@sizeOf(sh.Push)) catch {
        return map_out.setError("DebandPlacebo: failed to create pipeline layout.");
    };

    if (d.dither_on and (dmode == 0 or dmode == 1)) {
        const lut = allocator.alloc(f32, dlut_len) catch {
            return map_out.setError("DebandPlacebo: out of memory.");
        };
        defer allocator.free(lut);
        if (dmode == 0) {
            generateBlueNoise(lut) catch return map_out.setError("DebandPlacebo: out of memory.");
        } else {
            generateBayer(lut);
        }
        d.dlut_buf = vkutil.FilterBuffer.createStatic(ctx, &d.pool.?, std.mem.sliceAsBytes(lut)) catch {
            return vkutil.setCreateError(map_out, "DebandPlacebo: failed to allocate dither LUT GPU buffer");
        };
    }

    // Full fusion at equal dimensions only dispatches `pipe_fused`; skip unused `pipe_plane` builds.
    if (!(d.fused and d.same_dim and d.n_proc > 1)) {
        var key_iter: [3]u32 = undefined;
        var key_grain: [3]bool = undefined;
        for (0..d.n_proc) |r| {
            const p = d.rank_plane[r];
            var hit: ?usize = null;
            for (0..d.n_pipe) |m| {
                if (key_iter[m] == iterations[p] and key_grain[m] == grain_on[p]) {
                    hit = m;
                    break;
                }
            }
            if (hit) |m| {
                d.plane_pipe[p] = m;
                continue;
            }
            const spec_data = sh.SpecData{
                .iterations = iterations[p],
                .grain_on = @intFromBool(grain_on[p]),
                .dither_on = @intFromBool(d.dither_on),
                .dmode = dmode,
            };
            const spec_info = vkutil.specInfo(sh.SpecData, &spec_data);
            const m = d.n_pipe;
            d.pipe_plane[m] = ctx.createComputePipeline(.{
                .spv = shader_spv,
                .entry = if (use_lds) sh.entryNameLdsRuntime(.plane, d.fmt) else sh.entryNameRuntime(.plane, d.fmt),
                .layout = d.layout,
                .spec_info = &spec_info,
                .debug_label = "DebandPlacebo",
            }) catch {
                return map_out.setError("DebandPlacebo: failed to build Vulkan compute pipeline.");
            };
            key_iter[m] = iterations[p];
            key_grain[m] = grain_on[p];
            d.plane_pipe[p] = m;
            d.n_pipe += 1;
        }
    }

    if (d.fused and (d.same_dim or d.y_plus_uv)) {
        const p0 = d.rank_plane[0];
        const spec_data = sh.SpecData{
            .iterations = iterations[p0],
            .grain_on = @intFromBool(grain_on[p0]),
            .dither_on = @intFromBool(d.dither_on and d.same_dim),
            .dmode = dmode,
        };
        const spec_info = vkutil.specInfo(sh.SpecData, &spec_data);
        d.pipe_fused = ctx.createComputePipeline(.{
            .spv = shader_spv,
            .entry = if (use_lds) sh.entryNameLdsRuntime(.fused, d.fmt) else sh.entryNameRuntime(.fused, d.fmt),
            .layout = d.layout,
            .spec_info = &spec_info,
            .debug_label = "DebandPlacebo",
        }) catch {
            return map_out.setError("DebandPlacebo: failed to build fused Vulkan compute pipeline.");
        };
    }

    const data = allocator.create(Data) catch {
        return map_out.setError("DebandPlacebo: out of memory.");
    };
    data.* = d;
    keep = true;

    var dep = [_]vs.FilterDependency{
        .{ .source = data.node, .requestPattern = .StrictSpatial },
    };
    zapi.createVideoFilterEx(out, "DebandPlacebo", data.vi, getFrame, free, .Parallel, .{ .gpu_output = true }, &dep, data);
}
