//! Native Vulkan 1.4 GaussBlur filter (Vulkan).
//!
//! - Registers `clip:vnode:gpu;` -> `clip:vnode:gpu;` with `ffGPUOutput`.
//! - Unprocessed planes (`sigma[p] < FLT_EPSILON`) are aliased zero-copy via `newVideoFrame2`.
//! - `radius <= threshold` (default 8): single-pass fused shared-memory kernel (bit-exact).
//! - `radius > threshold` & `sigma < 6.0` (or `vszip_GAUSSBLUR_THRESHOLD=0` / odd/small plane): separable 2-pass
//!   (`vert` -> intra-cmdbuf barrier -> `horiz`, bit-exact).
//! - `sigma >= 6.0` on even planes `>= 64x64` (default threshold): 2x pyramid (`vert_ds2` -> barrier
//!   -> `horiz_us2`) with a `[1,3,3,1]` prefilter, reflect-101 borders and a least-squares fitted
//!   half-res kernel: 96.5 dB (sigma 6) to 116 dB (sigma 150) luma PSNR vs the exact path on 16-bit
//!   video, max error <= 1 LSB from sigma ~22, and ~4x smaller scratch VRAM.

const std = @import("std");
const math = std.math;
const vk = @import("vulkan");
const vapoursynth = @import("vapoursynth");
const vs = vapoursynth.vapoursynth4;
const ZAPI = vapoursynth.ZAPI;

const vkctx = @import("../vkctx.zig");
const vkutil = @import("../vkutil.zig");
const sh = @import("shared").gaussblur;

const allocator = std.heap.c_allocator;
const spv_bytes = @embedFile("spv_gaussblur");

// RAD <= 8: fused single-pass `small` (16 KiB smem) eliminates the `f32` intermediate buffer and
// intra-frame barrier; RAD >= 9: 2-pass separable `large`.
const default_large_threshold: u32 = sh.small_max_radius;

const Mode = enum { small, large, pyramid };

const PlaneCfg = struct {
    w: u32,
    h: u32,
    sigma: f32,
    klen: u32,
    radius: u32,
    mode: Mode,
    /// Single-pass weights for the `SpecId.w0..` specialization constants (zero past `klen`).
    wspec: [sh.small_max_klen]f32 = @splat(0.0),
    weights_buf: ?vkutil.FilterBuffer = null,
    /// Pipelines are lazily specialized on the real first-frame stride (mutex + release/acquire atomic).
    pipe_lock: std.Io.Mutex = .init,
    built_stride: std.atomic.Value(u32) = .init(0),
    pipe_small: vk.Pipeline = .null,
    pipe_vert: vk.Pipeline = .null,
    pipe_horiz: vk.Pipeline = .null,
};

const Data = struct {
    node: ?*vs.Node = null,
    vi: *const vs.VideoInfo = undefined,
    ctx: ?*vkctx.VkCtx = null,
    pool: ?vkutil.ExecPool = null,
    layout: vk.PipelineLayout = .null,

    fmt: sh.SampleFormat = .f32,
    process: [3]bool = @splat(false),
    all_processed: bool = true,
    plane_cfg: [3]usize = @splat(0),
    cfgs: [3]PlaneCfg = undefined,
    n_cfg: usize = 0,

    fn deinit(self: *Data, vsapi: *const vs.API) void {
        const drained = if (self.pool) |p| p.drainForTeardown() else true;
        if (drained) {
            if (self.ctx) |ctx| {
                for (self.cfgs[0..self.n_cfg]) |*cfg| {
                    ctx.destroyPipeline(cfg.pipe_small);
                    ctx.destroyPipeline(cfg.pipe_vert);
                    ctx.destroyPipeline(cfg.pipe_horiz);
                    if (cfg.weights_buf) |*b| b.deinit();
                }
                ctx.destroyPipelineLayout(self.layout);
                vkctx.release(ctx);
            }
            if (self.pool) |p| p.free();
        }
        if (self.node) |n| vsapi.freeNode.?(n);
    }

    fn ensurePipelines(self: *Data, cfg: *PlaneCfg, stride_elems: u32) !void {
        if (cfg.built_stride.load(.acquire) == stride_elems) return;

        cfg.pipe_lock.lockUncancelable(vkctx.threaded_io);
        defer cfg.pipe_lock.unlock(vkctx.threaded_io);
        if (cfg.built_stride.load(.monotonic) == stride_elems) return;

        if (cfg.pipe_small != .null or cfg.pipe_vert != .null) {
            // Only build once; stride is constant for constant-format clips.
            return error.StrideChanged;
        }

        const ctx = self.ctx.?;
        const spec_data = sh.SpecData{
            .width = cfg.w,
            .height = cfg.h,
            .stride = stride_elems,
            .klen = cfg.klen,
            .radius = cfg.radius,
            .w = cfg.wspec,
        };
        const spec_info = vkutil.specInfo(sh.SpecData, &spec_data);

        switch (cfg.mode) {
            .small => {
                cfg.pipe_small = try ctx.createComputePipeline(.{
                    .spv = spv_bytes,
                    .entry = sh.entryNameRuntime(.small, self.fmt),
                    .layout = self.layout,
                    .spec_info = &spec_info,
                    .debug_label = "GaussBlur",
                });
            },
            .large, .pyramid => |m| {
                const vert_k: sh.Kind = if (m == .large) .vert else .vert_ds2;
                const horiz_k: sh.Kind = if (m == .large) .horiz else .horiz_us2;
                cfg.pipe_vert = try ctx.createComputePipeline(.{
                    .spv = spv_bytes,
                    .entry = sh.entryNameRuntime(vert_k, self.fmt),
                    .layout = self.layout,
                    .spec_info = &spec_info,
                    .debug_label = "GaussBlur",
                });
                errdefer {
                    ctx.destroyPipeline(cfg.pipe_vert);
                    cfg.pipe_vert = .null;
                }
                cfg.pipe_horiz = try ctx.createComputePipeline(.{
                    .spv = spv_bytes,
                    .entry = sh.entryNameRuntime(horiz_k, self.fmt),
                    .layout = self.layout,
                    .spec_info = &spec_info,
                    .debug_label = "GaussBlur",
                });
            },
        }
        cfg.built_stride.store(stride_elems, .release);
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
    const num_planes: usize = @intCast(d.vi.format.numPlanes);
    const dst = vkutil.allocOutputFrame(ctx, vsapi.?, core, d.vi, src, d.process, d.all_processed);
    var dst_owned = true;
    defer if (dst_owned) zapi.freeFrame(dst);

    // Ensure pipelines are compiled for the real plane stride(s) BEFORE acquiring an exec context.
    var tmp_off: [3]u64 = @splat(0);
    var total_scratch_bytes: u64 = 0;
    var any_large = false;
    const elem_bytes: usize = d.fmt.bytesPerSample();
    var src_addrs: [3]u64 = @splat(0);
    var dst_addrs: [3]u64 = @splat(0);
    for (0..num_planes) |p| {
        if (!d.process[p]) continue;
        const pi: c_int = @intCast(p);
        const cfg = &d.cfgs[d.plane_cfg[p]];
        const src_p = vkutil.resolveGpuPlane(ctx, zapi, src, pi, elem_bytes);
        const dst_p = vkutil.resolveGpuPlane(ctx, zapi, dst, pi, elem_bytes);
        src_addrs[p] = src_p.addr;
        dst_addrs[p] = dst_p.addr;
        d.ensurePipelines(cfg, src_p.stride_elems) catch |err| {
            ctx.logCore(.Critical, "GaussBlur: pipeline build failed: {}", .{err});
            zapi.setFilterError("GaussBlur: compute pipeline creation failed.");
            return null;
        };
        if (cfg.mode == .large or cfg.mode == .pyramid) {
            any_large = true;
            const aligned = std.mem.alignForward(u64, total_scratch_bytes, 256);
            tmp_off[p] = aligned;
            const plane_bytes: u64 = if (cfg.mode == .pyramid)
                @as(u64, sh.pyrScratchStride(cfg.w >> 1, cfg.radius)) * sh.pyrScratchH(cfg.h >> 1) * @sizeOf(f32)
            else
                @as(u64, src_p.stride_elems) * cfg.h * @sizeOf(f32);
            total_scratch_bytes = aligned + plane_bytes;
        }
    }

    var rec = d.pool.?.acquire() catch {
        vkutil.setFrameError(zapi, "GaussBlur: gpuExecAcquire failed");
        return null;
    };
    defer rec.abandon();

    rec.readsFrame(src);
    for (0..num_planes) |p| {
        if (d.process[p]) rec.writesPlane(dst, @intCast(p));
    }

    // Allocate one per-frame f32 scratch buffer holding all large/pyramid planes side-by-side so
    // all vertical passes run in parallel behind a single compute barrier before horizontal passes.
    var tmp_base: u64 = 0;
    if (any_large) {
        if (total_scratch_bytes >= (@as(u64, 1) << 32)) {
            zapi.setFilterError("GaussBlur: large scratch buffer exceeds 4 GiB.");
            return null;
        }
        const scratch = vkutil.FrameScratch.createDeviceLocal(ctx, total_scratch_bytes) catch {
            vkutil.setFrameError(zapi, "GaussBlur: scratch buffer allocation failed");
            return null;
        };
        rec.usesBuffer(scratch.handle);
        tmp_base = scratch.address;
    }

    const dev = ctx.dev;
    // Pass 1: dispatch all `.small`, `.large` vert, and `.pyramid` vert_ds2 passes in parallel.
    for (0..num_planes) |p| {
        if (!d.process[p]) continue;
        const cfg = &d.cfgs[d.plane_cfg[p]];
        switch (cfg.mode) {
            .small => {
                dev.cmdBindPipeline(rec.cmd, .compute, cfg.pipe_small);
                vkutil.pushConstants(ctx, rec.cmd, d.layout, sh.Push{
                    .dst_addr = dst_addrs[p],
                    .src_addr = src_addrs[p],
                    .weights_addr = 0,
                });
                const gx = vkutil.ceilDiv(cfg.w, sh.small_blk_x);
                const gy = vkutil.ceilDiv(cfg.h, sh.small_vrt * sh.small_blk_y);
                dev.cmdDispatch(rec.cmd, gx, gy, 1);
            },
            .large => {
                dev.cmdBindPipeline(rec.cmd, .compute, cfg.pipe_vert);
                vkutil.pushConstants(ctx, rec.cmd, d.layout, sh.Push{
                    .dst_addr = tmp_base + tmp_off[p],
                    .src_addr = src_addrs[p],
                    .weights_addr = cfg.weights_buf.?.address,
                });
                const gx_v = vkutil.ceilDiv(cfg.w, sh.vert_blk_x);
                const gy_v = vkutil.ceilDiv(vkutil.ceilDiv(cfg.h, sh.large_rv), sh.vert_blk_y);
                dev.cmdDispatch(rec.cmd, gx_v, gy_v, 1);
            },
            .pyramid => {
                dev.cmdBindPipeline(rec.cmd, .compute, cfg.pipe_vert);
                vkutil.pushConstants(ctx, rec.cmd, d.layout, sh.Push{
                    .dst_addr = tmp_base + tmp_off[p],
                    .src_addr = src_addrs[p],
                    .weights_addr = cfg.weights_buf.?.address,
                });
                const gx_v = vkutil.ceilDiv(sh.pyrScratchW(cfg.w >> 1, cfg.radius), sh.ds2_blk_x);
                const gy_v = vkutil.ceilDiv(vkutil.ceilDiv(sh.pyrScratchH(cfg.h >> 1), sh.ds2_rv), sh.ds2_blk_y);
                dev.cmdDispatch(rec.cmd, gx_v, gy_v, 1);
            },
        }
    }

    // Pass 2: single compute barrier -> all `.large` / `.pyramid` horizontal passes in parallel.
    if (any_large) {
        vkutil.cmdComputeBarrier(ctx, rec.cmd);
        for (0..num_planes) |p| {
            if (!d.process[p]) continue;
            const cfg = &d.cfgs[d.plane_cfg[p]];
            switch (cfg.mode) {
                .small => continue,
                .large => {
                    dev.cmdBindPipeline(rec.cmd, .compute, cfg.pipe_horiz);
                    vkutil.pushConstants(ctx, rec.cmd, d.layout, sh.Push{
                        .dst_addr = dst_addrs[p],
                        .src_addr = tmp_base + tmp_off[p],
                        .weights_addr = cfg.weights_buf.?.address,
                    });
                    const gx_h = vkutil.ceilDiv(cfg.w, sh.horiz_tile_x);
                    const gy_h = vkutil.ceilDiv(cfg.h, sh.horiz_blk_y);
                    dev.cmdDispatch(rec.cmd, gx_h, gy_h, 1);
                },
                .pyramid => {
                    dev.cmdBindPipeline(rec.cmd, .compute, cfg.pipe_horiz);
                    vkutil.pushConstants(ctx, rec.cmd, d.layout, sh.Push{
                        .dst_addr = dst_addrs[p],
                        .src_addr = tmp_base + tmp_off[p],
                        .weights_addr = cfg.weights_buf.?.address,
                    });
                    const gx_h = vkutil.ceilDiv(cfg.w >> 1, sh.us2_blk_x);
                    const gy_h = vkutil.ceilDiv(cfg.h >> 1, sh.us2_blk_y);
                    dev.cmdDispatch(rec.cmd, gx_h, gy_h, 1);
                },
            }
        }
    }

    _ = rec.submit() catch {
        vkutil.setFrameError(zapi, "GaussBlur: gpuExecSubmit failed");
        return null;
    };

    dst_owned = false;
    return dst;
}

fn free(instance_data: ?*anyopaque, _: ?*vs.Core, vsapi: ?*const vs.API) callconv(.c) void {
    const d: *Data = @ptrCast(@alignCast(instance_data));
    d.deinit(vsapi.?);
    allocator.destroy(d);
}

pub fn create(in: ?*const vs.Map, out: ?*vs.Map, _: ?*anyopaque, core: ?*vs.Core, vsapi: ?*const vs.API) callconv(.c) void {
    var d: Data = .{};
    var keep = false;
    defer if (!keep) d.deinit(vsapi.?);

    const zapi = ZAPI.init(vsapi, core, null);
    const map_in = zapi.initZMap(in);
    const map_out = zapi.initZMap(out);

    d.node, d.vi = map_in.getNodeVi("clip").?;

    d.fmt = vkutil.validateStandardFormat(d.vi) orelse {
        return map_out.setError("GaussBlur: input bitdepth must be 8/16 (integer), 16 (half) or 32 (float), Gray/YUV/RGB.");
    };
    if (!vkutil.checkVideoInfoFitsU32(d.vi)) {
        return map_out.setError("GaussBlur: plane exceeds 4 GiB addressing limit.");
    }

    const sub_w: u5 = @intCast(d.vi.format.subSamplingW);
    const sub_h: u5 = @intCast(d.vi.format.subSamplingH);
    if ((map_in.numElements("sigma") orelse 0) > 3)
        return map_out.setError("GaussBlur: sigma cannot have more than 3 elements.");
    const sigma = vkutil.perPlaneSigma(map_in, "sigma", 0.5, sub_w, sub_h);
    for (sigma) |s| {
        if (!math.isFinite(s) or s < 0)
            return map_out.setError("GaussBlur: sigma must be a finite value >= 0.");
    }

    const threshold: u32 = default_large_threshold;

    const num_planes: usize = @intCast(d.vi.format.numPlanes);
    var any_proc = false;
    for (0..num_planes) |i| {
        d.process[i] = sigma[i] >= math.floatEps(f32);
        if (d.process[i]) any_proc = true else d.all_processed = false;
    }
    if (!any_proc) {
        return map_out.setError("GaussBlur: all planes have sigma < FLT_EPSILON (nothing to process).");
    }

    const ctx = vkctx.acquire(zapi.core, zapi.vsapi) catch |err| {
        vkutil.logCore(zapi.vsapi, zapi.core, .Critical, "GaussBlur: Vulkan init failed: {}", .{err});
        return vkutil.setCreateError(map_out, "GaussBlur: Vulkan device initialization failed");
    };
    d.ctx = ctx;

    d.pool = vkutil.ExecPool.init(ctx, .compute) catch {
        return vkutil.setCreateError(map_out, "GaussBlur: failed to create GPU exec pool");
    };
    var up = vkutil.StaticUploader.init(ctx, &d.pool.?);
    defer up.deinit();
    d.layout = ctx.createPushOnlyLayout(@sizeOf(sh.Push)) catch {
        return map_out.setError("GaussBlur: failed to create pipeline layout.");
    };

    for (0..num_planes) |pi| {
        if (!d.process[pi]) continue;
        const pw: u32 = @intCast(if (pi == 0) d.vi.width else d.vi.width >> sub_w);
        const ph: u32 = @intCast(if (pi == 0) d.vi.height else d.vi.height >> sub_h);
        const sig = sigma[pi];

        var found: ?usize = null;
        for (0..d.n_cfg) |ci| {
            if (d.cfgs[ci].w == pw and d.cfgs[ci].h == ph and d.cfgs[ci].sigma == sig) {
                found = ci;
                break;
            }
        }
        if (found) |ci| {
            d.plane_cfg[pi] = ci;
            continue;
        }

        if (sig > @as(f32, @floatFromInt(@min(pw, ph)))) {
            return map_out.setError("GaussBlur: sigma too large for plane (radius >= dimension).");
        }
        const weights = getGaussKernel(sig) catch {
            return map_out.setError("GaussBlur: out of memory computing weights.");
        };
        defer allocator.free(weights);

        const klen: u32 = @intCast(weights.len);
        const radius: u32 = klen / 2;
        if (radius >= pw or radius >= ph) {
            return map_out.setError("GaussBlur: sigma too large for plane (radius >= dimension).");
        }

        var mode: Mode = if (threshold == 0 or radius > threshold) .large else .small;
        var final_klen: u32 = klen;
        var final_radius: u32 = radius;
        var weights_buf: ?vkutil.FilterBuffer = null;

        if (threshold > 0 and sig >= sh.pyramid_min_sigma and
            pw >= sh.pyramid_min_dim and ph >= sh.pyramid_min_dim and
            (pw & 1) == 0 and (ph & 1) == 0)
        {
            const rad_h = pyramidRadius(radius);
            // `+ 3`: the mirrored odd-phase windows of the padded scratch (`RAD_H + 2` per side) must
            // stay inside the plane (`pyrWin` in the kernel).
            if (rad_h + 3 <= (pw >> 1) and rad_h + 3 <= (ph >> 1)) pyr: {
                const weights_h = pyramidKernel(weights, rad_h) catch |err| switch (err) {
                    error.OutOfMemory => return map_out.setError("GaussBlur: out of memory computing weights."),
                    error.NotPositiveDefinite => break :pyr, // unreachable in practice: keep the exact path
                };
                defer allocator.free(weights_h);
                const klen_h: u32 = @intCast(weights_h.len);
                mode = .pyramid;
                final_klen = klen_h;
                final_radius = rad_h;
                weights_buf = up.upload(std.mem.sliceAsBytes(weights_h)) catch {
                    return vkutil.setCreateError(map_out, "GaussBlur: failed to allocate weights GPU buffer");
                };
            }
        }
        if (mode == .large) {
            weights_buf = up.upload(std.mem.sliceAsBytes(weights)) catch {
                return vkutil.setCreateError(map_out, "GaussBlur: failed to allocate weights GPU buffer");
            };
        }
        var wspec: [sh.small_max_klen]f32 = @splat(0.0);
        if (mode == .small) @memcpy(wspec[0..final_klen], weights[0..final_klen]);
        d.cfgs[d.n_cfg] = .{
            .wspec = wspec,
            .w = pw,
            .h = ph,
            .sigma = sig,
            .klen = final_klen,
            .radius = final_radius,
            .mode = mode,
            .weights_buf = weights_buf,
        };
        d.plane_cfg[pi] = d.n_cfg;
        d.n_cfg += 1;
    }

    up.finish() catch {
        return vkutil.setCreateError(map_out, "GaussBlur: failed to upload weights to GPU");
    };

    const data = allocator.create(Data) catch {
        return map_out.setError("GaussBlur: out of memory.");
    };
    data.* = d;
    keep = true;

    var dep = [_]vs.FilterDependency{
        .{ .source = data.node, .requestPattern = .StrictSpatial },
    };
    zapi.createVideoFilterEx(out, "GaussBlur", data.vi, getFrame, free, .Parallel, .{ .gpu_output = true }, &dep, data);
}

/// Offsets `-pyr_chain_r .. pyr_chain_r` of `pyramidChainResponse`.
const pyr_chain_r = 5;

/// Phase-averaged impulse response of the pyramid with an identity half-res kernel: `[1,3,3,1]/8`
/// prefilter at centres `2i + 0.5` (`vert_ds2`), then the Catmull-Rom 2x upsample (`horiz_us2`).
/// The full pyramid response is `sum_j k_h[j] * g(x - 2j)` (separable, so 1D per axis). Evaluates to
/// `[-1.5, -9, -3.5, 84, 261, 362, 261, 84, -3.5, -9, -1.5] / 1024`.
fn pyramidChainResponse() [2 * pyr_chain_r + 1]f64 {
    const pre = [4]f64{ 1.0 / 8.0, 3.0 / 8.0, 3.0 / 8.0, 1.0 / 8.0 };
    const cr = [4]f64{ -3.0 / 128.0, 29.0 / 128.0, 111.0 / 128.0, -9.0 / 128.0 };
    var g: [2 * pyr_chain_r + 1]f64 = @splat(0.0);
    for (0..2) |ph_u| {
        const ph: i32 = @intCast(ph_u); // impulse at full-res x = ph
        for (0..g.len) |gi| {
            const x: i32 = @as(i32, @intCast(gi)) - pyr_chain_r + ph;
            const ib = @divFloor(x, 2);
            const odd = x - 2 * ib == 1;
            var out: f64 = 0.0;
            // even x = 2i: taps cr[0..3] on d[i-2 .. i+1]; odd x = 2i+1: cr[3..0] on d[i-1 .. i+2].
            for (0..4) |t| {
                const i = if (odd) ib - 1 + @as(i32, @intCast(t)) else ib - 2 + @as(i32, @intCast(t));
                const w = if (odd) cr[3 - t] else cr[t];
                const pi = ph - (2 * i - 1); // prefilter tap of `d[i]` hit by the impulse
                if (pi >= 0 and pi <= 3) out += w * pre[@intCast(pi)];
            }
            g[gi] += 0.5 * out;
        }
    }
    return g;
}

/// Half-res kernel radius for an exact kernel of radius `r`. Measured (1D model, 1/f noise vs exact):
/// odd `r` gains < 0.5 dB from a wider fit, even `r` gains 4-8 dB from `+2` (e.g. sigma 15, `r = 44`:
/// 103 -> 110 dB), which evens out accuracy across sigma.
fn pyramidRadius(r: u32) u32 {
    return r / 2 + (if (r & 1 == 0) @as(u32, 2) else 0);
}

/// Half-res kernel (radius `rh`) for the 2x pyramid: the least-squares fit of the pyramid's
/// phase-averaged response `sum_j k[j] g(x - 2j)` to the exact full-res kernel. A sampled Gaussian
/// with `sigma_h = sqrt(sigma^2 - 0.75)/2` matches its variance but not its truncation at `R`, which
/// cost up to ~10 dB; the fit stays within 0.4% of that Gaussian except at the tail (smooth, no
/// negative taps, unchanged aliasing). The normal matrix is banded Toeplitz
/// (`N[a][b] = autocorr_g(2(b - a))`, half-bandwidth 5), so a banded Cholesky solve is `O(rh)`.
fn pyramidKernel(exact: []const f32, rh: usize) error{ OutOfMemory, NotPositiveDefinite }![]f32 {
    const g = pyramidChainResponse();
    const bw = pyr_chain_r; // half-bandwidth: autocorr_g vanishes beyond lag 2 * pyr_chain_r
    var auto: [bw + 1]f64 = undefined; // auto[d] = autocorr_g(2d)
    for (&auto, 0..) |*a, d| {
        var s: f64 = 0.0;
        for (0..g.len) |t| {
            if (t + 2 * d < g.len) s += g[t] * g[t + 2 * d];
        }
        a.* = s;
    }

    const r_full: i64 = @intCast(exact.len / 2);
    const n = 2 * rh + 1;
    const l = try allocator.alloc(f64, n * (bw + 1)); // l[i*(bw+1) + (j - i + bw)], j in [i-bw, i]
    defer allocator.free(l);
    const y = try allocator.alloc(f64, n);
    defer allocator.free(y);
    @memset(l, 0.0);

    // rhs[a] = sum_x g(x - 2j) * exact(x), j = a - rh.
    for (y, 0..) |*v, a| {
        const j: i64 = @as(i64, @intCast(a)) - @as(i64, @intCast(rh));
        var s: f64 = 0.0;
        for (0..g.len) |t| {
            const x = 2 * j + @as(i64, @intCast(t)) - pyr_chain_r;
            if (x >= -r_full and x <= r_full) s += g[t] * exact[@intCast(x + r_full)];
        }
        v.* = s;
    }

    // Banded Cholesky N = L L^T.
    for (0..n) |i| {
        const k0 = i -| bw;
        for (k0..i + 1) |j| {
            var s: f64 = if (i - j <= bw) auto[i - j] else 0.0;
            for (k0..j) |k| s -= l[i * (bw + 1) + (k + bw - i)] * l[j * (bw + 1) + (k + bw - j)];
            if (i == j) {
                if (!(s > 0.0)) return error.NotPositiveDefinite;
                l[i * (bw + 1) + bw] = @sqrt(s);
            } else {
                l[i * (bw + 1) + (j + bw - i)] = s / l[j * (bw + 1) + bw];
            }
        }
    }
    // Forward (L y = rhs) then backward (L^T x = y) substitution, in place in `y`.
    for (0..n) |i| {
        var s = y[i];
        for ((i -| bw)..i) |k| s -= l[i * (bw + 1) + (k + bw - i)] * y[k];
        y[i] = s / l[i * (bw + 1) + bw];
    }
    var i = n;
    while (i > 0) {
        i -= 1;
        var s = y[i];
        for (i + 1..@min(n, i + bw + 1)) |k| s -= l[k * (bw + 1) + (i + bw - k)] * y[k];
        y[i] = s / l[i * (bw + 1) + bw];
    }

    var sum: f64 = 0.0;
    for (y) |v| sum += v;
    const out = try allocator.alloc(f32, n);
    for (out, y) |*o, v| o.* = @floatCast(v / sum);
    return out;
}

/// Exact Gaussian weight generator for Gaussian weights.
pub fn getGaussKernel(sigma: f32) ![]f32 {
    var taps: usize = @intFromFloat(@ceil(sigma * 6 + 1));
    if (taps % 2 == 0) taps += 1;

    var kernel: std.ArrayList(f64) = .empty;
    defer kernel.deinit(allocator);
    try kernel.ensureTotalCapacity(allocator, taps);

    const half_taps = taps / 2;
    for (0..half_taps) |x| {
        const x_f64: f64 = @floatFromInt(x);
        const value = 1.0 / (@sqrt(2.0 * math.pi) * @as(f64, sigma)) *
            @exp(-(x_f64 * x_f64) / @as(f64, 2 * sigma * sigma));
        kernel.appendAssumeCapacity(value);
    }

    const first_value = kernel.items[0];
    for (kernel.items[1..]) |*item| {
        item.* *= 1.0 / first_value;
    }
    kernel.items[0] = 1.0;

    var full_kernel: std.ArrayList(f64) = .empty;
    defer full_kernel.deinit(allocator);
    try full_kernel.ensureTotalCapacity(allocator, taps);

    var i: usize = kernel.items.len;
    while (i > 0) : (i -= 1) {
        full_kernel.appendAssumeCapacity(kernel.items[i - 1]);
    }
    full_kernel.appendSliceAssumeCapacity(kernel.items[1..]);

    var sum: f64 = 0.0;
    for (full_kernel.items) |v| sum += v;

    const out_kernel = try allocator.alloc(f32, full_kernel.items.len);
    for (out_kernel, full_kernel.items) |*s, f| {
        s.* = @floatCast(f / sum);
    }
    return out_kernel;
}
