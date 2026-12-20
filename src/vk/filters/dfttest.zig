//! Native Vulkan 1.4 `DFTTest` filter (Vulkan)
//! (2D/3D frequency-domain denoiser, `sbsize=16`, `tbsize=1,3,5,7`).
//!
//! - Registers `clip:vnode:gpu; ... planes:int[]:opt;` -> `clip:vnode:gpu;`.
//! - Reads temporal windows directly from VapourSynth's GPU-resident frame cache via `rec.readsFrame(f)`
//!   with inline single-fold mirror reflection inside `fused_r{0..3}` (no `reflect_pad` pass, no padded scratch).
//! - Unprocessed planes are aliased zero-copy via `vkutil.allocOutputFrame`.
//! - Packs `window`, `window_freq` (when `zmean=1`), and `sigma_array` (when non-scalar) into one static `FilterBuffer`.

const std = @import("std");
const math = std.math;
const vk = @import("vulkan");
const vapoursynth = @import("vapoursynth");
const vs = vapoursynth.vapoursynth4;
const ZAPI = vapoursynth.ZAPI;

const vkctx = @import("../vkctx.zig");
const vkutil = @import("../vkutil.zig");
const dispatch = @import("shared").dispatch;
const sh = @import("shared").dfttest;
const host_alloc = @import("host_alloc.zig");
const Norm = host_alloc.DftNorm;
const CurveError = host_alloc.DftCurveError;
const SigmaFunc = host_alloc.DftSigmaFunc;
const SigmaCurves = host_alloc.DftSigmaCurves;

const allocator = std.heap.c_allocator;

const spv_fused_r0 = @embedFile("spv_dfttest_fused_r0");
const spv_fused_r1 = @embedFile("spv_dfttest_fused_r1");
const spv_fused_r2 = @embedFile("spv_dfttest_fused_r2");
const spv_fused_r3 = @embedFile("spv_dfttest_fused_r3");
const spv_col2im = @embedFile("spv_dfttest_col2im");

// C libm for table math (matches `dfttest2` bit-for-bit).
extern "c" fn cos(f64) f64;
extern "c" fn sin(f64) f64;
extern "c" fn pow(f64, f64) f64;

const BS: i32 = 16;

// Shewchuk exact summation for `wscale` (naive `+=` drifts by 1+ ULP vs reference).
fn fsum(values: []const f64) f64 {
    var partials: [64]f64 = undefined;
    var n: usize = 0;
    for (values) |item| {
        var x = item;
        var i: usize = 0;
        var j: usize = 0;
        while (j < n) : (j += 1) {
            var y = partials[j];
            if (@abs(x) < @abs(y)) {
                const t = x;
                x = y;
                y = t;
            }
            const hi = x + y;
            const lo = y - (hi - x);
            if (lo != 0.0) {
                partials[i] = lo;
                i += 1;
            }
            x = hi;
        }
        std.debug.assert(i < partials.len);
        partials[i] = x;
        n = i + 1;
    }
    if (n == 0) return 0.0;
    var hi = partials[n - 1];
    var lo: f64 = 0.0;
    var k = n - 1;
    while (k > 0) {
        const x = hi;
        const y = partials[k - 1];
        k -= 1;
        hi = x + y;
        const yr = hi - x;
        lo = y - yr;
        if (lo != 0.0) break;
    }
    if (k > 0 and ((lo < 0.0 and partials[k - 1] < 0.0) or (lo > 0.0 and partials[k - 1] > 0.0))) {
        const y2 = lo * 2.0;
        const x2 = hi + y2;
        if (y2 == x2 - hi) hi = x2;
    }
    return hi;
}

fn besselI0(p_in: f64) f64 {
    const p = p_in / 2.0;
    var n: f64 = 1.0;
    var t: f64 = 1.0;
    var d: f64 = 1.0;
    var k: i32 = 1;
    while (true) {
        n *= p;
        d *= @as(f64, @floatFromInt(k));
        const v = n / d;
        t += v * v;
        k += 1;
        if (k >= 15 or v <= 1e-8) break;
    }
    return t;
}

fn getWindowValue(location: f64, size: i32, mode: i32, beta: f64) f64 {
    const size_f: f64 = @floatFromInt(size);
    const temp = math.pi * location / size_f;
    return switch (mode) {
        0 => 0.5 * (1.0 - cos(2.0 * temp)),
        1 => 0.53836 - 0.46164 * cos(2.0 * temp),
        2 => 0.42 - 0.5 * cos(2.0 * temp) + 0.08 * cos(4.0 * temp),
        3 => 0.35875 - 0.48829 * cos(2.0 * temp) + 0.14128 * cos(4.0 * temp) - 0.01168 * cos(6.0 * temp),
        4 => blk: {
            const v = 2.0 * location / size_f - 1.0;
            break :blk besselI0(math.pi * beta * @sqrt(1.0 - v * v)) / besselI0(math.pi * beta);
        },
        5 => 0.27105140069342415 - 0.433297939234486060 * cos(2.0 * temp) + 0.218122999543110620 * cos(4.0 * temp) - 0.065925446388030898 * cos(6.0 * temp) + 0.010811742098372268 * cos(8.0 * temp) - 7.7658482522509342e-4 * cos(10.0 * temp) + 1.3887217350903198e-5 * cos(12.0 * temp),
        6 => 0.2810639 - 0.5208972 * cos(2.0 * temp) + 0.1980399 * cos(4.0 * temp),
        7 => 1.0,
        8 => 1.0 - 2.0 * @abs(location - size_f / 2.0) / size_f,
        9 => 0.62 - 0.48 * (location / size_f - 0.5) - 0.38 * cos(2.0 * temp),
        10 => 0.355768 - 0.487396 * cos(2.0 * temp) + 0.144232 * cos(4.0 * temp) - 0.012604 * cos(6.0 * temp),
        11 => 0.3635819 - 0.4891775 * cos(2.0 * temp) + 0.1365995 * cos(4.0 * temp) - 0.0106411 * cos(6.0 * temp),
        else => unreachable,
    };
}

fn normalizeWindow(window: []f64, size: i32, step: i32) void {
    var nw: [16]f64 = @splat(0.0);
    var q: i32 = 0;
    while (q < size) : (q += 1) {
        var h: i32 = q;
        while (h >= 0) : (h -= step) {
            nw[@intCast(q)] += window[@intCast(h)] * window[@intCast(h)];
        }
        h = q + step;
        while (h < size) : (h += step) {
            nw[@intCast(q)] += window[@intCast(h)] * window[@intCast(h)];
        }
    }
    q = 0;
    while (q < size) : (q += 1) {
        window[@intCast(q)] = window[@intCast(q)] / @sqrt(nw[@intCast(q)]);
    }
}

const WindowParts = struct {
    window: []f64,
    spatial: [16]f64,
    temporal_div: [7]f64,
};

fn getWindow(radius: i32, block_step: i32, swin: i32, sbeta: f64, twin: i32, tbeta: f64) !WindowParts {
    const tw: usize = @intCast(2 * radius + 1);
    var temporal: [7]f64 = @splat(0.0);
    for (0..tw) |i| {
        temporal[i] = getWindowValue(@as(f64, @floatFromInt(i)) + 0.5, 2 * radius + 1, twin, tbeta);
    }
    var spatial: [16]f64 = undefined;
    for (0..16) |i| {
        spatial[i] = getWindowValue(@as(f64, @floatFromInt(i)) + 0.5, BS, swin, sbeta);
    }
    normalizeWindow(spatial[0..16], BS, block_step);

    const window = try allocator.alloc(f64, tw * 256);
    const div = @sqrt(@as(f64, @floatFromInt(2 * radius + 1))) * @as(f64, @floatFromInt(BS));
    var temporal_div: [7]f64 = @splat(0.0);
    for (0..tw) |t| temporal_div[t] = temporal[t] / div;
    var idx: usize = 0;
    for (0..tw) |t| {
        for (0..16) |s1| {
            for (0..16) |s2| {
                window[idx] = (temporal[t] * spatial[s1] * spatial[s2]) / div;
                idx += 1;
            }
        }
    }
    return .{
        .window = window,
        .spatial = spatial,
        .temporal_div = temporal_div,
    };
}

const Complex = struct { re: f64, im: f64 };

fn dftReal(dst: []Complex, dst_stride: usize, src: []const f64, src_stride: usize, n: i32) void {
    const out_num = @divTrunc(n, 2) + 1;
    var i: i32 = 0;
    while (i < out_num) : (i += 1) {
        var sum: Complex = .{ .re = 0.0, .im = 0.0 };
        var j: i32 = 0;
        while (j < n) : (j += 1) {
            const imag = @as(f64, @floatFromInt(-2 * i * j)) * math.pi / @as(f64, @floatFromInt(n));
            const s = src[@as(usize, @intCast(j)) * src_stride];
            sum.re += s * cos(imag);
            sum.im += s * sin(imag);
        }
        dst[@as(usize, @intCast(i)) * dst_stride] = sum;
    }
}

fn dftCplx(dst: []Complex, src: []const Complex, n: i32, stride: usize) void {
    var out: [7]Complex = undefined;
    var out16: [16]Complex = undefined;
    const o: []Complex = if (n <= 7) out[0..@intCast(n)] else out16[0..@intCast(n)];
    var i: i32 = 0;
    while (i < n) : (i += 1) {
        var sum: Complex = .{ .re = 0.0, .im = 0.0 };
        var j: i32 = 0;
        while (j < n) : (j += 1) {
            const imag = @as(f64, @floatFromInt(-2 * i * j)) * math.pi / @as(f64, @floatFromInt(n));
            const wre = cos(imag);
            const wim = sin(imag);
            const s = src[@as(usize, @intCast(j)) * stride];
            sum.re += s.re * wre - s.im * wim;
            sum.im += s.re * wim + s.im * wre;
        }
        o[@intCast(i)] = sum;
    }
    i = 0;
    while (i < n) : (i += 1) {
        dst[@as(usize, @intCast(i)) * stride] = o[@intCast(i)];
    }
}

fn rdftTables(radius: i32, input: []const f64) ![]f64 {
    const tw: usize = @intCast(2 * radius + 1);
    const cols: usize = 9;
    const csize = tw * 16 * cols;

    const output = try allocator.alloc(Complex, csize);
    defer allocator.free(output);
    const output2 = try allocator.alloc(Complex, csize);
    defer allocator.free(output2);

    if (radius == 0) {
        for (0..16) |i| {
            dftReal(output[i * cols ..], 1, input[i * 16 ..], 1, BS);
        }
        for (0..cols) |i| {
            dftCplx(output2[i..], output[i..], BS, cols);
        }
        const ret = try allocator.alloc(f64, csize * 2);
        for (output2, 0..) |v, i| {
            ret[i * 2] = v.re;
            ret[i * 2 + 1] = v.im;
        }
        return ret;
    }

    for (0..tw * 16) |i| {
        dftReal(output[i * cols ..], 1, input[i * 16 ..], 1, BS);
    }
    for (0..tw) |i| {
        for (0..cols) |j| {
            dftCplx(output2[i * 16 * cols + j ..], output[i * 16 * cols + j ..], BS, cols);
        }
    }
    for (0..16 * cols) |i| {
        dftCplx(output[i..], output2[i..], 2 * radius + 1, 16 * cols);
    }
    const ret = try allocator.alloc(f64, csize * 2);
    for (output, 0..) |v, i| {
        ret[i * 2] = v.re;
        ret[i * 2 + 1] = v.im;
    }
    return ret;
}

fn applyNorm(n: Norm, x: f64) f64 {
    return switch (n) {
        .identity => x,
        .sqrt => @sqrt(x),
        .cbrt => pow(x, 1.0 / 3.0),
    };
}

fn curveErrorMessage(err: CurveError) [:0]const u8 {
    return switch (err) {
        error.OutOfMemory => "DFTTest: out of memory.",
        error.IncompleteRange => "DFTTest: slocation/ssx/ssy/sst must cover the full [0, 1] frequency range.",
        error.DuplicateLocations => "DFTTest: slocation/ssx/ssy/sst must not contain duplicate frequency positions.",
    };
}

fn getLocation(position: i32, length: i32) f64 {
    if (length == 1) return 0.0;
    const half = @divTrunc(length, 2);
    if (position > half) {
        return @as(f64, @floatFromInt(length - position)) / @as(f64, @floatFromInt(half));
    }
    return @as(f64, @floatFromInt(position)) / @as(f64, @floatFromInt(half));
}

fn getSigma(position: i32, length: i32, func: *const SigmaFunc) ?f64 {
    if (length == 1) return 1.0;
    return func.eval(getLocation(position, length));
}

fn calcPadSize(size: i32, block_step: i32) i32 {
    const rem = @mod(size, BS);
    return size + (if (rem != 0) BS - rem else 0) + @max(BS - block_step, block_step) * 2;
}

fn calcPadNum(size: i32, block_step: i32) i32 {
    return @divTrunc(calcPadSize(size, block_step) - BS, block_step) + 1;
}

const Geom = struct {
    w: u32 = 0,
    h: u32 = 0,
    hn: u32 = 0,
    vn: u32 = 0,
    pad_x: u32 = 0,
    pad_y: u32 = 0,
    acc_stride: u32 = 0,
    acc_off: u64 = 0,
    fused_grid: dispatch.Grid2D = .{ .x = 0, .y = 1 },
};

const FusedSpecData = extern struct {
    block_step: u32,
    filter_type: u32,
    zmean: u32,
    sigma_is_scalar: u32,
    src_fmt: u32,
    wfreq_off: u32,
    sigma_off: u32,
    temporal_synth_fp_bits: u32,
    sigma_scalar_bits: u32,
    sigma2_bits: u32,
    pmin_bits: u32,
    pmax_bits: u32,
    beta_bits: u32,
};

const Data = struct {
    node: ?*vs.Node = null,
    vi: vs.VideoInfo = undefined,

    ctx: ?*vkctx.VkCtx = null,
    pool: ?vkutil.ExecPool = null,

    layout_fused: vk.PipelineLayout = .null,
    layout_col2im: vk.PipelineLayout = .null,
    pipe_fused: vk.Pipeline = .null,
    pipe_col2im: vk.Pipeline = .null,

    tables_buf: ?vkutil.FilterBuffer = null,

    radius: u32 = 0,
    bytes: u32 = 1,
    out_scale: f32 = 1.0,
    peak_f: f32 = 255.0,

    process: [3]bool = .{ false, false, false },
    all_processed: bool = false,
    geom: [3]Geom = .{ .{}, .{}, .{} },
    acc_bytes: u64 = 0,

    fn deinit(self: *Data, vsapi: *const vs.API) void {
        const drained = if (self.pool) |p| p.drainForTeardown() else true;
        if (drained) {
            if (self.ctx) |ctx| {
                if (self.tables_buf) |*b| b.deinit();
                ctx.destroyPipeline(self.pipe_fused);
                ctx.destroyPipeline(self.pipe_col2im);
                ctx.destroyPipelineLayout(self.layout_fused);
                ctx.destroyPipelineLayout(self.layout_col2im);
                vkctx.release(ctx);
            }
            if (self.pool) |p| p.free();
        }
        if (self.node) |n| vsapi.freeNode.?(n);
    }
};

fn fusedSpv(radius: u32) []const u8 {
    return switch (radius) {
        0 => spv_fused_r0,
        1 => spv_fused_r1,
        2 => spv_fused_r2,
        3 => spv_fused_r3,
        else => unreachable,
    };
}

fn finalizeEntry(src_fmt: u32) [:0]const u8 {
    return switch (src_fmt) {
        sh.src_fmt_u8 => "finalize_u8",
        sh.src_fmt_u16 => "finalize_u16",
        sh.src_fmt_f32 => "finalize_f32",
        else => unreachable,
    };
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
    const nf: i32 = @intCast(d.vi.numFrames);
    const tw: usize = @intCast(2 * r + 1);

    if (activation_reason == .Initial) {
        var prev_idx: c_int = -1;
        for (0..tw) |t| {
            const idx: c_int = @intCast(@min(@max(ni - r + @as(i32, @intCast(t)), 0), nf - 1));
            if (idx == prev_idx) continue;
            prev_idx = idx;
            zapi.requestFrameFilter(idx, d.node);
        }
        return null;
    }
    if (activation_reason != .AllFramesReady) return null;

    var frames: [7]*const vs.Frame = undefined;
    var unique_frames: [7]*const vs.Frame = undefined;
    var n_uniq: usize = 0;
    defer for (unique_frames[0..n_uniq]) |f| zapi.freeFrame(f);

    var prev_idx: c_int = -1;
    for (0..tw) |t| {
        const idx: c_int = @intCast(@min(@max(ni - r + @as(i32, @intCast(t)), 0), nf - 1));
        if (t > 0 and idx == prev_idx) {
            frames[t] = frames[t - 1];
            continue;
        }
        prev_idx = idx;
        const f = zapi.getFrameFilter(idx, d.node) orelse return null;
        frames[t] = f;
        unique_frames[n_uniq] = f;
        n_uniq += 1;
    }

    const ctx = d.ctx.?;
    const center_frame = frames[d.radius];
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

    const num_planes: usize = @intCast(d.vi.format.numPlanes);
    const bps: usize = d.bytes;

    var out_addr: [3]u64 = @splat(0);
    var out_stride: [3]u32 = @splat(0);
    var src_addr: [3][7]u64 = @splat(@splat(0));
    var src_stride: [3][7]u32 = @splat(@splat(0));

    for (0..num_planes) |p| {
        if (!d.process[p]) continue;
        const pi: c_int = @intCast(p);

        const dp = vkutil.resolveGpuPlane(ctx, zapi, dst_f, pi, bps);
        out_addr[p] = dp.addr;
        out_stride[p] = dp.stride_elems;

        for (0..tw) |t| {
            const sp = vkutil.resolveGpuPlane(ctx, zapi, frames[t], pi, bps);
            src_addr[p][t] = sp.addr;
            src_stride[p][t] = sp.stride_elems;
        }
    }

    var rec = d.pool.?.acquire() catch |err| {
        ctx.logCore(.Critical, "DFTTest: gpuExecAcquire failed: {}", .{err});
        vkutil.setFrameError(zapi, "DFTTest: failed to begin GPU execution");
        return null;
    };
    defer rec.abandon();

    for (unique_frames[0..n_uniq]) |f| rec.readsFrame(f);
    for (0..num_planes) |p| {
        if (d.process[p]) rec.writesPlane(dst_f, @intCast(p));
    }

    const scratch = vkutil.FrameScratch.createDeviceLocal(ctx, d.acc_bytes) catch {
        vkutil.setFrameError(zapi, "DFTTest: failed to allocate accumulator GPU buffer");
        return null;
    };
    rec.usesBuffer(scratch.handle);

    const dev = ctx.dev;

    // 0. Clear compact i32 fixed-point accumulator across all processed planes.
    dev.cmdFillBuffer(rec.cmd, scratch.buffer, 0, d.acc_bytes, 0);
    vkutil.cmdTransferToComputeBarrier(ctx, rec.cmd);

    // 1. Fused 3D-RDFT -> spectral filter -> IRDFT -> direct windowed i32 atomicAdd synthesis.
    dev.cmdBindPipeline(rec.cmd, .compute, d.pipe_fused);
    for (0..num_planes) |p| {
        if (!d.process[p]) continue;
        const g = &d.geom[p];
        const push = sh.FusedPush{
            .dst_addr = scratch.address + g.acc_off,
            .tables_addr = d.tables_buf.?.address,
            .src0 = src_addr[p][0],
            .src1 = src_addr[p][1],
            .src2 = src_addr[p][2],
            .src3 = src_addr[p][3],
            .src4 = src_addr[p][4],
            .src5 = src_addr[p][5],
            .src6 = src_addr[p][6],
            .stride0 = src_stride[p][0],
            .stride1 = src_stride[p][1],
            .stride2 = src_stride[p][2],
            .stride3 = src_stride[p][3],
            .stride4 = src_stride[p][4],
            .stride5 = src_stride[p][5],
            .stride6 = src_stride[p][6],
            .width = g.w,
            .height = g.h,
            .hn = g.hn,
            .vn = g.vn,
            .offset_x = g.pad_x,
            .offset_y = g.pad_y,
            .acc_stride = g.acc_stride,
        };
        vkutil.pushConstants(ctx, rec.cmd, d.layout_fused, push);
        dev.cmdDispatch(rec.cmd, g.fused_grid.x, g.fused_grid.y, 1);
    }
    vkutil.cmdComputeBarrier(ctx, rec.cmd);

    // 2. Vectorized accumulator finalization (`LDG.128` -> packed `STG.32/64/128`).
    dev.cmdBindPipeline(rec.cmd, .compute, d.pipe_col2im);
    for (0..num_planes) |p| {
        if (!d.process[p]) continue;
        const g = &d.geom[p];
        const push = sh.FinalizePush{
            .dst_addr = out_addr[p],
            .acc_addr = scratch.address + g.acc_off,
            .width = g.w,
            .height = g.h,
            .dst_stride = out_stride[p],
            .acc_stride = g.acc_stride,
            .out_scale = d.out_scale,
            .peak_f = d.peak_f,
        };
        vkutil.pushConstants(ctx, rec.cmd, d.layout_col2im, push);
        dev.cmdDispatch(rec.cmd, vkutil.ceilDiv(g.w, 128), vkutil.ceilDiv(g.h, 8), 1);
    }

    _ = rec.submit() catch |err| {
        ctx.logCore(.Critical, "DFTTest: gpuExecSubmit failed: {}", .{err});
        vkutil.setFrameError(zapi, "DFTTest: GPU submission failed");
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

pub fn create(in: ?*const vs.Map, out: ?*vs.Map, _: ?*anyopaque, core: ?*vs.Core, vsapi: ?*const vs.API) callconv(.c) void {
    var d: Data = .{};
    var keep = false;
    defer if (!keep) d.deinit(vsapi.?);

    const zapi = ZAPI.init(vsapi, core, null);
    const map_in = zapi.initZMap(in);
    const map_out = zapi.initZMap(out);

    d.node, const vi_ptr = map_in.getNodeVi("clip").?;

    d.vi = vi_ptr.*;
    const fmt = d.vi.format;
    const bits: i32 = fmt.bitsPerSample;
    const depth_ok = (fmt.sampleType == .Float and bits == 32) or
        (fmt.sampleType == .Integer and bits >= 8 and bits <= 16);
    if (!depth_ok or !d.vi.isConstant() or
        (fmt.colorFamily != .Gray and fmt.colorFamily != .YUV and fmt.colorFamily != .RGB))
    {
        return map_out.setError("DFTTest: input must be 8-16 bit integer or 32 bit float, Gray/YUV/RGB, constant format.");
    }
    if (!vkutil.checkVideoInfoFitsU32(&d.vi)) {
        return map_out.setError("DFTTest: plane exceeds 4 GiB addressing limit.");
    }
    d.bytes = @intCast(fmt.bytesPerSample);

    const ftype = map_in.get(i32, "ftype") orelse 0;
    if (ftype < 0 or ftype > 4) return map_out.setError("DFTTest: ftype must be 0, 1, 2, 3, or 4.");

    var sigma = map_in.get(f64, "sigma") orelse 8.0;
    var sigma2 = map_in.get(f64, "sigma2") orelse 8.0;
    var pmin = map_in.get(f64, "pmin") orelse 0.0;
    var pmax = map_in.get(f64, "pmax") orelse 500.0;
    if (!math.isFinite(sigma) or !math.isFinite(sigma2) or !math.isFinite(pmin) or !math.isFinite(pmax))
        return map_out.setError("DFTTest: sigma/sigma2/pmin/pmax must be finite.");
    if (pmin < 0 or pmax < 0) return map_out.setError("DFTTest: pmin/pmax must be >= 0.");

    const sbsize = map_in.get(i32, "sbsize") orelse 16;
    if (sbsize != 16) return map_out.setError("DFTTest: sbsize must be 16.");
    const sosize = map_in.get(i32, "sosize") orelse 12;
    if (sosize < 0 or sosize > 15) return map_out.setError("DFTTest: sosize must be 0..15.");
    if (sosize > 8 and @mod(sbsize, sbsize - sosize) != 0)
        return map_out.setError("DFTTest: spatial overlap > 50% requires that sbsize-sosize is a divisor of sbsize.");

    const tbsize = map_in.get(i32, "tbsize") orelse 3;
    if (tbsize < 1 or tbsize > 7) return map_out.setError("DFTTest: tbsize must be odd, 1..7 (temporal radius 0..3).");
    if (@mod(tbsize, 2) == 0) return map_out.setError("DFTTest: tbsize must be odd.");

    const swin = map_in.get(i32, "swin") orelse 0;
    const twin = map_in.get(i32, "twin") orelse 7;
    if (swin < 0 or swin > 11 or twin < 0 or twin > 11)
        return map_out.setError("DFTTest: swin/twin must be 0..11.");

    const sbeta = map_in.get(f64, "sbeta") orelse 2.5;
    const tbeta = map_in.get(f64, "tbeta") orelse 2.5;
    if (!math.isFinite(sbeta) or !math.isFinite(tbeta))
        return map_out.setError("DFTTest: sbeta/tbeta must be finite.");

    const zmean = map_in.get(bool, "zmean") orelse true;
    const f0beta = map_in.get(f64, "f0beta") orelse 1.0;
    const b32: f32 = @floatCast(f0beta);
    if (!(f0beta > 0) or !math.isFinite(b32) or b32 < math.floatMin(f32))
        return map_out.setError("DFTTest: f0beta must be > 0 (and a normal f32 value).");

    const ssystem = map_in.get(i32, "ssystem") orelse 0;
    if (ssystem < 0 or ssystem > 1) return map_out.setError("DFTTest: ssystem must be 0 or 1.");

    const slocation = map_in.get([]const f64, "slocation");
    const ssx = map_in.get([]const f64, "ssx");
    const ssy = map_in.get([]const f64, "ssy");
    const sst = map_in.get([]const f64, "sst");
    inline for (.{ slocation, ssx, ssy, sst }, .{ "slocation", "ssx", "ssy", "sst" }) |arr, nm| {
        if (arr) |a| {
            if (a.len % 2 != 0 or a.len < 2)
                return map_out.setError("DFTTest: number of elements in " ++ nm ++ " must be a non-zero multiple of 2.");
            for (a, 0..) |v, i| {
                if (!math.isFinite(v) or (i % 2 == 1 and v < 0))
                    return map_out.setError("DFTTest: " ++ nm ++ " values must be finite, with sigmas >= 0.");
            }
        }
    }

    const radius: i32 = @divTrunc(tbsize - 1, 2);
    const block_step: i32 = sbsize - sosize;
    const tw: usize = @intCast(2 * radius + 1);
    d.radius = @intCast(radius);

    const num_planes: usize = @intCast(fmt.numPlanes);
    const planes = vkutil.parsePlanes(map_in, num_planes) catch |err| {
        return map_out.setError(switch (err) {
            error.OutOfRange => "DFTTest: plane index out of range.",
            error.Duplicate => "DFTTest: plane specified twice.",
        });
    };
    d.process = planes.process;
    d.all_processed = planes.all_processed;

    var filter_type: u32 = @intCast(ftype);
    if (ftype == 0) {
        if (@abs(f0beta - 1.0) < 0.00005) {
            filter_type = 0;
        } else if (@abs(f0beta - 0.5) < 0.0005) {
            filter_type = 6;
        } else {
            filter_type = 5;
        }
    }

    const sub_w: u5 = @intCast(fmt.subSamplingW);
    const sub_h: u5 = @intCast(fmt.subSamplingH);
    var any_plane = false;
    for (0..num_planes) |pi| {
        if (!d.process[pi]) continue;
        any_plane = true;
        const pw_in: i32 = if (pi == 0) d.vi.width else d.vi.width >> sub_w;
        const ph_in: i32 = if (pi == 0) d.vi.height else d.vi.height >> sub_h;
        const pw = calcPadSize(pw_in, block_step);
        const ph = calcPadSize(ph_in, block_step);
        const hn = calcPadNum(pw_in, block_step);
        const vn = calcPadNum(ph_in, block_step);

        const ox = @divTrunc(pw - pw_in, 2);
        const oy = @divTrunc(ph - ph_in, 2);
        if (ox > pw_in - 1 or (pw - pw_in - ox) > pw_in - 1 or oy > ph_in - 1 or (ph - ph_in - oy) > ph_in - 1)
            return map_out.setError("DFTTest: a processed plane is too small for the padded block layout.");

        const nblk: u64 = @as(u64, @intCast(hn)) * @as(u64, @intCast(vn));
        if (nblk >= (1 << 31))
            return map_out.setError("DFTTest: frame too large.");

        // Align each plane's i32 accumulator to 256 bytes, with 4-element-aligned row stride for LDG.128.
        const acc_stride = std.mem.alignForward(u32, @intCast(pw_in), 4);
        const plane_bytes: u64 = @as(u64, acc_stride) * @as(u64, @intCast(ph_in)) * @sizeOf(i32);
        d.acc_bytes = std.mem.alignForward(u64, d.acc_bytes, 256);
        d.geom[pi] = .{
            .w = @intCast(pw_in),
            .h = @intCast(ph_in),
            .hn = @intCast(hn),
            .vn = @intCast(vn),
            .pad_x = @intCast(ox),
            .pad_y = @intCast(oy),
            .acc_stride = acc_stride,
            .acc_off = d.acc_bytes,
        };
        d.acc_bytes += plane_bytes;
    }
    if (!any_plane) return map_out.setError("DFTTest: no planes to process.");
    if (d.acc_bytes >= (1 << 32))
        return map_out.setError("DFTTest: frame too large (device buffers exceed 4 GiB).");

    const win_parts = getWindow(radius, block_step, swin, sbeta, twin, tbeta) catch
        return map_out.setError("DFTTest: out of memory.");
    const window = win_parts.window;
    defer allocator.free(window);
    for (window) |wv| {
        if (!math.isFinite(wv)) return map_out.setError("DFTTest: sbeta/tbeta too large (the Kaiser window is not finite).");
    }

    const sq = allocator.alloc(f64, window.len) catch return map_out.setError("DFTTest: out of memory.");
    defer allocator.free(sq);
    for (sq, window) |*s, wv| s.* = wv * wv;
    const wscale = fsum(sq);

    const sigma_is_scalar = slocation == null and ssx == null and ssy == null and sst == null;
    var sigma_array: []f64 = &.{};
    defer if (sigma_array.len > 0) allocator.free(sigma_array);

    if (!sigma_is_scalar) {
        const norm: Norm = if (slocation != null and ssystem == 1)
            .identity
        else if (tbsize == 1)
            .sqrt
        else
            .cbrt;

        const curves = SigmaCurves.init(allocator, slocation, ssx, ssy, sst, norm, sigma, applyNorm) catch |err|
            return map_out.setError(curveErrorMessage(err));
        defer curves.deinit(allocator);
        const fx = curves.fx;
        const fy = curves.fy;
        const ft = curves.ft;

        sigma_array = allocator.alloc(f64, tw * 16 * 9) catch return map_out.setError("DFTTest: out of memory.");
        var idx: usize = 0;
        var fail = false;
        if (ssystem == 0) {
            var t: i32 = 0;
            while (t < 2 * radius + 1) : (t += 1) {
                const st = getSigma(t, 2 * radius + 1, &ft) orelse {
                    fail = true;
                    break;
                };
                var y: i32 = 0;
                while (y < BS and !fail) : (y += 1) {
                    const sy = getSigma(y, BS, &fy) orelse {
                        fail = true;
                        break;
                    };
                    var x: i32 = 0;
                    while (x < @divTrunc(BS, 2) + 1) : (x += 1) {
                        const sx = getSigma(x, BS, &fx) orelse {
                            fail = true;
                            break;
                        };
                        sigma_array[idx] = st * sy * sx;
                        idx += 1;
                    }
                }
                if (fail) break;
            }
        } else {
            const ndim: f64 = if (radius > 0) 3.0 else 2.0;
            var t: i32 = 0;
            while (t < 2 * radius + 1) : (t += 1) {
                const lt = getLocation(t, 2 * radius + 1);
                var y: i32 = 0;
                while (y < BS and !fail) : (y += 1) {
                    const ly = getLocation(y, BS);
                    var x: i32 = 0;
                    while (x < @divTrunc(BS, 2) + 1) : (x += 1) {
                        const lx = getLocation(x, BS);
                        const location = @sqrt((lt * lt + ly * ly + lx * lx) / ndim);
                        sigma_array[idx] = ft.eval(location) orelse {
                            fail = true;
                            break;
                        };
                        idx += 1;
                    }
                }
                if (fail) break;
            }
        }
        if (fail)
            return map_out.setError("DFTTest: slocation/ssx/ssy/sst must cover the full [0, 1] frequency range.");
    }

    if (ftype < 2) {
        if (sigma_is_scalar) {
            sigma *= wscale;
        } else {
            for (sigma_array) |*s| s.* *= wscale;
        }
        sigma2 *= wscale;
    }
    pmin *= wscale;
    pmax *= wscale;

    {
        var ok = math.isFinite(@as(f32, @floatCast(sigma2))) and
            math.isFinite(@as(f32, @floatCast(pmin))) and
            math.isFinite(@as(f32, @floatCast(pmax)));
        if (sigma_is_scalar) {
            ok = ok and math.isFinite(@as(f32, @floatCast(sigma)));
        } else {
            for (sigma_array) |sv| ok = ok and math.isFinite(@as(f32, @floatCast(sv)));
        }
        if (!ok) return map_out.setError("DFTTest: sigma/sigma2/pmin/pmax too large (overflow f32 after window scaling).");
    }

    var peak_gain: f64 = 1.0;
    if (ftype >= 2) {
        var sumw: f64 = 0;
        for (window) |wv| sumw += @abs(wv);
        const max_f32_mult = @as(f64, math.floatMax(f32)) / (255.0 * sumw * sumw * 1024.0);
        // Keep peak_gain within the i32 fixed-point accumulator headroom (fp_scale >= 2.0, >= 4x margin on [0, 255]).
        const max_mult = @min(max_f32_mult, 262144.0 * 4.0);
        var peak_val: f64 = if (ftype == 3) @abs(sigma2) else 0;
        if (sigma_is_scalar) {
            peak_val = @max(peak_val, @abs(sigma));
        } else {
            for (sigma_array) |sv| peak_val = @max(peak_val, @abs(sv));
        }
        if (!(peak_val <= max_mult))
            return map_out.setError("DFTTest: sigma/sigma2 too large for ftype=2/3/4 (filtered coefficients or accumulator overflow).");
        peak_gain = @max(1.0, peak_val);
    }

    if (ftype == 4) {
        const pmin32: f32 = @floatCast(pmin);
        const pmax32: f32 = @floatCast(pmax);
        var den: f32 = pmin32 * pmax32;
        if (den < math.floatMin(f32)) den = 0;
        const q: f32 = pmax32 / (den + 1e-15);
        if (!math.isFinite(q))
            return map_out.setError("DFTTest: pmax too large for ftype=4 with this pmin (psd=0 gives 0*inf = NaN).");
    }

    var window_freq: []f64 = &.{};
    defer if (window_freq.len > 0) allocator.free(window_freq);
    if (zmean) {
        const scaled = allocator.alloc(f64, window.len) catch return map_out.setError("DFTTest: out of memory.");
        defer allocator.free(scaled);
        for (scaled, window) |*s, wv| s.* = wv * 255.0;
        window_freq = rdftTables(radius, scaled) catch return map_out.setError("DFTTest: out of memory.");
    }

    // Format parameters.
    const src_fmt: u32 = if (fmt.sampleType == .Float)
        sh.src_fmt_f32
    else if (bits <= 8)
        sh.src_fmt_u8
    else
        sh.src_fmt_u16;
    const scale_f64: f64 = if (fmt.sampleType == .Float)
        255.0
    else
        1.0 / @as(f64, @floatFromInt(@as(u32, 1) << @intCast(bits - 8)));
    const inv_scale_f64: f64 = if (fmt.sampleType == .Float)
        1.0 / 255.0
    else
        @floatFromInt(@as(u32, 1) << @intCast(bits - 8));
    d.peak_f = if (fmt.sampleType == .Float)
        0.0
    else
        @floatFromInt((@as(u32, 1) << @intCast(bits)) - 1);

    // Power-of-2 fixed-point accumulator scale: default 2^18 (+/-8192 in [0,255] units = +/-32.0 float,
    // ~3e-8 RMS error, 60x tighter than test_dfttest's 2e-6 tol), scaled down for high-gain ftype>=2.
    var fp_scale: f64 = 262144.0;
    while (fp_scale > 1.0 and fp_scale * peak_gain > 262144.0 * 8.0) {
        fp_scale *= 0.5;
    }
    const temporal_synth_fp_f: f32 = @floatCast(win_parts.temporal_div[@intCast(radius)] * fp_scale);
    d.out_scale = @floatCast(inv_scale_f64 / fp_scale);

    // Pack static f32 tables into a single contiguous buffer:
    // [spatial_win: 16][temporal_analysis: tw][pad to even][window_freq][sigma_array].
    const wfreq_off = std.mem.alignForward(u32, 16 + @as(u32, @intCast(tw)), 2);
    const sigma_off: u32 = wfreq_off + @as(u32, @intCast(window_freq.len));
    const total_floats: usize = @as(usize, sigma_off) + sigma_array.len;
    const host_tables = allocator.alloc(f32, total_floats) catch return map_out.setError("DFTTest: out of memory.");
    defer allocator.free(host_tables);
    @memset(host_tables, 0.0);
    for (win_parts.spatial, 0..) |v, i| host_tables[i] = @floatCast(v);
    for (0..tw) |t| host_tables[16 + t] = @floatCast(win_parts.temporal_div[t] * scale_f64);
    for (window_freq, 0..) |v, i| host_tables[wfreq_off + i] = @floatCast(v);
    for (sigma_array, 0..) |v, i| host_tables[sigma_off + i] = @floatCast(v);

    // Acquire Vulkan context & validate subgroup size 32 and shared memory budget.
    const ctx = vkctx.acquire(core.?, vsapi.?) catch return vkutil.setCreateError(map_out, "DFTTest: failed to initialize Vulkan context");
    d.ctx = ctx;

    if (ctx.caps.max_shared_mem < sh.smemBytes(d.radius)) {
        return map_out.setError("DFTTest: Vulkan device has insufficient compute shared memory.");
    }
    if (ctx.caps.min_subgroup_size > 32 or ctx.caps.max_subgroup_size < 32) {
        return map_out.setError("DFTTest: Vulkan device does not support 32-lane compute subgroups.");
    }

    const tiles_per_wg = sh.tilesPerWg(d.radius);
    for (0..num_planes) |pi| {
        if (!d.process[pi]) continue;
        const g = &d.geom[pi];
        const num_blocks: u64 = @as(u64, g.hn) * @as(u64, g.vn);
        const total_groups: u64 = dispatch.ceilDivU64(num_blocks, tiles_per_wg);
        g.fused_grid = dispatch.tile1D(
            total_groups,
            ctx.caps.max_compute_work_group_count[0],
            ctx.caps.max_compute_work_group_count[1],
            tiles_per_wg,
        ) catch return map_out.setError("DFTTest: frame dispatch exceeds Vulkan compute workgroup limits.");
        if (@import("builtin").mode == .debug and g.fused_grid.y > 1) {
            std.log.warn("DFTTest multi-row fused dispatch: plane={d} grid={d}x{d}", .{ pi, g.fused_grid.x, g.fused_grid.y });
        }
    }

    d.pool = vkutil.ExecPool.init(ctx, .compute) catch return vkutil.setCreateError(map_out, "DFTTest: failed to create GPU exec pool");
    d.tables_buf = vkutil.FilterBuffer.createStatic(ctx, &d.pool.?, std.mem.sliceAsBytes(host_tables)) catch {
        return vkutil.setCreateError(map_out, "DFTTest: failed to upload constant filter tables to GPU");
    };
    d.layout_fused = ctx.createPushOnlyLayout(@sizeOf(sh.FusedPush)) catch return map_out.setError("DFTTest: failed to create fused pipeline layout.");
    d.layout_col2im = ctx.createPushOnlyLayout(@sizeOf(sh.FinalizePush)) catch return map_out.setError("DFTTest: failed to create finalize pipeline layout.");

    var zmean_mode: u32 = 0;
    if (zmean) {
        var t0_only = true;
        if (radius > 0) {
            for (window_freq[288..]) |v| {
                if (@abs(v) > 1e-12) {
                    t0_only = false;
                    break;
                }
            }
        }
        zmean_mode = if (t0_only) 1 else 2;
    }

    const spec_data = FusedSpecData{
        .block_step = @intCast(block_step),
        .filter_type = filter_type,
        .zmean = zmean_mode,
        .sigma_is_scalar = @intFromBool(sigma_is_scalar),
        .src_fmt = src_fmt,
        .wfreq_off = wfreq_off,
        .sigma_off = sigma_off,
        .temporal_synth_fp_bits = @bitCast(temporal_synth_fp_f),
        .sigma_scalar_bits = @bitCast(@as(f32, @floatCast(sigma))),
        .sigma2_bits = @bitCast(@as(f32, @floatCast(sigma2))),
        .pmin_bits = @bitCast(@as(f32, @floatCast(pmin))),
        .pmax_bits = @bitCast(@as(f32, @floatCast(pmax))),
        .beta_bits = @bitCast(@as(f32, @floatCast(f0beta))),
    };
    const spec_info = vkutil.specInfo(FusedSpecData, &spec_data);

    d.pipe_fused = ctx.createComputePipeline(.{
        .spv = fusedSpv(@intCast(radius)),
        .entry = "fused",
        .layout = d.layout_fused,
        .spec_info = &spec_info,
        .required_subgroup_size = 32,
        .debug_label = "dfttest_fused",
    }) catch return map_out.setError("DFTTest: failed to create fused compute pipeline.");

    d.pipe_col2im = ctx.createComputePipeline(.{
        .spv = spv_col2im,
        .entry = finalizeEntry(src_fmt),
        .layout = d.layout_col2im,
        .debug_label = "dfttest_finalize",
    }) catch return map_out.setError("DFTTest: failed to create finalize compute pipeline.");

    const data = allocator.create(Data) catch return map_out.setError("DFTTest: out of memory.");
    data.* = d;
    keep = true;

    var deps = [_]vs.FilterDependency{
        .{ .source = data.node, .requestPattern = if (data.radius > 0) .General else .StrictSpatial },
    };
    zapi.createVideoFilterEx(out, "DFTTest", &data.vi, getFrame, free, .Parallel, .{ .gpu_output = true }, &deps, data);
}
