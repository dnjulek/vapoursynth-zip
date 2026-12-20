//! Native Vulkan 1.4 SSIMULACRA2 metric filter (`vszip.SSIMULACRA2`).
//!
//! - Registers `reference:vnode:gpu; distorted:vnode:gpu;` -> `clip:vnode:gpu;` with `ffGPUOutput`.
//! - Passes `reference` through zero-copy (`copyFrame`), attaches float64 `"SSIMULACRA2"` frame prop,
//!   and never triggers `GPUDownload`.
//! - Natively decodes constant-format 8–16-bit integer, `f16`, and `f32` RGB and YUV (4:4:4/4:2:2/
//!   4:4:0/4:2:0) on GPU using per-frame `_Transfer`, `_Range`/`_ColorRange`, `_Matrix`, and
//!   `_ChromaLocation`; falls back to GPU `resize.Bicubic(format=RGBS)` for Gray/4:1:1/other formats.
//! - Uses cancellation-free `blur((a-b)^2)` 9-tap zero-padded FIR, `w > 0.01` pruning when all 6
//!   scales are active, deterministic WG FP32 tree + parallel 108-WG Dekker two-float reduction into
//!   an 864-byte filter-owned `ReadbackBuffer` pool (`rb_free`/`rb_orphaned`) synchronized via `ExecPool.waitValue`.

const std = @import("std");
const math = std.math;
const vk = @import("vulkan");
const vapoursynth = @import("vapoursynth");
const vs = vapoursynth.vapoursynth4;
const ZAPI = vapoursynth.ZAPI;

const vkctx = @import("../vkctx.zig");
const vkutil = @import("../vkutil.zig");
const sh = @import("shared").ssimulacra2;

const allocator = std.heap.c_allocator;

const spv_prep = @embedFile("spv_ssimulacra2_prep");
const spv_scales = @embedFile("spv_ssimulacra2_scales");
const spv_mega = @embedFile("spv_ssimulacra2_mega");

const weight_pruning: f64 = 0.01;

const weight = [108]f64{
    0.0,                 0.0007376606707406586, 0.0,                0.0,                  0.0007793481682867309, 0.0,
    0.0,                 0.0004371155730107379, 0.0,                1.1041726426657346,   0.00066284834129271,   0.00015231632783718752,
    0.0,                 0.0016406437456599754, 0.0,                1.8422455520539298,   11.441172603757666,    0.0,
    0.00079891094360152, 0.000176816438078653,  0.0,                1.8787594979546387,   10.94906990605142,     0.0,
    0.00072893469915081, 0.9677937080626833,    0.0,                0.000140034242854359, 0.9981766977854967,    0.00031949755934435053,
    0.00045509921137921, 0.0,                   0.0,                0.00136487661632434,  0.0,                   0.0,
    0.0,                 0.0,                   0.0,                7.466890328078848,    0.0,                   17.445833984131262,
    0.00062356016340415, 0.0,                   0.0,                6.683678146179332,    0.000377244079796113,  1.027889937768264,
    225.20515300849274,  0.0,                   0.0,                19.213238186143016,   0.0011401524586618361, 0.001237755635509985,
    176.39317598450694,  0.0,                   0.0,                24.43300999870476,    0.28520802612117757,   0.0004485436923833408,
    0.0,                 0.0,                   0.0,                34.77906344483772,    44.835625328877896,    0.0,
    0.0,                 0.0,                   0.0,                0.0,                  0.0,                   0.0,
    0.0,                 0.0008680556573291698, 0.0,                0.0,                  0.0,                   0.0,
    0.0,                 0.0005313191874358747, 0.0,                0.000165338141613791, 0.0,                   0.0,
    0.0,                 0.0,                   0.0,                0.000417917180325134, 0.0017290828234722833, 0.0,
    0.00208270058466364, 0.0,                   0.0,                8.826982764996862,    23.19243343998926,     0.0,
    95.1080498811086,    0.9863978034400682,    0.9834382792465353, 0.001228640504827849, 171.2667255897307,     0.9807858872435379,
    0.0,                 0.0,                   0.0,                0.000513006458899068, 0.0,                   0.00010854057858411537,
};

const active_bits_6scale: [6][3]u32 = blk: {
    var tbl: [6][3]u32 = @splat(@splat(0));
    for (0..3) |p| {
        for (0..6) |s| {
            const base = p * 36 + s * 6;
            const do_ssim = weight[base + 0] > weight_pruning or weight[base + 3] > weight_pruning;
            const do_edge = weight[base + 1] > weight_pruning or weight[base + 4] > weight_pruning or
                weight[base + 2] > weight_pruning or weight[base + 5] > weight_pruning;
            tbl[s][p] = (@as(u32, @intFromBool(do_edge)) << 1) | @as(u32, @intFromBool(do_ssim));
        }
    }
    break :blk tbl;
};

fn numScales(w: u32, h: u32) u32 {
    var n: u32 = 1;
    var w2 = w;
    var h2 = h;
    while (n < 6 and w2 >= 8 and h2 >= 8) : (n += 1) {
        w2 = (w2 + 1) / 2;
        h2 = (h2 + 1) / 2;
    }
    return n;
}

fn matrixWeights(m: i64) ?[2]f64 {
    return switch (m) {
        1 => .{ 0.2126, 0.0722 }, // BT.709
        4 => .{ 0.30, 0.11 }, // FCC
        5, 6 => .{ 0.299, 0.114 }, // BT.470BG, ST 170M
        7 => .{ 0.212, 0.087 }, // ST 240M
        9 => .{ 0.2627, 0.0593 }, // BT.2020 NCL
        else => null,
    };
}

const SourceSpec = struct {
    kind: sh.InputKind = .rgb,
    fmt: sh.SampleFormat = .f32,
    bits: u6 = 32,
    is_float: bool = true,
    default_matrix: i64 = 1,
    prep_pipe: vk.Pipeline = .null,
};

const ScaleGeom = struct {
    w: u32 = 0,
    h: u32 = 0,
    stride: u32 = 0,
    plane_elems: u32 = 0,
    wg_x: u32 = 0,
    wg_y: u32 = 0,
    n_wgs: u32 = 0,
    active_bits: [3]u32 = .{ 0, 0, 0 },
    slot_off: [3]u32 = .{ sh.skip_slot, sh.skip_slot, sh.skip_slot },
};

const Data = struct {
    /// Original reference clip returned zero-copy with `"SSIMULACRA2"` frame prop.
    ref_out_node: ?*vs.Node = null,
    /// Processed input nodes (may alias `ref_out_node` / `dist_node` or be `resize.Bicubic(RGBS)`).
    node1: ?*vs.Node = null,
    node2: ?*vs.Node = null,
    ref_aliased: bool = true,
    vi_out: *const vs.VideoInfo = undefined,

    ctx: ?*vkctx.VkCtx = null,
    pool: ?vkutil.ExecPool = null,

    prep_layout: vk.PipelineLayout = .null,
    mega_layout: vk.PipelineLayout = .null,
    blur_layout: vk.PipelineLayout = .null,
    scale_layout: vk.PipelineLayout = .null,
    reduce_layout: vk.PipelineLayout = .null,

    mega_pipe: vk.Pipeline = .null,
    blur_pipe: vk.Pipeline = .null,
    scale_pipe: vk.Pipeline = .null,
    reduce_pipe: vk.Pipeline = .null,
    shared_prep: bool = false,
    use_mega: bool = false,

    src1: SourceSpec = .{},
    src2: SourceSpec = .{},

    w: u32 = 0,
    h: u32 = 0,
    n_scales: u32 = 1,
    last_active_scale: u32 = 0,
    scale0_y_only: bool = true,
    scales: [6]ScaleGeom = @splat(.{}),

    // Precomputed per-frame device-local scratch layout (15.7 MB mega / 32 MB 2-stage for 1080p).
    scratch_bytes: u64 = 0,
    mega_scratch_bytes: u64 = 0,
    off_xyb1: u64 = 0,
    off_xyb2: u64 = 0,
    off_lin_a1: u64 = 0,
    off_lin_a2: u64 = 0,
    off_lin_b1: u64 = 0,
    off_lin_b2: u64 = 0,
    off_partials: u64 = 0,
    mega_off_lin_a1: u64 = 0,
    mega_off_lin_a2: u64 = 0,
    mega_off_lin_b1: u64 = 0,
    mega_off_lin_b2: u64 = 0,
    mega_off_partials: u64 = 0,

    // Filter-owned host-readable readback slot pool (never passed to `usesBuffer`).
    rb_mutex: std.Io.Mutex = .init,
    rb_free: std.ArrayList(vkutil.ReadbackBuffer) = .empty,
    rb_orphaned: std.ArrayList(vkutil.ReadbackBuffer) = .empty,

    fn deinit(self: *Data, vsapi: *const vs.API) void {
        const drained = if (self.pool) |p| p.drainForTeardown() else true;
        if (drained) {
            for (self.rb_free.items) |*rb| rb.deinit();
            for (self.rb_orphaned.items) |*rb| rb.deinit();
            self.rb_free.deinit(allocator);
            self.rb_orphaned.deinit(allocator);

            if (self.ctx) |ctx| {
                ctx.destroyPipeline(self.src1.prep_pipe);
                if (!self.shared_prep) ctx.destroyPipeline(self.src2.prep_pipe);
                ctx.destroyPipeline(self.mega_pipe);
                ctx.destroyPipeline(self.blur_pipe);
                ctx.destroyPipeline(self.scale_pipe);
                ctx.destroyPipeline(self.reduce_pipe);
                ctx.destroyPipelineLayout(self.prep_layout);
                ctx.destroyPipelineLayout(self.mega_layout);
                ctx.destroyPipelineLayout(self.blur_layout);
                ctx.destroyPipelineLayout(self.scale_layout);
                ctx.destroyPipelineLayout(self.reduce_layout);
                vkctx.release(ctx);
            }
            if (self.pool) |p| p.free();
        }
        if (self.node2) |n| vsapi.freeNode.?(n);
        if (self.node1) |n| vsapi.freeNode.?(n);
        if (!self.ref_aliased) {
            if (self.ref_out_node) |n| vsapi.freeNode.?(n);
        }
    }

    fn acquireReadback(self: *Data) !vkutil.ReadbackBuffer {
        self.rb_mutex.lockUncancelable(vkctx.threaded_io);
        if (self.rb_free.pop()) |rb| {
            self.rb_mutex.unlock(vkctx.threaded_io);
            return rb;
        }
        self.rb_mutex.unlock(vkctx.threaded_io);
        return vkutil.ReadbackBuffer.create(self.ctx.?, sh.readback_bytes);
    }

    fn releaseReadback(self: *Data, rb: vkutil.ReadbackBuffer, safe_to_reuse: bool) void {
        self.rb_mutex.lockUncancelable(vkctx.threaded_io);
        defer self.rb_mutex.unlock(vkctx.threaded_io);
        if (safe_to_reuse) {
            self.rb_free.append(allocator, rb) catch rb.deinit();
        } else {
            self.rb_orphaned.append(allocator, rb) catch {};
        }
    }
};

fn classifyNative(vi: *const vs.VideoInfo) ?SourceSpec {
    if (!vi.isConstant()) return null;
    const vf = vi.format;
    const fmt: sh.SampleFormat = if (vf.sampleType == .Integer and vf.bitsPerSample >= 8 and vf.bitsPerSample <= 16)
        (if (vf.bytesPerSample == 1) .u8 else .u16)
    else if (vf.sampleType == .Float and vf.bitsPerSample == 16)
        .f16
    else if (vf.sampleType == .Float and vf.bitsPerSample == 32)
        .f32
    else
        return null;

    const kind: sh.InputKind = switch (vf.colorFamily) {
        .RGB => .rgb,
        .YUV => blk: {
            if (vf.subSamplingW > 1 or vf.subSamplingH > 1) return null;
            if (vf.subSamplingW == 0 and vf.subSamplingH == 0) break :blk .yuv444;
            if (vf.subSamplingW == 1 and vf.subSamplingH == 0) break :blk .yuv422;
            if (vf.subSamplingW == 0 and vf.subSamplingH == 1) break :blk .yuv440;
            break :blk .yuv420;
        },
        else => return null,
    };

    return .{
        .kind = kind,
        .fmt = fmt,
        .bits = @intCast(vf.bitsPerSample),
        .is_float = vf.sampleType == .Float,
        .default_matrix = if (vi.height > 650) 1 else 6,
    };
}

fn convertToGpuRgbs(zapi: ZAPI, node: *vs.Node, vi: *const vs.VideoInfo) ?*vs.Node {
    const args = zapi.createZMap();
    defer args.free();
    _ = args.setNode("clip", node, .Replace);
    if (vi.format.colorFamily == .YUV) {
        const matrix: i32 = if (vi.height > 650) 1 else 6;
        args.setInt("matrix_in", matrix, .Replace);
    }
    args.setInt("format", @backingInt(vs.PresetVideoFormat.RGBS), .Replace);

    const resize_plugin = zapi.getPluginByID2(.Resize) orelse return null;
    const ret = args.invoke(resize_plugin, "Bicubic");
    defer ret.free();
    if (ret.getError() != null) return null;
    return ret.getNode("clip");
}

const FrameColorParams = struct {
    y_mul: f32 = 1.0,
    y_add: f32 = 0.0,
    c_mul: f32 = 1.0,
    c_add: f32 = 0.0,
    cr_r: f32 = 0.0,
    cb_g: f32 = 0.0,
    cr_g: f32 = 0.0,
    cb_b: f32 = 0.0,
    hshift: f32 = 0.0,
    vshift: f32 = 0.0,
    is_srgb: bool = true,

    fn eql(a: FrameColorParams, b: FrameColorParams) bool {
        return a.y_mul == b.y_mul and a.y_add == b.y_add and
            a.c_mul == b.c_mul and a.c_add == b.c_add and
            a.cr_r == b.cr_r and a.cb_g == b.cb_g and
            a.cr_g == b.cr_g and a.cb_b == b.cb_b and
            a.hshift == b.hshift and a.vshift == b.vshift and
            a.is_srgb == b.is_srgb;
    }
};

fn extractFrameColor(zapi: ZAPI, frame: *const vs.Frame, spec: SourceSpec) !FrameColorParams {
    var out: FrameColorParams = .{};
    const props = zapi.initZMap(zapi.getFramePropertiesRO(frame));

    if (props.get(i64, "_Transfer")) |tr| {
        out.is_srgb = (tr != 8); // 8 = VSC_TRANSFER_LINEAR
    }

    if (spec.kind == .rgb) {
        if (!spec.is_float) {
            const peak: f64 = @floatFromInt((@as(u32, 1) << @as(u5, @intCast(spec.bits))) - 1);
            out.y_mul = @floatCast(1.0 / peak);
        }
        return out;
    }

    // YUV range normalization (VS `_Range`: 1 = full, 0 = limited; legacy `_ColorRange`: 0 = full, 1 = limited).
    const full: bool = if (props.get(i64, "_Range")) |r|
        (r == 1)
    else if (props.get(i64, "_ColorRange")) |r|
        (r == 0)
    else
        false;

    if (!spec.is_float) {
        const b: u5 = @intCast(spec.bits);
        const k: f64 = @floatFromInt(@as(u32, 1) << (b - 8));
        const peak: f64 = @floatFromInt((@as(u32, 1) << b) - 1);
        if (full) {
            out.y_mul = @floatCast(1.0 / peak);
            out.y_add = 0.0;
            out.c_mul = @floatCast(1.0 / peak);
            out.c_add = @floatCast(-128.0 * k / peak);
        } else {
            out.y_mul = @floatCast(1.0 / (219.0 * k));
            out.y_add = @floatCast(-16.0 / 219.0);
            out.c_mul = @floatCast(1.0 / (224.0 * k));
            out.c_add = @floatCast(-128.0 * k / (224.0 * k));
        }
    }

    const m_prop = props.get(i64, "_Matrix") orelse 2;
    const kw = if (m_prop == 2)
        matrixWeights(spec.default_matrix).?
    else
        matrixWeights(m_prop) orelse return error.UnsupportedMatrix;

    const kr = kw[0];
    const kb = kw[1];
    const kg = 1.0 - kr - kb;
    out.cr_r = @floatCast(2.0 * (1.0 - kr));
    out.cb_b = @floatCast(2.0 * (1.0 - kb));
    out.cb_g = @floatCast(-2.0 * kb * (1.0 - kb) / kg);
    out.cr_g = @floatCast(-2.0 * kr * (1.0 - kr) / kg);

    const loc = props.get(i64, "_ChromaLocation") orelse 0;
    if (spec.kind == .yuv422 or spec.kind == .yuv420) {
        out.hshift = if (loc == 1 or loc == 3 or loc == 5) 0.0 else 0.25;
    }
    if (spec.kind == .yuv440 or spec.kind == .yuv420) {
        out.vshift = switch (loc) {
            2, 3 => 0.25,
            4, 5 => -0.25,
            else => 0.0,
        };
    }

    return out;
}

fn computeScore(d: *const Data, rb_bytes: []const u8) f64 {
    const vals: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, rb_bytes[0..sh.readback_bytes]));

    var plane_avg_ssim: [6][6]f64 = @splat(@splat(0.0));
    var plane_avg_edge: [6][12]f64 = @splat(@splat(0.0));

    for (0..d.n_scales) |s| {
        const sg = d.scales[s];
        const inv_n: f64 = 1.0 / @as(f64, @floatFromInt(@as(u64, sg.w) * @as(u64, sg.h)));
        for (0..3) |p| {
            const bits = sg.active_bits[p];
            if (bits == 0) continue;
            const base_slot = (s * 3 + p) * 6;
            if ((bits & 1) != 0) {
                const s0: f64 = @as(f64, vals[(base_slot + 0) * 2]) + @as(f64, vals[(base_slot + 0) * 2 + 1]);
                const s1: f64 = @as(f64, vals[(base_slot + 1) * 2]) + @as(f64, vals[(base_slot + 1) * 2 + 1]);
                plane_avg_ssim[s][p * 2 + 0] = inv_n * s0;
                plane_avg_ssim[s][p * 2 + 1] = @sqrt(@sqrt(@max(inv_n * s1, 0.0)));
            }
            if ((bits & 2) != 0) {
                const a0: f64 = @as(f64, vals[(base_slot + 2) * 2]) + @as(f64, vals[(base_slot + 2) * 2 + 1]);
                const a1: f64 = @as(f64, vals[(base_slot + 3) * 2]) + @as(f64, vals[(base_slot + 3) * 2 + 1]);
                const d0: f64 = @as(f64, vals[(base_slot + 4) * 2]) + @as(f64, vals[(base_slot + 4) * 2 + 1]);
                const d1: f64 = @as(f64, vals[(base_slot + 5) * 2]) + @as(f64, vals[(base_slot + 5) * 2 + 1]);
                plane_avg_edge[s][p * 4 + 0] = inv_n * a0;
                plane_avg_edge[s][p * 4 + 1] = @sqrt(@sqrt(@max(inv_n * a1, 0.0)));
                plane_avg_edge[s][p * 4 + 2] = inv_n * d0;
                plane_avg_edge[s][p * 4 + 3] = @sqrt(@sqrt(@max(inv_n * d1, 0.0)));
            }
        }
    }

    var ssim: f64 = 0.0;
    var i: usize = 0;
    for (0..3) |p| {
        for (0..d.n_scales) |s| {
            for (0..2) |n| {
                ssim = @mulAdd(f64, weight[i], @abs(plane_avg_ssim[s][p * 2 + n]), ssim);
                i += 1;
                ssim = @mulAdd(f64, weight[i], @abs(plane_avg_edge[s][p * 4 + n]), ssim);
                i += 1;
                ssim = @mulAdd(f64, weight[i], @abs(plane_avg_edge[s][p * 4 + n + 2]), ssim);
                i += 1;
            }
        }
    }

    ssim *= 0.9562382616834844;
    ssim = (6.248496625763138e-5 * ssim * ssim) * ssim +
        2.326765642916932 * ssim -
        0.020884521182843837 * ssim * ssim;

    if (ssim > 0.0) {
        ssim = math.pow(f64, ssim, 0.6276336467831387) * -10.0 + 100.0;
    } else {
        ssim = 100.0;
    }
    return ssim;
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

    if (activation_reason == .Initial) {
        zapi.requestFrameFilter(n, d.node1);
        zapi.requestFrameFilter(n, d.node2);
        if (!d.ref_aliased) zapi.requestFrameFilter(n, d.ref_out_node);
        return null;
    }
    if (activation_reason != .AllFramesReady) return null;

    const f1 = zapi.getFrameFilter(n, d.node1) orelse return null;
    defer zapi.freeFrame(f1);
    const f2 = zapi.getFrameFilter(n, d.node2) orelse return null;
    defer zapi.freeFrame(f2);
    const f_out_src = if (d.ref_aliased) f1 else (zapi.getFrameFilter(n, d.ref_out_node) orelse return null);
    defer if (!d.ref_aliased) zapi.freeFrame(f_out_src);

    const col1 = extractFrameColor(zapi, f1, d.src1) catch {
        vkutil.setFrameError(zapi, "SSIMULACRA2: unsupported _Matrix on reference frame (supported: 1, 4, 5, 6, 7, 9, or 2/unset)");
        return null;
    };
    const col2 = extractFrameColor(zapi, f2, d.src2) catch {
        vkutil.setFrameError(zapi, "SSIMULACRA2: unsupported _Matrix on distorted frame (supported: 1, 4, 5, 6, 7, 9, or 2/unset)");
        return null;
    };

    const ctx = d.ctx.?;
    const dev = ctx.dev;

    const bps1: usize = d.src1.fmt.bytesPerSample();
    const bps2: usize = d.src2.fmt.bytesPerSample();
    const a0 = vkutil.resolveGpuPlane(ctx, zapi, f1, 0, bps1);
    const a1 = vkutil.resolveGpuPlane(ctx, zapi, f1, 1, bps1);
    const a2 = vkutil.resolveGpuPlane(ctx, zapi, f1, 2, bps1);
    const b0 = vkutil.resolveGpuPlane(ctx, zapi, f2, 0, bps2);
    const b1 = vkutil.resolveGpuPlane(ctx, zapi, f2, 1, bps2);
    const b2 = vkutil.resolveGpuPlane(ctx, zapi, f2, 2, bps2);

    const same_strides = (a0.stride_elems == b0.stride_elems) and
        (a1.stride_elems == b1.stride_elems) and
        (a2.stride_elems == b2.stride_elems) and
        (if (d.src1.kind == .rgb)
            (a0.stride_elems == a1.stride_elems and a0.stride_elems == a2.stride_elems)
        else
            (a1.stride_elems == a2.stride_elems));
    const run_mega = d.use_mega and col1.eql(col2) and same_strides;
    const alloc_bytes = if (run_mega) d.mega_scratch_bytes else d.scratch_bytes;

    const scratch = vkutil.FrameScratch.createDeviceLocal(ctx, alloc_bytes) catch {
        vkutil.setFrameError(zapi, "SSIMULACRA2: failed to allocate GPU scratch buffer");
        return null;
    };
    const rb = d.acquireReadback() catch {
        ctx.vkapi.destroyGPUBuffer.?(scratch.handle);
        vkutil.setFrameError(zapi, "SSIMULACRA2: failed to allocate readback buffer");
        return null;
    };
    var rb_released = false;
    defer if (!rb_released) d.releaseReadback(rb, true);

    var rec = d.pool.?.acquire() catch {
        ctx.vkapi.destroyGPUBuffer.?(scratch.handle);
        vkutil.setFrameError(zapi, "SSIMULACRA2: failed to begin GPU execution");
        return null;
    };
    defer rec.abandon();

    rec.readsFrame(f1);
    rec.readsFrame(f2);
    rec.usesBuffer(scratch.handle);

    const s0 = d.scales[0];
    const s1 = d.scales[1];
    const emit_ds0 = d.last_active_scale >= 1;
    const base_addr = scratch.address;
    const lin_a1_addr = base_addr + (if (run_mega) d.mega_off_lin_a1 else d.off_lin_a1);
    const lin_a2_addr = base_addr + (if (run_mega) d.mega_off_lin_a2 else d.off_lin_a2);
    const lin_b1_addr = base_addr + (if (run_mega) d.mega_off_lin_b1 else d.off_lin_b1);
    const lin_b2_addr = base_addr + (if (run_mega) d.mega_off_lin_b2 else d.off_lin_b2);
    const partials_addr = base_addr + (if (run_mega) d.mega_off_partials else d.off_partials);

    if (run_mega) {
        // Fused single-pass Scale-0 mega-tile (Input -> Scale-1 DS + Scale-0 Y BlurReduce).
        const hs_code: u32 = if (col1.hshift > 0.1) 1 else 0;
        const vs_code: u32 = if (col1.vshift > 0.1) 1 else if (col1.vshift < -0.1) 2 else 0;
        var packed_cfg: u32 = (s0.wg_x << 8) | (hs_code << 1) | (vs_code << 3);
        if (col1.is_srgb) packed_cfg |= 1;
        if (emit_ds0) packed_cfg |= (1 << 5);

        const mpush = sh.Scale0MegaPush{
            .src1_0 = a0.addr,
            .src1_1 = a1.addr,
            .src1_2 = a2.addr,
            .src2_0 = b0.addr,
            .src2_1 = b1.addr,
            .src2_2 = b2.addr,
            .dst_ds1 = lin_a1_addr,
            .dst_ds2 = lin_a2_addr,
            .partials = partials_addr + @as(u64, s0.slot_off[1]) * @sizeOf(f32),
            .w = d.w,
            .h = d.h,
            .stride0 = a0.stride_elems,
            .stride1 = a1.stride_elems,
            .y_mul = col1.y_mul,
            .y_add = col1.y_add,
            .c_mul = col1.c_mul,
            .c_add = col1.c_add,
            .cr_r = col1.cr_r,
            .cb_g = col1.cb_g,
            .cr_g = col1.cr_g,
            .cb_b = col1.cb_b,
            .packed_cfg = packed_cfg,
        };
        dev.cmdBindPipeline(rec.cmd, .compute, d.mega_pipe);
        vkutil.pushConstants(ctx, rec.cmd, d.mega_layout, mpush);
        dev.cmdDispatch(rec.cmd, s0.wg_x, s0.wg_y, 1);

        if (d.last_active_scale >= 1) vkutil.cmdComputeBarrier(ctx, rec.cmd);
    } else {
        const xyb1_addr = base_addr + d.off_xyb1;
        const xyb2_addr = base_addr + d.off_xyb2;

        // 2-stage prep path: Stage 1 (Prep + Scale-1 Downscale) for reference & distorted.
        const prep_gx = vkutil.ceilDiv((d.w + 1) >> 1, sh.prep_blk_x);
        const prep_gy = vkutil.ceilDiv((d.h + 1) >> 1, sh.prep_blk_y);

        inline for (0..2) |idx| {
            const spec = if (idx == 0) d.src1 else d.src2;
            const col = if (idx == 0) col1 else col2;
            const p0 = if (idx == 0) a0 else b0;
            const p1 = if (idx == 0) a1 else b1;
            const p2 = if (idx == 0) a2 else b2;

            var flags: u32 = 0;
            if (col.is_srgb) flags |= sh.PrepFlags.is_srgb;
            if (d.scale0_y_only) flags |= sh.PrepFlags.y_only;
            if (emit_ds0) flags |= sh.PrepFlags.emit_ds;

            const push = sh.PrepPush{
                .src0 = p0.addr,
                .src1 = p1.addr,
                .src2 = p2.addr,
                .dst_xyb0 = if (idx == 0) xyb1_addr else xyb2_addr,
                .dst_ds0 = if (idx == 0) lin_a1_addr else lin_a2_addr,
                .w = d.w,
                .h = d.h,
                .stride0 = p0.stride_elems,
                .stride1 = p1.stride_elems,
                .xyb_stride = s0.stride,
                .xyb_plane_elems = s0.plane_elems,
                .ds_stride = s1.stride,
                .ds_plane_elems = s1.plane_elems,
                .y_mul = col.y_mul,
                .y_add = col.y_add,
                .c_mul = col.c_mul,
                .c_add = col.c_add,
                .cr_r = col.cr_r,
                .cb_g = col.cb_g,
                .cr_g = col.cr_g,
                .cb_b = col.cb_b,
                .hshift = col.hshift,
                .vshift = col.vshift,
                .flags = flags,
            };
            dev.cmdBindPipeline(rec.cmd, .compute, spec.prep_pipe);
            vkutil.pushConstants(ctx, rec.cmd, d.prep_layout, push);
            dev.cmdDispatch(rec.cmd, prep_gx, prep_gy, 1);
        }

        vkutil.cmdComputeBarrier(ctx, rec.cmd);

        // Stage 2: Scale 0 fused 9x9 blur + SSIM/Edge + WG reduce from XYB planes.
        dev.cmdBindPipeline(rec.cmd, .compute, d.blur_pipe);
        for (0..3) |p| {
            const bits = s0.active_bits[p];
            if (bits == 0) continue;
            const plane_byte_off: u64 = if (d.scale0_y_only) 0 else @as(u64, p) * @as(u64, s0.plane_elems) * @sizeOf(f32);
            const push = sh.BlurXybPush{
                .src_a = xyb1_addr + plane_byte_off,
                .src_b = xyb2_addr + plane_byte_off,
                .partials = partials_addr + @as(u64, s0.slot_off[p]) * @sizeOf(f32),
                .w = s0.w,
                .h = s0.h,
                .stride = s0.stride,
                .mode_bits = bits,
                .wg_x = s0.wg_x,
            };
            vkutil.pushConstants(ctx, rec.cmd, d.blur_layout, push);
            dev.cmdDispatch(rec.cmd, s0.wg_x, s0.wg_y, 1);
        }
    }

    // Stage 3: Scales 1..last_active_scale (ping-pong between lin_a and lin_b).
    if (d.last_active_scale >= 1) {
        dev.cmdBindPipeline(rec.cmd, .compute, d.scale_pipe);
        var s: u32 = 1;
        while (s <= d.last_active_scale) : (s += 1) {
            if (s > 1) vkutil.cmdComputeBarrier(ctx, rec.cmd);
            const sg = d.scales[s];
            const emit_ds = s < d.last_active_scale;
            const next_g = if (emit_ds) d.scales[s + 1] else sg;
            const in_is_a = (s & 1) == 1;

            var active_flags: u32 = sg.active_bits[0] | (sg.active_bits[1] << 2) | (sg.active_bits[2] << 4);
            if (emit_ds) active_flags |= (1 << 6);

            const push = sh.ScaleStepPush{
                .in_lin1 = if (in_is_a) lin_a1_addr else lin_b1_addr,
                .in_lin2 = if (in_is_a) lin_a2_addr else lin_b2_addr,
                .out_ds1 = if (in_is_a) lin_b1_addr else lin_a1_addr,
                .out_ds2 = if (in_is_a) lin_b2_addr else lin_a2_addr,
                .partials = partials_addr,
                .w = sg.w,
                .h = sg.h,
                .in_stride = sg.stride,
                .in_plane_elems = sg.plane_elems,
                .ds_stride = next_g.stride,
                .ds_plane_elems = next_g.plane_elems,
                .active_flags = active_flags,
                .wg_x = sg.wg_x,
                .slot_off = sg.slot_off,
            };
            vkutil.pushConstants(ctx, rec.cmd, d.scale_layout, push);
            dev.cmdDispatch(rec.cmd, sg.wg_x, sg.wg_y, 3);
        }
    }

    vkutil.cmdComputeBarrier(ctx, rec.cmd);

    // Stage 4: Parallel 108-WG Dekker two-float reduction into host-readable ReadbackBuffer.
    var red_push = sh.FinalReducePush{
        .partials = partials_addr,
        .readback = rb.address,
    };
    for (0..d.n_scales) |s| {
        red_push.wgs_per_scale[s] = d.scales[s].n_wgs;
        for (0..3) |p| {
            red_push.slot_off[s * 3 + p] = d.scales[s].slot_off[p];
        }
    }
    dev.cmdBindPipeline(rec.cmd, .compute, d.reduce_pipe);
    vkutil.pushConstants(ctx, rec.cmd, d.reduce_layout, red_push);
    dev.cmdDispatch(rec.cmd, sh.num_reduce_slots, 1, 1);

    vkutil.cmdComputeToHostBarrier(ctx, rec.cmd);

    const signaled = rec.submit() catch {
        vkutil.setFrameError(zapi, "SSIMULACRA2: GPU execution submission failed");
        return null;
    };

    const wait_res = d.pool.?.waitValue(signaled);
    if (wait_res != .drained) {
        rb_released = true;
        d.releaseReadback(rb, wait_res.isSafeToDestroy());
        vkutil.setFrameError(zapi, "SSIMULACRA2: GPU execution wait failed");
        return null;
    }

    const score_val = computeScore(d, rb.mapped);
    rb_released = true;
    d.releaseReadback(rb, true);

    const dst = zapi.copyFrame(f_out_src);
    const dst_props = zapi.getFramePropertiesRW(dst);
    _ = zapi.vsapi.mapSetFloat.?(dst_props, "SSIMULACRA2", score_val, .Replace);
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

    const ref_in, const vi1 = map_in.getNodeVi("reference").?;
    const dist_in, const vi2 = map_in.getNodeVi("distorted").?;
    d.ref_out_node = ref_in;
    d.node1 = ref_in;
    d.node2 = dist_in;
    d.ref_aliased = true;
    d.vi_out = vi1;

    if (!vi1.isConstant() or !vi2.isConstant()) {
        return map_out.setError("SSIMULACRA2: input clips must have constant format and dimensions.");
    }
    if (vi1.width != vi2.width or vi1.height != vi2.height) {
        return map_out.setError("SSIMULACRA2: clips must have the same dimensions.");
    }
    if (vi1.numFrames != vi2.numFrames) {
        return map_out.setError("SSIMULACRA2: clips must have the same length.");
    }
    if (!vkutil.checkVideoInfoFitsU32(vi1) or !vkutil.checkVideoInfoFitsU32(vi2)) {
        return map_out.setError("SSIMULACRA2: plane exceeds 4 GiB addressing limit.");
    }

    // Classify clip 1 and clip 2; convert Gray / 4:1:1 / other formats via GPU resize.Bicubic(RGBS).
    if (classifyNative(vi1)) |sp| {
        d.src1 = sp;
    } else {
        const conv = convertToGpuRgbs(zapi, ref_in, vi1) orelse {
            return map_out.setError("SSIMULACRA2: failed to convert reference clip to RGBS.");
        };
        d.node1 = conv;
        d.ref_aliased = false;
        d.src1 = classifyNative(zapi.getVideoInfo(conv)).?;
    }

    if (classifyNative(vi2)) |sp| {
        d.src2 = sp;
    } else {
        const conv = convertToGpuRgbs(zapi, dist_in, vi2) orelse {
            return map_out.setError("SSIMULACRA2: failed to convert distorted clip to RGBS.");
        };
        zapi.freeNode(d.node2);
        d.node2 = conv;
        d.src2 = classifyNative(zapi.getVideoInfo(conv)).?;
    }

    d.w = @intCast(vi1.width);
    d.h = @intCast(vi1.height);
    d.n_scales = numScales(d.w, d.h);
    d.scale0_y_only = (d.n_scales == 6);

    // Precompute scale geometries, active masks, and partials offsets.
    var w2 = d.w;
    var h2 = d.h;
    var partial_cursor: u32 = 0;
    for (0..d.n_scales) |s| {
        if (s > 0) {
            w2 = (w2 + 1) / 2;
            h2 = (h2 + 1) / 2;
        }
        const stride = vkutil.alignUpU32(w2, 16) catch {
            return map_out.setError("SSIMULACRA2: plane dimensions overflow 32-bit stride.");
        };
        const pe = math.mul(u32, stride, h2) catch {
            return map_out.setError("SSIMULACRA2: plane dimensions overflow 32-bit element count.");
        };
        const wg_x = vkutil.ceilDiv(w2, sh.tile_w);
        const wg_y = vkutil.ceilDiv(h2, sh.tile_h);
        const n_wgs = math.mul(u32, wg_x, wg_y) catch {
            return map_out.setError("SSIMULACRA2: workgroup count overflow.");
        };

        var sg = ScaleGeom{
            .w = w2,
            .h = h2,
            .stride = stride,
            .plane_elems = pe,
            .wg_x = wg_x,
            .wg_y = wg_y,
            .n_wgs = n_wgs,
        };
        var any_active = false;
        for (0..3) |p| {
            const bits: u32 = if (d.n_scales == 6) active_bits_6scale[s][p] else 3;
            sg.active_bits[p] = bits;
            if (bits != 0) {
                any_active = true;
                sg.slot_off[p] = partial_cursor;
                const add_elems = math.mul(u32, n_wgs, 6) catch {
                    return map_out.setError("SSIMULACRA2: partial reduction buffer overflow.");
                };
                partial_cursor = math.add(u32, partial_cursor, add_elems) catch {
                    return map_out.setError("SSIMULACRA2: partial reduction buffer overflow.");
                };
            }
        }
        if (any_active) d.last_active_scale = @intCast(s);
        d.scales[s] = sg;
    }

    // Compute per-frame device-local scratch layout using ScratchArena.
    var arena = vkutil.ScratchArena{};
    const s0_planes: u64 = if (d.scale0_y_only) 1 else 3;
    const xyb_bytes = math.mul(u64, s0_planes * @as(u64, d.scales[0].plane_elems), @sizeOf(f32)) catch {
        return map_out.setError("SSIMULACRA2: frame too large for scratch buffer.");
    };
    d.off_xyb1 = arena.alloc(xyb_bytes) catch return map_out.setError("SSIMULACRA2: scratch buffer exceeds 4 GiB.");
    d.off_xyb2 = arena.alloc(xyb_bytes) catch return map_out.setError("SSIMULACRA2: scratch buffer exceeds 4 GiB.");

    if (d.last_active_scale >= 1) {
        const s1_bytes = math.mul(u64, 3 * @as(u64, d.scales[1].plane_elems), @sizeOf(f32)) catch {
            return map_out.setError("SSIMULACRA2: frame too large for scratch buffer.");
        };
        d.off_lin_a1 = arena.alloc(s1_bytes) catch return map_out.setError("SSIMULACRA2: scratch buffer exceeds 4 GiB.");
        d.off_lin_a2 = arena.alloc(s1_bytes) catch return map_out.setError("SSIMULACRA2: scratch buffer exceeds 4 GiB.");
    }
    if (d.last_active_scale >= 2) {
        const s2_bytes = math.mul(u64, 3 * @as(u64, d.scales[2].plane_elems), @sizeOf(f32)) catch {
            return map_out.setError("SSIMULACRA2: frame too large for scratch buffer.");
        };
        d.off_lin_b1 = arena.alloc(s2_bytes) catch return map_out.setError("SSIMULACRA2: scratch buffer exceeds 4 GiB.");
        d.off_lin_b2 = arena.alloc(s2_bytes) catch return map_out.setError("SSIMULACRA2: scratch buffer exceeds 4 GiB.");
    }
    const partials_bytes = math.mul(u64, @max(partial_cursor, 6), @sizeOf(f32)) catch {
        return map_out.setError("SSIMULACRA2: partials buffer overflow.");
    };
    d.off_partials = arena.alloc(partials_bytes) catch return map_out.setError("SSIMULACRA2: scratch buffer exceeds 4 GiB.");
    d.scratch_bytes = arena.totalBytes();

    // Compact scratch layout for fused Scale-0 mega-tile (zero Scale-0 XYB buffers).
    var m_arena = vkutil.ScratchArena{};
    if (d.last_active_scale >= 1) {
        const s1_bytes = math.mul(u64, 3 * @as(u64, d.scales[1].plane_elems), @sizeOf(f32)) catch {
            return map_out.setError("SSIMULACRA2: frame too large for scratch buffer.");
        };
        d.mega_off_lin_a1 = m_arena.alloc(s1_bytes) catch return map_out.setError("SSIMULACRA2: scratch buffer exceeds 4 GiB.");
        d.mega_off_lin_a2 = m_arena.alloc(s1_bytes) catch return map_out.setError("SSIMULACRA2: scratch buffer exceeds 4 GiB.");
    }
    if (d.last_active_scale >= 2) {
        const s2_bytes = math.mul(u64, 3 * @as(u64, d.scales[2].plane_elems), @sizeOf(f32)) catch {
            return map_out.setError("SSIMULACRA2: frame too large for scratch buffer.");
        };
        d.mega_off_lin_b1 = m_arena.alloc(s2_bytes) catch return map_out.setError("SSIMULACRA2: scratch buffer exceeds 4 GiB.");
        d.mega_off_lin_b2 = m_arena.alloc(s2_bytes) catch return map_out.setError("SSIMULACRA2: scratch buffer exceeds 4 GiB.");
    }
    d.mega_off_partials = m_arena.alloc(partials_bytes) catch return map_out.setError("SSIMULACRA2: scratch buffer exceeds 4 GiB.");
    d.mega_scratch_bytes = m_arena.totalBytes();

    const ctx = vkctx.acquire(zapi.core, zapi.vsapi) catch |err| {
        vkutil.logCore(zapi.vsapi, zapi.core, .Critical, "SSIMULACRA2: Vulkan init failed: {}", .{err});
        return vkutil.setCreateError(map_out, "SSIMULACRA2: Vulkan device initialization failed");
    };
    d.ctx = ctx;

    if (ctx.caps.max_shared_mem < sh.smem_floats * @sizeOf(f32)) {
        return map_out.setError("SSIMULACRA2: Vulkan device shared memory too small (requires >= 24 KiB).");
    }
    const req_sg: ?u32 = if (ctx.caps.subgroup_size_control_compute and
        ctx.caps.min_subgroup_size <= 32 and ctx.caps.max_subgroup_size >= 32)
        32
    else if (ctx.caps.subgroup_size == 32)
        null
    else {
        return map_out.setError("SSIMULACRA2: Vulkan device does not support 32-lane compute subgroups.");
    };

    d.pool = vkutil.ExecPool.init(ctx, .compute) catch {
        return vkutil.setCreateError(map_out, "SSIMULACRA2: failed to create GPU exec pool");
    };
    d.prep_layout = ctx.createPushOnlyLayout(@sizeOf(sh.PrepPush)) catch {
        return map_out.setError("SSIMULACRA2: failed to create prep pipeline layout.");
    };
    d.mega_layout = ctx.createPushOnlyLayout(@sizeOf(sh.Scale0MegaPush)) catch {
        return map_out.setError("SSIMULACRA2: failed to create mega pipeline layout.");
    };
    d.blur_layout = ctx.createPushOnlyLayout(@sizeOf(sh.BlurXybPush)) catch {
        return map_out.setError("SSIMULACRA2: failed to create blur pipeline layout.");
    };
    d.scale_layout = ctx.createPushOnlyLayout(@sizeOf(sh.ScaleStepPush)) catch {
        return map_out.setError("SSIMULACRA2: failed to create scale pipeline layout.");
    };
    d.reduce_layout = ctx.createPushOnlyLayout(@sizeOf(sh.FinalReducePush)) catch {
        return map_out.setError("SSIMULACRA2: failed to create reduce pipeline layout.");
    };

    d.src1.prep_pipe = ctx.createComputePipeline(.{
        .spv = spv_prep,
        .entry = sh.prepEntryNameRuntime(d.src1.kind, d.src1.fmt),
        .layout = d.prep_layout,
        .debug_label = "SSIMULACRA2_prep",
    }) catch {
        return map_out.setError("SSIMULACRA2: failed to build prep compute pipeline.");
    };

    if (d.src1.kind == d.src2.kind and d.src1.fmt == d.src2.fmt) {
        d.src2.prep_pipe = d.src1.prep_pipe;
        d.shared_prep = true;
    } else {
        d.src2.prep_pipe = ctx.createComputePipeline(.{
            .spv = spv_prep,
            .entry = sh.prepEntryNameRuntime(d.src2.kind, d.src2.fmt),
            .layout = d.prep_layout,
            .debug_label = "SSIMULACRA2_prep2",
        }) catch {
            return map_out.setError("SSIMULACRA2: failed to build prep2 compute pipeline.");
        };
    }

    if (d.scale0_y_only and d.shared_prep and d.scales[0].wg_x <= 0xFFFF) {
        d.mega_pipe = ctx.createComputePipeline(.{
            .spv = spv_mega,
            .entry = sh.megaEntryNameRuntime(d.src1.kind, d.src1.fmt),
            .layout = d.mega_layout,
            .required_subgroup_size = req_sg,
            .wg_invocations = 256,
            .debug_label = "SSIMULACRA2_mega",
        }) catch {
            return map_out.setError("SSIMULACRA2: failed to build mega compute pipeline.");
        };
        d.use_mega = true;
    }

    d.blur_pipe = ctx.createComputePipeline(.{
        .spv = spv_scales,
        .entry = sh.entry_blur_xyb,
        .layout = d.blur_layout,
        .required_subgroup_size = req_sg,
        .wg_invocations = 256,
        .debug_label = "SSIMULACRA2_blur_xyb",
    }) catch {
        return map_out.setError("SSIMULACRA2: failed to build blur_xyb compute pipeline.");
    };

    d.scale_pipe = ctx.createComputePipeline(.{
        .spv = spv_scales,
        .entry = sh.entry_scale_step,
        .layout = d.scale_layout,
        .required_subgroup_size = req_sg,
        .wg_invocations = 256,
        .debug_label = "SSIMULACRA2_scale_step",
    }) catch {
        return map_out.setError("SSIMULACRA2: failed to build scale_step compute pipeline.");
    };

    d.reduce_pipe = ctx.createComputePipeline(.{
        .spv = spv_scales,
        .entry = sh.entry_final_reduce,
        .layout = d.reduce_layout,
        .wg_invocations = sh.reduce_blk_x,
        .debug_label = "SSIMULACRA2_final_reduce",
    }) catch {
        return map_out.setError("SSIMULACRA2: failed to build final_reduce compute pipeline.");
    };

    const data = allocator.create(Data) catch {
        return map_out.setError("SSIMULACRA2: out of memory.");
    };
    data.* = d;
    keep = true;

    var dep = [_]vs.FilterDependency{
        .{ .source = data.node1, .requestPattern = .StrictSpatial },
        .{ .source = data.node2, .requestPattern = .StrictSpatial },
        .{ .source = data.ref_out_node, .requestPattern = .StrictSpatial },
    };
    const deps: []const vs.FilterDependency = if (data.ref_aliased) dep[0..2] else dep[0..3];

    zapi.createVideoFilterEx(out, "SSIMULACRA2", data.vi_out, getFrame, free, .Parallel, .{ .gpu_output = true }, deps, data);
}
