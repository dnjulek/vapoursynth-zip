//! Native Vulkan 1.4 BilateralDirect filter (2D spatial-range bilateral filter).
//!
//! - Supports 8/16-bit integer, 16-bit half, and 32-bit float Gray/YUV/RGB clips, with optional
//!   joint-bilateral `ref` guide clip and `planes` selection.
//! - Unprocessed planes (`planes` excluded, or `sigma_spatial`/`sigma_color < FLT_EPSILON`) are
//!   aliased zero-copy via `newVideoFrame2` (or return `src` directly if no plane is processed).
//! - Tiered `16x16` (256-thread) shared-memory pipelines (`8/16/24/32/48 KiB`) with strided
//!   `COLS=2` tiling (`32x16` tile) + precomputed L1-cached `SmTap`/`GlobalTap` tables encoding an
//!   isotropic σ-scaled multi-ring importance-weighted circular disk (`~2x` fewer taps than the
//!   full square at the default `r = 3σ`; see `tapLog2Weight`), with raw `u8`/`u16` scaling and
//!   `COLS=1`/`global` fallbacks.

const std = @import("std");
const math = std.math;
const vk = @import("vulkan");
const vapoursynth = @import("vapoursynth");
const vs = vapoursynth.vapoursynth4;
const ZAPI = vapoursynth.ZAPI;

const vkctx = @import("../vkctx.zig");
const vkutil = @import("../vkutil.zig");
const sh = @import("shared").bilateral;

const allocator = std.heap.c_allocator;

fn spvForKind(kind: sh.Kind) []const u8 {
    return switch (kind) {
        .sm8k => @embedFile("spv_bilateral_sm8k"),
        .sm16k => @embedFile("spv_bilateral_sm16k"),
        .sm24k => @embedFile("spv_bilateral_sm24k"),
        .sm32k => @embedFile("spv_bilateral_sm32k"),
        .sm48k => @embedFile("spv_bilateral_sm48k"),
        .global => @embedFile("spv_bilateral_global"),
    };
}

const max_table_radius: u32 = 128;

const PlaneCfg = struct {
    w: u32,
    h: u32,
    radius: u32,
    sig_s: f32,
    sp_scaled: f32,
    sc_scaled: f32,
    kind: sh.Kind,
    cols: u32,
    smem_w: u32,
    tap_off: u64 = 0,
    n_taps: u32 = 0,
    pipe: vk.Pipeline = .null,
};

const Data = struct {
    node: ?*vs.Node = null,
    ref_node: ?*vs.Node = null,
    vi: *const vs.VideoInfo = undefined,
    ctx: ?*vkctx.VkCtx = null,
    pool: ?vkutil.ExecPool = null,
    layout: vk.PipelineLayout = .null,
    taps_buf: ?vkutil.FilterBuffer = null,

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
                if (self.taps_buf) |*tb| tb.deinit();
                for (self.cfgs[0..self.n_cfg]) |c| ctx.destroyPipeline(c.pipe);
                ctx.destroyPipelineLayout(self.layout);
                vkctx.release(ctx);
            }
            if (self.pool) |p| p.free();
        }
        if (self.ref_node) |rn| vsapi.freeNode.?(rn);
        if (self.node) |n| vsapi.freeNode.?(n);
    }
};

fn selectTier(smem_bytes: usize, max_smem: usize) ?sh.Kind {
    if (smem_bytes > max_smem) return null;
    for (sh.smem_kinds) |kind| {
        const cap = kind.smemBytes().?;
        if (smem_bytes <= cap and cap <= max_smem) return kind;
    }
    return null;
}

/// Choose bank-conflict-free pitch (`smem_w % 32 == 16`) unless it bumps the allocation to a
/// larger shared-memory tier than the compact pitch (`2*rad + cols*16`).
fn pickSmLayout(layers: usize, rr: usize, cols: u32, max_smem: usize) ?struct { kind: sh.Kind, smem_w: u32 } {
    const sh_h = 2 * rr + sh.blk_y;
    const p_compact = sh.smemPitchCompact(rr, cols);
    const bytes_compact = layers * sh_h * p_compact * @sizeOf(f32);
    const t_compact = selectTier(bytes_compact, max_smem) orelse return null;

    const p_bf = sh.smemPitchBankFree(rr, cols);
    const bytes_bf = layers * sh_h * p_bf * @sizeOf(f32);
    if (selectTier(bytes_bf, max_smem)) |t_bf| {
        if (t_bf == t_compact) {
            return .{ .kind = t_bf, .smem_w = @intCast(p_bf) };
        }
    }
    return .{ .kind = t_compact, .smem_w = @intCast(p_compact) };
}

/// Evaluate the isotropic multi-ring importance-weighted circular disk schedule.
/// Returns `null` if `(cx, cy)` is skipped, or `log2(importance_weight)` (`0, 1, 2, 3`) if kept.
///
/// Ring radii scale with `sigma_spatial` (dense core `2σ`, 50% checkerboard to `2.75σ`, 25% stride-2
/// lattice to `3.25σ`, 12.5% lattice beyond; the default `radius = 3σ` never reaches the last ring).
/// The dense core must reach `~2σ`: at edges only a few neighbours pass the range weight, so
/// subsampling where the spatial weight is still large (`1.25σ` core: `e^-0.8`) is what dominated
/// the error vs the full square. f64 sweep on real video (edge-heavy crop): `1.25σ` core capped at
/// `6/12/20` gave 65.5–69.4 dB, max 1.6–3.5/255; this schedule gives 79–84 dB, max < 0.75/255,
/// for `1.5x` (σ3) to `3.3x` (σ12) the taps. Uncapped, so large σ no longer degrades.
fn tapLog2Weight(cx: i32, cy: i32, rad: u32, sig_s: f32, sp_scale: f32) ?f32 {
    if (cx == 0 and cy == 0) return 0.0;
    const d2: u64 = @as(u64, @intCast(cx * cx)) + @as(u64, @intCast(cy * cy));
    if (rad <= 2) return 0.0;
    const r2: u64 = @as(u64, rad) * @as(u64, rad);
    if (d2 > r2) return null;
    if (@as(f32, @floatFromInt(d2)) * sp_scale < -24.0) return null;

    // `@min(.., max_table_radius)` only bounds the float->int conversion; rad <= max_table_radius for tap tables.
    const max_r_f: f32 = @floatFromInt(max_table_radius);
    const c1_raw: u64 = @intFromFloat(@round(@min(2.0 * sig_s, max_r_f)));
    const c2_raw: u64 = @intFromFloat(@round(@min(2.75 * sig_s, max_r_f)));
    const c3_raw: u64 = @intFromFloat(@round(@min(3.25 * sig_s, max_r_f)));
    const c1: u64 = @max(3, c1_raw);
    const c2: u64 = @max(c1 + 2, c2_raw);
    const c3: u64 = @max(c2 + 2, c3_raw);

    if (d2 <= c1 * c1) return 0.0;
    if (d2 <= c2 * c2) {
        return if (((cx + cy) & 1) == 0) 1.0 else null;
    }
    if (d2 <= c3 * c3) {
        return if ((cx & 1) == 0 and (cy & 1) == 0) 2.0 else null;
    }
    return if ((cx & 1) == 0 and (cy & 1) == 0 and (((cx >> 1) + (cy >> 1)) & 1) == 0) 3.0 else null;
}

fn appendCfgTaps(table_bytes: *std.ArrayList(u8), cfg: *PlaneCfg) !void {
    while ((table_bytes.items.len & 7) != 0) try table_bytes.append(allocator, 0);
    cfg.tap_off = table_bytes.items.len;

    var eff_radius: u32 = cfg.radius;
    if (cfg.kind == .global and cfg.radius > max_table_radius) {
        // When every tap outside the radius-128 disk is already below the -24 log2 spatial cutoff,
        // reuse the exact radius-128 GlobalTap table so narrow sigmas stay bit-identical across 128/129.
        const beyond_d2: f32 = @floatFromInt(@as(u64, max_table_radius) * max_table_radius + 1);
        if (beyond_d2 * cfg.sp_scaled < -24.0) {
            eff_radius = max_table_radius;
        } else {
            // Broad procedural fallback: append O(radius) reverse cumulative 1D spatial Gaussian sum
            // T[d] = sum_{k=d..radius} exp2(k^2 * sp_scaled), with zero tail T[radius + 1] = 0.
            const rad_usize: usize = cfg.radius;
            const tbl_len: usize = rad_usize + 2;
            const edge_tbl = try allocator.alloc(f32, tbl_len);
            defer allocator.free(edge_tbl);
            edge_tbl[rad_usize + 1] = 0.0;
            const sp_f64: f64 = cfg.sp_scaled;
            var acc: f64 = 0.0;
            var k: usize = rad_usize + 1;
            while (k > 0) {
                k -= 1;
                const kf: f64 = @floatFromInt(k);
                acc += math.exp2(kf * kf * sp_f64);
                edge_tbl[k] = @floatCast(acc);
            }
            try table_bytes.appendSlice(allocator, std.mem.sliceAsBytes(edge_tbl));
            cfg.n_taps = 0;
            return;
        }
    }

    const radi: i32 = @intCast(eff_radius);
    var count: u32 = 0;
    var cy: i32 = -radi;
    while (cy <= radi) : (cy += 1) {
        var cx: i32 = -radi;
        while (cx <= radi) : (cx += 1) {
            const log2_w = tapLog2Weight(cx, cy, eff_radius, cfg.sig_s, cfg.sp_scaled) orelse continue;
            const d2_f: f32 = @floatFromInt(cx * cx + cy * cy);
            const sp_term: f32 = d2_f * cfg.sp_scaled + log2_w;
            if (cfg.kind == .global) {
                const entry = sh.GlobalTap{
                    .dx = @intCast(cx),
                    .dy = @intCast(cy),
                    .sp_term = sp_term,
                };
                try table_bytes.appendSlice(allocator, std.mem.asBytes(&entry));
            } else {
                const off: u32 = @as(u32, @intCast(cy + radi)) * cfg.smem_w + @as(u32, @intCast(cx + radi));
                const entry = sh.SmTap{
                    .off = off,
                    .sp_term = sp_term,
                };
                try table_bytes.appendSlice(allocator, std.mem.asBytes(&entry));
            }
            count += 1;
        }
    }
    cfg.n_taps = count;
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
        zapi.requestFrameFilter(n, d.node);
        if (d.ref_node) |rn| zapi.requestFrameFilter(n, rn);
        return null;
    }
    if (activation_reason != .AllFramesReady) return null;

    const src = zapi.getFrameFilter(n, d.node) orelse return null;
    defer zapi.freeFrame(src);

    const ref_frame: ?*const vs.Frame = if (d.ref_node) |rn|
        zapi.getFrameFilter(n, rn) orelse return null
    else
        null;
    defer if (ref_frame) |rf| zapi.freeFrame(rf);

    const ctx = d.ctx.?;
    const dst = vkutil.allocOutputFrame(ctx, vsapi.?, core, d.vi, src, d.process, d.all_processed);
    var keep_dst = false;
    defer if (!keep_dst) zapi.freeFrame(dst);

    var rec = d.pool.?.acquire() catch |err| {
        ctx.logCore(.Critical, "BilateralDirect: gpuExecAcquire failed: {}", .{err});
        vkutil.setFrameError(zapi, "BilateralDirect: failed to begin GPU execution");
        return null;
    };
    defer rec.abandon();

    rec.readsFrame(src);
    if (ref_frame) |rf| rec.readsFrame(rf);

    const num_planes: usize = @intCast(d.vi.format.numPlanes);
    const bps: usize = d.fmt.bytesPerSample();
    const dev = ctx.dev;
    const taps_base: u64 = if (d.taps_buf) |tb| tb.address else 0;

    for (0..num_planes) |p| {
        if (!d.process[p]) continue;
        const pi: c_int = @intCast(p);
        rec.writesPlane(dst, pi);

        const cfg = d.cfgs[d.plane_cfg[p]];
        const src_p = vkutil.resolveGpuPlane(ctx, zapi, src, pi, bps);
        const dst_p = vkutil.resolveGpuPlane(ctx, zapi, dst, pi, bps);

        var ref_addr: u64 = 0;
        var ref_stride_elems: u32 = 0;
        if (ref_frame) |rf| {
            const ref_p = vkutil.resolveGpuPlane(ctx, zapi, rf, pi, bps);
            ref_addr = ref_p.addr;
            ref_stride_elems = ref_p.stride_elems;
        }

        const push = sh.Push{
            .dst = dst_p.addr,
            .src = src_p.addr,
            .ref = ref_addr,
            .taps = if (taps_base != 0) taps_base + cfg.tap_off else 0,
            .width = cfg.w,
            .height = cfg.h,
            .dst_stride = dst_p.stride_elems,
            .src_stride = src_p.stride_elems,
            .ref_stride = ref_stride_elems,
            .n_taps = cfg.n_taps,
            .sigma_spatial_scaled = cfg.sp_scaled,
            .sigma_color_scaled = cfg.sc_scaled,
        };

        const tile_x: u32 = if (cfg.kind == .global) 2 * sh.blk_x else cfg.cols * sh.blk_x;
        const tile_y: u32 = sh.blk_y;
        dev.cmdBindPipeline(rec.cmd, .compute, cfg.pipe);
        vkutil.pushConstants(ctx, rec.cmd, d.layout, push);
        dev.cmdDispatch(
            rec.cmd,
            vkutil.ceilDiv(cfg.w, tile_x),
            vkutil.ceilDiv(cfg.h, tile_y),
            1,
        );
    }

    _ = rec.submit() catch |err| {
        ctx.logCore(.Critical, "BilateralDirect: gpuExecSubmit failed: {}", .{err});
        vkutil.setFrameError(zapi, "BilateralDirect: GPU execution submission failed");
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
    d.ref_node = map_in.getNode("ref");
    // Passing the same GPU node as `ref` is identical to the default self-guide; avoid a 2-layer smem tile.
    if (d.ref_node == d.node) {
        zapi.freeNode(d.ref_node);
        d.ref_node = null;
    }
    const has_ref = d.ref_node != null;

    d.fmt = vkutil.validateStandardFormat(d.vi) orelse {
        return map_out.setError("BilateralDirect: input bitdepth must be 8/16 (integer), 16 (half) or 32 (float), Gray/YUV/RGB, constant format.");
    };
    if (!vkutil.checkVideoInfoFitsU32(d.vi)) {
        return map_out.setError("BilateralDirect: plane exceeds 4 GiB addressing limit.");
    }

    if (d.ref_node) |rn| {
        const ref_vi = zapi.getVideoInfo(rn);
        if (!d.vi.isSame(ref_vi) or d.vi.numFrames != ref_vi.numFrames) {
            return map_out.setError("BilateralDirect: \"ref\" must be of the same format as \"clip\".");
        }
    }

    const ssw: u5 = @intCast(d.vi.format.subSamplingW);
    const ssh: u5 = @intCast(d.vi.format.subSamplingH);
    const sigma_spatial = vkutil.perPlaneSigma(map_in, "sigma_spatial", 3.0, ssw, ssh);
    for (sigma_spatial) |s| {
        if (!math.isFinite(s) or s < 0.0) {
            return map_out.setError("BilateralDirect: sigma_spatial must be a finite value >= 0.");
        }
    }

    const sigma_color = vkutil.perPlane(f32, map_in, "sigma_color", 0.02);
    for (sigma_color) |s| {
        if (!math.isFinite(s) or s < 0.0) {
            return map_out.setError("BilateralDirect: sigma_color must be a finite value >= 0.");
        }
    }

    var radius: [3]u32 = undefined;
    for (0..3) |i| {
        if (map_in.getAt(i32, "radius", i)) |given| {
            if (given <= 0 or given > 1_000_000) {
                return map_out.setError("BilateralDirect: radius must be 1..1000000.");
            }
            radius[i] = @intCast(given);
        } else {
            const r_f = @min(@round(sigma_spatial[i] * 3.0), 1_000_000.0);
            radius[i] = @max(1, @as(u32, @intFromFloat(r_f)));
        }
    }

    const use_shared_memory = map_in.get(bool, "use_shared_memory") orelse true;

    const num_planes: usize = @intCast(d.vi.format.numPlanes);
    const planes = vkutil.parsePlanes(map_in, num_planes) catch |err| {
        return map_out.setError(switch (err) {
            error.OutOfRange => "BilateralDirect: plane index out of range.",
            error.Duplicate => "BilateralDirect: plane specified twice.",
        });
    };

    var any_proc = false;
    const eps = math.floatEps(f32);
    for (0..num_planes) |i| {
        d.process[i] = planes.process[i] and sigma_spatial[i] >= eps and sigma_color[i] >= eps;
        if (d.process[i]) any_proc = true else d.all_processed = false;
    }
    if (!any_proc) {
        _ = map_out.setNode("clip", d.node, .Replace);
        return;
    }

    const peak_sq: f64 = switch (d.fmt) {
        .u8 => 255.0 * 255.0,
        .u16 => 65535.0 * 65535.0,
        .f16, .f32 => 1.0,
    };
    const log2e: f64 = math.log2e;
    var sig_sp_scaled: [3]f32 = undefined;
    var sig_col_scaled: [3]f32 = undefined;
    for (0..3) |i| {
        sig_sp_scaled[i] = if (sigma_spatial[i] >= eps)
            @floatCast((-0.5 / (@as(f64, sigma_spatial[i]) * @as(f64, sigma_spatial[i]))) * log2e)
        else
            0.0;
        sig_col_scaled[i] = if (sigma_color[i] >= eps)
            @floatCast(((-0.5 / (@as(f64, sigma_color[i]) * @as(f64, sigma_color[i]))) * log2e) / peak_sq)
        else
            0.0;
    }

    const ctx = vkctx.acquire(zapi.core, zapi.vsapi) catch |err| {
        vkutil.logCore(zapi.vsapi, zapi.core, .Critical, "BilateralDirect: Vulkan init failed: {}", .{err});
        return vkutil.setCreateError(map_out, "BilateralDirect: Vulkan device initialization failed");
    };
    d.ctx = ctx;

    d.pool = vkutil.ExecPool.init(ctx, .compute) catch {
        return vkutil.setCreateError(map_out, "BilateralDirect: failed to create GPU exec pool");
    };
    d.layout = ctx.createPushOnlyLayout(@sizeOf(sh.Push)) catch {
        return map_out.setError("BilateralDirect: failed to create pipeline layout.");
    };

    const max_smem = @min(sh.smem_budget_bytes, @as(usize, ctx.caps.max_shared_mem));
    const layers: usize = 1 + @as(usize, @intFromBool(has_ref));

    var table_bytes: std.ArrayList(u8) = .empty;
    defer table_bytes.deinit(allocator);

    for (0..num_planes) |p| {
        if (!d.process[p]) continue;
        const pw: u32 = @intCast(if (p == 0) d.vi.width else d.vi.width >> ssw);
        const ph: u32 = @intCast(if (p == 0) d.vi.height else d.vi.height >> ssh);
        const rad = radius[p];

        // Spatial squared distance is i32 in the procedural global fallback; guard against overflow.
        const dx: i64 = @min(@as(i64, rad), @as(i64, pw) - 1);
        const dy: i64 = @min(@as(i64, rad), @as(i64, ph) - 1);
        if (dx * dx + dy * dy > math.maxInt(i32)) {
            return map_out.setError("BilateralDirect: radius too large for this frame size.");
        }

        const rr: usize = rad;
        var kind: sh.Kind = .global;
        var cols: u32 = 1;
        var smem_w: u32 = 0;

        if (use_shared_memory and (sh.blk_x * sh.blk_y <= ctx.caps.max_wg_invocations)) {
            if (pickSmLayout(layers, rr, 2, max_smem)) |lay| {
                kind = lay.kind;
                cols = 2;
                smem_w = lay.smem_w;
            } else if (pickSmLayout(layers, rr, 1, max_smem)) |lay| {
                kind = lay.kind;
                cols = 1;
                smem_w = lay.smem_w;
            }
        }

        const cand = PlaneCfg{
            .w = pw,
            .h = ph,
            .radius = rad,
            .sig_s = sigma_spatial[p],
            .sp_scaled = sig_sp_scaled[p],
            .sc_scaled = sig_col_scaled[p],
            .kind = kind,
            .cols = cols,
            .smem_w = smem_w,
        };

        var found: ?usize = null;
        for (0..d.n_cfg) |ci| {
            const e = d.cfgs[ci];
            if (e.w == cand.w and e.h == cand.h and e.radius == cand.radius and
                e.sig_s == cand.sig_s and e.sp_scaled == cand.sp_scaled and e.sc_scaled == cand.sc_scaled and
                e.kind == cand.kind and e.cols == cand.cols and e.smem_w == cand.smem_w)
            {
                found = ci;
                break;
            }
        }
        if (found) |ci| {
            d.plane_cfg[p] = ci;
            continue;
        }

        const spec_data = sh.SpecData{
            .radius = rad,
            .has_ref = @intFromBool(has_ref),
            .smem_w = smem_w,
            .cols = cols,
        };
        const spec_info = vkutil.specInfo(sh.SpecData, &spec_data);
        var stored = cand;
        appendCfgTaps(&table_bytes, &stored) catch {
            return map_out.setError("BilateralDirect: out of memory building tap table.");
        };
        stored.pipe = ctx.createComputePipeline(.{
            .spv = spvForKind(kind),
            .entry = sh.entryNameRuntime(kind, d.fmt),
            .layout = d.layout,
            .spec_info = &spec_info,
            .debug_label = "BilateralDirect",
        }) catch {
            return map_out.setError("BilateralDirect: failed to build Vulkan compute pipeline.");
        };

        d.cfgs[d.n_cfg] = stored;
        d.plane_cfg[p] = d.n_cfg;
        d.n_cfg += 1;
    }

    if (table_bytes.items.len > 0) {
        d.taps_buf = vkutil.FilterBuffer.createStatic(ctx, &d.pool.?, table_bytes.items) catch {
            return vkutil.setCreateError(map_out, "BilateralDirect: failed to upload tap table");
        };
    }

    const data = allocator.create(Data) catch {
        return map_out.setError("BilateralDirect: out of memory.");
    };
    data.* = d;
    keep = true;

    var dep = [_]vs.FilterDependency{
        .{ .source = data.node, .requestPattern = .StrictSpatial },
        .{ .source = data.ref_node, .requestPattern = .StrictSpatial },
    };
    const deps: []const vs.FilterDependency = if (has_ref) dep[0..2] else dep[0..1];

    zapi.createVideoFilterEx(out, "BilateralDirect", data.vi, getFrame, free, .Parallel, .{ .gpu_output = true }, deps, data);
}
