//! Native Vulkan 1.4 FGrain filter (Vulkan).
//!
//! Supports all three execution paths of `FGrain`:
//! - `fast` (`mode=0` default): binned Boolean-model coverage + separable Gaussian (`bins_h` -> barrier -> `filter_v`).
//! - `exact` (`mode=1`, or `mode=0` when bins don't apply): bit-exact Monte-Carlo tile kernel using subgroup ballots
//!   (`required_subgroup_size = 32`).
//! - `legacy`: per-pixel Monte-Carlo fallback (also used on non-wave32 GPUs or tiny shared memory).

const std = @import("std");
const math = std.math;
const vk = @import("vulkan");
const vapoursynth = @import("vapoursynth");
const vs = vapoursynth.vapoursynth4;
const ZAPI = vapoursynth.ZAPI;

const vkctx = @import("../vkctx.zig");
const vkutil = @import("../vkutil.zig");
const sh = @import("shared").fgrain;

const allocator = std.heap.c_allocator;

// UCRT libm for host tables so bit patterns match vs-fgrain-cuda.
extern "c" fn logf(f32) f32;
extern "c" fn expf(f32) f32;

const Mt19937 = struct {
    mt: [624]u32,
    idx: usize,

    fn init(seed: u32) Mt19937 {
        var self: Mt19937 = .{ .mt = undefined, .idx = 624 };
        self.mt[0] = seed;
        var i: u32 = 1;
        while (i < 624) : (i += 1) {
            self.mt[i] = 1812433253 *% (self.mt[i - 1] ^ (self.mt[i - 1] >> 30)) +% i;
        }
        return self;
    }

    fn gen(self: *Mt19937) u32 {
        if (self.idx >= 624) {
            for (0..624) |i| {
                const y = (self.mt[i] & 0x80000000) | (self.mt[(i + 1) % 624] & 0x7FFFFFFF);
                self.mt[i] = self.mt[(i + 397) % 624] ^ (y >> 1);
                if (y & 1 != 0) self.mt[i] ^= 0x9908B0DF;
            }
            self.idx = 0;
        }
        var y = self.mt[self.idx];
        self.idx += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9D2C5680;
        y ^= (y << 15) & 0xEFC60000;
        y ^= y >> 18;
        return y;
    }
};

fn nrandF32(g: *Mt19937) f32 {
    return @as(f32, @floatFromInt(g.gen() >> 8)) * 0x1p-24;
}

const NormalF32 = struct {
    sigma: f32,
    valid: bool = false,
    xx2: f32 = 0,

    fn next(self: *NormalF32, g: *Mt19937) f32 {
        var res: f32 = undefined;
        if (self.valid) {
            res = self.xx2;
            self.valid = false;
        } else {
            var v1: f32 = undefined;
            var v2: f32 = undefined;
            var sx: f32 = undefined;
            while (true) {
                v1 = 2.0 * nrandF32(g) - 1.0;
                v2 = 2.0 * nrandF32(g) - 1.0;
                sx = v1 * v1 + v2 * v2;
                if (sx < 1.0 and v1 != 0.0 and v2 != 0.0) break;
            }
            var logsx: f32 = undefined;
            if (sx > 1e-4) {
                logsx = logf(sx);
            } else {
                const ln2: f32 = 0.69314718055994530941723212145818;
                const maxabs = @max(@abs(v1), @abs(v2));
                const expmax = math.ilogb(maxabs);
                v1 = math.scalbn(v1, -expmax);
                v2 = math.scalbn(v2, -expmax);
                sx = v1 * v1 + v2 * v2;
                logsx = logf(sx) + @as(f32, @floatFromInt(expmax)) * (ln2 * 2.0);
            }
            const fx = @sqrt(-2.0 * logsx / sx);
            self.xx2 = fx * v2;
            self.valid = true;
            res = fx * v1;
        }
        return res * self.sigma;
    }
};

const Path = enum { fast, exact, legacy };

const Bins = struct {
    m: i32 = 0,
    size: f32 = 0,
    jx0: i32 = 0,
    jy0: i32 = 0,
    bw: i32 = 0,
    bh: i32 = 0,
    q: f32 = 0,
    log2_1mq: f32 = 0,
    inv2s2: f32 = 0,
    reach: f32 = 0,
    tile_w: i32 = 0,
};

const Exact = struct {
    n_eff: i32 = 0,
    mult: i32 = 1,
    chunk: i32 = 0,
    list_len: i32 = 0,
    nbuck: i32 = 1,
    reach_x: f32 = 0,
    reach_y: f32 = 0,
    cand_r: f32 = 0,
};

const fast_bin_ratio = 2.0;
const fast_max_q = 0.5;
const fast_min_bin = 0.25;
const fast_bin_div = 8.0;
const gain_xmax = 8.0;
const exact_buckets = 32;

fn fastGeometry(w_i: i32, h_i: i32, num_iterations: i32, grain_radius_mean: f32, sigma: f32, ag_f: f32, max_smem: usize) ?Bins {
    const ag: f64 = ag_f;
    const r: f64 = grain_radius_mean;
    const sg: f64 = sigma;
    const s = sg * sg;
    const m_min = @ceil(r * @sqrt(math.pi / fast_max_q) / ag);
    const m_res = @floor(s / (fast_bin_ratio * ag));
    const m = @max(m_min, @ceil(@max(fast_min_bin, s / fast_bin_div) / ag - 1e-6));
    if (!(m >= 1.0 and m <= m_res)) return null;
    const bin = m * ag;
    const q = math.pi * r * r / (bin * bin);
    const var_f = s * s - bin * bin / 12.0;
    if (!(q > 0.0 and q <= fast_max_q and var_f > 0.0)) return null;
    const reach = 3.5 * @sqrt(var_f);

    const w: f64 = @floatFromInt(w_i);
    const h: f64 = @floatFromInt(h_i);
    const jx0 = @floor(-reach / bin - 0.5) - 1.0;
    const jy0 = jx0;
    const jx1 = @ceil((w - 1.0 + reach) / bin - 0.5) + 1.0;
    const jy1 = @ceil((h - 1.0 + reach) / bin - 0.5) + 1.0;
    const bw = jx1 - jx0 + 1.0;
    const bh = jy1 - jy0 + 1.0;
    const lim: f64 = 1 << 27;
    const imax: f64 = math.maxInt(i32);
    if (!(bw * bh < lim and w * bh < lim and (jx1 + 1.0) * m < imax and (jy1 + 1.0) * m < imax and
        -jx0 * m < imax and bh / 4.0 < 65535.0)) return null;

    const tile_w = @ceil((@as(f64, sh.fast_tile_x) - 1.0 + 2.0 * reach) / bin) + 3.0;
    const cov_floats = @as(f64, sh.fast_tile_k) * tile_w;
    if (!(cov_floats <= @as(f64, sh.fast_sm48k_floats))) return null;
    const need_bytes: usize = if (cov_floats <= @as(f64, sh.fast_sm24k_floats))
        sh.fast_sm24k_bytes
    else
        sh.fast_sm48k_bytes;
    if (need_bytes > max_smem) return null;

    const n_iter: f64 = @floatFromInt(num_iterations);
    const cells = tile_w / (@as(f64, sh.fast_tile_x) / bin) * bw * bh * m * m;
    if (!(m <= 256.0 and cells <= @max(400.0, 16.0 * n_iter) * w * h)) return null;

    return .{
        .m = @intFromFloat(m),
        .size = @floatCast(bin),
        .jx0 = @intFromFloat(jx0),
        .jy0 = @intFromFloat(jy0),
        .bw = @intFromFloat(bw),
        .bh = @intFromFloat(bh),
        .q = @floatCast(q),
        .log2_1mq = @floatCast(@log2(1.0 - q)),
        .inv2s2 = @floatCast(1.0 / (2.0 * var_f)),
        .reach = @floatCast(reach),
        .tile_w = @intFromFloat(tile_w),
    };
}

fn fastGain(b: Bins, r: f64, s: f64) [256]f32 {
    const bin: f64 = b.size;
    const reach: f64 = b.reach;
    const inv2s2: f64 = b.inv2s2;
    var w2: f64 = 0.0;
    const m: usize = @intCast(b.m);
    for (0..m) |xi| {
        const x: f64 = @floatFromInt(xi);
        var j = @ceil((x - reach) / bin - 0.5);
        const j1 = @floor((x + reach) / bin - 0.5);
        var sw: f64 = 0.0;
        var sw2: f64 = 0.0;
        while (j <= j1) : (j += 1.0) {
            const dd = (j + 0.5) * bin - x;
            const w = @exp(-dd * dd * inv2s2);
            sw += w;
            sw2 += w * w;
        }
        w2 += sw2 / (sw * sw);
    }
    w2 /= @floatFromInt(m);
    w2 *= w2;

    const q: f64 = b.q;
    const n = 1024;
    const dh = 2.0 * r / n;
    var lens_tab: [n + 1]f64 = undefined;
    var base_tab: [n + 1]f64 = undefined;
    for (0..n + 1) |k| {
        const h = @as(f64, @floatFromInt(k)) * dh;
        const u = @min(h / (2.0 * r), 1.0);
        lens_tab[k] = (2.0 / math.pi) * (math.acos(u) - u * @sqrt(1.0 - u * u));
        const k2 = @exp(-h * h / (4.0 * s * s)) / (4.0 * math.pi * s * s);
        base_tab[k] = 2.0 * math.pi * h * k2;
    }
    var out: [256]f32 = undefined;
    for (&out, 0..) |*g, i| {
        const x = @max(@as(f64, @floatFromInt(i)) * (gain_xmax / 255.0), 1e-6);
        var acc: f64 = 0.0;
        for (0..n + 1) |k| {
            const v = base_tab[k] * math.expm1(x * lens_tab[k]);
            const wk: f64 = if (k == 0 or k == n) 1.0 else if (k % 2 == 1) 4.0 else 2.0;
            acc += wk * v;
        }
        const v_model = acc * dh / 3.0;
        const v_bins = math.expm1(x * q) * w2;
        g.* = @floatCast(@sqrt(v_model / v_bins));
    }
    return out;
}

fn exactPlan(w_i: i32, h_i: i32, num_iterations: i32, grain_radius_mean: f32, sigma: f32, ag_f: f32, xg: []const f32, yg: []const f32) ?Exact {
    const ag: f64 = ag_f;
    const inv = 1.0 / ag;
    const r: f64 = grain_radius_mean;
    const sg: f32 = sigma;
    const n: usize = xg.len;
    const dedup = sg == 0.0;
    const n_eff: usize = if (dedup) 1 else n;
    const n_chunks = (n_eff + sh.exact_max_chunk - 1) / sh.exact_max_chunk;
    const chunk: usize = (n_eff + n_chunks - 1) / n_chunks;

    var rx: f64 = 0.0;
    var ry: f64 = 0.0;
    for (xg, yg) |x, y| {
        rx = @max(rx, @abs(@as(f64, sg * x)));
        ry = @max(ry, @abs(@as(f64, sg * y)));
    }
    const maxdim: f64 = @floatFromInt(@max(w_i, h_i));
    const margin = 1e-3 + 8.0 * 0x1p-24 * (maxdim + @max(rx, ry) + 2.0);
    const cand_r = r + margin;
    const nbuck: usize = if (cand_r < 0.45) exact_buckets else 1;

    const ncx_est = (@as(f64, sh.exact_tile) + 2.0 * (rx + cand_r)) * inv + 4.0;
    const ncy_est = (@as(f64, sh.exact_tile) + 2.0 * (ry + cand_r)) * inv + 4.0;
    if (ncx_est >= 65535.0 or ncy_est >= 65535.0) return null;
    const cells = ncx_est * ncy_est;
    const grains = cells * (ag * ag) / (math.pi * r * r) * math.ln2;
    const nb: f64 = @floatFromInt(nbuck);
    const scanned = if (nbuck == 1) 1.0 else @min(1.0, math.pi * cand_r * cand_r + 4.0 * cand_r / nb + 1.0 / (nb * nb));
    const nc: f64 = @floatFromInt(n_chunks);
    const exact_cost = nc * cells * 45.0 + grains * @as(f64, @floatFromInt(n_eff)) * scanned * 40.0;
    const legacy_cost = @as(f64, sh.exact_tile * sh.exact_tile) * @as(f64, @floatFromInt(n)) * 8.0 * 50.0;
    if (!(exact_cost < legacy_cost)) return null;

    return .{
        .n_eff = @intCast(n_eff),
        .mult = if (dedup) num_iterations else 1,
        .chunk = @intCast(chunk),
        .nbuck = @intCast(nbuck),
        .reach_x = @floatCast(rx + margin),
        .reach_y = @floatCast(ry + margin),
        .cand_r = @floatCast(cand_r),
    };
}

const ExactTables = struct {
    plan: Exact,
    offs: [][2]f32,
    lstart: [][2]u32, // per-bucket [start, end] with even-aligned start for 1 LDG.32 / 2 u16s
    lidx: []u16,

    fn deinit(self: ExactTables) void {
        allocator.free(self.lidx);
        allocator.free(self.lstart);
        allocator.free(self.offs);
    }
};

fn buildExactTables(plan_in: Exact, sigma: f32, xg: []const f32, yg: []const f32) !ExactTables {
    var plan = plan_in;
    const n_eff: usize = @intCast(plan.n_eff);
    const chunk: usize = @intCast(plan.chunk);
    const nb: usize = @intCast(plan.nbuck);
    const nb2 = nb * nb;
    const n_chunks = (n_eff + chunk - 1) / chunk;
    const nbf: f64 = @floatFromInt(nb);
    const r2: f64 = @as(f64, plan.cand_r) * @as(f64, plan.cand_r);

    const frac = try allocator.alloc([2]f64, n_eff);
    defer allocator.free(frac);
    for (frac, 0..) |*f, i| {
        const fx: f64 = sigma * xg[i];
        const fy: f64 = sigma * yg[i];
        f.* = .{ fx - @floor(fx), fy - @floor(fy) };
    }

    const Circ = struct {
        fn dist(u: f64, a: f64, w: f64) f64 {
            var best: f64 = 1.0;
            for ([_]f64{ -1.0, 0.0, 1.0 }) |s| {
                const v = u + s;
                best = @min(best, @max(0.0, @max(a - v, v - (a + w))));
            }
            return best;
        }
    };
    const listed = struct {
        fn f(fr: [2]f64, b: usize, n: usize, nf: f64, rr: f64) bool {
            if (n == 1) return true;
            const dx = Circ.dist(fr[0], @as(f64, @floatFromInt(b % n)) / nf, 1.0 / nf);
            const dy = Circ.dist(fr[1], @as(f64, @floatFromInt(b / n)) / nf, 1.0 / nf);
            return dx * dx + dy * dy <= rr;
        }
    }.f;

    var list_len: usize = 0;
    for (0..n_chunks) |c| {
        var cnt: usize = 0;
        for (0..nb2) |b| {
            var bcnt: usize = 0;
            for (frac[c * chunk .. @min(n_eff, (c + 1) * chunk)]) |fr| bcnt += @intFromBool(listed(fr, b, nb, nbf, r2));
            cnt += std.mem.alignForward(usize, bcnt, 2); // even-align each bucket so kernel can load 2 u16s per LDG.32
        }
        list_len = @max(list_len, cnt);
    }
    list_len = @max(std.mem.alignForward(usize, list_len, 2), 2);

    const offs = try allocator.alloc([2]f32, n_chunks * chunk);
    errdefer allocator.free(offs);
    const lstart = try allocator.alloc([2]u32, n_chunks * nb2);
    errdefer allocator.free(lstart);
    const lidx = try allocator.alloc(u16, n_chunks * list_len);
    errdefer allocator.free(lidx);
    @memset(offs, .{ 0, 0 });
    @memset(lidx, 0);

    for (0..n_chunks) |c| {
        const base = c * chunk;
        const cn = @min(chunk, n_eff - base);
        for (0..cn) |i| offs[base + i] = .{ xg[base + i], yg[base + i] };
        const st = lstart[c * nb2 ..][0..nb2];
        const li = lidx[c * list_len ..];
        var e: usize = 0;
        for (0..nb2) |b| {
            const b_start = e;
            for (frac[base..][0..cn], 0..) |fr, k| {
                if (!listed(fr, b, nb, nbf, r2)) continue;
                li[e] = @intCast(k);
                e += 1;
            }
            const b_end = e;
            st[b] = .{ @intCast(b_start), @intCast(b_end) };
            if ((e & 1) != 0) {
                li[e] = 0;
                e += 1;
            }
        }
    }

    plan.list_len = @intCast(list_len);
    return .{ .plan = plan, .offs = offs, .lstart = lstart, .lidx = lidx };
}

const Data = struct {
    node: ?*vs.Node = null,
    vi: *const vs.VideoInfo = undefined,
    ctx: ?*vkctx.VkCtx = null,
    pool: ?vkutil.ExecPool = null,

    w: i32 = 0,
    h: i32 = 0,
    num_iterations: i32 = 0,
    grain_radius_mean: f32 = 0,
    sigma: f32 = 0,
    inv_r: f32 = 0,
    ag: f32 = 0,
    seed: i32 = 0,
    path: Path = .legacy,
    bins: Bins = .{},
    exact: Exact = .{},

    layout_a: vk.PipelineLayout = .null,
    layout_b: vk.PipelineLayout = .null,
    pipe_a: vk.Pipeline = .null,
    pipe_b: vk.Pipeline = .null,

    buf_lambda: ?vkutil.FilterBuffer = null,
    buf_exp_lambda: ?vkutil.FilterBuffer = null,
    buf_gain: ?vkutil.FilterBuffer = null,
    buf_level: ?vkutil.FilterBuffer = null,
    buf_xg: ?vkutil.FilterBuffer = null,
    buf_yg: ?vkutil.FilterBuffer = null,
    buf_offs: ?vkutil.FilterBuffer = null,
    buf_lstart: ?vkutil.FilterBuffer = null,
    buf_lidx: ?vkutil.FilterBuffer = null,

    fn deinit(self: *Data, vsapi: *const vs.API) void {
        const drained = if (self.pool) |p| p.drainForTeardown() else true;
        if (drained) {
            if (self.ctx) |ctx| {
                ctx.destroyPipeline(self.pipe_a);
                ctx.destroyPipeline(self.pipe_b);
                ctx.destroyPipelineLayout(self.layout_a);
                ctx.destroyPipelineLayout(self.layout_b);
                const bufs = [_]?vkutil.FilterBuffer{
                    self.buf_lidx, self.buf_lstart,     self.buf_offs,
                    self.buf_yg,   self.buf_xg,         self.buf_level,
                    self.buf_gain, self.buf_exp_lambda, self.buf_lambda,
                };
                for (bufs) |b| if (b) |fb| fb.deinit();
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
    const dst = ctx.vkapi.newGPUVideoFrame.?(&d.vi.format, d.vi.width, d.vi.height, src, core).?;
    var keep_dst = false;
    defer if (!keep_dst) zapi.freeFrame(dst);

    const seed_offset: i32 = zapi.initZMap(zapi.getFramePropertiesRO(src)).get(i32, "FGRAIN_SEED_OFFSET") orelse 0;
    const frame_seed: i32 = d.seed +% seed_offset;

    const src_p = vkutil.resolveGpuPlane(ctx, zapi, src, 0, 4);
    const dst_p = vkutil.resolveGpuPlane(ctx, zapi, dst, 0, 4);
    const stride_elems: i32 = @intCast(src_p.stride_elems);

    var rec = d.pool.?.acquire() catch |err| {
        ctx.logCore(.Critical, "FGrain: gpuExecAcquire failed: {}", .{err});
        vkutil.setFrameError(zapi, "FGrain: failed to begin GPU execution");
        return null;
    };
    defer rec.abandon();

    rec.readsFrame(src);
    rec.writesPlane(dst, 0);

    const dev = ctx.dev;
    const w_u: u32 = @intCast(d.w);
    const h_u: u32 = @intCast(d.h);

    switch (d.path) {
        .fast => {
            const b = d.bins;
            const bh_u: u32 = @intCast(b.bh);
            const tmp_bytes: u64 = @as(u64, w_u) * @as(u64, bh_u) * 4;
            const tmp = vkutil.FrameScratch.createDeviceLocal(ctx, tmp_bytes) catch {
                vkutil.setFrameError(zapi, "FGrain: failed to allocate scratch GPU buffer");
                return null;
            };
            rec.usesBuffer(tmp.handle);

            const neg_inv2s2_log2e: f32 = @floatCast(-@as(f64, b.inv2s2) * math.log2e);
            const push_h = sh.PushBinsH{
                .tmp = tmp.address,
                .src = src_p.addr,
                .gain = d.buf_gain.?.address,
                .level = d.buf_level.?.address,
                .width = d.w,
                .height = d.h,
                .stride = stride_elems,
                .bw = b.bw,
                .bh = b.bh,
                .jx0 = b.jx0,
                .jy0 = b.jy0,
                .bin_m = b.m,
                .seed = frame_seed,
                .tile_w = b.tile_w,
                .ag = d.ag,
                .q = b.q,
                .log2_1mq = b.log2_1mq,
                .gain_scale = 255.0 / gain_xmax,
                .bin = b.size,
                .neg_inv2s2_log2e = neg_inv2s2_log2e,
                .reach = b.reach,
            };
            dev.cmdBindPipeline(rec.cmd, .compute, d.pipe_a);
            vkutil.pushConstants(ctx, rec.cmd, d.layout_a, push_h);
            dev.cmdDispatch(
                rec.cmd,
                vkutil.ceilDiv(w_u, sh.fast_tile_x),
                vkutil.ceilDiv(bh_u, sh.fast_tile_k),
                1,
            );

            vkutil.cmdComputeBarrier(ctx, rec.cmd);

            const push_v = sh.PushFilterV{
                .dst = dst_p.addr,
                .tmp = tmp.address,
                .width = d.w,
                .height = d.h,
                .stride = stride_elems,
                .bh = b.bh,
                .jy0 = b.jy0,
                .bin = b.size,
                .neg_inv2s2_log2e = neg_inv2s2_log2e,
                .reach = b.reach,
            };
            dev.cmdBindPipeline(rec.cmd, .compute, d.pipe_b);
            vkutil.pushConstants(ctx, rec.cmd, d.layout_b, push_v);
            dev.cmdDispatch(rec.cmd, vkutil.ceilDiv(vkutil.ceilDiv(w_u, 4), 32), vkutil.ceilDiv(h_u, 8), 1);
        },
        .exact => {
            const e = d.exact;
            const push = sh.PushExact{
                .dst = dst_p.addr,
                .src = src_p.addr,
                .lambda = d.buf_lambda.?.address,
                .exp_lambda = d.buf_exp_lambda.?.address,
                .offs = d.buf_offs.?.address,
                .lstart = d.buf_lstart.?.address,
                .lidx = d.buf_lidx.?.address,
                .width = d.w,
                .height = d.h,
                .stride = stride_elems,
                .num_iterations = d.num_iterations,
                .seed = frame_seed,
                .n_eff = e.n_eff,
                .chunk = e.chunk,
                .list_len = e.list_len,
                .nbuck = e.nbuck,
                .mult = e.mult,
                .r = d.grain_radius_mean,
                .sigma = d.sigma,
                .reach_x = e.reach_x,
                .reach_y = e.reach_y,
                .cand_r = e.cand_r,
                .inv_r = d.inv_r,
                .ag = d.ag,
            };
            dev.cmdBindPipeline(rec.cmd, .compute, d.pipe_a);
            vkutil.pushConstants(ctx, rec.cmd, d.layout_a, push);
            dev.cmdDispatch(rec.cmd, vkutil.ceilDiv(w_u, sh.exact_tile), vkutil.ceilDiv(h_u, sh.exact_tile), 1);
        },
        .legacy => {
            const push = sh.PushLegacy{
                .dst = dst_p.addr,
                .src = src_p.addr,
                .lambda = d.buf_lambda.?.address,
                .exp_lambda = d.buf_exp_lambda.?.address,
                .x_gauss = d.buf_xg.?.address,
                .y_gauss = d.buf_yg.?.address,
                .width = d.w,
                .height = d.h,
                .stride = stride_elems,
                .num_iterations = d.num_iterations,
                .seed = frame_seed,
                .grain_radius_mean = d.grain_radius_mean,
                .sigma = d.sigma,
                .inv_r = d.inv_r,
                .ag = d.ag,
            };
            dev.cmdBindPipeline(rec.cmd, .compute, d.pipe_a);
            vkutil.pushConstants(ctx, rec.cmd, d.layout_a, push);
            dev.cmdDispatch(rec.cmd, vkutil.ceilDiv(w_u, 32), vkutil.ceilDiv(h_u, 4), 1);
        },
    }

    _ = rec.submit() catch |err| {
        ctx.logCore(.Critical, "FGrain: gpuExecSubmit failed: {}", .{err});
        vkutil.setFrameError(zapi, "FGrain: GPU execution submission failed");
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

    const fmt = d.vi.format;
    if (!d.vi.isConstant() or fmt.colorFamily != .Gray or
        fmt.sampleType != .Float or fmt.bitsPerSample != 32)
    {
        return map_out.setError("FGrain: only constant-format GRAYS input is supported (like vs-fgrain-cuda).");
    }
    if (!vkutil.checkVideoInfoFitsU32(d.vi)) {
        return map_out.setError("FGrain: plane exceeds 4 GiB addressing limit.");
    }
    d.w = d.vi.width;
    d.h = d.vi.height;

    d.num_iterations = map_in.get(i32, "num_iterations") orelse 800;
    if (d.num_iterations < 1 or d.num_iterations > (1 << 20)) return map_out.setError("FGrain: num_iterations must be 1..1048576.");
    const mean_f64 = map_in.get(f64, "grain_radius_mean") orelse 0.1;
    if (!math.isFinite(mean_f64) or mean_f64 <= 0.0 or mean_f64 > 100.0)
        return map_out.setError("FGrain: grain_radius_mean must be a finite value in (0, 100].");
    d.grain_radius_mean = @floatCast(mean_f64);

    const gstd_f64 = map_in.get(f64, "grain_radius_std") orelse 0.0;
    if (!math.isFinite(gstd_f64) or gstd_f64 < 0.0)
        return map_out.setError("FGrain: grain_radius_std must be a finite value >= 0.");
    const grain_radius_std: f32 = @floatCast(gstd_f64);

    const sigma_f64 = map_in.get(f64, "sigma") orelse 0.8;
    if (!math.isFinite(sigma_f64) or sigma_f64 < 0.0)
        return map_out.setError("FGrain: sigma must be a finite value >= 0.");
    d.sigma = @floatCast(sigma_f64);

    const r_d: f64 = d.grain_radius_mean;
    const extent = @as(f64, @floatFromInt(@max(d.w, d.h))) + 9.0 * sigma_f64 * sigma_f64 + r_d;
    if (!(extent * @ceil(1.0 / r_d) < 2147483648.0))
        return map_out.setError("FGrain: grain_radius_mean too small or sigma too large for this frame size (grain cell index overflows int32).");

    const std2: f64 = @as(f64, grain_radius_std) * grain_radius_std;
    const k_rat = (r_d * r_d) / (r_d * r_d + std2);
    if (!(1.0 - math.pow(f64, 0.5, k_rat) >= 1.0 / 255.0))
        return map_out.setError("FGrain: grain_radius_std too large for grain_radius_mean (a mid-grey frame would render black).");

    d.seed = map_in.get(i32, "seed") orelse 0;
    const mode = map_in.get(i32, "mode") orelse 0;
    if (mode != 0 and mode != 1) return map_out.setError("FGrain: mode must be 0 or 1.");

    // IEEE-754 f32 grid parameters (exact match between host and SPIR-V).
    d.inv_r = @ceil(1.0 / d.grain_radius_mean);
    d.ag = 1.0 / d.inv_r;

    const ctx = vkctx.acquire(zapi.core, zapi.vsapi) catch |err| {
        vkutil.logCore(zapi.vsapi, zapi.core, .Critical, "FGrain: Vulkan init failed: {}", .{err});
        return vkutil.setCreateError(map_out, "FGrain: Vulkan device initialization failed");
    };
    d.ctx = ctx;

    d.pool = vkutil.ExecPool.init(ctx, .compute) catch {
        return vkutil.setCreateError(map_out, "FGrain: failed to create GPU exec pool");
    };

    var up = vkutil.StaticUploader.init(ctx, &d.pool.?);
    defer up.deinit();

    if (mode == 0) {
        if (fastGeometry(d.w, d.h, d.num_iterations, d.grain_radius_mean, d.sigma, d.ag, ctx.caps.max_shared_mem)) |b| {
            d.bins = b;
            d.path = .fast;
        }
    }

    // Compute lambda & exp_lambda tables on CPU.
    var lambda: [256]f32 = undefined;
    var exp_lambda: [256]f32 = undefined;
    {
        const ag_tab: f32 = @floatCast(1.0 / @ceil(1.0 / @as(f64, d.grain_radius_mean)));
        const pi_f: f32 = 0x1.921fb6p+1;
        for (0..256) |i| {
            const frac = @as(f32, @floatFromInt(255 - @as(i32, @intCast(i)))) / 255.1;
            lambda[i] = -((ag_tab * ag_tab) / (pi_f *
                (d.grain_radius_mean * d.grain_radius_mean + grain_radius_std * grain_radius_std))) *
                logf(frac);
            exp_lambda[i] = expf(-lambda[i]);
        }
    }

    if (d.path == .fast) {
        const sg: f64 = d.sigma;
        const gain = fastGain(d.bins, d.grain_radius_mean, sg * sg);
        var gain_v2: [256][2]f32 = undefined;
        for (0..256) |i| {
            const g0 = gain[i];
            const g1 = if (i + 1 < 256) gain[i + 1] else gain[255];
            gain_v2[i] = .{ g0, g1 - g0 };
        }
        d.buf_gain = up.upload(std.mem.sliceAsBytes(&gain_v2)) catch {
            return vkutil.setCreateError(map_out, "FGrain: failed to allocate gain GPU buffer");
        };

        // Pack level buffer: [256][4]u32 exact CDF thresholds (4096 B) + [256]f32 lam_mu (1024 B) + [256]f32 exp_lambda (1024 B) + [256]f32 lam (1024 B).
        var level_words: [256 * 7]u32 = undefined;
        for (0..256) |i| {
            const lam = lambda[i];
            var prod = exp_lambda[i];
            var sum = prod;
            var cdf: [4]f32 = .{ sum, 0, 0, 0 };
            var x: f32 = 0.0;
            for (1..4) |k| {
                x += 1.0;
                prod *= lam / x;
                sum += prod;
                cdf[k] = sum;
            }
            const cap = @floor(10000.0 * lam);
            for (0..4) |k| {
                const kf: f32 = @floatFromInt(k);
                const cf: f32 = if (math.isNan(cdf[k]) or kf >= cap) math.inf(f32) else cdf[k];
                level_words[i * 4 + k] = sh.f32ToU32Threshold(cf);
            }
            level_words[1024 + i] = @bitCast(if (i == 255) @as(f32, 0.0) else lam);
            level_words[1280 + i] = @bitCast(exp_lambda[i]);
            level_words[1536 + i] = @bitCast(lam);
        }
        d.buf_level = up.upload(std.mem.sliceAsBytes(&level_words)) catch {
            return vkutil.setCreateError(map_out, "FGrain: failed to allocate level GPU buffer");
        };

        const cov_floats: usize = @as(usize, sh.fast_tile_k) * @as(usize, @intCast(d.bins.tile_w));
        const spv_h: []const u8 = if (cov_floats <= sh.fast_sm24k_floats)
            @embedFile("spv_fgrain_bins_h_sm24k")
        else
            @embedFile("spv_fgrain_bins_h_sm48k");
        const entry_h: [:0]const u8 = switch (d.bins.m) {
            3 => "fgrain_bins_h_m3",
            4 => "fgrain_bins_h_m4",
            5 => "fgrain_bins_h_m5",
            6 => "fgrain_bins_h_m6",
            else => "fgrain_bins_h_m0",
        };

        d.layout_a = ctx.createPushOnlyLayout(@sizeOf(sh.PushBinsH)) catch {
            return map_out.setError("FGrain: failed to create bins_h pipeline layout.");
        };
        d.layout_b = ctx.createPushOnlyLayout(@sizeOf(sh.PushFilterV)) catch {
            return map_out.setError("FGrain: failed to create filter_v pipeline layout.");
        };
        d.pipe_a = ctx.createComputePipeline(.{
            .spv = spv_h,
            .entry = entry_h,
            .layout = d.layout_a,
            .debug_label = "FGrain",
        }) catch {
            return map_out.setError("FGrain: failed to build bins_h pipeline.");
        };
        d.pipe_b = ctx.createComputePipeline(.{
            .spv = @embedFile("spv_fgrain_filter_v"),
            .entry = "fgrain_filter_v",
            .layout = d.layout_b,
            .debug_label = "FGrain",
        }) catch {
            return map_out.setError("FGrain: failed to build filter_v pipeline.");
        };
    } else {
        d.buf_lambda = up.upload(std.mem.sliceAsBytes(&lambda)) catch {
            return vkutil.setCreateError(map_out, "FGrain: failed to allocate lambda GPU buffer");
        };
        d.buf_exp_lambda = up.upload(std.mem.sliceAsBytes(&exp_lambda)) catch {
            return vkutil.setCreateError(map_out, "FGrain: failed to allocate exp_lambda GPU buffer");
        };

        const n: usize = @intCast(d.num_iterations);
        const xg = allocator.alloc(f32, n) catch return map_out.setError("FGrain: out of memory.");
        defer allocator.free(xg);
        const yg = allocator.alloc(f32, n) catch return map_out.setError("FGrain: out of memory.");
        defer allocator.free(yg);
        var rng = Mt19937.init(@bitCast(d.seed));
        var dist: NormalF32 = .{ .sigma = d.sigma };
        for (0..n) |i| {
            xg[i] = dist.next(&rng);
            yg[i] = dist.next(&rng);
        }

        const wave32_ok = ctx.caps.min_subgroup_size <= 32 and 32 <= ctx.caps.max_subgroup_size;
        const n_eff_est: usize = if (d.sigma == 0.0) 1 else n;
        const need_exact_smem = if (n_eff_est <= sh.exact_sm32k_chunk) sh.exact_sm32k_bytes else sh.exact_smem_bytes;
        const smem_ok = ctx.caps.max_shared_mem >= need_exact_smem and ctx.caps.max_wg_invocations >= sh.exact_threads;
        const plan = if (wave32_ok and smem_ok)
            exactPlan(d.w, d.h, d.num_iterations, d.grain_radius_mean, d.sigma, d.ag, xg, yg)
        else
            null;

        if (plan) |e| {
            const tables = buildExactTables(e, d.sigma, xg, yg) catch {
                return map_out.setError("FGrain: out of memory building exact tables.");
            };
            defer tables.deinit();

            d.path = .exact;
            d.exact = tables.plan;
            d.buf_offs = up.upload(std.mem.sliceAsBytes(tables.offs)) catch {
                return vkutil.setCreateError(map_out, "FGrain: failed to allocate offs GPU buffer");
            };
            d.buf_lstart = up.upload(std.mem.sliceAsBytes(tables.lstart)) catch {
                return vkutil.setCreateError(map_out, "FGrain: failed to allocate lstart GPU buffer");
            };
            d.buf_lidx = up.upload(std.mem.sliceAsBytes(tables.lidx)) catch {
                return vkutil.setCreateError(map_out, "FGrain: failed to allocate lidx GPU buffer");
            };
            const spv_exact: []const u8 = if (tables.plan.chunk <= sh.exact_sm32k_chunk)
                @embedFile("spv_fgrain_exact_sm32k")
            else
                @embedFile("spv_fgrain_exact");
            const exact_entry: [:0]const u8 = if (tables.plan.nbuck > 1)
                "fgrain_exact"
            else
                "fgrain_exact_big";
            d.layout_a = ctx.createPushOnlyLayout(@sizeOf(sh.PushExact)) catch {
                return map_out.setError("FGrain: failed to create exact pipeline layout.");
            };
            d.pipe_a = ctx.createComputePipeline(.{
                .spv = spv_exact,
                .entry = exact_entry,
                .layout = d.layout_a,
                .required_subgroup_size = 32,
                .debug_label = "FGrain",
            }) catch {
                return map_out.setError("FGrain: failed to build exact pipeline.");
            };
        } else {
            d.path = .legacy;
            d.buf_xg = up.upload(std.mem.sliceAsBytes(xg)) catch {
                return vkutil.setCreateError(map_out, "FGrain: failed to allocate x_gaussian GPU buffer");
            };
            d.buf_yg = up.upload(std.mem.sliceAsBytes(yg)) catch {
                return vkutil.setCreateError(map_out, "FGrain: failed to allocate y_gaussian GPU buffer");
            };
            d.layout_a = ctx.createPushOnlyLayout(@sizeOf(sh.PushLegacy)) catch {
                return map_out.setError("FGrain: failed to create legacy pipeline layout.");
            };
            d.pipe_a = ctx.createComputePipeline(.{
                .spv = @embedFile("spv_fgrain_legacy"),
                .entry = "fgrain_legacy",
                .layout = d.layout_a,
                .debug_label = "FGrain",
            }) catch {
                return map_out.setError("FGrain: failed to build legacy pipeline.");
            };
        }
    }

    up.finish() catch {
        return vkutil.setCreateError(map_out, "FGrain: failed to upload constant tables to GPU");
    };

    const data = allocator.create(Data) catch return map_out.setError("FGrain: out of memory.");
    data.* = d;
    keep = true;

    var dep = [_]vs.FilterDependency{
        .{ .source = data.node, .requestPattern = .StrictSpatial },
    };
    zapi.createVideoFilterEx(out, "FGrain", data.vi, getFrame, free, .Parallel, .{ .gpu_output = true }, &dep, data);
}
