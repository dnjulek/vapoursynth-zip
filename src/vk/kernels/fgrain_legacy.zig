//! FGrain legacy Monte-Carlo pixel loop (`mode=1` fallback, 0 B shared memory).

const std = @import("std");
const spirv = std.spirv;
const gpu = @import("gpu");
const bda = gpu.bda;
const common = @import("fgrain_common.zig");
const sh = @import("shared").fgrain;

pub const panic = std.debug.no_panic;

const pc = @extern(*addrspace(.push_constant) const sh.PushLegacy, .{ .name = "pc" });

fn entry() callconv(.{ .spirv_kernel = .{ .x = 32, .y = 4, .z = 1 } }) void {
    const x: u32 = spirv.global_invocation_id[0];
    const y: u32 = spirv.global_invocation_id[1];
    const width_u: u32 = @intCast(pc.width);
    const height_u: u32 = @intCast(pc.height);
    if (x >= width_u or y >= height_u) return;

    const src_ptr = bda.Ptr(f32){ .addr = pc.src };
    const dst_ptr = bda.Ptr(f32){ .addr = pc.dst };
    const lam_ptr = bda.Ptr(f32){ .addr = pc.lambda };
    const exp_ptr = bda.Ptr(f32){ .addr = pc.exp_lambda };
    const xg_ptr = bda.Ptr(f32){ .addr = pc.x_gauss };
    const yg_ptr = bda.Ptr(f32){ .addr = pc.y_gauss };

    const stride_u: u32 = @intCast(pc.stride);
    const inv_r = pc.inv_r;
    const ag = pc.ag;
    const r = pc.grain_radius_mean;
    const r2 = r * r;
    const thr = r2 * 1.0001;
    const xf: f32 = @floatFromInt(x);
    const yf: f32 = @floatFromInt(y);

    var pixel_val: i32 = 0;
    const n_iters: u32 = @intCast(pc.num_iterations);
    var i: u32 = 0;
    while (i < n_iters) : (i += 1) {
        const x_gauss = xf + pc.sigma * xg_ptr.load(i);
        const y_gauss = yf + pc.sigma * yg_ptr.load(i);

        const x_start: i32 = @intFromFloat((x_gauss - r) * inv_r);
        const x_end: i32 = @intFromFloat(@ceil((x_gauss + r) * inv_r));
        const y_start: i32 = @intFromFloat((y_gauss - r) * inv_r);
        const y_end: i32 = @intFromFloat(@ceil((y_gauss + r) * inv_r));

        var hit = false;
        var ix: i32 = x_start;
        while (ix <= x_end and !hit) : (ix += 1) {
            const cx = ag * @as(f32, @floatFromInt(ix));
            const ddx = @max(@max(cx - x_gauss, x_gauss - (cx + ag)), 0.0);
            const ddx2 = ddx * ddx;
            if (ddx2 < thr) {
                var iy: i32 = y_start;
                while (iy <= y_end and !hit) : (iy += 1) {
                    const cy = ag * @as(f32, @floatFromInt(iy));
                    const ddy = @max(@max(cy - y_gauss, y_gauss - (cy + ag)), 0.0);
                    if (ddx2 + ddy * ddy < thr) {
                        var p = common.NoisePrng.init(common.cellSeed(ix, iy, pc.seed));
                        const px = common.clampRoundCoord(cx, pc.width);
                        const py = common.clampRoundCoord(cy, pc.height);
                        const idx = common.sampleIndex(src_ptr.load(py * stride_u + px));
                        const n_cell = common.randPoissonLazy(&p, lam_ptr, exp_ptr, idx);

                        var k: i32 = 0;
                        while (k < n_cell and !hit) : (k += 1) {
                            const gx = cx + ag * p.uniform01();
                            const gy = cy + ag * p.uniform01();
                            const dx = gx - x_gauss;
                            const dy = gy - y_gauss;
                            if (dx * dx + dy * dy < r2) {
                                pixel_val += 1;
                                hit = true;
                            }
                        }
                    }
                }
            }
        }
    }

    dst_ptr.store(y * stride_u + x, @as(f32, @floatFromInt(pixel_val)) / @as(f32, @floatFromInt(pc.num_iterations)));
}

comptime {
    @export(&entry, .{ .name = "fgrain_legacy" });
}
