//! FGrain fast-path vertical Gaussian filter (`0 B` smem, `32x8` WG, `COLS=4` `LDG.128`/`STG.128` + `exp2`).

const std = @import("std");
const spirv = std.spirv;
const gpu = @import("gpu");
const bda = gpu.bda;
const intr = gpu.intr;
const sh = @import("shared").fgrain;

pub const panic = std.debug.no_panic;

const pc = @extern(*addrspace(.push_constant) const sh.PushFilterV, .{ .name = "pc" });

fn entry() callconv(.{ .spirv_kernel = .{ .x = 32, .y = 8, .z = 1 } }) void {
    const qx: u32 = spirv.global_invocation_id[0];
    const y: u32 = spirv.global_invocation_id[1];
    const width_u: u32 = @intCast(pc.width);
    const height_u: u32 = @intCast(pc.height);
    const x0: u32 = qx << 2;
    if (x0 >= width_u or y >= height_u) return;

    const yf: f32 = @floatFromInt(y);
    const bin = pc.bin;
    const reach = pc.reach;
    const neg_inv2s2_log2e = pc.neg_inv2s2_log2e;
    const jy0 = pc.jy0;

    // Vertical weights are warp-uniform across all 32 lanes and all 4 columns.
    const k0: i32 = @max(@as(i32, @intFromFloat(@ceil((yf - reach) / bin - 0.5))), jy0);
    const k1: i32 = @min(@as(i32, @intFromFloat(@floor((yf + reach) / bin - 0.5))), jy0 + pc.bh - 1);
    const stride_u: u32 = @intCast(pc.stride);

    if (x0 + 4 <= width_u and (width_u & 3) == 0 and (stride_u & 3) == 0) {
        const tmp_v4 = bda.Ptr(@Vector(4, f32)){ .addr = pc.tmp };
        const dst_v4 = bda.Ptr(@Vector(4, f32)){ .addr = pc.dst };
        const width_q: u32 = width_u >> 2;
        const row0: u32 = @intCast(k0 - jy0);
        var qidx: u32 = row0 * width_q + qx;

        var acc: @Vector(4, f32) = @splat(0.0);
        var wsum: f32 = 0.0;
        var d: f32 = (@as(f32, @floatFromInt(k0)) + 0.5) * bin - yf;
        var k: i32 = k0;
        while (k <= k1) : ({
            k += 1;
            d += bin;
            qidx += width_q;
        }) {
            const w = intr.exp2(d * d * neg_inv2s2_log2e);
            acc = intr.fma4(@splat(w), tmp_v4.load(qidx), acc);
            wsum += w;
        }
        const inv_w: @Vector(4, f32) = @splat(1.0 / wsum);
        const zero: @Vector(4, f32) = @splat(0.0);
        const one: @Vector(4, f32) = @splat(1.0);
        dst_v4.store(y * (stride_u >> 2) + qx, @min(@max(acc * inv_w, zero), one));
        return;
    }

    const tmp_ptr = bda.Ptr(f32){ .addr = pc.tmp };
    const dst_ptr = bda.Ptr(f32){ .addr = pc.dst };
    const row0: u32 = @intCast(k0 - jy0);
    inline for (0..4) |col| {
        const x: u32 = x0 + @as(u32, col);
        if (x < width_u) {
            var acc: f32 = 0.0;
            var wsum: f32 = 0.0;
            var d: f32 = (@as(f32, @floatFromInt(k0)) + 0.5) * bin - yf;
            var idx: u32 = row0 * width_u + x;
            var k: i32 = k0;
            while (k <= k1) : ({
                k += 1;
                d += bin;
                idx += width_u;
            }) {
                const w = intr.exp2(d * d * neg_inv2s2_log2e);
                acc += w * tmp_ptr.load(idx);
                wsum += w;
            }
            dst_ptr.store(y * stride_u + x, @min(@max(acc / wsum, 0.0), 1.0));
        }
    }
}

comptime {
    @export(&entry, .{ .name = "fgrain_filter_v" });
}
