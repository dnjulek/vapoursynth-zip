//! Vectorized fixed-point accumulator finalization SPIR-V compute kernel for `DFTTest` (Vulkan).
//!
//! Replaces the 210–414 MB `spatial` + `col2im` pass with a `12.4–24.9 MB` `i32` fixed-point
//! accumulator read (`LDG.128`) and packed 4-sample store (`STG.32/64/128`), `32x8` (`128x8` tile, 0 smem).
//! Exports `finalize_u8`, `finalize_u16`, `finalize_f32`.

const std = @import("std");
const spirv = std.spirv;
const gpu = @import("gpu");
const bda = gpu.bda;
const sh = @import("shared").dfttest;

pub const panic = std.debug.no_panic;

const pc = @extern(*addrspace(.push_constant) const sh.FinalizePush, .{
    .name = "pc",
});

inline fn quantInt(sum_f: f32, peak_f: f32) u32 {
    return @intFromFloat(@max(0.0, @min(sum_f + 0.5, peak_f)));
}

inline fn finalizeImpl(comptime fmt: u32) void {
    const qx: u32 = spirv.global_invocation_id[0];
    const oy: u32 = spirv.global_invocation_id[1];
    const x0: u32 = qx << 2;
    if (x0 >= pc.width or oy >= pc.height) return;

    const acc_v = (bda.Ptr(@Vector(4, i32)){ .addr = pc.acc_addr }).load(oy * (pc.acc_stride >> 2) + qx);
    const scale = pc.out_scale;
    const f0: f32 = @as(f32, @floatFromInt(acc_v[0])) * scale;
    const f1: f32 = @as(f32, @floatFromInt(acc_v[1])) * scale;
    const f2: f32 = @as(f32, @floatFromInt(acc_v[2])) * scale;
    const f3: f32 = @as(f32, @floatFromInt(acc_v[3])) * scale;

    if (x0 + 4 <= pc.width and (pc.dst_stride & 3) == 0) {
        const qidx: u32 = oy * (pc.dst_stride >> 2) + qx;
        if (fmt == sh.src_fmt_u8) {
            const b0: u32 = quantInt(f0, pc.peak_f);
            const b1: u32 = quantInt(f1, pc.peak_f);
            const b2: u32 = quantInt(f2, pc.peak_f);
            const b3: u32 = quantInt(f3, pc.peak_f);
            (bda.Ptr(u32){ .addr = pc.dst_addr }).store(qidx, b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
        } else if (fmt == sh.src_fmt_u16) {
            const b0: u64 = quantInt(f0, pc.peak_f);
            const b1: u64 = quantInt(f1, pc.peak_f);
            const b2: u64 = quantInt(f2, pc.peak_f);
            const b3: u64 = quantInt(f3, pc.peak_f);
            (bda.Ptr(u64){ .addr = pc.dst_addr }).store(qidx, b0 | (b1 << 16) | (b2 << 32) | (b3 << 48));
        } else {
            (bda.Ptr(@Vector(4, f32)){ .addr = pc.dst_addr }).store(qidx, .{ f0, f1, f2, f3 });
        }
        return;
    }

    const base_idx: u32 = oy * pc.dst_stride + x0;
    const vals = [4]f32{ f0, f1, f2, f3 };
    inline for (0..4) |k| {
        const ox: u32 = x0 + @as(u32, k);
        if (ox < pc.width) {
            if (fmt == sh.src_fmt_u8) {
                (bda.Ptr(u8){ .addr = pc.dst_addr }).store(base_idx + @as(u32, k), @truncate(quantInt(vals[k], pc.peak_f)));
            } else if (fmt == sh.src_fmt_u16) {
                (bda.Ptr(u16){ .addr = pc.dst_addr }).store(base_idx + @as(u32, k), @truncate(quantInt(vals[k], pc.peak_f)));
            } else {
                (bda.Ptr(f32){ .addr = pc.dst_addr }).store(base_idx + @as(u32, k), vals[k]);
            }
        }
    }
}

const cc: std.lang.CallingConvention = .{ .spirv_kernel = .{ .x = 32, .y = 8, .z = 1 } };

pub export fn finalize_u8() callconv(cc) void {
    finalizeImpl(sh.src_fmt_u8);
}

pub export fn finalize_u16() callconv(cc) void {
    finalizeImpl(sh.src_fmt_u16);
}

pub export fn finalize_f32() callconv(cc) void {
    finalizeImpl(sh.src_fmt_f32);
}
