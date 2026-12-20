//! 2-stage Prep+Downscale SPIR-V kernel for `vszip.SSIMULACRA2`.
//!
//! Exports 20 entry points (`5 InputKind x 4 SampleFormat`) with 0 bytes of shared memory.
//! Each thread in a `32x8` workgroup processes a `2x2` pixel quad (`64x16` input tile):
//! - Decodes native RGB or YUV (4:4:4/4:2:2/4:4:0/4:2:0) -> linear RGB in registers.
//! - Emits 2x2 box-downscaled Scale-1 linear RGB directly from registers (0 barriers/smem).
//! - Emits Scale-0 XYB (Y-only when `y_only` is set, else all 3 XYB planes).

const std = @import("std");
const spirv = std.spirv;
const gpu = @import("gpu");
const bda = gpu.bda;
const sh = @import("shared").ssimulacra2;
const cmn = @import("ssimulacra2_common.zig");

pub const panic = std.debug.no_panic;

const pc = @extern(*addrspace(.push_constant) const sh.PrepPush, .{
    .name = "pc",
});

fn PrepKernel(comptime kind: sh.InputKind, comptime fmt: sh.SampleFormat) type {
    return struct {
        inline fn loadQuadCorner(x: u32, y: u32, is_srgb: bool) [3]f32 {
            return cmn.loadLinearRgb(
                kind,
                fmt,
                pc.src0,
                pc.src1,
                pc.src2,
                x,
                y,
                pc.w,
                pc.h,
                pc.stride0,
                pc.stride1,
                pc.y_mul,
                pc.y_add,
                pc.c_mul,
                pc.c_add,
                pc.cr_r,
                pc.cb_g,
                pc.cr_g,
                pc.cb_b,
                pc.hshift,
                pc.vshift,
                is_srgb,
            );
        }

        inline fn writePix(
            dst_base: u64,
            plane_elems: u32,
            idx: u32,
            rgb: [3]f32,
            y_only: bool,
        ) void {
            const p0 = bda.Ptr(f32){ .addr = dst_base };
            if (y_only) {
                p0.store(idx, cmn.linRgbToXybY(rgb[0], rgb[1], rgb[2]));
            } else {
                const xyb = cmn.linRgbToXyb3(rgb[0], rgb[1], rgb[2]);
                p0.store(idx, xyb[0]);
                p0.store(plane_elems + idx, xyb[1]);
                p0.store(2 * plane_elems + idx, xyb[2]);
            }
        }

        pub fn entry() callconv(.{ .spirv_kernel = .{ .x = sh.prep_blk_x, .y = sh.prep_blk_y, .z = 1 } }) void {
            @setEvalBranchQuota(50_000);
            const qx = spirv.workgroup_id[0] * sh.prep_blk_x + spirv.local_invocation_id[0];
            const qy = spirv.workgroup_id[1] * sh.prep_blk_y + spirv.local_invocation_id[1];
            const out_w = (pc.w + 1) >> 1;
            const out_h = (pc.h + 1) >> 1;
            if (qx >= out_w or qy >= out_h) return;

            const is_srgb = (pc.flags & sh.PrepFlags.is_srgb) != 0;
            const y_only = (pc.flags & sh.PrepFlags.y_only) != 0;
            const emit_ds = (pc.flags & sh.PrepFlags.emit_ds) != 0;

            const x0 = qx * 2;
            const y0 = qy * 2;
            const has_x1 = (x0 + 1) < pc.w;
            const has_y1 = (y0 + 1) < pc.h;
            const x1 = if (has_x1) x0 + 1 else x0;
            const y1 = if (has_y1) y0 + 1 else y0;

            const c00 = loadQuadCorner(x0, y0, is_srgb);
            const c10 = if (has_x1) loadQuadCorner(x1, y0, is_srgb) else c00;
            const c01 = if (has_y1) loadQuadCorner(x0, y1, is_srgb) else c00;
            const c11 = if (has_x1 and has_y1)
                loadQuadCorner(x1, y1, is_srgb)
            else if (has_y1)
                c01
            else
                c10;

            if (emit_ds) {
                const ds_idx = qy * pc.ds_stride + qx;
                const ds_ptr = bda.Ptr(f32){ .addr = pc.dst_ds0 };
                inline for (0..3) |c| {
                    const avg = (((c00[c] + c10[c]) + c01[c]) + c11[c]) * 0.25;
                    ds_ptr.store(@as(u32, c) * pc.ds_plane_elems + ds_idx, avg);
                }
            }

            if (pc.dst_xyb0 != 0) {
                const row0 = y0 * pc.xyb_stride;
                const row1 = y1 * pc.xyb_stride;
                writePix(pc.dst_xyb0, pc.xyb_plane_elems, row0 + x0, c00, y_only);
                if (has_x1) writePix(pc.dst_xyb0, pc.xyb_plane_elems, row0 + x1, c10, y_only);
                if (has_y1) writePix(pc.dst_xyb0, pc.xyb_plane_elems, row1 + x0, c01, y_only);
                if (has_x1 and has_y1) writePix(pc.dst_xyb0, pc.xyb_plane_elems, row1 + x1, c11, y_only);
            }
        }
    };
}

comptime {
    for (std.meta.tags(sh.InputKind)) |kind| {
        for (std.meta.tags(sh.SampleFormat)) |fmt| {
            @export(&PrepKernel(kind, fmt).entry, .{ .name = sh.prepEntryName(kind, fmt) });
        }
    }
}
