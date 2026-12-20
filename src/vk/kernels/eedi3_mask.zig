//! `mclip` bitmask preparation and heaviest-first row scheduling kernels for `EEDI3` / `EEDI3H`.
//!
//! Kept in its own tiny SPIR-V module (`528 B` LDS) so `eedi3_aux.zig` stays under AMD's 32 KiB
//! per-module shared-memory limit and `eedi3_interp_*.zig` modules add zero shared memory.

const std = @import("std");
const spirv = std.spirv;
const gpu = @import("gpu");
const bda = gpu.bda;
const intr = gpu.intr;
const io = gpu.io;
const sh = @import("shared").eedi3;

pub const panic = std.debug.no_panic;

const pc = @extern(*addrspace(.push_constant) const sh.AuxPush, .{
    .name = "pc",
});

extern var smem_raw: [68]u32 addrspace(.shared);
extern var smem_red: [64]u32 addrspace(.shared);

/// Exact Gray8 full-range truthiness matching CPU `vszip`'s `SetFrameProps(_Range=FULL) + resize.Point(GRAY8)`.
inline fn isMaskSampleOn(comptime fmt: io.SampleFormat, base: u64, off: u32) bool {
    return switch (fmt) {
        .u8 => (bda.Ptr(u8){ .addr = base }).load(off) != 0,
        .u16 => (bda.Ptr(u16){ .addr = base }).load(off) >= 129,
        .f16 => intr.unpackHalf((bda.Ptr(u16){ .addr = base }).load(off)) > (0.5 / 255.0),
        .f32 => (bda.Ptr(f32){ .addr = base }).load(off) > (0.5 / 255.0),
    };
}

/// Packs 32 mask bits for one plane row into a `u32`.
/// For subsampled chroma planes (`sw > 0` or `sh_s > 0`), each chroma pixel ORs its spatially aligned
/// `2^sw x 2^sh` block in the full-resolution Gray mask (matching CPU `vszip`).
inline fn packMaskWord(
    comptime fmt: io.SampleFormat,
    mclip_addr: u64,
    mstride: u32,
    mw: u32,
    mh: u32,
    w: u32,
    nwords: u32,
    mrow: u32,
    sw: u32,
    sh_s: u32,
    wi: u32,
) u32 {
    var word: u32 = 0;
    if (wi < nwords) {
        const x_base: u32 = wi << 5;
        const n_bits: u32 = @min(32, w - x_base);
        if (sw == 0 and sh_s == 0) {
            const row_off: u32 = mrow * mstride;
            var b: u32 = 0;
            while (b < n_bits) : (b += 1) {
                if (isMaskSampleOn(fmt, mclip_addr, row_off + x_base + b)) {
                    word |= @as(u32, 1) << @as(u5, @truncate(b));
                }
            }
        } else {
            const sw_u: u5 = @truncate(sw);
            const sh_u: u5 = @truncate(sh_s);
            const y0: u32 = mrow << sh_u;
            const ny: u32 = @as(u32, 1) << sh_u;
            const nx: u32 = @as(u32, 1) << sw_u;
            var b: u32 = 0;
            while (b < n_bits) : (b += 1) {
                const x0: u32 = (x_base + b) << sw_u;
                var on: bool = false;
                var dy: u32 = 0;
                while (dy < ny) : (dy += 1) {
                    const my: u32 = @min(y0 + dy, mh - 1);
                    const row_off: u32 = my * mstride;
                    var dx: u32 = 0;
                    while (dx < nx) : (dx += 1) {
                        const mx: u32 = @min(x0 + dx, mw - 1);
                        if (isMaskSampleOn(fmt, mclip_addr, row_off + mx)) on = true;
                    }
                }
                if (on) word |= @as(u32, 1) << @as(u5, @truncate(b));
            }
        }
    }
    return word;
}

inline fn prepBmaskImpl(comptime fmt: io.SampleFormat) void {
    const off: u32 = spirv.workgroup_id[1];
    const tid: u32 = spirv.local_invocation_id[0];

    const w: u32 = pc.p0;
    const mstride: u32 = pc.p1;
    const mw: u32 = pc.p2;
    const mh: u32 = pc.p3;
    const mdis: u32 = pc.p4;
    const flags: u32 = pc.p5;
    const dh: bool = (flags & 1) != 0;
    const field: u32 = (flags >> 1) & 1;
    const sw: u32 = (flags >> 2) & 3;
    const sh_s: u32 = (flags >> 4) & 3;

    const mrow: u32 = if (dh) off else (field + 2 * off);
    const nwords: u32 = (w + 31) >> 5;
    const bmask_out = (bda.Ptr(u32){ .addr = pc.addr0 }).offsetBytes(off * nwords * 4);
    const rem_bits: u32 = w & 31;
    const tail_mask: u32 = if (rem_bits == 0) 0xFFFF_FFFF else (@as(u32, 1) << @as(u5, @truncate(rem_bits))) - 1;

    var total_active: u32 = 0;
    var prev0: u32 = 0;
    var prev1: u32 = 0;
    var wbase: u32 = 0;
    while (wbase < nwords) : (wbase += 64) {
        const wi: u32 = wbase + tid;
        smem_raw[tid + 2] = packMaskWord(fmt, pc.addr2, mstride, mw, mh, w, nwords, mrow, sw, sh_s, wi);
        if (tid == 0) {
            smem_raw[0] = prev0;
            smem_raw[1] = prev1;
        }
        if (tid < 2) {
            smem_raw[66 + tid] = packMaskWord(fmt, pc.addr2, mstride, mw, mh, w, nwords, mrow, sw, sh_s, wbase + 64 + tid);
        }
        intr.workgroupBarrier();

        if (tid == 0) {
            prev0 = smem_raw[64];
            prev1 = smem_raw[65];
        }
        if (wi < nwords) {
            var d = sh.dilateWord(
                smem_raw[tid],
                smem_raw[tid + 1],
                smem_raw[tid + 2],
                smem_raw[tid + 3],
                smem_raw[tid + 4],
                mdis,
            );
            if (wi == nwords - 1) d &= tail_mask;
            bmask_out.store(wi, d);
            total_active += intr.popCount(d);
        }
        intr.workgroupBarrier();
    }

    smem_red[tid] = total_active;
    intr.workgroupBarrier();
    inline for (.{ 32, 16, 8, 4, 2, 1 }) |step| {
        if (tid < step) smem_red[tid] += smem_red[tid + step];
        intr.workgroupBarrier();
    }
    if (tid == 0) {
        (bda.Ptr(u32){ .addr = pc.addr1 }).store(off, smem_red[0]);
    }
}

pub export fn prep_bmask_u8() callconv(.{ .spirv_kernel = .{ .x = 64, .y = 1, .z = 1 } }) void {
    prepBmaskImpl(.u8);
}

pub export fn prep_bmask_u16() callconv(.{ .spirv_kernel = .{ .x = 64, .y = 1, .z = 1 } }) void {
    prepBmaskImpl(.u16);
}

pub export fn prep_bmask_f16() callconv(.{ .spirv_kernel = .{ .x = 64, .y = 1, .z = 1 } }) void {
    prepBmaskImpl(.f16);
}

pub export fn prep_bmask_f32() callconv(.{ .spirv_kernel = .{ .x = 64, .y = 1, .z = 1 } }) void {
    prepBmaskImpl(.f32);
}

/// 32-bucket descending Longest-Processing-Time (LPT) row scheduler.
/// Outputs `row_order[i] = off | (is_empty << 31) | (is_full << 30)` so heavy rows launch first,
/// empty rows (`cnt == 0`) take the parallel cubic early-out, and fully-active rows (`cnt == w`)
/// skip per-tile/per-pixel bitmask loads in `interp`.
pub export fn sort_rows() callconv(.{ .spirv_kernel = .{ .x = 64, .y = 1, .z = 1 } }) void {
    const tid: u32 = spirv.local_invocation_id[0];
    const n_interp: u32 = pc.p0;
    const w: u32 = pc.p1;
    const row_order = bda.Ptr(u32){ .addr = pc.addr0 };
    const row_active = bda.Ptr(u32){ .addr = pc.addr1 };

    if (tid < 32) smem_raw[tid] = 0;
    intr.workgroupBarrier();

    var off: u32 = tid;
    while (off < n_interp) : (off += 64) {
        const cnt: u32 = row_active.load(off);
        const bucket: u32 = if (cnt == 0) 31 else 30 - @min((cnt * 30) / w, 30);
        _ = intr.atomicAddSharedU32(&smem_raw[bucket], 1);
    }
    intr.workgroupBarrier();

    if (tid == 0) {
        var acc: u32 = 0;
        var b: u32 = 0;
        while (b < 32) : (b += 1) {
            smem_red[b] = acc;
            acc += smem_raw[b];
        }
    }
    intr.workgroupBarrier();

    off = tid;
    while (off < n_interp) : (off += 64) {
        const cnt: u32 = row_active.load(off);
        const bucket: u32 = if (cnt == 0) 31 else 30 - @min((cnt * 30) / w, 30);
        const pos: u32 = intr.atomicAddSharedU32(&smem_red[bucket], 1);
        const hi_flag: u32 = if (cnt == 0) 0x8000_0000 else if (cnt == w) 0x4000_0000 else 0;
        const entry: u32 = off | hi_flag;
        row_order.store(pos, entry);
    }
}
