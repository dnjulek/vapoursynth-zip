//! NNEDI3 `pad` and shared-memory tiled `prescreen` SPIR-V compute kernels.
//! Vulkan implementation with 2D shared-tile pixel reuse, `vec4` weights,
//! and `vkCmdDispatchIndirect` workgroup count generation.

const std = @import("std");
const spirv = std.spirv;
const gpu = @import("gpu");
const bda = gpu.bda;
const intr = gpu.intr;
const sh = @import("shared").nnedi3;

pub const panic = std.debug.no_panic;

const pc = @extern(*addrspace(.push_constant) const sh.PushPadPs, .{ .name = "pc" });

// Shared tile for pscrn >= 2: 7 rows × 36 vec4s (144 floats/row, covers 140 cols) = 4,032 B.
extern var smem_ps4: [7 * 36]@Vector(4, f32) addrspace(.shared);
// Shared tile for pscrn == 1: 7 rows × 44 floats (covers 43 cols) = 1,232 B.
extern var smem_ps1: [7 * 44]f32 addrspace(.shared);

inline fn loadPix(comptime fmt: sh.SampleFormat, base: u64, idx: u32) f32 {
    return switch (fmt) {
        .u8 => @floatFromInt((bda.Ptr(u8){ .addr = base }).load(idx)),
        .u16 => @floatFromInt((bda.Ptr(u16){ .addr = base }).load(idx)),
        .f16 => intr.unpackHalf((bda.Ptr(u16){ .addr = base }).load(idx)),
        .f32 => (bda.Ptr(f32){ .addr = base }).load(idx),
    };
}

inline fn storePix(comptime fmt: sh.SampleFormat, base: u64, idx: u32, val: f32, peak_f: f32) void {
    switch (fmt) {
        .u8 => {
            const q: u32 = @intFromFloat(intr.roundEven(@min(@max(val, 0.0), peak_f)));
            (bda.Ptr(u8){ .addr = base }).store(idx, @truncate(q));
        },
        .u16 => {
            const q: u32 = @intFromFloat(intr.roundEven(@min(@max(val, 0.0), peak_f)));
            (bda.Ptr(u16){ .addr = base }).store(idx, @truncate(q));
        },
        .f16 => (bda.Ptr(u16){ .addr = base }).store(idx, intr.f32ToF16Rte(val)),
        .f32 => (bda.Ptr(f32){ .addr = base }).store(idx, val),
    }
}

inline fn loadRaw(comptime fmt: sh.SampleFormat, src: u64, sidx: u32) u32 {
    return switch (fmt) {
        .u8 => (bda.Ptr(u8){ .addr = src }).load(sidx),
        .u16, .f16 => (bda.Ptr(u16){ .addr = src }).load(sidx),
        .f32 => (bda.Ptr(u32){ .addr = src }).load(sidx),
    };
}

inline fn storeRaw(comptime fmt: sh.SampleFormat, dst: u64, didx: u32, raw: u32) void {
    switch (fmt) {
        .u8 => (bda.Ptr(u8){ .addr = dst }).store(didx, @truncate(raw)),
        .u16, .f16 => (bda.Ptr(u16){ .addr = dst }).store(didx, @truncate(raw)),
        .f32 => (bda.Ptr(u32){ .addr = dst }).store(didx, raw),
    }
}

inline fn elliottPre(x: f32) f32 {
    return x / (1.0 + @abs(x));
}

inline fn cubic4(v0: f32, v1: f32, v2: f32, v3: f32) f32 {
    var acc: f32 = 0.0;
    acc += (-3.0 / 32.0) * v0;
    acc += (19.0 / 32.0) * v1;
    acc += (19.0 / 32.0) * v2;
    acc += (-3.0 / 32.0) * v3;
    return acc;
}

fn PadKernel(comptime fmt: sh.SampleFormat) type {
    return struct {
        fn entry() callconv(.{ .spirv_kernel = .{ .x = sh.pad_blk_x, .y = sh.pad_blk_y, .z = 1 } }) void {
            const x_u = spirv.global_invocation_id[0];
            const i_u = spirv.global_invocation_id[1];
            const pad_w: u32 = @bitCast(pc.width + sh.margin_h * 2);
            const pad_h: u32 = @bitCast(pc.rows + sh.margin_v * 2);
            if (x_u >= pad_w or i_u >= pad_h) return;

            const xi: i32 = @bitCast(x_u);
            const ii: i32 = @bitCast(i_u);
            const f_raw = ii - (sh.margin_v - pc.fp);
            const c_raw = xi - sh.margin_h;
            const f: u32 = @bitCast(@min(@max(f_raw, 0), pc.rows - 1));
            const c: u32 = @bitCast(@min(@max(c_raw, 0), pc.width - 1));

            const fstride: u32 = @bitCast(pc.stride_a);
            const pstride: u32 = @bitCast(pc.stride_b);
            const src_idx = f * fstride + c;
            const pad_idx = i_u * pstride + x_u;
            const raw = loadRaw(fmt, pc.field_or_dst, src_idx);
            storeRaw(fmt, pc.pad_buf, pad_idx, raw);

            if (pc.kept_or_psw != 0 and f_raw >= 0 and f_raw < pc.rows and c_raw >= 0 and c_raw < pc.width) {
                const kstride: u32 = @bitCast(pc.stride_c);
                const fu: u32 = @bitCast(f_raw);
                const cu: u32 = @bitCast(c_raw);
                storeRaw(fmt, pc.kept_or_psw, fu * kstride + cu, raw);
            }
        }
    };
}

fn PrescreenKernel(comptime fmt: sh.SampleFormat) type {
    return struct {
        fn entry() callconv(.{ .spirv_kernel = .{ .x = sh.ps_blk_x, .y = sh.ps_blk_y, .z = 1 } }) void {
            const pscrn = spirv.specConst(u32, 2, sh.SpecId.pscrn);
            const lx = spirv.local_invocation_id[0]; // 0..31 (subgroup lane)
            const ly = spirv.local_invocation_id[1]; // 0..3 (row within tile)

            const width_u: u32 = @bitCast(pc.width);
            const rows_u: u32 = @bitCast(pc.rows);
            const pad_stride: u32 = @bitCast(pc.stride_a);
            const dst_stride: u32 = @bitCast(pc.stride_b);
            const pad_w: u32 = width_u + @as(u32, @intCast(sh.margin_h * 2));
            const pad_h: u32 = rows_u + @as(u32, @intCast(sh.margin_v * 2));
            const psw4 = bda.Ptr(@Vector(4, f32)){ .addr = pc.kept_or_psw };

            const tile_r0: u32 = spirv.workgroup_id[1] * sh.ps_blk_y;
            const r: u32 = tile_r0 + ly;
            const pad_r0: u32 = tile_r0 + 1;

            var cnt: u32 = 0;
            var pix_idx: [4]u32 = .{ 0, 0, 0, 0 };

            if (pscrn == 1) {
                const tile_x0: u32 = spirv.workgroup_id[0] * sh.ps_blk_x;
                const xbase: u32 = tile_x0 + lx;
                const pad_c0: u32 = tile_x0 + @as(u32, @intCast(sh.margin_h - 5));

                // Cooperatively load 7 × 43 pixel tile into smem_ps1 (2.4 coalesced loads/thread).
                inline for (0..2) |rp| {
                    const dy: u32 = ly + @as(u32, rp) * sh.ps_blk_y;
                    if (dy < 7) {
                        const pr: u32 = @min(pad_r0 + dy, pad_h - 1);
                        const row_base: u32 = pr * pad_stride;
                        const c0: u32 = @min(pad_c0 + lx, pad_w - 1);
                        smem_ps1[dy * 44 + lx] = loadPix(fmt, pc.pad_buf, row_base + c0);
                        if (lx < 11) {
                            const c1: u32 = @min(pad_c0 + lx + 32, pad_w - 1);
                            smem_ps1[dy * 44 + lx + 32] = loadPix(fmt, pc.pad_buf, row_base + c1);
                        }
                    }
                }
                intr.workgroupBarrier();

                if (r < rows_u and xbase < width_u) {
                    var st_acc: @Vector(4, f32) = @splat(0.0);
                    inline for (0..4) |dr| {
                        const srow: u32 = (ly + @as(u32, dr)) * 44 + lx;
                        inline for (0..12) |dc| {
                            const v: @Vector(4, f32) = @splat(smem_ps1[srow + @as(u32, dc)]);
                            const w4 = psw4.load(@as(u32, dr * 12 + dc));
                            st_acc += w4 * v;
                        }
                    }
                    const b0 = psw4.load(48);
                    var st: [8]f32 = undefined;
                    st[0] = st_acc[0] + b0[0];
                    st[1] = elliottPre(st_acc[1] + b0[1]);
                    st[2] = elliottPre(st_acc[2] + b0[2]);
                    st[3] = elliottPre(st_acc[3] + b0[3]);

                    const b1 = psw4.load(53);
                    inline for (0..4) |n| {
                        const w4 = psw4.load(49 + @as(u32, n));
                        var acc: f32 = 0.0;
                        acc += w4[0] * st[0];
                        acc += w4[1] * st[1];
                        acc += w4[2] * st[2];
                        acc += w4[3] * st[3];
                        st[4 + n] = elliottPre(acc + b1[n]);
                    }

                    const b2 = psw4.load(62);
                    var l2: [4]f32 = undefined;
                    inline for (0..4) |n| {
                        const wa = psw4.load(54 + @as(u32, n) * 2);
                        const wb = psw4.load(55 + @as(u32, n) * 2);
                        var acc: f32 = 0.0;
                        acc += wa[0] * st[0];
                        acc += wa[1] * st[1];
                        acc += wa[2] * st[2];
                        acc += wa[3] * st[3];
                        acc += wb[0] * st[4];
                        acc += wb[1] * st[5];
                        acc += wb[2] * st[6];
                        acc += wb[3] * st[7];
                        l2[n] = acc + b2[n];
                    }

                    if (@max(l2[2], l2[3]) > @max(l2[0], l2[1])) {
                        pix_idx[0] = (r << 16) | xbase;
                        cnt = 1;
                    } else {
                        const cx: u32 = lx + 5;
                        const cval = cubic4(
                            smem_ps1[(ly + 0) * 44 + cx],
                            smem_ps1[(ly + 1) * 44 + cx],
                            smem_ps1[(ly + 2) * 44 + cx],
                            smem_ps1[(ly + 3) * 44 + cx],
                        );
                        storePix(fmt, pc.field_or_dst, r * dst_stride + xbase, cval, pc.peak_f);
                    }
                }
            } else {
                const tile_x0: u32 = spirv.workgroup_id[0] * (sh.ps_blk_x * 4);
                const xbase: u32 = tile_x0 + lx * 4;
                const pad_c0: u32 = tile_x0 + @as(u32, @intCast(sh.margin_h - 6));

                // Cooperatively load 7 × 140 pixel tile into smem_ps4 (bank-conflict-free LDS.128).
                inline for (0..2) |rp| {
                    const dy: u32 = ly + @as(u32, rp) * sh.ps_blk_y;
                    if (dy < 7) {
                        const pr: u32 = @min(pad_r0 + dy, pad_h - 1);
                        const row_base: u32 = pr * pad_stride;
                        const bc0: u32 = pad_c0 + lx * 4;
                        smem_ps4[dy * 36 + lx] = .{
                            loadPix(fmt, pc.pad_buf, row_base + @min(bc0 + 0, pad_w - 1)),
                            loadPix(fmt, pc.pad_buf, row_base + @min(bc0 + 1, pad_w - 1)),
                            loadPix(fmt, pc.pad_buf, row_base + @min(bc0 + 2, pad_w - 1)),
                            loadPix(fmt, pc.pad_buf, row_base + @min(bc0 + 3, pad_w - 1)),
                        };
                        if (lx < 3) {
                            const bc1: u32 = pad_c0 + (lx + 32) * 4;
                            smem_ps4[dy * 36 + lx + 32] = .{
                                loadPix(fmt, pc.pad_buf, row_base + @min(bc1 + 0, pad_w - 1)),
                                loadPix(fmt, pc.pad_buf, row_base + @min(bc1 + 1, pad_w - 1)),
                                loadPix(fmt, pc.pad_buf, row_base + @min(bc1 + 2, pad_w - 1)),
                                loadPix(fmt, pc.pad_buf, row_base + @min(bc1 + 3, pad_w - 1)),
                            };
                        }
                    }
                }
                intr.workgroupBarrier();

                if (r < rows_u and xbase < width_u) {
                    var st_acc: @Vector(4, f32) = @splat(0.0);
                    inline for (0..4) |dr| {
                        const srow: u32 = (ly + @as(u32, dr)) * 36 + lx;
                        inline for (0..4) |dc4| {
                            const v4 = smem_ps4[srow + @as(u32, dc4)];
                            inline for (0..4) |sub| {
                                const v: @Vector(4, f32) = @splat(v4[sub]);
                                const w4 = psw4.load(@as(u32, dr * 16 + dc4 * 4 + sub));
                                st_acc += w4 * v;
                            }
                        }
                    }
                    const b0 = psw4.load(64);
                    const st0 = elliottPre(st_acc[0] + b0[0]);
                    const st1 = elliottPre(st_acc[1] + b0[1]);
                    const st2 = elliottPre(st_acc[2] + b0[2]);
                    const st3 = elliottPre(st_acc[3] + b0[3]);

                    const b1 = psw4.load(69);
                    var need_mask: u32 = 0;
                    inline for (0..4) |n| {
                        const w4 = psw4.load(65 + @as(u32, n));
                        var acc: f32 = 0.0;
                        acc += w4[0] * st0;
                        acc += w4[1] * st1;
                        acc += w4[2] * st2;
                        acc += w4[3] * st3;
                        if (!(acc + b1[n] > 0.0)) {
                            need_mask |= @as(u32, 1) << @intCast(n);
                        }
                    }

                    // Cubic fallback reads straight from smem_ps4 (dx = lx*4 + 6 + n).
                    inline for (0..4) |n| {
                        const x = xbase + @as(u32, n);
                        if (x < width_u) {
                            if ((need_mask & (@as(u32, 1) << @intCast(n))) != 0) {
                                pix_idx[cnt] = (r << 16) | x;
                                cnt += 1;
                            } else {
                                const col_v4: u32 = if (n < 2) lx + 1 else lx + 2;
                                const lane_v4: comptime_int = if (n < 2) n + 2 else n - 2;
                                const cval = cubic4(
                                    smem_ps4[(ly + 0) * 36 + col_v4][lane_v4],
                                    smem_ps4[(ly + 1) * 36 + col_v4][lane_v4],
                                    smem_ps4[(ly + 2) * 36 + col_v4][lane_v4],
                                    smem_ps4[(ly + 3) * 36 + col_v4][lane_v4],
                                );
                                storePix(fmt, pc.field_or_dst, r * dst_stride + x, cval, pc.peak_f);
                            }
                        }
                    }
                }
            }

            const total = intr.subgroupAddU32(cnt);
            const excl = intr.subgroupExclusiveAddU32(cnt);
            var base: u32 = 0;
            if (lx == 0 and total > 0) {
                base = intr.atomicAddDeviceU32(pc.pred_count, total);
                const new_cnt = base + total;
                const wgs = (new_cnt / pc.wg_px) + @intFromBool((new_cnt % pc.wg_px) != 0);
                _ = intr.atomicMaxDeviceU32(pc.pred_count - 12, wgs);
            }
            base = intr.subgroupBroadcastFirstU32(base);
            const off = base + excl;
            const list_ptr = bda.Ptr(u32){ .addr = pc.list_buf };
            var ci: u32 = 0;
            while (ci < cnt) : (ci += 1) {
                list_ptr.store(off + ci, pix_idx[ci]);
            }
        }
    };
}

comptime {
    for (std.meta.tags(sh.SampleFormat)) |fmt| {
        @export(&PadKernel(fmt).entry, .{ .name = sh.padPsEntry(.pad, fmt) });
        @export(&PrescreenKernel(fmt).entry, .{ .name = sh.padPsEntry(.prescreen, fmt) });
    }
}
