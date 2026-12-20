//! Shared host/device constants and push-constant layouts for `DFTTest` (Vulkan).

const std = @import("std");

pub const block_size: u32 = 16;
pub const warp_size: u32 = 32;
pub const tiles_per_warp: u32 = 2;
pub const transpose_stride: u32 = block_size + 1; // 17 (bank-conflict-free for 16x16 complex & 8x16 vec2 real transpose)
pub const r0_tile_v2: u32 = 16 * 9; // 144 vec2<f32> = 1,152 bytes (fits 8x17=136 real + 16x9=144 complex)
pub const rn_tile_v2: u32 = 16 * transpose_stride; // 272 vec2<f32> = 2,176 bytes (stride 17 => constant immediate offsets in SASS)

pub const RadiusCfg = struct {
    warps_per_block: u32,
    wg_size: u32,
    tiles_per_wg: u32,
    tile_smem_v2: u32,
    smem_v2: u32,
};

pub fn radiusConfig(comptime radius: comptime_int) RadiusCfg {
    const wpb: u32 = switch (radius) {
        0 => 2, //  64 thr, 4 tiles/WG,  4,608 B smem
        1 => 1, //  32 thr, 2 tiles/WG,  4,352 B smem
        2 => 1, //  32 thr, 2 tiles/WG,  4,352 B smem
        3 => 1, //  32 thr, 2 tiles/WG,  4,352 B smem
        else => @compileError("unsupported DFTTest temporal radius"),
    };
    const tpw: u32 = wpb * tiles_per_warp;
    const tile_v2: u32 = if (radius == 0) r0_tile_v2 else rn_tile_v2;
    return .{
        .warps_per_block = wpb,
        .wg_size = wpb * warp_size,
        .tiles_per_wg = tpw,
        .tile_smem_v2 = tile_v2,
        .smem_v2 = tpw * tile_v2,
    };
}

pub fn radiusConfigRuntime(radius: u32) RadiusCfg {
    return switch (radius) {
        inline 0...3 => |r| radiusConfig(r),
        else => unreachable,
    };
}

pub fn tilesPerWg(radius: u32) u32 {
    return radiusConfigRuntime(radius).tiles_per_wg;
}

pub fn smemBytes(radius: u32) u32 {
    return radiusConfigRuntime(radius).smem_v2 * @sizeOf(@Vector(2, f32));
}

pub const src_fmt_u8: u32 = 0;
pub const src_fmt_u16: u32 = 1;
pub const src_fmt_f32: u32 = 2;

/// Push constants for `dfttest` `fused_r{0,1,2,3}` (128 bytes — Vulkan minimum guarantee).
/// Uses scalar fields instead of arrays to avoid Zig 0.17 SPIR-V `OpInBoundsAccessChain`
/// miscompilation on comptime-indexed `addrspace(.push_constant)` arrays.
pub const FusedPush = extern struct {
    dst_addr: u64,
    tables_addr: u64,
    src0: u64 = 0,
    src1: u64 = 0,
    src2: u64 = 0,
    src3: u64 = 0,
    src4: u64 = 0,
    src5: u64 = 0,
    src6: u64 = 0,
    stride0: u32 = 0,
    stride1: u32 = 0,
    stride2: u32 = 0,
    stride3: u32 = 0,
    stride4: u32 = 0,
    stride5: u32 = 0,
    stride6: u32 = 0,
    width: u32,
    height: u32,
    hn: u32,
    vn: u32,
    offset_x: u32,
    offset_y: u32,
    acc_stride: u32 = 0,

    pub inline fn getSrc(self: anytype, comptime idx: comptime_int) u64 {
        return switch (idx) {
            0 => self.src0,
            1 => self.src1,
            2 => self.src2,
            3 => self.src3,
            4 => self.src4,
            5 => self.src5,
            6 => self.src6,
            else => @compileError("invalid slice index"),
        };
    }

    pub inline fn getStride(self: anytype, comptime idx: comptime_int) u32 {
        return switch (idx) {
            0 => self.stride0,
            1 => self.stride1,
            2 => self.stride2,
            3 => self.stride3,
            4 => self.stride4,
            5 => self.stride5,
            6 => self.stride6,
            else => @compileError("invalid slice index"),
        };
    }
};

/// Push constants for `dfttest` `finalize_{u8,u16,f32}` (40 bytes).
pub const FinalizePush = extern struct {
    dst_addr: u64,
    acc_addr: u64,
    width: u32,
    height: u32,
    dst_stride: u32,
    acc_stride: u32,
    out_scale: f32,
    peak_f: f32,
};

comptime {
    if (@sizeOf(FusedPush) != 128) @compileError("FusedPush must be 128 bytes");
    if (@sizeOf(FinalizePush) != 40) @compileError("FinalizePush must be 40 bytes");
}
