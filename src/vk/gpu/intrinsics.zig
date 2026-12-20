//! SPIR-V intrinsics & IEEE-754 helpers for Zig 0.17 `stage2_spirv` compute kernels.
//!
//! All inline SPIR-V `asm` wrappers below were validated with `spirv-val --target-env vulkan1.4`.
//! Note: Zig 0.17 SPIR-V inline asm requires numeric opcodes for `OpExtInst "GLSL.std.450"`.

const std = @import("std");
const builtin = @import("builtin");

pub const is_spirv = builtin.target.cpu.arch == .spirv32 or builtin.target.cpu.arch == .spirv64;

/// GLSL.std.450 RoundEven (opcode 2): IEEE round-to-nearest-even, matching OpenCL `*_rte` / CUDA `rint`.
pub inline fn roundEven(x: f32) f32 {
    if (comptime is_spirv) {
        return asm (
            \\%ext = OpExtInstImport "GLSL.std.450"
            \\%ret = OpExtInst %f32t %ext 2 %x
            : [ret] "" (-> f32),
            : [f32t] "t" (f32),
              [x] "" (x),
        );
    } else {
        // Host reference: IEEE round-to-nearest-even.
        const r = @floor(x + 0.5);
        const diff = (x + 0.5) - r;
        if (diff == 0.0) {
            const half = r * 0.5;
            if (half != @floor(half)) return r - 1.0;
        }
        return r;
    }
}

/// Exact IEEE-754 packed f16x2 -> `@Vector(2, f32)` via GLSL.std.450 UnpackHalf2x16 (opcode 62).
/// Works on every Vulkan 1.4 device without requiring optional `shaderFloat16`.
pub inline fn unpackHalf2(bits: u32) @Vector(2, f32) {
    if (comptime is_spirv) {
        return asm (
            \\%ext = OpExtInstImport "GLSL.std.450"
            \\%ret = OpExtInst %v2f %ext 62 %bits
            : [ret] "" (-> @Vector(2, f32)),
            : [v2f] "t" (@Vector(2, f32)),
              [bits] "" (bits),
        );
    } else {
        const lo: f16 = @bitCast(@as(u16, @truncate(bits)));
        const hi: f16 = @bitCast(@as(u16, @truncate(bits >> 16)));
        return .{ @floatCast(lo), @floatCast(hi) };
    }
}

/// Exact IEEE-754 f16 -> f32 widening via GLSL.std.450 UnpackHalf2x16 (opcode 62).
/// Works on every Vulkan 1.4 device without requiring optional `shaderFloat16`.
pub inline fn unpackHalf(h: u16) f32 {
    return unpackHalf2(@as(u32, h))[0];
}

/// Pure-bitwise IEEE-754 f32 -> f16 round-to-nearest-even (RTE).
/// Matches OpenCL `vstore_half_rte` and CUDA `__float2half_rn` bit-for-bit across all 2^32 f32 inputs
/// (normals, subnormals, ties-to-even, overflow -> Inf, signed zero, quiet NaN) without depending on
/// `PackHalf2x16`'s implementation-defined rounding or optional `shaderFloat16`.
pub inline fn f32ToF16Rte(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    const sign: u32 = (bits >> 16) & 0x8000;
    const abs_bits: u32 = bits & 0x7FFF_FFFF;

    var out: u32 = undefined;
    if (abs_bits >= 0x4780_0000) {
        // NaN, Inf, or finite overflow (>= 65536.0 -> Inf).
        out = if (abs_bits > 0x7F80_0000)
            // Preserve quiet NaN bit + payload.
            sign | 0x7E00 | ((abs_bits >> 13) & 0x01FF)
        else
            sign | 0x7C00;
    } else if (abs_bits < 0x3880_0000) {
        // Subnormal half or underflow to signed zero (< 2^-25 rounds to 0 even with ties).
        if (abs_bits < 0x3300_0000) {
            out = sign;
        } else {
            const exp_bits: u32 = abs_bits >> 23;
            const mant: u32 = (abs_bits & 0x007F_FFFF) | 0x0080_0000;
            const shift: u5 = @truncate(126 - exp_bits); // 14..24
            const round_bit: u32 = @as(u32, 1) << (shift - 1);
            const sticky: u32 = @intFromBool((mant & (round_bit - 1)) != 0);
            const shifted: u32 = mant >> shift;
            const round_up: u32 = @intFromBool((mant & round_bit) != 0) & (sticky | (shifted & 1));
            out = sign | (shifted + round_up);
        }
    } else {
        // Normal half: bias difference 127 - 15 = 112 (0x3800_0000).
        // Note: rounding up 0x477F_F000 (65520.0) naturally carries into exponent 31 -> 0x7C00 (Inf),
        // matching IEEE-754 RTE overflow semantics.
        const biased: u32 = abs_bits - 0x3800_0000;
        const round_bias: u32 = 0x0FFF + ((biased >> 13) & 1);
        out = sign | ((biased + round_bias) >> 13);
    }
    return @truncate(out);
}

/// GLSL.std.450 Fma (opcode 50): pinned fused multiply-add `a * b + c` (RN).
pub inline fn fma(a: f32, b: f32, c: f32) f32 {
    if (comptime is_spirv) {
        return asm (
            \\%ext = OpExtInstImport "GLSL.std.450"
            \\%ret = OpExtInst %f32t %ext 50 %a %b %c
            : [ret] "" (-> f32),
            : [f32t] "t" (f32),
              [a] "" (a),
              [b] "" (b),
              [c] "" (c),
        );
    } else {
        return @mulAdd(f32, a, b, c);
    }
}

/// GLSL.std.450 Fma (opcode 50) on `@Vector(4, f32)` (clean SSA vector FMA, avoids Function-scope scalarization).
pub inline fn fma4(a: @Vector(4, f32), b: @Vector(4, f32), c: @Vector(4, f32)) @Vector(4, f32) {
    if (comptime is_spirv) {
        return asm (
            \\%ext = OpExtInstImport "GLSL.std.450"
            \\%ret = OpExtInst %v4f %ext 50 %a %b %c
            : [ret] "" (-> @Vector(4, f32)),
            : [v4f] "t" (@Vector(4, f32)),
              [a] "" (a),
              [b] "" (b),
              [c] "" (c),
        );
    } else {
        return @mulAdd(@Vector(4, f32), a, b, c);
    }
}

/// GLSL.std.450 Sin (opcode 13).
pub inline fn sin(x: f32) f32 {
    if (comptime is_spirv) {
        return asm (
            \\%ext = OpExtInstImport "GLSL.std.450"
            \\%ret = OpExtInst %f32t %ext 13 %x
            : [ret] "" (-> f32),
            : [f32t] "t" (f32),
              [x] "" (x),
        );
    } else {
        return @sin(x);
    }
}

/// GLSL.std.450 Cos (opcode 14).
pub inline fn cos(x: f32) f32 {
    if (comptime is_spirv) {
        return asm (
            \\%ext = OpExtInstImport "GLSL.std.450"
            \\%ret = OpExtInst %f32t %ext 14 %x
            : [ret] "" (-> f32),
            : [f32t] "t" (f32),
              [x] "" (x),
        );
    } else {
        return @cos(x);
    }
}

/// GLSL.std.450 Pow (opcode 26): `x^y` (`x > 0`).
pub inline fn pow(x: f32, y: f32) f32 {
    if (comptime is_spirv) {
        return asm (
            \\%ext = OpExtInstImport "GLSL.std.450"
            \\%ret = OpExtInst %f32t %ext 26 %x %y
            : [ret] "" (-> f32),
            : [f32t] "t" (f32),
              [x] "" (x),
              [y] "" (y),
        );
    } else {
        return std.math.pow(f32, x, y);
    }
}

/// Safe `powr(x, y)` for `x >= 0`: returns 0 when `x <= 0` and `y > 0` (matching OpenCL `native_powr`).
pub inline fn powrSafe(x: f32, y: f32) f32 {
    return if (x <= 0.0) 0.0 else pow(x, y);
}

/// GLSL.std.450 Log (opcode 28): natural logarithm `ln(x)`.
pub inline fn log(x: f32) f32 {
    if (comptime is_spirv) {
        return asm (
            \\%ext = OpExtInstImport "GLSL.std.450"
            \\%ret = OpExtInst %f32t %ext 28 %x
            : [ret] "" (-> f32),
            : [f32t] "t" (f32),
              [x] "" (x),
        );
    } else {
        return @log(x);
    }
}

/// GLSL.std.450 Exp (opcode 27): natural exponential `e^x`.
pub inline fn exp(x: f32) f32 {
    if (comptime is_spirv) {
        return asm (
            \\%ext = OpExtInstImport "GLSL.std.450"
            \\%ret = OpExtInst %f32t %ext 27 %x
            : [ret] "" (-> f32),
            : [f32t] "t" (f32),
              [x] "" (x),
        );
    } else {
        return @exp(x);
    }
}

/// GLSL.std.450 Exp2 (opcode 29): base-2 exponential (`MUFU.EX2` on NVIDIA).
pub inline fn exp2(x: f32) f32 {
    if (comptime is_spirv) {
        return asm (
            \\%ext = OpExtInstImport "GLSL.std.450"
            \\%ret = OpExtInst %f32t %ext 29 %x
            : [ret] "" (-> f32),
            : [f32t] "t" (f32),
              [x] "" (x),
        );
    } else {
        return @exp2(x);
    }
}

/// GLSL.std.450 Log2 (opcode 30): base-2 logarithm (`MUFU.LG2` on NVIDIA).
pub inline fn log2(x: f32) f32 {
    if (comptime is_spirv) {
        return asm (
            \\%ext = OpExtInstImport "GLSL.std.450"
            \\%ret = OpExtInst %f32t %ext 30 %x
            : [ret] "" (-> f32),
            : [f32t] "t" (f32),
              [x] "" (x),
        );
    } else {
        return @log2(x);
    }
}

/// GLSL.std.450 InverseSqrt (opcode 32): `1 / sqrt(x)` (`MUFU.RSQ` on NVIDIA).
pub inline fn inverseSqrt(x: f32) f32 {
    if (comptime is_spirv) {
        return asm (
            \\%ext = OpExtInstImport "GLSL.std.450"
            \\%ret = OpExtInst %f32t %ext 32 %x
            : [ret] "" (-> f32),
            : [f32t] "t" (f32),
              [x] "" (x),
        );
    } else {
        return 1.0 / @sqrt(x);
    }
}

/// Exact round-half-away-from-zero for finite non-negative f32 (`x >= 0`), matching C/CUDA `roundf`.
pub inline fn roundHalfUpNonNeg(x: f32) f32 {
    const f = @floor(x);
    return if (x - f >= 0.5) f + 1.0 else f;
}

/// Pure-bitwise IEEE-754 f32 -> f16 round-toward-zero (RTZ).
/// Matches OpenCL `vstore_half_rtz` / CUDA `cvt.rz.f16.f32` / Vulkan `r16f` render-target store.
pub inline fn f32ToF16Rtz(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    const sign: u32 = (bits >> 16) & 0x8000;
    const abs_bits: u32 = bits & 0x7FFF_FFFF;

    var out: u32 = undefined;
    if (abs_bits >= 0x7F80_0000) {
        out = if (abs_bits > 0x7F80_0000)
            sign | 0x7E00 | ((abs_bits >> 13) & 0x01FF)
        else
            sign | 0x7C00;
    } else if (abs_bits >= 0x477F_E000) {
        // Finite >= 65504.0 truncates toward zero to MAX_HALF (65504.0 = 0x7BFF).
        out = sign | 0x7BFF;
    } else if (abs_bits < 0x3880_0000) {
        // Subnormal half or underflow (< 2^-24 truncates to signed zero).
        if (abs_bits < 0x3380_0000) {
            out = sign;
        } else {
            const exp_bits: u32 = abs_bits >> 23;
            const mant: u32 = (abs_bits & 0x007F_FFFF) | 0x0080_0000;
            const shift: u5 = @truncate(126 - exp_bits); // 14..23
            out = sign | (mant >> shift);
        }
    } else {
        const biased: u32 = abs_bits - 0x3800_0000;
        out = sign | (biased >> 13);
    }
    return @truncate(out);
}

/// Exact 32-bit computation of NVIDIA UNORM16 store:
///   `((u64(k) * 65535 + 524287) >> 20)` for `k = trunc(clamp(x, 0, 1) * 2^20) in 0..=2^20`.
/// Avoids 64-bit `OpIMul` completely while remaining 100% bit-identical for all `k in 0..=2^20`.
pub inline fn unormStore16(x: f32) u16 {
    const k: u32 = @intFromFloat(@min(@max(x, 0.0), 1.0) * 1048576.0);
    const q: i32 = @intCast(k >> 4);
    const r: u32 = k & 15;
    const rem: i32 = @as(i32, @intCast((r << 16) + 524287)) - @as(i32, @intCast(k));
    return @intCast(q + (rem >> 20));
}

/// SPIR-V `OpBitCount` (Zig 0.17 `stage2_spirv` has `TODO` for `@popCount`).
pub inline fn popCount(x: u32) u32 {
    if (comptime is_spirv) {
        return asm (
            \\%ret = OpBitCount %ty %x
            : [ret] "" (-> u32),
            : [ty] "t" (u32),
              [x] "" (x),
        );
    } else {
        return @popCount(x);
    }
}

/// GLSL.std.450 FindILsb (opcode 73): index 0..31 of least-significant 1-bit, or -1 if `x == 0`.
pub inline fn findLsb(x: u32) i32 {
    if (comptime is_spirv) {
        return asm (
            \\%ext = OpExtInstImport "GLSL.std.450"
            \\%ret = OpExtInst %i32t %ext 73 %x
            : [ret] "" (-> i32),
            : [i32t] "t" (i32),
              [x] "" (x),
        );
    } else {
        return if (x == 0) -1 else @intCast(@ctz(x));
    }
}

/// GLSL.std.450 FindUMsb (opcode 75): index 0..31 of most-significant 1-bit, or -1 if `x == 0`.
pub inline fn findMsb(x: u32) i32 {
    if (comptime is_spirv) {
        return asm (
            \\%ext = OpExtInstImport "GLSL.std.450"
            \\%ret = OpExtInst %i32t %ext 75 %x
            : [ret] "" (-> i32),
            : [i32t] "t" (i32),
              [x] "" (x),
        );
    } else {
        return if (x == 0) -1 else @intCast(31 - @clz(x));
    }
}

pub inline fn workgroupBarrier() void {
    std.spirv.workgroupBarrier();
}

/// Workgroup execution barrier that also makes StorageBuffer / PhysicalStorageBuffer writes
/// visible across threads in the same workgroup (e.g. EEDI3 backtrack `pbackt`/`dmap` and `vcheck`).
/// Uses `.workgroup` memory scope (`MEMBAR.CTA`) so L1/L2 is not flushed device-wide per row.
pub inline fn workgroupStorageBarrier() void {
    std.spirv.controlBarrier(.workgroup, .workgroup, .{
        .acquire_release = true,
        .uniform_memory = true,
        .workgroup_memory = true,
    });
}

pub inline fn subgroupBarrier() void {
    std.spirv.controlBarrier(.subgroup, .subgroup, .{
        .acquire_release = true,
        .workgroup_memory = true,
    });
}

pub inline fn atomicOrSharedU32(ptr: *addrspace(.shared) u32, val: u32) u32 {
    return asm volatile (
        \\%ret = OpAtomicOr %ty %ptr %scope %sem %val
        : [ret] "" (-> u32),
        : [ty] "t" (u32),
          [ptr] "" (ptr),
          [scope] "" (@as(u32, @backingInt(std.spirv.Scope.workgroup))),
          [sem] "" (@as(u32, @bitCast(std.spirv.MemorySemantics.none))),
          [val] "" (val),
    );
}

pub inline fn subgroupAny(cond: bool) bool {
    return asm volatile (
        \\%ret = OpGroupNonUniformAny %ty %scope %cond
        : [ret] "" (-> bool),
        : [ty] "t" (bool),
          [scope] "" (@as(u32, @backingInt(std.spirv.Scope.subgroup))),
          [cond] "" (cond),
    );
}

/// Low 32 bits of `OpGroupNonUniformBallot` (exact 32-lane warp mask when subgroup size == 32).
pub inline fn subgroupBallotU32(cond: bool) u32 {
    const v = asm volatile (
        \\%ret = OpGroupNonUniformBallot %ty %scope %cond
        : [ret] "" (-> @Vector(4, u32)),
        : [ty] "t" (@Vector(4, u32)),
          [scope] "" (@as(u32, @backingInt(std.spirv.Scope.subgroup))),
          [cond] "" (cond),
    );
    return v[0];
}

pub inline fn atomicAddSharedI32(ptr: *addrspace(.shared) i32, val: i32) i32 {
    return asm volatile (
        \\%ret = OpAtomicIAdd %ty %ptr %scope %sem %val
        : [ret] "" (-> i32),
        : [ty] "t" (i32),
          [ptr] "" (ptr),
          [scope] "" (@as(u32, @backingInt(std.spirv.Scope.workgroup))),
          [sem] "" (@as(u32, @bitCast(std.spirv.MemorySemantics.none))),
          [val] "" (val),
    );
}

pub inline fn atomicAddSharedU32(ptr: *addrspace(.shared) u32, val: u32) u32 {
    return asm volatile (
        \\%ret = OpAtomicIAdd %ty %ptr %scope %sem %val
        : [ret] "" (-> u32),
        : [ty] "t" (u32),
          [ptr] "" (ptr),
          [scope] "" (@as(u32, @backingInt(std.spirv.Scope.workgroup))),
          [sem] "" (@as(u32, @bitCast(std.spirv.MemorySemantics.none))),
          [val] "" (val),
    );
}

pub inline fn atomicAddDeviceI32(addr: u64, val: i32) i32 {
    const ptr: *addrspace(.physical_storage_buffer) i32 = @ptrFromInt(addr);
    return asm volatile (
        \\%ret = OpAtomicIAdd %ty %ptr %scope %sem %val
        : [ret] "" (-> i32),
        : [ty] "t" (i32),
          [ptr] "" (ptr),
          [scope] "" (@as(u32, @backingInt(std.spirv.Scope.device))),
          [sem] "" (@as(u32, @bitCast(std.spirv.MemorySemantics.none))),
          [val] "" (val),
    );
}

pub inline fn atomicAddDeviceU32(addr: u64, val: u32) u32 {
    const ptr: *addrspace(.physical_storage_buffer) u32 = @ptrFromInt(addr);
    return asm volatile (
        \\%ret = OpAtomicIAdd %ty %ptr %scope %sem %val
        : [ret] "" (-> u32),
        : [ty] "t" (u32),
          [ptr] "" (ptr),
          [scope] "" (@as(u32, @backingInt(std.spirv.Scope.device))),
          [sem] "" (@as(u32, @bitCast(std.spirv.MemorySemantics.none))),
          [val] "" (val),
    );
}

pub inline fn atomicMaxDeviceU32(addr: u64, val: u32) u32 {
    const ptr: *addrspace(.physical_storage_buffer) u32 = @ptrFromInt(addr);
    return asm volatile (
        \\%ret = OpAtomicUMax %ty %ptr %scope %sem %val
        : [ret] "" (-> u32),
        : [ty] "t" (u32),
          [ptr] "" (ptr),
          [scope] "" (@as(u32, @backingInt(std.spirv.Scope.device))),
          [sem] "" (@as(u32, @bitCast(std.spirv.MemorySemantics.none))),
          [val] "" (val),
    );
}

pub inline fn subgroupAddU32(val: u32) u32 {
    return asm volatile (
        \\%ret = OpGroupNonUniformIAdd %ty %scope 0 %val
        : [ret] "" (-> u32),
        : [ty] "t" (u32),
          [scope] "" (@as(u32, @backingInt(std.spirv.Scope.subgroup))),
          [val] "" (val),
    );
}

pub inline fn subgroupExclusiveAddU32(val: u32) u32 {
    return asm volatile (
        \\%ret = OpGroupNonUniformIAdd %ty %scope 2 %val
        : [ret] "" (-> u32),
        : [ty] "t" (u32),
          [scope] "" (@as(u32, @backingInt(std.spirv.Scope.subgroup))),
          [val] "" (val),
    );
}

pub inline fn subgroupBroadcastFirstU32(val: u32) u32 {
    return asm volatile (
        \\%ret = OpGroupNonUniformBroadcastFirst %ty %scope %val
        : [ret] "" (-> u32),
        : [ty] "t" (u32),
          [scope] "" (@as(u32, @backingInt(std.spirv.Scope.subgroup))),
          [val] "" (val),
    );
}

pub inline fn subgroupShuffleXor(val: f32, mask: u32) f32 {
    return asm volatile (
        \\%ret = OpGroupNonUniformShuffleXor %ty %scope %val %mask
        : [ret] "" (-> f32),
        : [ty] "t" (f32),
          [scope] "" (@as(u32, @backingInt(std.spirv.Scope.subgroup))),
          [val] "" (val),
          [mask] "" (mask),
    );
}

pub inline fn subgroupShuffleXorU32(val: u32, mask: u32) u32 {
    return asm volatile (
        \\%ret = OpGroupNonUniformShuffleXor %ty %scope %val %mask
        : [ret] "" (-> u32),
        : [ty] "t" (u32),
          [scope] "" (@as(u32, @backingInt(std.spirv.Scope.subgroup))),
          [val] "" (val),
          [mask] "" (mask),
    );
}

pub inline fn subgroupBroadcast(val: f32, lane: u32) f32 {
    return asm volatile (
        \\%ret = OpGroupNonUniformBroadcast %ty %scope %val %lane
        : [ret] "" (-> f32),
        : [ty] "t" (f32),
          [scope] "" (@as(u32, @backingInt(std.spirv.Scope.subgroup))),
          [val] "" (val),
          [lane] "" (lane),
    );
}

pub inline fn subgroupAddF32(val: f32) f32 {
    return asm volatile (
        \\%ret = OpGroupNonUniformFAdd %ty %scope 0 %val
        : [ret] "" (-> f32),
        : [ty] "t" (f32),
          [scope] "" (@as(u32, @backingInt(std.spirv.Scope.subgroup))),
          [val] "" (val),
    );
}
