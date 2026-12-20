//! Buffer Device Address (`PhysicalStorageBuffer64`) helpers shared between host and GPU kernels.
//!
//! Design rules (verified empirically on Zig 0.17.0 + Vulkan 1.4):
//! - Store raw 64-bit GPU addresses in `extern struct` push constants so host and GPU share one type.
//! - Compute element byte offsets in `u32` (host rejects planes >= 4 GiB) and widen once via
//!   `OpUConvert` to `u64`, avoiding emulated 64-bit `OpIMul` on NVIDIA.
//! - Avoid `[*]addrspace(.physical_storage_buffer) T` (`OpPtrAccessChain` lacks `ArrayStride`) and
//!   avoid `*addrspace(.physical_storage_buffer) extern struct { runtime_array }` (segfaults Zig 0.17.0).
//! - BDA has NO `pipelineRobustness` protection: every caller must clamp coordinates explicitly.

pub fn Ptr(comptime T: type) type {
    return extern struct {
        addr: u64 = 0,

        pub inline fn load(self: @This(), idx: u32) T {
            const byte_off: u32 = idx * @as(u32, @sizeOf(T));
            const p: *addrspace(.physical_storage_buffer) const T = @ptrFromInt(self.addr + byte_off);
            return p.*;
        }

        pub inline fn store(self: @This(), idx: u32, val: T) void {
            const byte_off: u32 = idx * @as(u32, @sizeOf(T));
            const p: *addrspace(.physical_storage_buffer) T = @ptrFromInt(self.addr + byte_off);
            p.* = val;
        }

        pub inline fn loadAtByte(self: @This(), byte_off: u32) T {
            const p: *addrspace(.physical_storage_buffer) const T = @ptrFromInt(self.addr + byte_off);
            return p.*;
        }

        pub inline fn storeAtByte(self: @This(), byte_off: u32, val: T) void {
            const p: *addrspace(.physical_storage_buffer) T = @ptrFromInt(self.addr + byte_off);
            p.* = val;
        }

        pub inline fn offsetBytes(self: @This(), byte_off: u32) @This() {
            return .{ .addr = self.addr + byte_off };
        }
    };
}

/// Vectorized 4-byte load/store for 8-bit planes when 4-byte aligned (avoids scalar u8 bandwidth loss).
pub inline fn load4U8(base: u64, byte_off: u32) @Vector(4, u8) {
    const p: *addrspace(.physical_storage_buffer) const u32 = @ptrFromInt(base + byte_off);
    return @bitCast(p.*);
}

pub inline fn store4U8(base: u64, byte_off: u32, val: @Vector(4, u8)) void {
    const p: *addrspace(.physical_storage_buffer) u32 = @ptrFromInt(base + byte_off);
    p.* = @bitCast(val);
}
