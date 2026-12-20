//! Checked 1D-to-2D Vulkan compute dispatch tiling helpers (`maxComputeWorkGroupCount`).
//!
//! Direct and GPU-generated indirect 1D dispatches flatten `group = workgroup_id.x * num_workgroups.y + workgroup_id.y`,
//! staying within `maxComputeWorkGroupCount[0..2]` without growing push-constant layouts or adding host readbacks.

const std = @import("std");

pub const Grid2D = struct {
    x: u32,
    y: u32,
};

pub const GridError = error{
    InvalidLimit,
    ExceedsDeviceLimits,
    IndexOverflow,
};

pub fn ceilDivU64(num: u64, den: u64) u64 {
    std.debug.assert(den > 0);
    if (num == 0) return 0;
    return 1 + (num - 1) / den;
}

/// Tile `total_groups` linear workgroups into a 2D `(x, y)` dispatch with `x <= max_x` and `y <= max_y`.
/// Also verifies that `x * y` and `x * y * items_per_group` do not overflow `u32` device indexing.
pub fn tile1D(total_groups: u64, max_x: u32, max_y: u32, items_per_group: u32) GridError!Grid2D {
    if (max_x == 0 or max_y == 0 or items_per_group == 0) return error.InvalidLimit;
    if (total_groups == 0) return .{ .x = 0, .y = 1 };

    const rows: u64 = ceilDivU64(total_groups, max_x);
    if (rows > max_y) return error.ExceedsDeviceLimits;

    const cols: u64 = ceilDivU64(total_groups, rows);
    std.debug.assert(cols <= max_x);

    const padded_groups = std.math.mul(u64, cols, rows) catch return error.IndexOverflow;
    if (padded_groups > std.math.maxInt(u32)) return error.IndexOverflow;

    const padded_items = std.math.mul(u64, padded_groups, items_per_group) catch return error.IndexOverflow;
    if (padded_items > std.math.maxInt(u32)) return error.IndexOverflow;

    return .{ .x = @intCast(cols), .y = @intCast(rows) };
}

/// Divisor `wg_px * rows` passed to a prescreener kernel generating `indirect.x = ceil(actual_items / (wg_px * rows))`.
/// Because `ceil(actual / (wg_px * rows)) = ceil(ceil(actual / wg_px) / rows)`, `indirect.x` never exceeds `tile1D().x`.
pub fn indirectDivisor(wg_px: u32, rows: u32) GridError!u32 {
    if (wg_px == 0 or rows == 0) return error.InvalidLimit;
    const prod = std.math.mul(u64, wg_px, rows) catch return error.IndexOverflow;
    if (prod > std.math.maxInt(u32)) return error.IndexOverflow;
    return @intCast(prod);
}

/// Overflow-safe ceiling division matching the device prescreener's indirect X calculation.
pub fn indirectGroupsX(actual_items: u32, div_px: u32) u32 {
    std.debug.assert(div_px > 0);
    if (actual_items == 0) return 0;
    return (actual_items / div_px) + @intFromBool((actual_items % div_px) != 0);
}
