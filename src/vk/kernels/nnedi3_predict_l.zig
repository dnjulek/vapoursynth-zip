//! NNEDI3 `predict` large-window tier (`128 < fs <= 288`, `nsize = 2, 3`, 18 KiB shared memory).

const std = @import("std");
const sh = @import("shared").nnedi3;
const impl = @import("nnedi3_predict_impl.zig");

pub const panic = std.debug.no_panic;

const cfg = sh.pred_tier_l;
const pc = @extern(*addrspace(.push_constant) const sh.PushPredict, .{ .name = "pc" });
extern var sh_in: [cfg.warps * cfg.max_fs * cfg.px_groups]@Vector(4, f32) addrspace(.shared);

fn Kernel(comptime ppl_chunk: comptime_int, comptime fmt: sh.SampleFormat) type {
    return struct {
        fn entry() callconv(.{ .spirv_kernel = .{ .x = cfg.warps * 32, .y = 1, .z = 1 } }) void {
            impl.runPredict(cfg, ppl_chunk, fmt, pc, &sh_in);
        }
    };
}

comptime {
    for (std.meta.tags(sh.SampleFormat)) |fmt| {
        @export(&Kernel(1, fmt).entry, .{ .name = sh.predictEntry(.ppl1, fmt) });
        @export(&Kernel(2, fmt).entry, .{ .name = sh.predictEntry(.ppl2, fmt) });
        @export(&Kernel(4, fmt).entry, .{ .name = sh.predictEntry(.ppl4, fmt) });
    }
}
