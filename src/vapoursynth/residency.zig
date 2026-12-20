//! Shared CPU/GPU residency dispatch helpers for VapourSynth R82 (API 4.3).
//!
//! Filter residency modes:
//! - `.cpu_only`: `vnode -> clip:vnode;` (core auto-downloads GPU inputs).
//! - `.gpu_only`: `vnode:gpu -> clip:vnode:gpu;` (core auto-uploads CPU inputs).
//! - `.dual`: `vnode:all -> clip:vnode:all;` (routes all-CPU inputs to the CPU backend,
//!   all-GPU inputs to the Vulkan GPU backend, and rejects mixed CPU+GPU clips explicitly).

const std = @import("std");
const vapoursynth = @import("vapoursynth");
const vs = vapoursynth.vapoursynth4;
const ZAPI = vapoursynth.ZAPI;
const zon = @import("zon");

pub const Mode = enum {
    cpu_only,
    dual,
    gpu_only,
};

pub const dual_return: [:0]const u8 = if (zon.vulkan) "clip:vnode:all;" else "clip:vnode;";
pub const gpu_return: [:0]const u8 = "clip:vnode:gpu;";

/// Rewrites every `:vnode;` / `:vnode:` token in `base` to `:vnode:all;` / `:vnode:all:` at
/// comptime when `zon.vulkan` is enabled, or returns `base` unchanged when disabled.
pub fn dualParams(comptime base: [:0]const u8) [:0]const u8 {
    if (!zon.vulkan) return base;
    comptime {
        @setEvalBranchQuota(100_000);
        var out: []const u8 = "";
        var i: usize = 0;
        while (i < base.len) {
            if (i + 6 <= base.len and std.mem.eql(u8, base[i..][0..6], ":vnode") and
                (i + 6 == base.len or base[i + 6] == ';' or base[i + 6] == ':'))
            {
                out = out ++ ":vnode:all";
                i += 6;
            } else {
                out = out ++ base[i .. i + 1];
                i += 1;
            }
        }
        return out ++ "";
    }
}

/// Inspects all present clip arguments listed in `clip_args` and returns their shared residency
/// (`.CPU` or `.GPU`), or sets a mismatch error on `map_out` and returns `null`.
pub fn detect(
    zapi: *const ZAPI,
    map_in: anytype,
    map_out: anytype,
    comptime filter_name: []const u8,
    comptime clip_args: []const [:0]const u8,
) ?vs.NodeResidency {
    var seen: ?vs.NodeResidency = null;
    inline for (clip_args) |arg_name| {
        if (map_in.getNode(arg_name)) |node| {
            defer zapi.freeNode(node);
            const r = zapi.getNodeResidency(node);
            if (seen) |prev| {
                if (prev != r) {
                    map_out.setError(filter_name ++ ": cannot mix CPU and GPU clips; insert std.GPUUpload or std.GPUDownload explicitly.");
                    return null;
                }
            } else {
                seen = r;
            }
        }
    }
    return seen orelse .CPU;
}

pub const CreateFn = *const fn (?*const vs.Map, ?*vs.Map, ?*anyopaque, ?*vs.Core, ?*const vs.API) callconv(.c) void;

/// Wraps a CPU `create` and a lazily-resolved Vulkan GPU `create` into one `CreateFn`.
/// When `zon.vulkan == false`, `getGpuCreate` is never evaluated so GPU kernels are not compiled.
pub fn dispatch(
    comptime filter_name: []const u8,
    comptime clip_args: []const [:0]const u8,
    comptime cpuCreate: CreateFn,
    comptime getGpuCreate: fn () CreateFn,
) CreateFn {
    if (!zon.vulkan) return cpuCreate;
    return struct {
        fn create(
            in: ?*const vs.Map,
            out: ?*vs.Map,
            user_data: ?*anyopaque,
            core: ?*vs.Core,
            vsapi: ?*const vs.API,
        ) callconv(.c) void {
            const zapi = ZAPI.init(vsapi, core, null);
            const map_in = zapi.initZMap(in);
            const map_out = zapi.initZMap(out);
            const res = detect(&zapi, map_in, map_out, filter_name, clip_args) orelse return;
            if (res == .GPU) {
                (comptime getGpuCreate())(in, out, user_data, core, vsapi);
            } else {
                cpuCreate(in, out, user_data, core, vsapi);
            }
        }
    }.create;
}
