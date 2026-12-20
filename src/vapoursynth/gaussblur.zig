//! VapourSynth adapter for `vszip.GaussBlur` (Vulkan GPU-only; ready for dual CPU/GPU).

const zon = @import("zon");
const residency = @import("residency.zig");

pub const filter_name = "GaussBlur";
pub const residency_mode = residency.Mode.gpu_only;
pub const params = "clip:vnode:gpu;sigma:float[]:opt;";
pub const return_type = residency.gpu_return;
pub const create = if (zon.vulkan) @import("../vk/filters/gaussblur.zig").create else undefined;
