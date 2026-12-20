//! VapourSynth adapter for `vszip.FGrain` (Vulkan GPU-only; ready for dual CPU/GPU).

const zon = @import("zon");
const residency = @import("residency.zig");

pub const filter_name = "FGrain";
pub const residency_mode = residency.Mode.gpu_only;
pub const params = "clip:vnode:gpu;num_iterations:int:opt;grain_radius_mean:float:opt;grain_radius_std:float:opt;sigma:float:opt;seed:int:opt;mode:int:opt;";
pub const return_type = residency.gpu_return;
pub const create = if (zon.vulkan) @import("../vk/filters/fgrain.zig").create else undefined;
