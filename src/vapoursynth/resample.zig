//! VapourSynth adapter for `vszip.Resample` (Vulkan GPU-only; ready for dual CPU/GPU).

const zon = @import("zon");
const residency = @import("residency.zig");

pub const filter_name = "Resample";
pub const residency_mode = residency.Mode.gpu_only;
pub const params = "clip:vnode:gpu;width:int;height:int;filter:data:opt;clamp:float:opt;blur:float:opt;" ++
    "taper:float:opt;radius:float:opt;param1:float:opt;param2:float:opt;" ++
    "src_width:float:opt;src_height:float:opt;sx:float:opt;sy:float:opt;antiring:float:opt;" ++
    "sigmoidize:int:opt;sigmoid_center:float:opt;sigmoid_slope:float:opt;linearize:int:opt;trc:int:opt;" ++
    "min_luma:float:opt;";
pub const return_type = residency.gpu_return;
pub const create = if (zon.vulkan) @import("../vk/filters/resample.zig").create else undefined;
