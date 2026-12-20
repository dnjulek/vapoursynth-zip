"""Self-contained tests for `vszip.Resample` (Vulkan GPU-only)."""

import numpy as np
import pytest
import vapoursynth as vs

from helpers import assert_gpu_frame, dl, planes


@pytest.mark.parametrize(
    "fmt",
    [
        vs.GRAY8,
        vs.GRAY16,
        vs.GRAYH,
        vs.GRAYS,
        vs.YUV420P8,
        vs.YUV420P16,
        vs.YUV420PH,
        vs.YUV420PS,
        vs.YUV444P16,
        vs.RGB24,
        vs.RGB48,
        vs.RGBH,
        vs.RGBS,
    ],
    ids=lambda f: f.name,
)
@pytest.mark.parametrize("flt", ["lanczos", "ewa_lanczos"])
def test_formats_downscale_and_upscale(core, vulkan_gpu, make_clip, fmt, flt):
    src = make_clip(fmt, "full").std.CropAbs(width=192, height=128, left=160, top=64)
    for w, h in ((128, 96), (256, 160), (192, 128)):
        out = core.vszip.Resample(src.std.GPUUpload(), width=w, height=h, filter=flt, linearize=False, sigmoidize=False)
        assert_gpu_frame(out)
        assert (out.width, out.height) == (w, h)
        for arr in planes(dl(out)):
            assert np.isfinite(arr).all()


@pytest.mark.parametrize(
    "flt",
    [
        "bilinear",
        "bicubic",
        "mitchell",
        "catmull_rom",
        "lanczos",
        "spline16",
        "spline36",
        "spline64",
        "robidoux",
        "ewa_lanczos",
        "ewa_lanczossharp",
        "ewa_hanning",
        "ewa_robidoux",
    ],
)
def test_filter_presets_constant_invariance_and_oracle(core, vulkan_gpu, make_clip, flt):
    # Every preset must preserve a constant RGBS field.
    const_c = core.std.BlankClip(width=128, height=96, format=vs.RGBS, length=1, color=[0.25, 0.5, 0.75])
    c_out = planes(dl(core.vszip.Resample(const_c, width=96, height=72, filter=flt, linearize=False, sigmoidize=False)))
    for p, val in enumerate((0.25, 0.5, 0.75)):
        assert np.allclose(c_out[p], val, atol=1e-4), f"{flt} constant drift on plane {p}"

    # Upscale on real photo (where libplacebo bilinear and zimg Bilinear share identical support)
    # and downscale for all wider kernels must closely match their reference resampler.
    src = make_clip(vs.RGBS, "full").std.CropAbs(width=256, height=160, left=160, top=64)
    dw, dh = (320, 200) if flt == "bilinear" else (160, 100)
    got = planes(dl(core.vszip.Resample(src, width=dw, height=dh, filter=flt, linearize=False, sigmoidize=False)))
    if flt == "bilinear":
        ref_clip = src.resize.Bilinear(dw, dh)
    elif flt == "bicubic":
        ref_clip = src.resize.Bicubic(dw, dh, filter_param_a=1.0, filter_param_b=0.0)
    elif flt == "mitchell":
        ref_clip = src.resize.Bicubic(dw, dh, filter_param_a=1.0 / 3.0, filter_param_b=1.0 / 3.0)
    elif flt == "catmull_rom":
        ref_clip = src.resize.Bicubic(dw, dh, filter_param_a=0.0, filter_param_b=0.5)
    elif flt == "spline16":
        ref_clip = src.resize.Spline16(dw, dh)
    elif flt in ("spline36", "spline64"):
        ref_clip = src.resize.Spline36(dw, dh)
    else:
        ref_clip = src.resize.Lanczos(dw, dh)
    ref = planes(ref_clip)
    tol = 0.05 if flt.startswith("ewa_") or flt == "robidoux" else 0.015
    for p in range(3):
        assert np.isfinite(got[p]).all()
        assert np.abs(got[p] - ref[p]).mean() < tol, f"{flt} p{p}: mean={np.abs(got[p] - ref[p]).mean()}"


def test_options_antiring_linearize_sigmoidize_and_crop(core, vulkan_gpu, make_clip):
    src = make_clip(vs.RGBS, "full").std.CropAbs(width=192, height=128, left=160, top=64)

    # Linearize + sigmoidize + antiring + blur/taper/clamp/radius/param1/param2.
    for kw in (
        dict(filter="lanczos", antiring=0.8, linearize=False, sigmoidize=False),
        dict(filter="ewa_lanczos", antiring=0.5, linearize=True, sigmoidize=True, trc=1),
        dict(filter="ewa_lanczos", linearize=True, sigmoidize=True, sigmoid_center=0.65, sigmoid_slope=5.0, trc=13),
        dict(filter="bicubic", param1=0.0, param2=0.5, clamp=0.1, blur=1.05, taper=0.1, linearize=False, sigmoidize=False),
        dict(filter="lanczos", radius=4.0, linearize=False, sigmoidize=False),
    ):
        arrs = planes(dl(core.vszip.Resample(src, width=128, height=96, **kw)))
        for arr in arrs:
            assert np.isfinite(arr).all()

    # Sub-region crop via src_width/src_height/sx/sy shifts output smoothly.
    a = planes(dl(core.vszip.Resample(src, width=96, height=64, src_width=96, src_height=64, sx=0.0, sy=0.0, filter="lanczos", linearize=False, sigmoidize=False)))[0]
    b = planes(dl(core.vszip.Resample(src, width=96, height=64, src_width=96, src_height=64, sx=32.0, sy=16.0, filter="lanczos", linearize=False, sigmoidize=False)))[0]
    assert not np.array_equal(a, b)


def test_asymmetric_and_odd_output_dims(core, vulkan_gpu, make_clip):
    src = make_clip(vs.RGBS, "odd")
    # Upscale width while downscaling height to odd dimensions.
    out = core.vszip.Resample(src, width=src.width + 37, height=src.height - 41, filter="lanczos", linearize=False, sigmoidize=False)
    assert_gpu_frame(out)
    assert (out.width, out.height) == (src.width + 37, src.height - 41)
    for arr in planes(dl(out)):
        assert np.isfinite(arr).all()


def test_arg_guards(core, vulkan_gpu):
    y420 = core.std.BlankClip(width=64, height=64, format=vs.YUV420P16, length=1)
    for bad in (
        lambda: core.vszip.Resample(y420, width=0, height=64),
        lambda: core.vszip.Resample(y420, width=64, height=-8),
        lambda: core.vszip.Resample(y420, width=63, height=64),  # indivisible by 4:2:0 subsampling
        lambda: core.vszip.Resample(y420, width=64, height=63),
        lambda: core.vszip.Resample(y420, width=64, height=64, trc=99),
        lambda: core.vszip.Resample(y420, width=64, height=64, antiring=1.5),
        lambda: core.vszip.Resample(y420, width=64, height=64, sigmoid_center=1.0),
        lambda: core.vszip.Resample(y420, width=64, height=64, sigmoid_slope=25.0),
        lambda: core.vszip.Resample(y420, width=64, height=64, src_width=0.0),
    ):
        with pytest.raises(vs.Error):
            bad()
