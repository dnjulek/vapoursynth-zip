"""Self-contained tests for `vszip.GaussBlur` (Vulkan GPU-only)."""

import math
import numpy as np
import pytest
import vapoursynth as vs

from helpers import assert_gpu_frame, dl, planes


def _gaussian_kernel_1d(sigma: float) -> np.ndarray:
    taps = int(math.ceil(sigma * 6.0 + 1.0))
    if taps % 2 == 0:
        taps += 1
    half = taps // 2
    x = np.arange(-(half - 1), half, dtype=np.float64)
    w = np.exp(-(x * x) / (2.0 * sigma * sigma))
    return w / w.sum()


def _ref_gaussblur_2d(img: np.ndarray, sigma: float) -> np.ndarray:
    """Reference 2D separable Gaussian blur with reflected border clamping."""
    w = _gaussian_kernel_1d(sigma)
    r = len(w) // 2

    def _mirror(idx: np.ndarray, n: int) -> np.ndarray:
        if n <= 1:
            return np.zeros_like(idx)
        out = idx.copy()
        while np.any((out < 0) | (out >= n)):
            out = np.where(out < 0, -out, out)
            out = np.where(out >= n, 2 * (n - 1) - out, out)
        return out

    h, wd = img.shape
    xs = np.arange(wd)
    tmp = np.zeros_like(img, dtype=np.float64)
    for k in range(-r, r + 1):
        tmp += w[k + r] * img[:, _mirror(xs + k, wd)]
    ys = np.arange(h)
    out = np.zeros_like(img, dtype=np.float64)
    for k in range(-r, r + 1):
        out += w[k + r] * tmp[_mirror(ys + k, h), :]
    return out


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
        vs.RGB48,
        vs.RGBS,
    ],
    ids=lambda f: f.name,
)
@pytest.mark.parametrize("sigma", [0.8, 2.5, 4.5, 8.5])
def test_formats_and_paths_finite_and_smooth(core, vulkan_gpu, make_clip, fmt, sigma):
    src = make_clip(fmt, "full").std.CropAbs(width=192, height=128, left=160, top=64)
    out = core.vszip.GaussBlur(src.std.GPUUpload(), sigma=[sigma])
    assert_gpu_frame(out)
    got = planes(dl(out))
    orig = planes(src)
    for p, (g, o) in enumerate(zip(got, orig)):
        assert np.isfinite(g).all(), f"{fmt.name} sigma={sigma} p{p} non-finite"
        assert g.astype(np.float64).std() <= o.astype(np.float64).std() + 1e-3


@pytest.mark.parametrize("sigma", [1.2, 3.5])
def test_matches_numpy_separable_oracle(core, vulkan_gpu, make_clip, sigma):
    # Tests both small single-pass (sigma=1.2) and large 2-pass separable (sigma=3.5) paths.
    src_f = make_clip(vs.GRAYS, "full").std.CropAbs(width=160, height=112, left=160, top=64)
    got_f = planes(dl(core.vszip.GaussBlur(src_f, sigma=[sigma])))[0]
    ref_f = _ref_gaussblur_2d(planes(src_f)[0].astype(np.float64), sigma)
    assert np.abs(got_f - ref_f).max() < 5e-4, f"GRAYS sigma={sigma}: max={np.abs(got_f - ref_f).max()}"

    src_16 = make_clip(vs.GRAY16, "full").std.CropAbs(width=160, height=112, left=160, top=64)
    got_16 = planes(dl(core.vszip.GaussBlur(src_16, sigma=[sigma])))[0]
    ref_16 = np.rint(_ref_gaussblur_2d(planes(src_16)[0].astype(np.float64), sigma))
    assert np.abs(got_16.astype(np.float64) - ref_16).max() <= 2.0


@pytest.mark.parametrize("geometry", ["odd", "tiny"])
def test_odd_and_tiny_geometries(core, vulkan_gpu, make_clip, geometry):
    sigmas = (1.0, 4.0, 8.0) if geometry == "odd" else (0.5,)
    for fmt in (vs.YUV420P16, vs.GRAYS, vs.RGBS):
        src = make_clip(fmt, geometry)
        for sig in sigmas:
            out = core.vszip.GaussBlur(src, sigma=[sig])
            assert_gpu_frame(out)
            for arr in planes(dl(out)):
                assert np.isfinite(arr).all()
    if geometry == "tiny":
        # Tiny plane (13x7) must reject sigma whose radius >= dimension.
        with pytest.raises(vs.Error, match="radius >= dimension"):
            core.vszip.GaussBlur(make_clip(vs.GRAYS, "tiny"), sigma=[4.0])


def test_constant_field_and_zero_copy_plane_skip(core, vulkan_gpu, make_clip):
    for fmt, col, tol in (
        (vs.GRAY8, [123], 0.0),
        (vs.GRAY16, [40000], 0.0),
        (vs.GRAYH, [0.375], 1e-3),
        (vs.GRAYS, [0.42], 1e-5),
    ):
        c = core.std.BlankClip(width=128, height=96, format=fmt, length=1, color=col)
        for sig in (1.5, 4.5, 9.0):
            arr = planes(dl(core.vszip.GaussBlur(c, sigma=[sig])))[0]
            assert np.allclose(arr, col[0], atol=tol), f"{fmt.name} sig={sig}"

    # Skipping chroma planes (`sigma=[2.0, 0.0, 0.0]`) must preserve U/V bit-exact.
    src = make_clip(vs.YUV420P16, "full").std.CropAbs(width=160, height=112, left=160, top=64)
    got = planes(dl(core.vszip.GaussBlur(src, sigma=[2.0, 0.0, 0.0])))
    orig = planes(src)
    assert not np.array_equal(got[0], orig[0])
    assert np.array_equal(got[1], orig[1])
    assert np.array_equal(got[2], orig[2])


def test_arg_guards(core, vulkan_gpu):
    c = core.std.BlankClip(width=64, height=64, format=vs.YUV420P16, length=1)
    with pytest.raises(vs.Error):
        core.vszip.GaussBlur(c, sigma=[-1.0])
    with pytest.raises(vs.Error):
        core.vszip.GaussBlur(c, sigma=[0.0, 0.0, 0.0])
    with pytest.raises(vs.Error):
        core.vszip.GaussBlur(c, sigma=[1.0, 1.0, 1.0, 1.0])
    c10 = core.std.BlankClip(width=64, height=64, format=vs.YUV420P10, length=1)
    with pytest.raises(vs.Error):
        core.vszip.GaussBlur(c10, sigma=[1.0])
