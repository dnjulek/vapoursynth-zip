"""Self-contained tests for `vszip.FGrain` (Vulkan GPU-only)."""

import numpy as np
import pytest
import vapoursynth as vs

from helpers import assert_gpu_frame, dl, planes


@pytest.mark.parametrize("mode", [0, 1])
def test_determinism_seed_and_temporal_independence(core, vulkan_gpu, mode):
    src = core.std.BlankClip(width=160, height=120, format=vs.GRAYS, length=3, color=[0.5])
    a = core.vszip.FGrain(src, num_iterations=400, grain_radius_mean=0.1, sigma=0.8, seed=42, mode=mode)
    b = core.vszip.FGrain(src, num_iterations=400, grain_radius_mean=0.1, sigma=0.8, seed=42, mode=mode)
    c = core.vszip.FGrain(src, num_iterations=400, grain_radius_mean=0.1, sigma=0.8, seed=99, mode=mode)
    assert_gpu_frame(a)

    a0, a1 = planes(dl(a), 0)[0], planes(dl(a), 1)[0]
    b0 = planes(dl(b), 0)[0]
    c0 = planes(dl(c), 0)[0]

    assert np.isfinite(a0).all()
    assert np.array_equal(a0, b0), f"mode={mode} same seed not bit-exact"
    assert np.array_equal(a0, a1), f"mode={mode} static seed should repeat deterministically across identical frames"
    assert not np.array_equal(a0, c0), f"mode={mode} different seeds produced identical grain"
    assert abs(float(a0.mean()) - 0.5) < 0.05


def test_radius_std_and_sigma_response(core, vulkan_gpu):
    src = core.std.BlankClip(width=160, height=120, format=vs.GRAYS, length=1, color=[0.5])

    # Higher grain_radius_mean produces visibly coarser (higher-variance) grain.
    fine = planes(dl(core.vszip.FGrain(src, num_iterations=400, grain_radius_mean=0.05, sigma=0.8, seed=7, mode=0)))[0]
    coarse = planes(dl(core.vszip.FGrain(src, num_iterations=400, grain_radius_mean=0.25, sigma=0.8, seed=7, mode=0)))[0]
    assert np.isfinite(fine).all() and np.isfinite(coarse).all()
    assert coarse.std() > fine.std()

    # Non-zero grain_radius_std and sigma=0 (no PSF blur) both produce finite, bounded output.
    for kw in (
        dict(grain_radius_mean=0.15, grain_radius_std=0.05, sigma=0.8, mode=0),
        dict(grain_radius_mean=0.15, grain_radius_std=0.05, sigma=0.8, mode=1),
        dict(grain_radius_mean=0.1, grain_radius_std=0.0, sigma=0.0, mode=0),
        dict(grain_radius_mean=0.1, grain_radius_std=0.0, sigma=0.0, mode=1),
    ):
        arr = planes(dl(core.vszip.FGrain(src, num_iterations=200, seed=11, **kw)))[0]
        assert np.isfinite(arr).all()
        assert arr.min() >= -1e-5 and arr.max() <= 1.0 + 1e-5


@pytest.mark.parametrize("geometry", ["odd", "tiny"])
@pytest.mark.parametrize("mode", [0, 1])
def test_odd_and_tiny_geometries(core, vulkan_gpu, make_clip, geometry, mode):
    src = make_clip(vs.GRAYS, geometry)
    out = core.vszip.FGrain(src.std.GPUUpload(), num_iterations=100, sigma=0.8, seed=3, mode=mode)
    assert_gpu_frame(out)
    arr = planes(dl(out))[0]
    assert np.isfinite(arr).all()


def test_black_and_white_extrema_and_arg_guards(core, vulkan_gpu):
    black = core.std.BlankClip(width=64, height=64, format=vs.GRAYS, length=1, color=[0.0])
    white = core.std.BlankClip(width=64, height=64, format=vs.GRAYS, length=1, color=[1.0])
    b_arr = planes(dl(core.vszip.FGrain(black, num_iterations=100, mode=0)))[0]
    assert np.isfinite(b_arr).all() and float(b_arr.mean()) < 0.01 and float(b_arr.min()) >= -1e-5
    w_arr = planes(dl(core.vszip.FGrain(white, num_iterations=100, mode=0)))[0]
    assert np.isfinite(w_arr).all() and float(w_arr.mean()) > 0.95 and float(w_arr.max()) <= 1.0 + 1e-5

    g8 = core.std.BlankClip(width=64, height=64, format=vs.GRAY8, length=1)
    y32 = core.std.BlankClip(width=64, height=64, format=vs.YUV420PS, length=1)
    for bad in (
        lambda: core.vszip.FGrain(g8),
        lambda: core.vszip.FGrain(y32),
        lambda: core.vszip.FGrain(black, num_iterations=0),
        lambda: core.vszip.FGrain(black, grain_radius_mean=0.0),
        lambda: core.vszip.FGrain(black, grain_radius_mean=-0.1),
        lambda: core.vszip.FGrain(black, grain_radius_std=-0.1),
        lambda: core.vszip.FGrain(black, sigma=-0.5),
        lambda: core.vszip.FGrain(black, mode=2),
    ):
        with pytest.raises(vs.Error):
            bad()
