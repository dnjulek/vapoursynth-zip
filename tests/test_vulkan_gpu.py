"""Self-contained Vulkan GPU & dual CPU/GPU residency tests for `vszip`.

Covers:
1. API registration signatures (`vnode:all` for dual CPU+GPU, `vnode:gpu` for GPU-only).
2. Residency routing (CPU -> CPU, GPU -> GPU, mixed CPU+GPU rejected with explicit error).
3. Deep CPU-vs-GPU parity & GPU edge cases across all 9 dual filters:
   `DebandPlacebo`, `BilateralDirect`, `NNEDI3`, `EEDI3`, `EEDI3H`,
   `NLMeans`, `DFTTest`, `BM3D`, and `SSIMULACRA2`.
4. Full multi-filter Vulkan validation layer (`VS_VULKAN_VALIDATION=1`) subprocess check.

Dedicated GPU-only filter tests live in `test_gaussblur.py`, `test_fgrain.py`, and
`test_resample.py`. Every GPU test skips cleanly on headless hosts without Vulkan.
"""

from concurrent.futures import ThreadPoolExecutor
import os
import subprocess
import sys

import numpy as np
import pytest
import vapoursynth as vs

from conftest import _plugin_path
from helpers import assert_cpu_frame, assert_gpu_frame, dl, planes

DUAL_FILTERS = (
    "DebandPlacebo",
    "BilateralDirect",
    "NNEDI3",
    "EEDI3",
    "EEDI3H",
    "NLMeans",
    "DFTTest",
    "BM3D",
    "SSIMULACRA2",
)
GPU_ONLY_FILTERS = ("GaussBlur", "FGrain", "Resample")


def _sample(make_clip, fmt: int, w: int = 256, h: int = 160) -> vs.VideoNode:
    return make_clip(fmt, "full").std.CropAbs(width=w, height=h, left=160, top=64)


def test_gpu_and_dual_registration_signatures(core):
    if not hasattr(core.vszip, "GaussBlur"):
        pytest.skip("vszip built without Vulkan support (-Dvulkan=false)")
    by_name = {f.name: f for f in core.vszip.functions()}
    for name in DUAL_FILTERS:
        fn = by_name[name]
        assert ":vnode:all" in fn.signature, f"{name} signature missing vnode:all: {fn.signature}"
        assert fn.return_signature == "clip:vnode:all;", f"{name} return_signature: {fn.return_signature}"
    for name in GPU_ONLY_FILTERS:
        fn = by_name[name]
        assert ":vnode:gpu" in fn.signature, f"{name} signature missing vnode:gpu: {fn.signature}"
        assert fn.return_signature == "clip:vnode:gpu;", f"{name} return_signature: {fn.return_signature}"
    assert "BM3Dv2" not in by_name
    assert "VAggregate" not in by_name


def test_residency_routing_and_mixed_clip_rejection(core, vulkan_gpu, make_clip):
    cpu16 = _sample(make_clip, vs.YUV420P16, 128, 96)
    gpu16 = cpu16.std.GPUUpload()
    cpuf32 = _sample(make_clip, vs.YUV420PS, 128, 96)
    gpuf32 = cpuf32.std.GPUUpload()
    cpu_mask = _sample(make_clip, vs.GRAY8, 128, 96)
    gpu_mask = cpu_mask.std.GPUUpload()

    # Single-clip dual filter preserves residency.
    assert_cpu_frame(core.vszip.DebandPlacebo(cpu16))
    assert_gpu_frame(core.vszip.DebandPlacebo(gpu16))

    # GPU-only filter auto-uploads CPU inputs and returns GPU output.
    assert_gpu_frame(core.vszip.GaussBlur(cpu16, sigma=1.5))
    assert_gpu_frame(core.vszip.GaussBlur(gpu16, sigma=1.5))

    # Multi-clip dual filters must reject mixed CPU + GPU clips explicitly.
    for bad in (
        lambda: core.vszip.BilateralDirect(cpu16, ref=gpu16),
        lambda: core.vszip.BilateralDirect(gpu16, ref=cpu16),
        lambda: core.vszip.EEDI3(cpu16, field=1, sclip=gpu16),
        lambda: core.vszip.EEDI3(gpu16, field=1, mclip=cpu_mask),
        lambda: core.vszip.EEDI3H(cpu16, field=1, mclip=gpu_mask),
        lambda: core.vszip.NLMeans(cpu16, rclip=gpu16),
        lambda: core.vszip.NLMeans(gpu16, rclip=cpu16),
        lambda: core.vszip.BM3D(cpuf32, ref=gpuf32),
        lambda: core.vszip.BM3D(gpuf32, ref=cpuf32),
        lambda: core.vszip.SSIMULACRA2(cpu16, gpu16),
        lambda: core.vszip.SSIMULACRA2(gpu16, cpu16),
    ):
        with pytest.raises(vs.Error, match="cannot mix CPU and GPU"):
            bad()


# --- DebandPlacebo ------------------------------------------------------------


@pytest.mark.parametrize("fmt", [vs.YUV420P8, vs.YUV420P16, vs.YUV420PH, vs.YUV420PS, vs.RGB48], ids=lambda f: f.name)
def test_dual_deband_placebo_parity(core, vulkan_gpu, make_clip, fmt):
    cpu_in = _sample(make_clip, fmt)
    gpu_in = cpu_in.std.GPUUpload()
    kwargs = dict(iterations=[2, 1, 1], threshold=[4.0, 3.0, 3.0], radius=[12.0, 8.0, 8.0], grain=[3.0, 0.0, 0.0])
    cpu_out = core.vszip.DebandPlacebo(cpu_in, **kwargs)
    gpu_out = core.vszip.DebandPlacebo(gpu_in, **kwargs)
    assert_gpu_frame(gpu_out)
    tol = 1.0 if fmt in (vs.YUV420P8, vs.YUV420P16, vs.RGB48) else (2e-3 if fmt == vs.YUV420PH else 1e-4)
    for a, b in zip(planes(cpu_out), planes(dl(gpu_out))):
        diff = np.abs(a.astype(np.float64) - b.astype(np.float64))
        assert diff.max() <= tol, f"DebandPlacebo {fmt.name}: max={diff.max()}"


def test_dual_deband_placebo_dither_planes_and_geometry(core, vulkan_gpu, make_clip):
    # All 4 dither algorithms + dither=False on u8.
    cpu8 = _sample(make_clip, vs.YUV420P8, 160, 112)
    gpu8 = cpu8.std.GPUUpload()
    for algo in (0, 1, 2, 3):
        c = core.vszip.DebandPlacebo(cpu8, dither=True, dither_algo=algo)
        g = core.vszip.DebandPlacebo(gpu8, dither=True, dither_algo=algo)
        for a, b in zip(planes(c), planes(dl(g))):
            assert np.abs(a.astype(np.int32) - b.astype(np.int32)).max() <= 1
    c0 = core.vszip.DebandPlacebo(cpu8, dither=False)
    g0 = core.vszip.DebandPlacebo(gpu8, dither=False)
    for a, b in zip(planes(c0), planes(dl(g0))):
        assert np.abs(a.astype(np.int32) - b.astype(np.int32)).max() <= 1

    # Plane subset alias + empty planes passthrough + odd/tiny geometries.
    gpu16 = _sample(make_clip, vs.YUV420P16, 160, 112).std.GPUUpload()
    sub = core.vszip.DebandPlacebo(gpu16, planes=[0])
    assert_gpu_frame(sub)
    orig = planes(dl(gpu16))
    got = planes(dl(sub))
    assert np.array_equal(got[1], orig[1]) and np.array_equal(got[2], orig[2])

    pt = core.vszip.DebandPlacebo(gpu16, planes=[])
    assert_gpu_frame(pt)
    for a, b in zip(orig, planes(dl(pt))):
        assert np.array_equal(a, b)

    for geom in ("odd", "tiny"):
        c = make_clip(vs.YUV420P16, geom)
        g = core.vszip.DebandPlacebo(c.std.GPUUpload())
        for a, b in zip(planes(core.vszip.DebandPlacebo(c)), planes(dl(g))):
            assert np.abs(a.astype(np.int32) - b.astype(np.int32)).max() <= 1


# --- BilateralDirect ----------------------------------------------------------


@pytest.mark.parametrize("fmt", [vs.YUV420P8, vs.YUV420P16, vs.YUV420PH, vs.YUV420PS], ids=lambda f: f.name)
def test_dual_bilateral_direct_parity(core, vulkan_gpu, make_clip, fmt):
    cpu_in = _sample(make_clip, fmt)
    gpu_in = cpu_in.std.GPUUpload()
    cpu_ref = cpu_in.std.BoxBlur(hradius=1, vradius=1)
    gpu_ref = cpu_ref.std.GPUUpload()

    for ref_c, ref_g in ((None, None), (cpu_ref, gpu_ref)):
        kw = dict(sigma_spatial=[2.5, 1.5, 1.5], sigma_color=[0.04, 0.03, 0.03], planes=[0, 1])
        cpu_out = core.vszip.BilateralDirect(cpu_in, ref=ref_c, **kw)
        gpu_out = core.vszip.BilateralDirect(gpu_in, ref=ref_g, **kw)
        assert_gpu_frame(gpu_out)
        cp = planes(cpu_out)
        gp = planes(dl(gpu_out))
        assert np.array_equal(cp[2], gp[2])
        tol = 2.0 if fmt == vs.YUV420P8 else (128.0 if fmt == vs.YUV420P16 else 4e-3)
        for p in (0, 1):
            diff = np.abs(cp[p].astype(np.float64) - gp[p].astype(np.float64))
            assert diff.mean() <= tol * 0.15 and diff.max() <= tol


def test_dual_bilateral_direct_smem_vs_global_and_geometry(core, vulkan_gpu, make_clip):
    gpu16 = _sample(make_clip, vs.YUV420P16, 160, 112).std.GPUUpload()
    sm = core.vszip.BilateralDirect(gpu16, sigma_spatial=[3.0], sigma_color=[0.03], use_shared_memory=True)
    gl = core.vszip.BilateralDirect(gpu16, sigma_spatial=[3.0], sigma_color=[0.03], use_shared_memory=False)
    for a, b in zip(planes(dl(sm)), planes(dl(gl))):
        assert np.abs(a.astype(np.int32) - b.astype(np.int32)).max() <= 1

    # Large radius hitting global path + empty planes passthrough + odd/tiny geometry.
    big = core.vszip.BilateralDirect(gpu16, sigma_spatial=[6.0], sigma_color=[0.04], radius=[20], planes=[0])
    assert_gpu_frame(big)
    pt = core.vszip.BilateralDirect(gpu16, planes=[])
    for a, b in zip(planes(dl(gpu16)), planes(dl(pt))):
        assert np.array_equal(a, b)
    for geom in ("odd", "tiny"):
        g = core.vszip.BilateralDirect(make_clip(vs.GRAYS, geom).std.GPUUpload(), sigma_spatial=[2.0], sigma_color=[0.03])
        assert np.isfinite(planes(dl(g))[0]).all()


# --- NNEDI3 -------------------------------------------------------------------


@pytest.mark.parametrize("fmt", [vs.YUV420P8, vs.YUV420P16, vs.YUV420PH, vs.YUV420PS], ids=lambda f: f.name)
@pytest.mark.parametrize("dh", [False, True])
def test_dual_nnedi3_parity(core, vulkan_gpu, make_clip, fmt, dh):
    cpu_in = _sample(make_clip, fmt, 160, 120)
    gpu_in = cpu_in.std.GPUUpload()
    kw = dict(field=1, dh=dh, nsize=6, nns=1, qual=1, pscrn=2)
    cpu_out = core.vszip.NNEDI3(cpu_in, **kw)
    gpu_out = core.vszip.NNEDI3(gpu_in, **kw)
    assert_gpu_frame(gpu_out)
    tol = 1.0 if fmt == vs.YUV420P8 else (32.0 if fmt == vs.YUV420P16 else (4e-3 if fmt == vs.YUV420PH else 1e-3))
    for a, b in zip(planes(cpu_out), planes(dl(gpu_out))):
        diff = np.abs(a.astype(np.float64) - b.astype(np.float64))
        assert diff.max() <= tol, f"NNEDI3 {fmt.name} dh={dh}: max={diff.max()}"


def test_dual_nnedi3_modes_and_double_rate(core, vulkan_gpu, make_clip):
    cpu16 = _sample(make_clip, vs.YUV420P16, 128, 96)
    gpu16 = cpu16.std.GPUUpload()
    # Double-rate field=2/3 (dh=False), dh=True with pscrn=1, pscrn=0 + qual=2, and plane-0-only alias.
    for kw in (
        dict(field=2, dh=False, nsize=6, nns=0, pscrn=2),
        dict(field=3, dh=False, nsize=4, nns=1, pscrn=1),
        dict(field=1, dh=True, nsize=4, nns=1, pscrn=1),
        dict(field=0, dh=False, nsize=0, nns=0, qual=2, pscrn=0, planes=[0]),
    ):
        c = core.vszip.NNEDI3(cpu16, **kw)
        g = core.vszip.NNEDI3(gpu16, **kw)
        assert c.num_frames == g.num_frames
        assert (c.width, c.height) == (g.width, g.height)
        for fn in range(c.num_frames):
            cp, gp = planes(c, fn), planes(dl(g), fn)
            for p, (a, b) in enumerate(zip(cp, gp)):
                if kw.get("planes") == [0] and p > 0:
                    assert np.array_equal(a, b)
                else:
                    assert np.abs(a.astype(np.int32) - b.astype(np.int32)).max() <= 32


# --- EEDI3 / EEDI3H -----------------------------------------------------------


@pytest.mark.parametrize("horizontal", [False, True])
@pytest.mark.parametrize("fmt", [vs.YUV420P8, vs.YUV420P16, vs.YUV420PS], ids=lambda f: f.name)
def test_dual_eedi3_parity(core, vulkan_gpu, make_clip, horizontal, fmt):
    cpu_in = _sample(make_clip, fmt, 160, 120)
    gpu_in = cpu_in.std.GPUUpload()
    fn = core.vszip.EEDI3H if horizontal else core.vszip.EEDI3
    kw = dict(field=1, dh=False, alpha=0.2, beta=0.25, gamma=20.0, nrad=2, mdis=12, hp=0, vcheck=2)
    cpu_out = fn(cpu_in, **kw)
    gpu_out = fn(gpu_in, **kw)
    assert_gpu_frame(gpu_out)
    for a, b in zip(planes(cpu_out), planes(dl(gpu_out))):
        diff = np.abs(a.astype(np.float64) - b.astype(np.float64))
        if fmt == vs.YUV420PS:
            assert diff.max() <= 1e-4, f"EEDI3(h={horizontal}) {fmt.name}: max={diff.max()}"
        elif fmt == vs.YUV420P8:
            assert diff.mean() <= 0.1 and np.percentile(diff, 99) <= 1.0
        else:
            assert diff.mean() <= 5.0 and np.percentile(diff, 99) <= 32.0


def test_dual_eedi3_hp_mdis40_dh_sclip_mclip(core, vulkan_gpu, make_clip):
    cpu_f = _sample(make_clip, vs.YUV420PS, 128, 96)
    gpu_f = cpu_f.std.GPUUpload()
    sclip_c = cpu_f.std.BoxBlur(hradius=1, vradius=1)
    sclip_g = sclip_c.std.GPUUpload()
    mclip_c = core.std.BlankClip(width=128, height=96, format=vs.GRAY8, length=1, color=[255])
    mclip_g = mclip_c.std.GPUUpload()

    # hp=1 + mdis=24 (m40 tier) + sclip + mclip on both EEDI3 and EEDI3H.
    for fn in (core.vszip.EEDI3, core.vszip.EEDI3H):
        kw = dict(field=0, dh=False, nrad=3, mdis=24, hp=1, vcheck=2)
        c = fn(cpu_f, sclip=sclip_c, mclip=mclip_c, **kw)
        g = fn(gpu_f, sclip=sclip_g, mclip=mclip_g, **kw)
        assert_gpu_frame(g)
        for a, b in zip(planes(c), planes(dl(g))):
            assert np.abs(a - b).max() <= 5e-4

    # dh=True (field=1) + double-rate field=2 (dh=False).
    c_dh = core.vszip.EEDI3(cpu_f, field=1, dh=True, mdis=12, nrad=2, vcheck=0)
    g_dh = core.vszip.EEDI3(gpu_f, field=1, dh=True, mdis=12, nrad=2, vcheck=0)
    assert c_dh.height == g_dh.height == 192
    for a, b in zip(planes(c_dh), planes(dl(g_dh))):
        assert np.abs(a - b).max() <= 5e-4

    c_dr = core.vszip.EEDI3(cpu_f, field=2, dh=False, mdis=12, nrad=2, vcheck=0)
    g_dr = core.vszip.EEDI3(gpu_f, field=2, dh=False, mdis=12, nrad=2, vcheck=0)
    assert c_dr.num_frames == g_dr.num_frames == 2
    for a, b in zip(planes(c_dr, 1), planes(dl(g_dr), 1)):
        assert np.abs(a - b).max() <= 5e-4


# --- NLMeans ------------------------------------------------------------------


@pytest.mark.parametrize("fmt", [vs.YUV420P8, vs.YUV420P16, vs.YUV420PH, vs.YUV420PS], ids=lambda f: f.name)
def test_dual_nlmeans_parity(core, vulkan_gpu, make_clip, fmt):
    cpu_in = _sample(make_clip, fmt, 160, 120)
    gpu_in = cpu_in.std.GPUUpload()
    kw = dict(d=0, a=2, s=2, h=1.5, channels="Y")
    cpu_out = core.vszip.NLMeans(cpu_in, **kw)
    gpu_out = core.vszip.NLMeans(gpu_in, **kw)
    assert_gpu_frame(gpu_out)
    cp = planes(cpu_out)
    gp = planes(dl(gpu_out))
    assert np.array_equal(cp[1], gp[1]) and np.array_equal(cp[2], gp[2])
    tol = 1.0 if fmt == vs.YUV420P8 else (2.0 if fmt == vs.YUV420P16 else (4e-3 if fmt == vs.YUV420PH else 2e-4))
    assert np.abs(cp[0].astype(np.float64) - gp[0].astype(np.float64)).max() <= tol


def test_dual_nlmeans_temporal_channels_wmode_rclip_and_split(core, vulkan_gpu, make_clip, make_temporal_clip):
    # Temporal d=1, UV channels, wmode=1/2/3, rclip, RGB, and large a=10 (split fallback path).
    tc = make_temporal_clip(vs.YUV420PS, "full").std.CropAbs(width=128, height=96, left=160, top=64)
    tg = tc.std.GPUUpload()
    rc = tc.std.BoxBlur(hradius=1, vradius=1)
    rg = rc.std.GPUUpload()

    for kw in (
        dict(d=1, a=2, s=2, h=1.8, channels="Y", wmode=0),
        dict(d=0, a=2, s=2, h=1.5, channels="UV", wmode=1),
        dict(d=0, a=2, s=2, h=1.5, channels="Y", wmode=2),
        dict(d=0, a=2, s=2, h=1.5, channels="Y", wmode=3),
        dict(d=0, a=10, s=2, h=1.5, channels="Y", wmode=0),
    ):
        c = core.vszip.NLMeans(tc, rclip=rc if kw["d"] == 0 and kw["wmode"] == 1 else None, **kw)
        g = core.vszip.NLMeans(tg, rclip=rg if kw["d"] == 0 and kw["wmode"] == 1 else None, **kw)
        assert_gpu_frame(g, 1)
        for a, b in zip(planes(c, 1), planes(dl(g), 1)):
            diff = np.abs(a - b)
            if kw["a"] > 8:
                assert diff.mean() <= 2e-4 and np.percentile(diff, 99) <= 5e-4
            else:
                assert diff.max() <= 3e-4, f"NLMeans {kw}: max={diff.max()}"

    rgb_c = _sample(make_clip, vs.RGBS, 128, 96)
    rgb_g = rgb_c.std.GPUUpload()
    for a, b in zip(
        planes(core.vszip.NLMeans(rgb_c, d=0, a=2, s=2, h=1.5, channels="RGB")),
        planes(dl(core.vszip.NLMeans(rgb_g, d=0, a=2, s=2, h=1.5, channels="RGB"))),
    ):
        assert np.abs(a - b).max() <= 3e-4


# --- DFTTest ------------------------------------------------------------------


@pytest.mark.parametrize("fmt", [vs.YUV420P8, vs.YUV420P16, vs.YUV420PS], ids=lambda f: f.name)
def test_dual_dfttest_parity(core, vulkan_gpu, make_clip, fmt):
    cpu_in = _sample(make_clip, fmt)
    gpu_in = cpu_in.std.GPUUpload()
    kw = dict(ftype=0, sigma=6.0, sbsize=16, sosize=12, tbsize=1, planes=[0])
    cpu_out = core.vszip.DFTTest(cpu_in, **kw)
    gpu_out = core.vszip.DFTTest(gpu_in, **kw)
    assert_gpu_frame(gpu_out)
    cp = planes(cpu_out)
    gp = planes(dl(gpu_out))
    assert np.array_equal(cp[1], gp[1]) and np.array_equal(cp[2], gp[2])
    tol = 1.0 if fmt == vs.YUV420P8 else (3.0 if fmt == vs.YUV420P16 else 2e-4)
    assert np.abs(cp[0].astype(np.float64) - gp[0].astype(np.float64)).max() <= tol


def test_dual_dfttest_temporal_ftypes_and_slocation(core, vulkan_gpu, make_temporal_clip):
    tc = make_temporal_clip(vs.YUV420PS, "full").std.CropAbs(width=160, height=112, left=160, top=64)
    tg = tc.std.GPUUpload()
    for kw in (
        dict(ftype=0, sigma=6.0, tbsize=3, planes=[0]),
        dict(ftype=1, sigma=6.0, tbsize=1, planes=[0]),
        dict(ftype=2, sigma=6.0, tbsize=1, planes=[0]),
        dict(ftype=3, sigma=6.0, sigma2=12.0, pmin=1.0, pmax=50.0, tbsize=1, planes=[0]),
        dict(ftype=0, slocation=[0.0, 4.0, 0.5, 8.0, 1.0, 2.0], tbsize=1, planes=[0]),
    ):
        c = core.vszip.DFTTest(tc, **kw)
        g = core.vszip.DFTTest(tg, **kw)
        assert_gpu_frame(g, 1)
        assert np.abs(planes(c, 1)[0] - planes(dl(g), 1)[0]).max() <= 3e-4, f"DFTTest {kw}"


# --- BM3D ---------------------------------------------------------------------


@pytest.mark.parametrize("radius", [0, 1, 2])
def test_dual_bm3d_parity(core, vulkan_gpu, make_clip, radius):
    base = _sample(make_clip, vs.YUV420PS, 192, 128)
    frames = [base.std.BoxBlur(hradius=i, vradius=i) if i > 0 else base for i in range(5)]
    cpu_in = core.std.Splice(frames)
    gpu_in = cpu_in.std.GPUUpload()
    kw = dict(sigma=[4.0, 2.0, 2.0], radius=radius, block_step=[8, 8, 8], bm_range=[9, 9, 9])
    cpu_out = core.vszip.BM3D(cpu_in, **kw)
    gpu_out = core.vszip.BM3D(gpu_in, **kw)
    assert_gpu_frame(gpu_out, 2)
    assert cpu_out.height == gpu_out.height == cpu_in.height
    for a, b in zip(planes(cpu_out, 2), planes(dl(gpu_out), 2)):
        diff = np.abs(a.astype(np.float64) - b.astype(np.float64))
        if radius == 0:
            assert diff.max() <= 5e-4, f"BM3D radius=0: max={diff.max()}"
        else:
            assert diff.mean() <= 2e-3 and diff.max() <= 0.05


def test_dual_bm3d_ref_transforms_and_fast_fused(core, vulkan_gpu, make_clip):
    base444 = _sample(make_clip, vs.YUV444PS, 160, 112)
    cpu_in = core.std.Splice([base444, base444.std.BoxBlur(hradius=1, vradius=1), base444.std.BoxBlur(hradius=2, vradius=2)])
    gpu_in = cpu_in.std.GPUUpload()

    # Basic + final (ref) pass parity with chroma=True on YUV444PS.
    ref_c = core.vszip.BM3D(cpu_in, sigma=[4.0, 2.0, 2.0], radius=0, chroma=True)
    ref_g = core.vszip.BM3D(gpu_in, sigma=[4.0, 2.0, 2.0], radius=0, chroma=True)
    fin_c = core.vszip.BM3D(cpu_in, ref=ref_c, sigma=[4.0, 2.0, 2.0], radius=0, chroma=True)
    fin_g = core.vszip.BM3D(gpu_in, ref=ref_g, sigma=[4.0, 2.0, 2.0], radius=0, chroma=True)
    for a, b in zip(planes(fin_c, 1), planes(dl(fin_g), 1)):
        assert np.abs(a - b).max() <= 2e-3

    # Alternative bm_error_s & transforms.
    for bm_err, t2d in (("sad", "haar"), ("zssd", "wht"), ("zsad", "bior1.5")):
        c = core.vszip.BM3D(cpu_in[:1], sigma=[3.0, 0.0, 0.0], bm_error_s=[bm_err], transform_2d_s=[t2d])
        g = core.vszip.BM3D(gpu_in[:1], sigma=[3.0, 0.0, 0.0], bm_error_s=[bm_err], transform_2d_s=[t2d])
        diff = np.abs(planes(c)[0] - planes(dl(g))[0])
        assert diff.mean() <= 5e-4 and np.percentile(diff, 99) <= 5e-3, f"BM3D {bm_err}/{t2d}: mean={diff.mean()}"

    # GPU fast_fused=True vs fast_fused=False self-parity on radius=1.
    ff_t = core.vszip.BM3D(gpu_in, sigma=[4.0, 0.0, 0.0], radius=1, fast_fused=True)
    ff_f = core.vszip.BM3D(gpu_in, sigma=[4.0, 0.0, 0.0], radius=1, fast_fused=False)
    assert np.array_equal(planes(dl(ff_t), 1)[0], planes(dl(ff_f), 1)[0])


# --- SSIMULACRA2 --------------------------------------------------------------


@pytest.mark.parametrize(
    "fmt",
    [
        vs.RGB24,
        vs.RGB30,
        vs.RGB48,
        vs.RGBS,
        vs.YUV420P8,
        vs.YUV420P10,
        vs.YUV420P16,
        vs.YUV420PS,
        vs.YUV422P10,
        vs.YUV444P16,
        vs.YUV440P8,
        vs.GRAY8,
        vs.GRAY16,
    ],
    ids=lambda f: f.name,
)
def test_dual_ssimulacra2_all_formats_parity(core, vulkan_gpu, make_clip, fmt):
    ref_cpu = _sample(make_clip, fmt)
    dist_cpu = ref_cpu.std.BoxBlur(hradius=1, vradius=1)
    ref_gpu = ref_cpu.std.GPUUpload()
    dist_gpu = dist_cpu.std.GPUUpload()

    cpu_s = core.vszip.SSIMULACRA2(ref_cpu, dist_cpu).get_frame(0).props["SSIMULACRA2"]
    gpu_out = core.vszip.SSIMULACRA2(ref_gpu, dist_gpu)
    with gpu_out.get_frame(0) as f:
        gpu_s = f.props["SSIMULACRA2"]
        with pytest.raises(vs.Error, match="GPU resident"):
            _ = f[0]
    assert abs(gpu_s - cpu_s) <= 2e-3, f"SSIMULACRA2 {fmt.name}: gpu={gpu_s} cpu={cpu_s}"
    assert core.vszip.SSIMULACRA2(ref_gpu, ref_gpu).get_frame(0).props["SSIMULACRA2"] == pytest.approx(100.0, abs=1e-4)


@pytest.mark.filterwarnings("ignore:.*_ColorRange.*:DeprecationWarning")
def test_dual_ssimulacra2_props_mixed_formats_boundaries_and_threads(core, vulkan_gpu, make_clip):
    # Frame props: _Matrix (1,4,5,6,7,9), _Range (0,1), _ChromaLocation (0,1,2,5), legacy _ColorRange, _Transfer=8.
    base = _sample(make_clip, vs.YUV420P16)
    for mat, loc, rng in ((1, 0, 0), (4, 1, 1), (5, 2, 0), (6, 5, 1), (7, 0, 0), (9, 2, 1)):
        rc = base.std.SetFrameProps(_Matrix=mat, _ChromaLocation=loc, _Range=rng)
        dc = rc.std.BoxBlur(hradius=1, vradius=1)
        cs = core.vszip.SSIMULACRA2(rc, dc).get_frame(0).props["SSIMULACRA2"]
        gs = core.vszip.SSIMULACRA2(rc.std.GPUUpload(), dc.std.GPUUpload()).get_frame(0).props["SSIMULACRA2"]
        assert abs(gs - cs) <= 2e-3, f"mat={mat} loc={loc} rng={rng}: gpu={gs} cpu={cs}"

    # Legacy _ColorRange.
    legacy = base.std.RemoveFrameProps(["_Range", "_ColorRange"]).std.SetFrameProps(_ColorRange=0)
    legacy_d = legacy.std.BoxBlur(hradius=1, vradius=1)
    assert abs(
        core.vszip.SSIMULACRA2(legacy.std.GPUUpload(), legacy_d.std.GPUUpload()).get_frame(0).props["SSIMULACRA2"]
        - core.vszip.SSIMULACRA2(legacy, legacy_d).get_frame(0).props["SSIMULACRA2"]
    ) <= 2e-3

    # Linear transfer (_Transfer=8) + mixed ref/dist formats + bit-exact mega vs 2-stage self-parity.
    rgbs = _sample(make_clip, vs.RGBS).std.SetFrameProps(_Transfer=8)
    rgbs_d = rgbs.std.BoxBlur(hradius=1, vradius=1)
    assert abs(
        core.vszip.SSIMULACRA2(rgbs.std.GPUUpload(), rgbs_d.std.GPUUpload()).get_frame(0).props["SSIMULACRA2"]
        - core.vszip.SSIMULACRA2(rgbs, rgbs_d).get_frame(0).props["SSIMULACRA2"]
    ) <= 2e-3

    mix_d = base.std.BoxBlur(hradius=1, vradius=1).resize.Bicubic(format=vs.RGBS)
    assert abs(
        core.vszip.SSIMULACRA2(base.std.GPUUpload(), mix_d.std.GPUUpload()).get_frame(0).props["SSIMULACRA2"]
        - core.vszip.SSIMULACRA2(base, mix_d).get_frame(0).props["SSIMULACRA2"]
    ) <= 2e-3

    ref8 = _sample(make_clip, vs.YUV420P8).std.SetFrameProps(_Matrix=1, _Range=0)
    dist8 = ref8.std.BoxBlur(hradius=1, vradius=1)
    dist16 = dist8.std.Expr("x 256 *", format=vs.YUV420P16).std.SetFrameProps(_Matrix=1, _Range=0)
    s_mega = core.vszip.SSIMULACRA2(ref8.std.GPUUpload(), dist8.std.GPUUpload()).get_frame(0).props["SSIMULACRA2"]
    s_2stg = core.vszip.SSIMULACRA2(ref8.std.GPUUpload(), dist16.std.GPUUpload()).get_frame(0).props["SSIMULACRA2"]
    assert s_mega == s_2stg

    # Scale boundaries (<113 -> <6 scales, >=113 -> 6 scales) and tiny 1x1.
    for w, h in ((1, 1), (13, 9), (112, 112), (113, 113)):
        rc = make_clip(vs.RGB24, "full").std.CropAbs(width=w, height=h, left=100, top=50)
        dc = rc.std.BoxBlur(hradius=1, vradius=1) if (w >= 4 and h >= 4) else rc.std.Invert()
        cs = core.vszip.SSIMULACRA2(rc, dc).get_frame(0).props["SSIMULACRA2"]
        gs = core.vszip.SSIMULACRA2(rc.std.GPUUpload(), dc.std.GPUUpload()).get_frame(0).props["SSIMULACRA2"]
        assert abs(gs - cs) <= 3e-3, f"{w}x{h}: gpu={gs} cpu={cs}"

    # 8-thread concurrent GPU readback determinism.
    frames = [base.std.Crop(left=i * 2, right=(16 - i * 2)) for i in range(8)]
    ref_seq = core.std.Splice(frames).std.GPUUpload()
    dist_seq = core.vszip.GaussBlur(ref_seq, sigma=[1.2])
    out_serial = core.vszip.SSIMULACRA2(ref_seq, dist_seq)
    serial = [out_serial.get_frame(i).props["SSIMULACRA2"] for i in range(8)]
    out_par = core.vszip.SSIMULACRA2(ref_seq, dist_seq)
    order = [7, 2, 5, 0, 6, 1, 4, 3, 7, 0]
    with ThreadPoolExecutor(max_workers=8) as pool:
        par = list(pool.map(lambda n: out_par.get_frame(n).props["SSIMULACRA2"], order))
    for n, val in zip(order, par):
        assert val == serial[n]


# --- Vulkan Validation Layers (all 12 GPU filters) ----------------------------


def test_vulkan_validation_layers_clean(vulkan_gpu):
    lib = _plugin_path().resolve()
    script = f"""
import vapoursynth as vs
core = vs.core
core.std.LoadPlugin({str(lib)!r})

# Chain all 12 Vulkan GPU filters under VK_LAYER_KHRONOS_validation.
src16 = core.std.BlankClip(width=192, height=128, format=vs.YUV420P16, length=3, color=[30000, 32768, 32768]).std.GPUUpload()
c = core.vszip.GaussBlur(src16, sigma=[1.5, 0.8, 0.8])
c = core.vszip.DebandPlacebo(c, iterations=[1], threshold=[3.0], radius=[12.0], grain=[2.0])
c = core.vszip.BilateralDirect(c, sigma_spatial=[2.0], sigma_color=[0.03], ref=src16)
c = core.vszip.NLMeans(c, d=1, a=2, s=2, h=1.2)
c = core.vszip.DFTTest(c, sigma=4.0, tbsize=3)
c = core.vszip.NNEDI3(c, field=1, dh=False, nsize=6, nns=0, pscrn=2)
c = core.vszip.EEDI3(c, field=1, dh=False, mdis=12, nrad=2, vcheck=2, sclip=src16)
c = core.vszip.EEDI3H(c, field=1, dh=False, mdis=12, nrad=2, vcheck=0)
c = core.vszip.Resample(c, width=128, height=96, filter="ewa_lanczos")
_ = c.std.GPUDownload().get_frame(1)

# SSIMULACRA2: fused mega path + mixed-format 2-stage path + <6-scale GRAY path.
assert core.vszip.SSIMULACRA2(src16[:1], src16[:1]).get_frame(0).props["SSIMULACRA2"] == 100.0
rgb = core.std.BlankClip(width=192, height=128, format=vs.RGBS, length=1, color=[0.5, 0.4, 0.3]).std.GPUUpload()
assert core.vszip.SSIMULACRA2(src16[:1], rgb).get_frame(0).props["SSIMULACRA2"] < 100.0
g64 = core.std.BlankClip(width=64, height=64, format=vs.GRAY16, length=1, color=[20000]).std.GPUUpload()
assert core.vszip.SSIMULACRA2(g64, g64).get_frame(0).props["SSIMULACRA2"] == 100.0

# Float32-only BM3D (spatial + temporal + ref) and FGrain (mode=0 + mode=1).
srcf = core.std.BlankClip(width=128, height=96, format=vs.YUV420PS, length=3, color=[0.4, 0.0, 0.0]).std.GPUUpload()
b0 = core.vszip.BM3D(srcf, sigma=[3.0, 0.0, 0.0], radius=0)
b1 = core.vszip.BM3D(srcf, ref=b0, sigma=[3.0, 0.0, 0.0], radius=1)
_ = b1.std.GPUDownload().get_frame(1)
fg0 = core.vszip.FGrain(srcf.std.ShufflePlanes(0, vs.GRAY), sigma=0.6, seed=7, mode=0)
fg1 = core.vszip.FGrain(srcf.std.ShufflePlanes(0, vs.GRAY), sigma=0.6, seed=7, mode=1)
_ = fg0.std.GPUDownload().get_frame(0)
_ = fg1.std.GPUDownload().get_frame(0)
print("OK")
"""
    env = os.environ.copy()
    env["VS_VULKAN_VALIDATION"] = "1"
    r = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, env=env, timeout=120)
    assert r.returncode == 0 and "OK" in r.stdout, f"rc={r.returncode}\nstdout={r.stdout}\nstderr={r.stderr}"
    for bad in ("Validation Error", "Validation Warning", "Vulkan error:", "Vulkan warning:", "VUID-"):
        assert bad not in r.stderr, f"Vulkan validation message ({bad}):\n{r.stderr}"
