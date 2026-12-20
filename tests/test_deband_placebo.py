"""DebandPlacebo (CPU SIMD port of libplacebo / vszipvk.Deband) tests.

Contract (src/vapoursynth/deband_placebo.zig, src/filters/deband_placebo.zig):
- Constant format 8-16 bit integer (native peak = (1<<bits)-1), 16-bit half float
  (RTZ matching GPU), and 32-bit float across Gray/YUV/RGB.
- Unprocessed planes are aliased zero-copy; `planes=[]` passes through the input node.
- Dithering (`dither=True`, `dither_algo` in 0..3) applies only on u8 first processed
  plane (`r == 0`), matching vszipvk.Deband / vs-placebo.
- Deterministic pure-SIMD math (30-bit integer-quadrant sinCosFromU32 + scalar tail
  parity) guarantees byte-identical output across FMA targets (AVX2 haswell and
  AVX-512 znver4-sse4a).
"""

import hashlib
import math
from pathlib import Path

import numpy as np
import pytest
import vapoursynth as vs

from golden import Case, grid, sweep
from helpers import assert_same_clip, diff, props

CASES = (
    sweep(
        base_fmt=vs.YUV420P16,
        base_args={},
        formats=[
            vs.GRAY8,
            vs.GRAY10,
            vs.GRAY16,
            vs.GRAYH,
            vs.GRAYS,
            vs.YUV420P8,
            vs.YUV420P10,
            vs.YUV420P16,
            vs.YUV420PS,
            vs.YUV444P16,
            vs.RGB24,
            vs.RGBS,
        ],
        args=(
            grid(iterations=[0, 2, 3, 4])
            + [
                dict(grain=0.0),
                dict(iterations=3, threshold=4.5, radius=12.0, grain=6.0),
                dict(iterations=[1, 2, 0], threshold=[3.0, 5.0, 2.0], radius=[16.0, 8.0, 4.0], grain=[4.0, 0.0, 2.0]),
                dict(planes=[0]),
                dict(planes=[1, 2]),
            ]
        ),
        geometries=["odd"],
    )
    + [
        Case(vs.YUV420P8, args=dict(dither=False)),
        Case(vs.YUV420P8, args=dict(dither=True, dither_algo=0)),
        Case(vs.YUV420P8, args=dict(dither=True, dither_algo=1)),
        Case(vs.YUV420P8, args=dict(dither=True, dither_algo=2)),
        Case(vs.YUV420P8, args=dict(dither=True, dither_algo=3)),
        Case(vs.YUV420P8, args=dict(iterations=0, grain=4.0, dither=True, dither_algo=0)),
        Case(vs.GRAYH, args=dict(iterations=2, threshold=4.0, radius=12.0, grain=5.0)),
    ]
)


@pytest.mark.parametrize("case", CASES, ids=str)
def test_golden_deband_placebo(golden, make_clip, case):
    src = make_clip(case.fmt, case.geometry)
    is_float = vs.core.get_video_format(case.fmt).sample_type == vs.FLOAT
    golden.check(
        "deband_placebo",
        case,
        src.vszip.DebandPlacebo(**case.args),
        extrema_abs=1e-5 if is_float else 1,
        avg_abs=1e-7,
    )


# --- behavioral contract ----------------------------------------------------


def test_passthrough_empty_planes(make_clip):
    src = make_clip(vs.YUV420P16)
    assert_same_clip(src.vszip.DebandPlacebo(planes=[]), src)


@pytest.mark.parametrize("fmt", [vs.GRAY8, vs.GRAY10, vs.GRAY16, vs.GRAYH, vs.GRAYS])
def test_passthrough_zero_iter_zero_grain(make_clip, fmt):
    src = make_clip(fmt)
    assert_same_clip(src.vszip.DebandPlacebo(iterations=0, grain=0.0, dither=False), src)


def test_unprocessed_planes_aliased_untouched(make_clip):
    src = make_clip(vs.YUV420P16)
    out = src.vszip.DebandPlacebo(planes=[0], threshold=6.0, grain=8.0)
    with src.get_frame(0) as fs, out.get_frame(0) as fo:
        assert not np.array_equal(np.asarray(fs[0]), np.asarray(fo[0]))
        np.testing.assert_array_equal(np.asarray(fs[1]), np.asarray(fo[1]))
        np.testing.assert_array_equal(np.asarray(fs[2]), np.asarray(fo[2]))


def test_deterministic_and_temporal_seed(make_clip):
    src = make_clip(vs.GRAY16)
    clip3 = src + src + src
    a = clip3.vszip.DebandPlacebo(iterations=1, threshold=4.0, radius=16.0, grain=6.0)
    b = clip3.vszip.DebandPlacebo(iterations=1, threshold=4.0, radius=16.0, grain=6.0)
    assert_same_clip(a, b)
    # Different frame numbers get distinct zseed -> different outputs
    assert diff(a.std.Trim(0, 0), a.std.Trim(1, 1)) > 0.0
    assert diff(a.std.Trim(1, 1), a.std.Trim(2, 2)) > 0.0
    # Frame properties preserved
    assert props(a, 0) == props(clip3, 0)


def test_dither_u8_first_processed_plane_only(make_clip):
    src = make_clip(vs.YUV420P8)
    on = src.vszip.DebandPlacebo(iterations=1, threshold=3.0, radius=16.0, grain=4.0, dither=True, dither_algo=0)
    off = src.vszip.DebandPlacebo(iterations=1, threshold=3.0, radius=16.0, grain=4.0, dither=False)
    with on.get_frame(0) as fon, off.get_frame(0) as foff:
        # Plane 0 (r == 0) is dithered
        assert not np.array_equal(np.asarray(fon[0]), np.asarray(foff[0]))
        # Planes 1 and 2 (r == 1, 2) are NOT dithered, matching vszipvk/vs-placebo
        np.testing.assert_array_equal(np.asarray(fon[1]), np.asarray(foff[1]))
        np.testing.assert_array_equal(np.asarray(fon[2]), np.asarray(foff[2]))

    # When planes=[1], plane 1 is the first processed plane (r == 0), so it IS dithered
    on1 = src.vszip.DebandPlacebo(planes=[1], grain=4.0, dither=True, dither_algo=0)
    off1 = src.vszip.DebandPlacebo(planes=[1], grain=4.0, dither=False)
    with on1.get_frame(0) as fon, off1.get_frame(0) as foff:
        assert not np.array_equal(np.asarray(fon[1]), np.asarray(foff[1]))


@pytest.mark.parametrize(("fmt", "bits"), [(vs.GRAY10, 10), (vs.GRAY12, 12), (vs.YUV420P10, 10)])
def test_intermediate_bit_depths_clamped_to_peak(core, fmt, bits):
    peak = (1 << bits) - 1
    n_planes = core.get_video_format(fmt).num_planes
    hi = core.std.BlankClip(width=64, height=48, format=fmt, length=1, color=[peak] * n_planes)
    lo = core.std.BlankClip(width=64, height=48, format=fmt, length=1, color=[0] * n_planes)
    src = core.std.StackVertical([hi, lo])
    out = src.vszip.DebandPlacebo(iterations=2, threshold=10.0, radius=8.0, grain=50.0)
    with out.get_frame(0) as f:
        for p in range(n_planes):
            arr = np.asarray(f[p])
            assert int(arr.min()) >= 0
            assert int(arr.max()) <= peak


# --- cross-ISA byte-exact determinism ---------------------------------------

_XISA_CASES = [
    ("u8_bn", vs.GRAY8, 97, 67, dict(iterations=1, threshold=3.0, radius=16.0, grain=4.0, dither=True, dither_algo=0)),
    ("u8_bayer", vs.GRAY8, 97, 67, dict(iterations=1, threshold=3.0, radius=16.0, grain=4.0, dither=True, dither_algo=1)),
    ("u8_fixed", vs.GRAY8, 97, 67, dict(iterations=1, threshold=3.0, radius=16.0, grain=4.0, dither=True, dither_algo=2)),
    ("u8_white", vs.GRAY8, 97, 67, dict(iterations=1, threshold=3.0, radius=16.0, grain=4.0, dither=True, dither_algo=3)),
    ("u16_def", vs.GRAY16, 131, 83, dict(iterations=1, threshold=3.0, radius=16.0, grain=4.0)),
    ("u16_it3", vs.GRAY16, 131, 83, dict(iterations=3, threshold=4.5, radius=12.0, grain=6.0)),
    ("f16_def", vs.GRAYH, 97, 67, dict(iterations=1, threshold=3.0, radius=16.0, grain=4.0)),
    ("f32_def", vs.GRAYS, 131, 83, dict(iterations=1, threshold=3.0, radius=16.0, grain=4.0)),
]

_XISA_HASHES_FMA = {
    "u8_bn": "00bfee7fe46d1d90c7fbe89c60d7e2d8982e836b6ce572ede0c862a45c51b013",
    "u8_bayer": "47da6fb3215e3d202049cc01eaa579249aa8917da17e933d7f638da8b565c361",
    "u8_fixed": "a96533282bb275b34883b977e809f989b9c5989d762888d91e7b89334f35ff4d",
    "u8_white": "4b3389c2b40d21cb0e544e1a3c6a98466e373fe17fdad7b903f91a43827f1782",
    "u16_def": "aebe41052c9dcce7389dbbbfd9e822d95e74459de3f55010af01744b52a2d94a",
    "u16_it3": "02fafccaf1727f19e2a84b16986899469bd85803ee83f2d24fa87a01ad73d0c2",
    "f16_def": "20715fadb1c054a2f8ca10ec22775df1c977eec133a1d078bfb3effcfad6be96",
    "f32_def": "3063b9c1e2b1ae57d6e1e8515bfb0b55b2af677460f97fba2fcd63523b57ed4f",
}
_XISA_HASHES_NO_FMA = {
    "u8_bn": "00bfee7fe46d1d90c7fbe89c60d7e2d8982e836b6ce572ede0c862a45c51b013",
    "u8_bayer": "47da6fb3215e3d202049cc01eaa579249aa8917da17e933d7f638da8b565c361",
    "u8_fixed": "a96533282bb275b34883b977e809f989b9c5989d762888d91e7b89334f35ff4d",
    "u8_white": "4b3389c2b40d21cb0e544e1a3c6a98466e373fe17fdad7b903f91a43827f1782",
    "u16_def": "aebe41052c9dcce7389dbbbfd9e822d95e74459de3f55010af01744b52a2d94a",
    "u16_it3": "02fafccaf1727f19e2a84b16986899469bd85803ee83f2d24fa87a01ad73d0c2",
    "f16_def": "20715fadb1c054a2f8ca10ec22775df1c977eec133a1d078bfb3effcfad6be96",
    "f32_def": "48783ab50ea6246bdaa23a27d32e6312711e8babbc929a1fe419a58d3f2bfbe4",
}


def _make_xisa_clip(core: vs.Core, fmt, w: int, h: int) -> vs.VideoNode:
    y, x = np.mgrid[0:h, 0:w].astype(np.float64)
    img = np.clip(
        0.5 + 0.30 * np.sin((x + y * 1.7) * 0.13) + 0.15 * np.cos((x * 2.1 - y) * 0.21),
        0.0,
        1.0,
    )
    if fmt == vs.GRAY8:
        arr = np.round(img * 255.0).astype(np.uint8)
    elif fmt == vs.GRAY16:
        arr = np.round(img * 65535.0).astype(np.uint16)
    elif fmt == vs.GRAYH:
        arr = img.astype(np.float16)
    else:
        arr = img.astype(np.float32)

    base = core.std.BlankClip(width=w, height=h, format=fmt, length=3)

    def _fill(n, f):
        fout = f.copy()
        np.asarray(fout[0])[:, :] = arr
        return fout

    return base.std.ModifyFrame(base, _fill)


@pytest.fixture(scope="module")
def xisa_expected(core):
    """Select one consistent digest table for the loaded build (FMA vs non-FMA SSE2)."""
    cid_p, fmt_p, w_p, h_p, kw_p = _XISA_CASES[-1]  # f32_def distinguishes FMA vs no-FMA
    with _make_xisa_clip(core, fmt_p, w_p, h_p).vszip.DebandPlacebo(**kw_p).get_frame(2) as outp:
        dp = hashlib.sha256(np.ascontiguousarray(np.asarray(outp[0])).tobytes()).hexdigest()
    return _XISA_HASHES_NO_FMA if dp == _XISA_HASHES_NO_FMA[cid_p] else _XISA_HASHES_FMA


@pytest.mark.parametrize("case_id,fmt,w,h,kw", _XISA_CASES, ids=[c[0] for c in _XISA_CASES])
def test_byte_exact_cross_isa_hashes(core, xisa_expected, case_id, fmt, w, h, kw):
    src = _make_xisa_clip(core, fmt, w, h)
    with src.vszip.DebandPlacebo(**kw).get_frame(2) as out:
        digest = hashlib.sha256(np.ascontiguousarray(np.asarray(out[0])).tobytes()).hexdigest()
    assert digest == xisa_expected[case_id]


# --- optional parity against GPU vszipvk.Deband if available ----------------


def _try_load_vszipvk(core: vs.Core):
    if hasattr(core, "vszipvk"):
        return core.vszipvk
    cand = Path(r"D:\dev\gpu\vapoursynth-zipvk\zig-out\bin\vszipvk.dll")
    if cand.is_file():
        try:
            core.std.LoadPlugin(str(cand))
            return core.vszipvk
        except vs.Error:
            return None
    return None


@pytest.mark.parametrize(
    ("fmt", "kw", "min_psnr"),
    [
        (vs.YUV420P8, dict(dither=True, dither_algo=0), 80.0),
        (vs.YUV420P8, dict(dither=True, dither_algo=1), 80.0),
        (vs.YUV420P8, dict(dither=True, dither_algo=2), 80.0),
        (vs.YUV420P8, dict(dither=True, dither_algo=3), 80.0),
        (vs.YUV420P8, dict(dither=False), 80.0),
        (vs.YUV420P16, dict(iterations=1, threshold=3.0, radius=16.0, grain=4.0), 95.0),
        (vs.YUV420P16, dict(iterations=3, threshold=4.5, radius=12.0, grain=6.0), 95.0),
        (vs.YUV420P16, dict(iterations=0, grain=4.0), 100.0),
        (vs.YUV420P16, dict(planes=[1]), 95.0),
        (vs.GRAYH, dict(iterations=1, threshold=3.0, radius=16.0, grain=4.0), 95.0),
        (vs.YUV420PS, dict(iterations=1, threshold=3.0, radius=16.0, grain=4.0), 110.0),
        (vs.YUV420PS, dict(iterations=3, threshold=4.5, radius=12.0, grain=6.0), 100.0),
    ],
)
def test_parity_against_vszipvk_if_available(core, make_clip, fmt, kw, min_psnr):
    vk_ns = _try_load_vszipvk(core)
    if vk_ns is None:
        pytest.skip("vszipvk not installed")
    src = make_clip(fmt, "odd")
    cpu = src.vszip.DebandPlacebo(**kw)
    gpu = vk_ns.Deband(src, **kw).std.GPUDownload()
    vf = core.get_video_format(fmt)
    peak = 1.0 if vf.sample_type == vs.FLOAT else float((1 << vf.bits_per_sample) - 1)
    with cpu.get_frame(0) as fc, gpu.get_frame(0) as fg:
        for p in range(vf.num_planes):
            a = np.asarray(fc[p], dtype=np.float64)
            b = np.asarray(fg[p], dtype=np.float64)
            mse = float(np.mean((a - b) ** 2))
            psnr = 999.0 if mse == 0.0 else 10.0 * math.log10((peak * peak) / mse)
            # Undithered u8 uses IEEE RTE vs GPU's 12-bit half-down unormStore8 (~3-4% +-1 LSB -> ~62 dB).
            is_undithered_u8 = vf.sample_type == vs.INTEGER and vf.bits_per_sample == 8 and (not kw.get("dither", True) or p > 0)
            if is_undithered_u8:
                assert float(np.max(np.abs(a - b))) <= 1.0, f"fmt={fmt} plane={p} kw={kw}: max_diff > 1"
                assert psnr >= 60.0, f"fmt={fmt} plane={p} kw={kw}: PSNR={psnr:.2f} dB < 60 dB"
            else:
                assert psnr >= min_psnr, f"fmt={fmt} plane={p} kw={kw}: PSNR={psnr:.2f} dB < {min_psnr} dB"


# --- validation & error handling --------------------------------------------


def test_unsupported_format_rejected(core):
    clip = core.std.BlankClip(format=vs.GRAY32, width=64, height=64)
    with pytest.raises(vs.Error, match="8-16 bit integer and 16/32 bit float"):
        clip.vszip.DebandPlacebo()


def test_variable_format_rejected(core):
    a = core.std.BlankClip(format=vs.GRAY16, width=64, height=64, length=1)
    b = core.std.BlankClip(format=vs.GRAY8, width=64, height=64, length=1)
    with pytest.raises(vs.Error, match="constant format"):
        core.std.Splice([a, b], mismatch=True).vszip.DebandPlacebo()


@pytest.mark.parametrize(
    ("args", "msg"),
    [
        (dict(iterations=-1), "iterations must be 0..32"),
        (dict(iterations=33), "iterations must be 0..32"),
        (dict(iterations=[1, 1, 1, 1]), "too many elements"),
        (dict(threshold=-0.1), "threshold must be a finite value"),
        (dict(threshold=math.nan), "threshold must be a finite value"),
        (dict(threshold=math.inf), "threshold must be a finite value"),
        (dict(threshold=1e300), "threshold must be a finite value"),
        (dict(threshold=[1.0, 2.0, 3.0, 4.0]), "too many elements"),
        (dict(radius=-1.0), "radius must be a finite value"),
        (dict(radius=math.nan), "radius must be a finite value"),
        (dict(radius=1e300), "radius must be a finite value"),
        (dict(radius=[1.0, 2.0, 3.0, 4.0]), "too many elements"),
        (dict(grain=-0.5), "grain must be a finite value"),
        (dict(grain=math.inf), "grain must be a finite value"),
        (dict(grain=1e300), "grain must be a finite value"),
        (dict(grain=[1.0, 2.0, 3.0, 4.0]), "too many elements"),
        (dict(dither_algo=-1), "dither_algo must be 0..3"),
        (dict(dither_algo=4), "dither_algo must be 0..3"),
        (dict(planes=[3]), "plane index out of range"),
        (dict(planes=[-1]), "plane index out of range"),
        (dict(planes=[0, 0]), "plane specified twice"),
    ],
)
def test_param_validation(make_clip, args, msg):
    src = make_clip(vs.YUV420P16)
    with pytest.raises(vs.Error, match=msg):
        src.vszip.DebandPlacebo(**args)
