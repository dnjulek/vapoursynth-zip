"""DFTTest (pure-Zig SIMD CPU 2D/3D frequency-domain denoiser) tests.

Contract (src/vapoursynth/dfttest.zig, src/filters/dfttest.zig, src/filters/dfttest_tables.zig):
- Constant format 8-16 bit integer, 16-bit half float, and 32-bit float across
  Gray/YUV/RGB; output keeps input format, dimensions, length, and center frame's props.
- Unprocessed planes are aliased zero-copy.
- Temporal window [n - r .. n + r] clamps cleanly at clip boundaries without i32 overflow
  (verified up to 2^31 - 1 frames).
- Pure-SIMD deterministic math (including powPosV for ftype=0, f0beta not in {0.5, 1.0})
  guarantees byte-identical output across FMA targets (AVX2 haswell and AVX-512 znver4-sse4a).
"""

import hashlib
import math
from pathlib import Path

import numpy as np
import pytest
import vapoursynth as vs

from conftest import _geometry
from golden import Case, grid, sweep
from helpers import assert_long_clip_edges, assert_same_clip, diff, max_abs_diff, props, repack

FLOAT_FMTS = [vs.GRAYS, vs.GRAYH, vs.YUV420PS, vs.YUV444PS, vs.RGBS]
INT_FMTS = [vs.GRAY8, vs.GRAY10, vs.GRAY16, vs.YUV420P10, vs.YUV420P16, vs.RGB24]

CASES = (
    sweep(
        base_fmt=vs.GRAYS,
        base_args={},
        formats=FLOAT_FMTS,
        args=(
            grid(tbsize=[1, 5, 7])
            + grid(sosize=[0, 8, 14])
            + grid(ftype=[1], sigma=[12.0])
            + grid(ftype=[2], sigma=[0.8])
            + [
                dict(ftype=0, sigma=16.0, f0beta=0.5),
                dict(ftype=0, sigma=8.0, f0beta=0.7),
                dict(ftype=3, sigma=0.5, sigma2=1.2, pmin=1.0, pmax=100.0),
                dict(ftype=4, sigma=1.0, pmin=1.0, pmax=200.0),
                dict(zmean=0),
                dict(swin=4, twin=4, sbeta=3.0, tbeta=2.0),
                dict(slocation=[0.0, 2.0, 0.5, 8.0, 1.0, 16.0], ssystem=0),
                dict(slocation=[0.0, 2.0, 0.5, 8.0, 1.0, 16.0], ssystem=1),
                dict(ssx=[0.0, 4.0, 1.0, 12.0], ssy=[0.0, 6.0, 1.0, 10.0], sst=[0.0, 5.0, 1.0, 15.0]),
            ]
        ),
        geometries=["odd"],
    )
    + sweep(
        base_fmt=vs.GRAY16,
        base_args={},
        formats=INT_FMTS,
        args=(
            grid(tbsize=[1, 7])
            + grid(sosize=[0, 8])
            + [dict(ftype=0, sigma=8.0, f0beta=0.7), dict(zmean=0)]
        ),
        geometries=["odd"],
    )
    + [
        Case(vs.YUV420P16, args=dict(planes=[0])),
        Case(vs.YUV420PS, args=dict(planes=[1, 2])),
    ]
)


@pytest.fixture(scope="module")
def temporal(make_temporal_clip, temporal_rgb):
    """5-frame moving clip across Gray/YUV/RGB so tbsize=5/7 have distinct frames."""

    def make(fmt, geometry="full"):
        if vs.core.get_video_format(fmt).color_family == vs.RGB:
            base = temporal_rgb if fmt == vs.RGB24 else temporal_rgb.resize.Point(format=fmt)
            base = _geometry(base, geometry)
        else:
            base = make_temporal_clip(fmt, geometry)
        # 5 frames: [0, 1, 2, flipH(1), flipV(2)]
        return base + base[1].std.FlipHorizontal() + base[2].std.FlipVertical()

    return make


@pytest.fixture(scope="module")
def grays(temporal):
    return temporal(vs.GRAYS).std.CropAbs(width=128, height=96, left=100, top=60)


@pytest.fixture(scope="module")
def yuv420(temporal):
    return temporal(vs.YUV420P16).std.CropAbs(width=128, height=96, left=100, top=60)


@pytest.mark.parametrize("case", CASES, ids=str)
def test_golden_dfttest(golden, temporal, case):
    src = temporal(case.fmt, case.geometry)
    is_float = vs.core.get_video_format(case.fmt).sample_type == vs.FLOAT
    golden.check(
        "dfttest",
        case,
        src.vszip.DFTTest(**case.args),
        n=2,
        extrema_abs=1e-5 if is_float else 1,
        avg_abs=1e-7,
    )


# --- behavioral contract ----------------------------------------------------


@pytest.mark.parametrize(
    ("fmt", "val", "tol"),
    [
        (vs.GRAY8, 120, 0),
        (vs.GRAY16, 30000, 0),
        (vs.GRAYH, 0.375, 1e-3),
        (vs.GRAYS, 0.375, 2e-6),
    ],
)
@pytest.mark.parametrize("tbsize", [1, 3, 5, 7])
def test_constant_plane_identity(core, fmt, val, tol, tbsize):
    src = core.std.BlankClip(width=64, height=48, format=fmt, color=[val], length=5)
    out = src.vszip.DFTTest(tbsize=tbsize, zmean=1)
    for n in (0, 2, 4):
        with out.get_frame(n) as f:
            arr = np.asarray(f[0])
            assert np.isfinite(arr).all()
            assert float(np.max(np.abs(arr.astype(np.float64) - val))) <= tol


@pytest.mark.parametrize("planes", [[0], [1, 2], [0, 2]])
def test_partial_planes_aliases_unprocessed(yuv420, planes):
    out = yuv420.vszip.DFTTest(planes=planes)
    assert (out.width, out.height, out.format.id) == (yuv420.width, yuv420.height, yuv420.format.id)
    for p in range(3):
        if p in planes:
            assert diff(out, yuv420, plane=p, n=2) > 0.0
        else:
            assert max_abs_diff(out, yuv420, plane=p, n=2) == 0.0


def test_props_from_center_frame(grays):
    tagged = vs.core.std.Splice([grays[i].std.SetFrameProps(Marker=100 + i) for i in range(grays.num_frames)])
    for tbsize in (1, 3, 5, 7):
        out = tagged.vszip.DFTTest(tbsize=tbsize)
        assert [props(out, n)["Marker"] for n in range(grays.num_frames)] == [100 + i for i in range(grays.num_frames)]


def test_stride_handling_and_crop(grays):
    cropped = grays.std.Crop(left=19, top=7)
    assert_same_clip(cropped.vszip.DFTTest(tbsize=3), repack(cropped).vszip.DFTTest(tbsize=3))


@pytest.mark.parametrize(
    "kw",
    [
        dict(tbsize=1),
        dict(tbsize=3, sosize=12),
        dict(tbsize=3, sosize=8),
        dict(tbsize=5, ftype=0, f0beta=0.7),
        dict(tbsize=3, ftype=4, sigma=1.0, pmin=1.0, pmax=200.0),
    ],
)
def test_f16_matches_f32_upconvert_byte_exact(temporal, kw):
    """D14 oracle: f16 input processed directly must be byte-identical to
    f16 -> f32 upconvert -> f32 DFTTest -> IEEE RTE round back to f16."""
    src_h = temporal(vs.GRAYH).std.CropAbs(width=113, height=87, left=40, top=20)
    got_h = src_h.vszip.DFTTest(**kw)
    ref_f32 = src_h.resize.Point(format=vs.GRAYS).vszip.DFTTest(**kw)
    for n in (0, 2, 4):
        with got_h.get_frame(n) as fh, ref_f32.get_frame(n) as ff:
            got_u16 = np.asarray(fh[0]).view(np.uint16)
            want_u16 = np.asarray(ff[0]).astype(np.float16).view(np.uint16)
            assert np.array_equal(got_u16, want_u16), f"f16 mismatch at frame {n}"


def test_all_windows_run_cleanly(grays):
    for win in range(12):
        out = grays.vszip.DFTTest(tbsize=3, swin=win, twin=win, sbeta=2.5, tbeta=2.5)
        with out.get_frame(2) as f:
            assert np.isfinite(np.asarray(f[0])).all()


def test_curve_sorting_and_wider_domain(grays):
    sorted_curve = [0.0, 2.0, 0.35, 10.0, 0.75, 4.0, 1.0, 14.0]
    unsorted_curve = [0.75, 4.0, 0.0, 2.0, 1.0, 14.0, 0.35, 10.0]
    for ssys in (0, 1):
        a = grays.vszip.DFTTest(tbsize=3, ssystem=ssys, slocation=sorted_curve)
        b = grays.vszip.DFTTest(tbsize=3, ssystem=ssys, slocation=unsorted_curve)
        assert_same_clip(a, b)

    wide = grays.vszip.DFTTest(tbsize=3, slocation=[-0.2, 1.0, 0.5, 6.0, 1.5, 12.0])
    with wide.get_frame(2) as f:
        assert np.isfinite(np.asarray(f[0])).all()


@pytest.mark.parametrize("tbsize", [3, 7])
def test_last_frames_of_the_longest_clip(tbsize):
    """Temporal window near frame 2^31 - 1 must not overflow i32."""
    assert_long_clip_edges(f"{{c}}.vszip.DFTTest(tbsize={tbsize})")


# --- cross-ISA byte-identity hashes -----------------------------------------
# FMA targets (AVX2 haswell/x86_64_v3, AVX-512 znver4-sse4a, AArch64 NEON)
# share one exact digest set; the non-FMA x86_64 (SSE2) baseline has its own
# deterministic digest set (separate mul + add).
_XISA_CASES = [
    ("u16_tb1_so12", "u16", 128, 96, dict(tbsize=1, sosize=12)),
    ("u16_tb3_so12", "u16", 128, 96, dict(tbsize=3, sosize=12)),
    ("u16_tb5_so12", "u16", 128, 96, dict(tbsize=5, sosize=12)),
    ("u16_tb7_so12", "u16", 128, 96, dict(tbsize=7, sosize=12)),
    ("f32_tb3_so0", "f32", 128, 96, dict(tbsize=3, sosize=0)),
    ("f32_tb3_so8", "f32", 128, 96, dict(tbsize=3, sosize=8)),
    ("f32_tb3_so14", "f32", 128, 96, dict(tbsize=3, sosize=14)),
    ("f32_tb3_b07", "f32", 128, 96, dict(tbsize=3, ftype=0, f0beta=0.7)),
    ("f32_tb3_f4", "f32", 128, 96, dict(tbsize=3, ftype=4, sigma=1.0, pmin=1.0, pmax=200.0)),
    ("f32_tb3_sloc", "f32", 128, 96, dict(tbsize=3, slocation=[0.0, 2.0, 0.5, 8.0, 1.0, 16.0])),
    ("u16_odd_tb3", "u16", 113, 87, dict(tbsize=3, sosize=12)),
    ("f32_odd_tb3", "f32", 113, 87, dict(tbsize=3, sosize=12)),
]

_XISA_HASHES_FMA = {
    "u16_tb1_so12": "9ba514de602c85b64d1e83c1464e3422b2bfca825027f510500d9102ed987084",
    "u16_tb3_so12": "d9c7794e8ec6c6d9a72fc3a645d50e6f0deeb11111216bd5110f1e939fe79407",
    "u16_tb5_so12": "e12081d3e172725cc06b65f8d2af501a9c437755440e80677bba932f3e9efbc3",
    "u16_tb7_so12": "b61e8b6efc639ef9479759921f2a4ec20ad2176af80daa4c6a28755970c33819",
    "f32_tb3_so0": "121ec95ace3aaa392f64ef3bb8fd7e07aa78a31f739407769ec29dc3b340414a",
    "f32_tb3_so8": "0e81b2794802a9c8d26c19e6ab58c78cc6f3e4e989b9e7aa5b84d570cd33df6a",
    "f32_tb3_so14": "ee55cee33565a8067ef212b4cdd9bca4349382060de4c5905b90d6801d391101",
    "f32_tb3_b07": "ae2f33b6667ebbcdc9e332c85e1192c0854ca4fc00347475dfb831294b84e1c4",
    "f32_tb3_f4": "90f70e07113e8ce526fc0bb55ff1683d929b1afc28c400b0a1192b8e28f5ae04",
    "f32_tb3_sloc": "7d2ae8decd6b6821d12e2bacbe08c8b96698252c4c36d66d3f671afbc8baf165",
    "u16_odd_tb3": "9f99b0e14a64bb25712fc500a17c4f1e98d1f35663b68d231b953ad0eea73077",
    "f32_odd_tb3": "7493bbd93c1b0b687d6720097768b9a699ce25a451ccc3c0be46eebcf97e0c52",
}

_XISA_HASHES_NO_FMA = {
    "u16_tb1_so12": "f5b68870de33c43bc1dc8ea4e4926eb6194344ba2b7650c9c788c14fea075268",
    "u16_tb3_so12": "9f0b57e499602f9bc2556913f34d295b2f093302df40bb2057adb72e85e90640",
    "u16_tb5_so12": "369fbe2e099144ddc217abf3f09e477e771f96e2241a714e7c2b0f41b9b18448",
    "u16_tb7_so12": "028aa21c1ab18df203ac807d24e903b7fa5f73d47a1989b769633dd31f9cb124",
    "f32_tb3_so0": "6a5bc22626d8892503e846c11a4ebd8fbf2d1ed4a0f5c90b2f62780b4f452797",
    "f32_tb3_so8": "462856e26531d5823cde65419fac49f85bad1448d7f4c5509d1676ebdb4747d1",
    "f32_tb3_so14": "bb9e0fa8d8b660dd31bd61769b4feb9a1f4526316c7df061bc271627f250793f",
    "f32_tb3_b07": "f385dfbc1f30294eb0eb590398b917c433b21349fecdf4d68103cadf68073a5b",
    "f32_tb3_f4": "7e156b7932bb4de850a1306dedf6484ba7ba2f353bdbb39fc9f0134888bd0a8e",
    "f32_tb3_sloc": "739aaf673ca4e4834bb82ec02e514b30fe2f2594803fe234136b99c01f90e9d4",
    "u16_odd_tb3": "a0871784d93448bd6366317ae5335e4040132df3ff31582a4ff5a922373f6998",
    "f32_odd_tb3": "962ae1f779540750e5e326e29beda4e276ad4d1031bdbcfbde1ece484790a5ba",
}


def _make_xisa_clip(core: vs.Core, fmt_name: str, w: int, h: int, length: int = 7) -> vs.VideoNode:
    y, x = np.mgrid[0:h, 0:w].astype(np.float64)
    fmt = vs.GRAYS if fmt_name == "f32" else vs.GRAY16
    frames = []
    for n in range(length):
        img = np.clip(
            0.5
            + 0.30 * np.sin((x + y * 1.7 + n * 3.0) * 0.13)
            + 0.15 * np.cos((x * 2.1 - y + n * 2.0) * 0.21),
            0.0,
            1.0,
        )
        frames.append(img.astype(np.float32) if fmt_name == "f32" else np.round(img * 65535.0).astype(np.uint16))
    base = core.std.BlankClip(width=w, height=h, format=fmt, length=length)

    def _fill(n, f):
        fout = f.copy()
        np.asarray(fout[0])[:, :] = frames[n]
        return fout

    return base.std.ModifyFrame(base, _fill)


@pytest.fixture(scope="module")
def xisa_expected(core):
    """Select one consistent digest table for the loaded build (FMA vs non-FMA SSE2)."""
    cid, fmt_name, w, h, kw = _XISA_CASES[0]
    src = _make_xisa_clip(core, fmt_name, w, h)
    with src.vszip.DFTTest(**kw).get_frame(3) as out:
        digest = hashlib.sha256(np.ascontiguousarray(np.asarray(out[0])).tobytes()).hexdigest()
    return _XISA_HASHES_NO_FMA if digest == _XISA_HASHES_NO_FMA[cid] else _XISA_HASHES_FMA


@pytest.mark.parametrize("case_id,fmt_name,w,h,kw", _XISA_CASES, ids=[c[0] for c in _XISA_CASES])
def test_byte_exact_cross_isa_hashes(core, xisa_expected, case_id, fmt_name, w, h, kw):
    src = _make_xisa_clip(core, fmt_name, w, h)
    with src.vszip.DFTTest(**kw).get_frame(3) as out:
        digest = hashlib.sha256(np.ascontiguousarray(np.asarray(out[0])).tobytes()).hexdigest()
    assert digest == xisa_expected[case_id]


# --- optional parity against vszipvk / vszipcu if available -----------------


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
    "kw",
    [
        dict(tbsize=1),
        dict(tbsize=3),
        dict(tbsize=5),
        dict(tbsize=7),
        dict(sosize=0),
        dict(sosize=8),
        dict(ftype=0, f0beta=0.5),
        dict(ftype=0, f0beta=0.7),
        dict(ftype=2, sigma=0.8),
        dict(ftype=3, sigma=0.5, sigma2=1.2, pmin=1.0, pmax=100.0),
        dict(ftype=4, sigma=1.0, pmin=1.0, pmax=200.0),
        dict(zmean=0),
        dict(swin=4, twin=4, sbeta=3.0, tbeta=2.0),
        dict(slocation=[0.0, 2.0, 0.5, 8.0, 1.0, 16.0], ssystem=0),
        dict(slocation=[0.0, 2.0, 0.5, 8.0, 1.0, 16.0], ssystem=1),
    ],
)
def test_parity_against_vszipvk_if_available(core, grays, kw):
    vk_ns = _try_load_vszipvk(core)
    if vk_ns is None:
        pytest.skip("vszipvk not installed")
    cpu = grays.vszip.DFTTest(**kw)
    gpu = vk_ns.DFTTest(grays, **kw).std.GPUDownload()
    with cpu.get_frame(2) as fc, gpu.get_frame(2) as fg:
        diffs = np.abs(np.asarray(fc[0]) - np.asarray(fg[0]))
        if kw.get("ftype") == 3:
            # Discontinuous step (pmin <= psd <= pmax): a 1-ULP psd difference can flip a single bin
            # in one 16x16 block (affecting <= 256 pixels of the 128x96 frame).
            assert float(np.max(diffs)) <= 1e-4, f"max diff {np.max(diffs)} vs vszipvk for {kw}"
            assert float(np.sqrt(np.mean(diffs.astype(np.float64) ** 2))) <= 5e-6
        else:
            assert float(np.max(diffs)) <= 2e-6, f"max diff {np.max(diffs)} vs vszipvk for {kw}"


# --- validation / format rejection (D2 + D4) --------------------------------


def test_unsupported_format_rejected(core):
    clip = core.std.BlankClip(format=vs.GRAY32, width=64, height=64)
    with pytest.raises(vs.Error, match="8-16 bit integer and 16/32 bit float"):
        clip.vszip.DFTTest()


@pytest.mark.parametrize(
    ("args", "msg"),
    [
        (dict(ftype=-1), "ftype must be"),
        (dict(ftype=5), "ftype must be"),
        (dict(sigma=math.nan), "finite"),
        (dict(sigma=math.inf), "finite"),
        (dict(sigma2=-math.inf), "finite"),
        (dict(pmin=-1.0), "pmin/pmax must be >= 0"),
        (dict(pmax=-0.1), "pmin/pmax must be >= 0"),
        (dict(sbsize=8), "sbsize must be 16"),
        (dict(sosize=-1), "sosize must be 0..15"),
        (dict(sosize=16), "sosize must be 0..15"),
        (dict(sosize=13), "divisor of sbsize"),
        (dict(tbsize=0), "tbsize must be odd, 1..7"),
        (dict(tbsize=9), "tbsize must be odd, 1..7"),
        (dict(tbsize=4), "tbsize must be odd"),
        (dict(swin=-1), "swin/twin must be 0..11"),
        (dict(swin=12), "swin/twin must be 0..11"),
        (dict(twin=-1), "swin/twin must be 0..11"),
        (dict(twin=12), "swin/twin must be 0..11"),
        (dict(sbeta=math.nan), "sbeta/tbeta must be finite"),
        (dict(tbeta=math.inf), "sbeta/tbeta must be finite"),
        (dict(swin=4, sbeta=1e300), "Kaiser window is not finite"),
        (dict(f0beta=0.0), "f0beta must be > 0"),
        (dict(f0beta=-1.0), "f0beta must be > 0"),
        (dict(f0beta=1e-42), "f0beta must be > 0"),
        (dict(f0beta=math.nan), "f0beta must be > 0"),
        (dict(ssystem=-1), "ssystem must be 0 or 1"),
        (dict(ssystem=2), "ssystem must be 0 or 1"),
        (dict(slocation=[0.0, 1.0, 1.0]), "non-zero multiple of 2"),
        (dict(slocation=[0.0, -1.0, 1.0, 2.0]), "sigmas >= 0"),
        (dict(slocation=[0.0, math.nan, 1.0, 2.0]), "finite"),
        (dict(slocation=[0.5, 1.0, 1.0, 4.0]), "cover the full"),
        (dict(slocation=[0.0, 1.0, 0.5, 4.0]), "cover the full"),
        (dict(slocation=[0.0, 2.0]), "cover the full"),
        (dict(slocation=[0.0, 1.0, 0.0, 2.0, 1.0, 4.0]), "duplicate"),
        (dict(ssx=[0.0, 1.0, 1.0, 2.0], ssy=[0.5, 1.0, 1.0, 2.0]), "cover the full"),
        (dict(swin=6, sosize=0, zmean=1), "zero DC"),
        (dict(sigma=1e40), "overflow f32"),
        (dict(slocation=[0.0, 1e40, 1.0, 1e40]), "overflow f32"),
        (dict(ftype=2, sigma=1e35), "overflow f32"),
        (dict(ftype=4, pmin=0.0, pmax=1e30), "0\\*inf = NaN"),
    ],
)
def test_param_validation(grays, args, msg):
    with pytest.raises(vs.Error, match=msg):
        grays.vszip.DFTTest(**args)


def test_plane_validation_and_minimum_size(core):
    yuv = core.std.BlankClip(format=vs.YUV420P8, width=64, height=48, length=3)
    with pytest.raises(vs.Error, match="plane index out of range"):
        yuv.vszip.DFTTest(planes=[3])
    with pytest.raises(vs.Error, match="plane specified twice"):
        yuv.vszip.DFTTest(planes=[0, 0])

    # 13x13 is too small for single-fold mirror padding at sosize=12 (exact legal minimum is 14x14).
    small = core.std.BlankClip(format=vs.GRAY8, width=13, height=13, length=3)
    with pytest.raises(vs.Error, match="too small"):
        small.vszip.DFTTest()
    core.std.BlankClip(format=vs.GRAY8, width=14, height=14, length=3).vszip.DFTTest().get_frame(0)

    # YUV420 26x26 has 13x13 chroma: rejected when chroma processed, allowed when planes=[0].
    yuv_small = core.std.BlankClip(format=vs.YUV420P8, width=26, height=26, length=3)
    with pytest.raises(vs.Error, match="too small"):
        yuv_small.vszip.DFTTest()
    yuv_small.vszip.DFTTest(planes=[0]).get_frame(0)

    # swin=6, sosize=0 succeeds when zmean=0 (no division by wfreq[0]).
    g = core.std.BlankClip(format=vs.GRAYS, width=64, height=48, length=3, color=[0.25])
    with g.vszip.DFTTest(swin=6, sosize=0, zmean=0).get_frame(1) as f:
        assert np.isfinite(np.asarray(f[0])).all()
