import hashlib
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import vapoursynth as vs

from golden import Case, grid, sweep
from helpers import assert_same_clip, diff, max_abs_diff, repack

# NNEDI3 (default overflow-proof 14-bit INT16-HQ predictor, opt-out to exact
# FP32 via int16_predictor=False matching znedi3).
# Supports constant 8-16 bit integer, f16, and f32 across Gray/YUV/RGB.
FLOAT_FMTS = [vs.GRAYS, vs.GRAYH, vs.YUV420PS, vs.YUV444PS, vs.RGBS]
INT_FMTS = [vs.GRAY8, vs.GRAY16, vs.YUV420P10, vs.RGB24]

CASES = (
    sweep(
        base_fmt=vs.GRAYS,
        base_args=dict(field=1),
        formats=FLOAT_FMTS,
        args=(
            grid(field=[0])
            + grid(dh=[True])
            + grid(nsize=[0, 1, 2, 3, 4, 5])
            + grid(nns=[0, 2, 3])
            + grid(qual=[2])
            + grid(etype=[1])
            + grid(pscrn=[0, 1, 3, 4])
            + grid(int16_predictor=[False])
        ),
    )
    + [
        Case(vs.GRAYS, args=dict(field=2)),
        Case(vs.YUV420PS, args=dict(field=3)),
        Case(vs.YUV420PS, args=dict(field=1, planes=[0])),
        Case(vs.GRAYS, args=dict(field=1, nsize=4, nns=4, qual=2, pscrn=0)),
        Case(vs.GRAYS, args=dict(field=1, nsize=1, nns=4, qual=2, pscrn=4)),
    ]
    + sweep(
        base_fmt=vs.GRAY8,
        base_args=dict(field=1),
        formats=INT_FMTS,
        args=(
            grid(dh=[True])
            + grid(pscrn=[0, 1, 4])
            + grid(qual=[2])
            + grid(nsize=[0, 4], nns=[0, 2])
            + grid(int16_predictor=[False])
        ),
    )
    + [Case(vs.GRAY16, args=dict(field=2))]
)


@pytest.fixture(scope="module")
def grays(make_clip):
    return make_clip(vs.GRAYS)


@pytest.fixture(scope="module")
def yuv420(make_clip):
    return make_clip(vs.YUV420PS)


@pytest.mark.parametrize("case", CASES, ids=str)
def test_golden_nnedi3(golden, make_clip, case):
    src = make_clip(case.fmt, case.geometry)
    is_float = vs.core.get_video_format(case.fmt).sample_type == vs.FLOAT
    golden.check(
        "nnedi3",
        case,
        src.vszip.NNEDI3(**case.args),
        extrema_abs=1e-5 if is_float else 1,
        avg_abs=1e-7,
    )


# --- behavioral contract ----------------------------------------------------


def test_dh_doubles_height(grays):
    out = grays.vszip.NNEDI3(field=1, dh=True)
    assert (out.width, out.height) == (grays.width, grays.height * 2)


def test_dh_false_keeps_dimensions(grays):
    out = grays.vszip.NNEDI3(field=1)
    assert (out.width, out.height) == (grays.width, grays.height)


def test_double_rate_doubles_frames_and_fps(grays):
    clip = grays.std.AssumeFPS(fpsnum=30000, fpsden=1001).std.Loop(4)
    clip = clip.std.SetFrameProps(_DurationNum=1001, _DurationDen=30000, _FieldBased=2, _Field=1)
    out = clip.vszip.NNEDI3(field=2)
    assert out.num_frames == clip.num_frames * 2
    assert (out.fps_num, out.fps_den) == (60000, 1001)
    props = out.get_frame(0).props
    assert props["_FieldBased"] == 0
    assert "_Field" not in props
    assert (props["_DurationNum"], props["_DurationDen"]) == (1001, 60000)


@pytest.mark.parametrize("field,kept", [(1, 0), (0, 1)])
def test_kept_field_untouched(grays, field, kept):
    out = grays.vszip.NNEDI3(field=field)
    f_src = np.asarray(grays.get_frame(0)[0])
    f_out = np.asarray(out.get_frame(0)[0])
    assert np.array_equal(f_out[kept::2], f_src[kept::2])
    assert not np.array_equal(f_out[(1 - kept) :: 2], f_src[(1 - kept) :: 2])


def test_partial_planes_aliases_unprocessed(yuv420):
    out = yuv420.vszip.NNEDI3(field=1, planes=[0])
    assert diff(out, yuv420, plane=0) > 0.0
    for p in (1, 2):
        assert max_abs_diff(out, yuv420, plane=p) == 0.0


def test_field_props_override_dh_and_bob(grays):
    # dh=True honours _Field (0 -> keep even rows, 1 -> keep odd rows).
    f0 = grays.std.SetFrameProps(_Field=0).vszip.NNEDI3(field=0, dh=True).get_frame(0)
    f1 = grays.std.SetFrameProps(_Field=1).vszip.NNEDI3(field=1, dh=True).get_frame(0)
    ref_keep_even = grays.vszip.NNEDI3(field=1, dh=True).get_frame(0)
    ref_keep_odd = grays.vszip.NNEDI3(field=0, dh=True).get_frame(0)
    assert np.array_equal(np.asarray(f0[0]), np.asarray(ref_keep_even[0]))
    assert np.array_equal(np.asarray(f1[0]), np.asarray(ref_keep_odd[0]))
    assert "_Field" not in f0.props

    # Bob honours _FieldBased (1=bottom -> same as field=2, 2=top -> same as field=3).
    bob_tff = grays.std.SetFrameProps(_FieldBased=2).vszip.NNEDI3(field=2)
    ref_tff = grays.vszip.NNEDI3(field=3)
    assert_same_clip(bob_tff, ref_tff)


def test_stride_handling_and_narrow_widths(grays):
    cropped = grays.std.Crop(left=19)
    assert_same_clip(cropped.vszip.NNEDI3(field=1), repack(cropped).vszip.NNEDI3(field=1))

    for w in (1, 7, 15, 23, 25, 33, 65, 96, 160):
        narrow = grays.std.CropAbs(width=w, height=32, left=100, top=80)
        for pscrn in (0, 1, 2, 4):
            f = narrow.vszip.NNEDI3(field=1, pscrn=pscrn).get_frame(0)
            arr = np.asarray(f[0])
            assert arr.shape == (32, w)
            assert np.isfinite(arr).all()


# Exact FP32 plane SHA-256 hashes across widths that exercise both vector and
# scalar tails (w % 64 != 0: 96, 100, 160, 1450) and all prescreener paths.
# FMA targets (AVX2 haswell/x86_64_v3, AVX-512 znver4-sse4a/x86_64_v4, NEON)
# share one exact digest set; non-FMA x86_64 (SSE2) has its own deterministic set.
_XISA_HASHES_FMA = {
    ("f32", 96, 1): "462b3b66c515e5df41970539799f10cf0d0ba6e5e76d3e84d7140943c799d98a",
    ("f32", 96, 2): "d482357b956be394265e677edcf85b78c034da41ebb7838f2fd091a923de4b1b",
    ("f32", 96, 4): "dae554f2025ae45819207b81d653c02595fad57963150a79bcd540969f1f6f48",
    ("u16", 96, 1): "43c9aac6a164a25389bb2b85f6a9641756afc53f07735ea70cb03e956597bed9",
    ("u16", 96, 2): "e3b3922de845abc21e93d407ac43154d5a707b435fd10f1fb379b6b3f639dab9",
    ("u16", 96, 4): "50935d86006ce6964f65289d582e5a93a33b07f70f1ff8f7a62f8f156d379850",
    ("f32", 100, 1): "f0c833f7aede42f0195b408201660fd040968193ad002d42ebe754c8b86fc44d",
    ("f32", 100, 2): "03adf078ad699cd489944e097941c1d8228f5508357263de18d9d55abb852d89",
    ("f32", 100, 4): "03a6258cffbbdcf28376315860585b8e908b7a56301839536375823aa860d718",
    ("u16", 100, 1): "faab003333d2ab364d9f147a539b90515bc890146931d462dbd248b1891e9918",
    ("u16", 100, 2): "7ec97265ff7dde922bf5f7f2078878e411fc8577af26f1a85cc54108aac012ee",
    ("u16", 100, 4): "a5764c1363a16baa0a4214312745eb3cb5aa185575ce7a98b16b02c2f5a507d1",
    ("f32", 160, 1): "a4c9376e170b3c6d1a074575b9580af0a53f53805f4d3496736b154ab3b6ee77",
    ("f32", 160, 2): "3419f7e15ba883857bcd528ecc9175310a2b7a5be16d1b3e8d24e4f9bdd9b89a",
    ("f32", 160, 4): "2d63891386e9c12764292b07e1bcefa90c731c24f3d97ce38d4ce7c622631db4",
    ("u16", 160, 1): "40911dada03fe0c2da23e885a424e7d6df5b804cd121505ad6d94316415bae02",
    ("u16", 160, 2): "7d48c32a81ca189e66705a5a02ec81178371e3379b9e175a7f1fbdf9d33b7fd1",
    ("u16", 160, 4): "1393c1c9d20870521984ab3726826ab39df1427fad4d8651cc8f2ff0582584fb",
    ("f32", 1450, 1): "a1b3544a63cc2ff27caf33dd32a22f9f7ad1e4e67b11108f3325c96fc7958d28",
    ("f32", 1450, 2): "0d76ecd8ddee8b7fcbe9df9740e4ed70bb8a345160a7ff722832ce5ffc141660",
    ("f32", 1450, 4): "a2040e9eb8eaae0cf371fa719f7f0667d1e8dd7ed92eac85a2eb86acacd2f4d8",
    ("u16", 1450, 1): "35d139231d04d6f2a4b9e692f2f2a76dfdb1afc6577d8c1c6ab5e350a6b0e33a",
    ("u16", 1450, 2): "63d18cbdde6def25c2c5861d7b562fa7c3989f41dcec97f73353bfb1d8087a8d",
    ("u16", 1450, 4): "e46c087f287716c59c1b53ab0df58b9ba70b00c2be9ee229b8d9e59634202f1c",
}

_XISA_HASHES_NO_FMA = {
    ("f32", 96, 1): "675ea34d0fc6a5d10e5111b8982758533613381559b5d0b1393b3f64adfc3695",
    ("f32", 96, 2): "60a4983cefbfee3f4febeb9928a27574b41f04dd7a5af8efe89c0cdbea0790b9",
    ("f32", 96, 4): "10b3c5ade7649d3077c44405fe7880a357d200cab6090d414b7f16866c232dde",
    ("u16", 96, 1): "43c9aac6a164a25389bb2b85f6a9641756afc53f07735ea70cb03e956597bed9",
    ("u16", 96, 2): "e3b3922de845abc21e93d407ac43154d5a707b435fd10f1fb379b6b3f639dab9",
    ("u16", 96, 4): "50935d86006ce6964f65289d582e5a93a33b07f70f1ff8f7a62f8f156d379850",
    ("f32", 100, 1): "78918e57cf677263e3b24c0190252814543836fef8d0294d667d9835023f55e3",
    ("f32", 100, 2): "e00048725bd6899f032c2ac883af88ca008899ee2b4b1ada98c12b383dba73ff",
    ("f32", 100, 4): "35849c24c3fd3ea7efbb2a41827bc90533f63c1f99c4673393bc1de15bad36bd",
    ("u16", 100, 1): "562c4eb76f3d1445dbdcea9892a4e5b70706c35eabd4f8ef9cc9a3a480dd65ac",
    ("u16", 100, 2): "7ec97265ff7dde922bf5f7f2078878e411fc8577af26f1a85cc54108aac012ee",
    ("u16", 100, 4): "c1062e113883e5f192a253b27a7b480c00c082ab2a1e870d6f0be3f2631f67fc",
    ("f32", 160, 1): "32c4f7d5a80879b33efbf4ea7a3023bfb016133e990ef083d9529095ebf81f62",
    ("f32", 160, 2): "cb012120980111e3b938e8561793395d462c5e8b8c67aedf90fc78a224e47509",
    ("f32", 160, 4): "aec2ddbf2bae34d9956353a33d416ec43bf26c55233498ae50b487076082e376",
    ("u16", 160, 1): "503050f21c7a563bf46b0c6482c23cd30e608215ccae8f8af870d3673dd23e32",
    ("u16", 160, 2): "4656a8f70a7255240d3419e9e1e0ae05c83bfe9fa8cbd224f555035e94bd0275",
    ("u16", 160, 4): "cdaa8de716c8015150da22183984d9836b866eaac6f8423dcc4c3ada456b465f",
    ("f32", 1450, 1): "b84144916bd48832a77b469def0d2237e7a1e040240ff39ba0402b34d3a3a964",
    ("f32", 1450, 2): "026bf5bc8ac7bbc35d0ebcf62440ec635b16980891d0ff0ff83c8e3de196a90f",
    ("f32", 1450, 4): "7c17ea9bea6aa6deb82544f755749e4d0fab1552a0cc0d676b82ca57fd087b5d",
    ("u16", 1450, 1): "21aea1ddc2b031bae7326b1c0e38ee7439b2de089fe74a15a5def1be1ba0a545",
    ("u16", 1450, 2): "ddbfd4d6aecaf6f528ffdc40b21a3cec1f889ce4109ab43cedf9581773f99967",
    ("u16", 1450, 4): "3308bc8b73dae2ff4fddedfe69c1600ed4e7ab8930c17194fe3bd7599704cb4b",
}


def _make_xisa_clip(core: vs.Core, fmt_name: str, w: int, h: int = 48) -> vs.VideoNode:
    y, x = np.mgrid[0:h, 0:w].astype(np.float64)
    img = np.clip(
        0.5 + 0.35 * np.sin((x + y * 1.7) * 0.13) + 0.15 * np.cos((x * 2.1 - y) * 0.21),
        0.0,
        1.0,
    )
    if fmt_name == "f32":
        arr = img.astype(np.float32)
        fmt = vs.GRAYS
    else:
        arr = np.round(img * 65535.0).astype(np.uint16)
        fmt = vs.GRAY16
    base = core.std.BlankClip(width=w, height=h, format=fmt, length=1)

    def _fill(n, f):
        fout = f.copy()
        np.asarray(fout[0])[:, :] = arr
        return fout

    return base.std.ModifyFrame(base, _fill)


@pytest.fixture(scope="module")
def xisa_expected(core):
    """Select one consistent FP32 digest table for the loaded build (FMA vs non-FMA SSE2)."""
    probe = ("f32", 96, 1)
    src = _make_xisa_clip(core, *probe[:2])
    out = src.vszip.NNEDI3(field=1, pscrn=probe[2], int16_predictor=False).get_frame(0)
    digest = hashlib.sha256(np.ascontiguousarray(np.asarray(out[0])).tobytes()).hexdigest()
    return _XISA_HASHES_NO_FMA if digest == _XISA_HASHES_NO_FMA[probe] else _XISA_HASHES_FMA


@pytest.mark.parametrize("key", sorted(_XISA_HASHES_FMA.keys()))
def test_byte_exact_cross_isa_hashes(core, xisa_expected, key):
    fmt_name, w, pscrn = key
    src = _make_xisa_clip(core, fmt_name, w)
    out = src.vszip.NNEDI3(field=1, pscrn=pscrn, int16_predictor=False).get_frame(0)
    digest = hashlib.sha256(np.ascontiguousarray(np.asarray(out[0])).tobytes()).hexdigest()
    assert digest == xisa_expected[key]


_FP32_FALLBACK_NETS = {
    (2, 4, 1),
    (2, 4, 2),
    (3, 4, 2),
    (6, 4, 2),
    (3, 2, 2),
}


def test_all_nets_int16_precision_envelope(make_clip):
    # Sweep all 70 (nsize x nns x qual) nets on a textured 16-bit crop with pscrn=0
    # so every interpolated pixel goes through the predictor.
    src = make_clip(vs.GRAY16).std.CropAbs(width=96, height=48, left=80, top=60)
    for nsize in range(7):
        for nns in range(5):
            for qual in (1, 2):
                a = np.asarray(
                    src.vszip.NNEDI3(field=1, nsize=nsize, nns=nns, qual=qual, pscrn=0, int16_predictor=True).get_frame(0)[0],
                    dtype=np.int32,
                )
                b = np.asarray(
                    src.vszip.NNEDI3(field=1, nsize=nsize, nns=nns, qual=qual, pscrn=0, int16_predictor=False).get_frame(0)[0],
                    dtype=np.int32,
                )
                diff_abs = np.abs(a - b)
                max_d = int(diff_abs.max())
                if (nsize, nns, qual) in _FP32_FALLBACK_NETS:
                    assert max_d == 0, f"expected FP32 fallback for nsize={nsize} nns={nns} qual={qual}, got max={max_d}"
                else:
                    assert max_d <= 64, f"nsize={nsize} nns={nns} qual={qual}: max={max_d} > 64"
                    mse = float(np.mean(diff_abs.astype(np.float64) ** 2))
                    if mse > 0.0:
                        psnr = 10.0 * np.log10((65535.0 ** 2) / mse)
                        assert psnr >= 85.0, f"nsize={nsize} nns={nns} qual={qual}: PSNR={psnr:.2f} dB < 85"


@pytest.mark.parametrize(
    "fmt,kwargs,max_tol,psnr_min",
    [
        (vs.GRAY8, dict(field=1, pscrn=2), 1, 75.0),
        (vs.GRAY16, dict(field=1, pscrn=2), 20, 95.0),
        (vs.GRAY16, dict(field=1, nsize=1, nns=4, qual=2, pscrn=4), 20, 95.0),
        (vs.GRAYS, dict(field=1, pscrn=0, nsize=6, nns=1, qual=2), 5e-4, 90.0),
        (vs.GRAYS, dict(field=1, pscrn=0, nsize=4, nns=0, qual=1), 5e-4, 90.0),
        (vs.GRAYH, dict(field=1, pscrn=2), 2e-3, 75.0),
    ],
)
def test_int16_vs_fp32_parity(make_clip, fmt, kwargs, max_tol, psnr_min):
    src = make_clip(fmt)
    a = np.asarray(src.vszip.NNEDI3(int16_predictor=True, **kwargs).get_frame(0)[0], dtype=np.float64)
    b = np.asarray(src.vszip.NNEDI3(int16_predictor=False, **kwargs).get_frame(0)[0], dtype=np.float64)
    diff_abs = np.abs(a - b)
    assert float(diff_abs.max()) <= max_tol
    mse = float(np.mean(diff_abs * diff_abs))
    if mse > 0.0:
        peak = 255.0 if fmt == vs.GRAY8 else (65535.0 if fmt == vs.GRAY16 else 1.0)
        psnr = 10.0 * np.log10((peak * peak) / mse)
        assert psnr >= psnr_min


def test_int16_hostile_floats(core):
    base = core.std.BlankClip(width=64, height=32, format=vs.GRAYS, length=1)

    def _fill(n, f):
        fout = f.copy()
        arr = np.asarray(fout[0])
        arr[:, :] = 0.5
        arr[4, 10] = np.nan
        arr[6, 20] = np.inf
        arr[8, 30] = -np.inf
        arr[10, 40] = 1e20
        arr[12, 50] = -1e20
        return fout

    clip = base.std.ModifyFrame(base, _fill)
    for use_i16 in (True, False):
        out = np.asarray(clip.vszip.NNEDI3(field=1, pscrn=0, int16_predictor=use_i16).get_frame(0)[0])
        assert out.shape == (32, 64)
        # Rows away from hostile pixels must stay completely finite.
        assert np.isfinite(out[20:, :]).all()


@pytest.mark.parametrize("fmt,bits", [(vs.GRAY8, 8), (vs.YUV420P10, 10), (vs.GRAY16, 16)])
def test_int_output_clamped_to_peak(make_clip, fmt, bits):
    src = make_clip(fmt)
    for use_i16 in (True, False):
        out = src.vszip.NNEDI3(field=1, pscrn=0, int16_predictor=use_i16)
        assert out.format.id == src.format.id
        s = out.std.PlaneStats().get_frame(0).props
        assert 0 <= s["PlaneStatsMin"] <= s["PlaneStatsMax"] <= (1 << bits) - 1


def test_parity_against_znedi3_if_installed(make_clip):
    if not hasattr(vs.core, "znedi3"):
        pytest.skip("znedi3 not installed")

    # Exact FP32 path (int16_predictor=False) matches znedi3 (exp=2) closely.
    g8 = make_clip(vs.GRAY8)
    a8 = np.asarray(g8.vszip.NNEDI3(field=1, pscrn=2, int16_predictor=False).get_frame(0)[0], dtype=np.int32)
    b8 = np.asarray(g8.znedi3.nnedi3(field=1, pscrn=2, exp=2).get_frame(0)[0], dtype=np.int32)
    assert np.max(np.abs(a8 - b8)) <= 1
    assert (a8 != b8).mean() < 1e-4

    # Default INT16-HQ path (int16_predictor=True) also matches 8-bit within <=1 LSB.
    a8_i16 = np.asarray(g8.vszip.NNEDI3(field=1, pscrn=2).get_frame(0)[0], dtype=np.int32)
    assert np.max(np.abs(a8_i16 - b8)) <= 1

    # 16-bit and float match within the documented FP32 / INT16-HQ precision envelopes.
    g16 = make_clip(vs.GRAY16)
    a16 = np.asarray(g16.vszip.NNEDI3(field=1, pscrn=2, int16_predictor=False).get_frame(0)[0], dtype=np.int32)
    b16 = np.asarray(g16.znedi3.nnedi3(field=1, pscrn=2, exp=2).get_frame(0)[0], dtype=np.int32)
    assert np.max(np.abs(a16 - b16)) <= 2

    a16_i16 = np.asarray(g16.vszip.NNEDI3(field=1, pscrn=2).get_frame(0)[0], dtype=np.int32)
    assert np.max(np.abs(a16_i16 - b16)) <= 20

    gs = make_clip(vs.GRAYS)
    as_ = np.asarray(gs.vszip.NNEDI3(field=1, pscrn=0, nsize=6, nns=1, qual=2, int16_predictor=False).get_frame(0)[0])
    bs_ = np.asarray(gs.znedi3.nnedi3(field=1, pscrn=0, nsize=6, nns=1, qual=2, exp=2).get_frame(0)[0])
    assert float(np.max(np.abs(as_ - bs_))) < 5e-5

    as_i16 = np.asarray(gs.vszip.NNEDI3(field=1, pscrn=0, nsize=6, nns=1, qual=2).get_frame(0)[0])
    assert float(np.max(np.abs(as_i16 - bs_))) < 5e-4


# --- validation / format rejection ------------------------------------------


def test_unsupported_format_rejected():
    clip = vs.core.std.BlankClip(format=vs.GRAY32, width=64, height=64)
    with pytest.raises(vs.Error, match="8-16 bit integer and 16/32 bit float"):
        clip.vszip.NNEDI3(field=1).get_frame(0)


@pytest.mark.parametrize(
    ("args", "msg"),
    [
        (dict(field=-1), "field must be"),
        (dict(field=4), "field must be"),
        (dict(field=2, dh=True), "field must be 0 or 1 when dh"),
        (dict(field=1, nsize=-1), "nsize"),
        (dict(field=1, nsize=7), "nsize"),
        (dict(field=1, nns=-1), "nns"),
        (dict(field=1, nns=5), "nns"),
        (dict(field=1, qual=0), "qual"),
        (dict(field=1, qual=3), "qual"),
        (dict(field=1, etype=-1), "etype"),
        (dict(field=1, etype=2), "etype"),
        (dict(field=1, pscrn=-1), "pscrn"),
        (dict(field=1, pscrn=5), "pscrn"),
    ],
)
def test_param_validation(grays, args, msg):
    with pytest.raises(vs.Error, match=msg):
        grays.vszip.NNEDI3(**args).get_frame(0)


def test_dh_rejects_partial_planes(yuv420):
    with pytest.raises(vs.Error, match="all planes must be processed when dh=True"):
        yuv420.vszip.NNEDI3(field=1, dh=True, planes=[0]).get_frame(0)


def test_odd_plane_height_rejected_without_dh(grays, yuv420):
    with pytest.raises(vs.Error, match="height must be mod 2"):
        grays.std.Crop(bottom=1).vszip.NNEDI3(field=1).get_frame(0)
    # YUV420 with h=6 has chroma height=3 (odd): rejected when chroma is processed,
    # allowed when only luma (planes=[0]) is processed.
    yuv_odd_c = yuv420.std.Crop(bottom=yuv420.height - 6)
    with pytest.raises(vs.Error, match="height must be mod 2"):
        yuv_odd_c.vszip.NNEDI3(field=1).get_frame(0)
    yuv_odd_c.vszip.NNEDI3(field=1, planes=[0]).get_frame(0)


@pytest.mark.parametrize(
    "fmt",
    [
        vs.GRAY8, vs.GRAY10, vs.GRAY16, vs.GRAYH, vs.GRAYS,
        vs.YUV420P8, vs.YUV422P10, vs.YUV444P16, vs.YUV420PH, vs.YUV420PS, vs.RGB24, vs.RGBS,
    ],
)
def test_all_supported_formats_run(make_clip, fmt):
    make_clip(fmt).vszip.NNEDI3(field=1).get_frame(0)


def test_vspipe_small_stack_weights_load(core, tmp_path):
    """Regression: loading external nnedi3_weights.bin must not overflow vspipe's 1 MiB stack."""
    vspipe = None
    if sys.platform == "win32":
        cand = Path(vs.__file__).resolve().parent / "vspipe.exe"
        if cand.is_file():
            vspipe = str(cand)
    if vspipe is None:
        vspipe = shutil.which("vspipe")
    if vspipe is None:
        pytest.skip("vspipe executable not found")

    plugin_path = core.vszip.plugin_path
    assert plugin_path
    vpy = tmp_path / "nnedi3_stack.vpy"
    vpy.write_text(
        "import vapoursynth as vs\n"
        "core = vs.core\n"
        f"if not hasattr(core, 'vszip'): core.std.LoadPlugin({plugin_path!r})\n"
        "c = core.std.BlankClip(width=64, height=64, format=vs.YUV420P16, length=2)\n"
        "c.vszip.NNEDI3(field=1).set_output()\n",
        encoding="utf-8",
    )
    proc = subprocess.run([vspipe, "-p", str(vpy), "."], capture_output=True, timeout=60)
    assert proc.returncode == 0, f"vspipe exited {proc.returncode:#x}: {proc.stderr.decode(errors='replace')}"
