"""BilateralDirect (CPU SIMD 2D spatial-range bilateral filter) tests.

Contract (src/vapoursynth/bilateral_direct.zig, src/filters/bilateral_direct.zig):
- Constant format 8-16 bit integer (native peak = (1<<bits)-1), 16-bit half
  float, and 32-bit float across Gray/YUV/RGB, with optional joint `ref` clip.
- Unprocessed planes are aliased zero-copy; when no plane is processed (e.g.
  `planes=[]`, `sigma_spatial=0`, or `sigma_color=0`), the input node is
  returned directly without requesting `ref`.
- Multi-ring circular disk schedule for `radius <= 128` (exact full square for
  `radius <= 2`); narrow sigmas with `radius > 128` truncate to the `128` table,
  and broad `radius > 128` is rejected in `create()` (use `BilateralRecursive`).
- Pure-SIMD degree-5 `exp2Bounded` guarantees byte-identical output across FMA
  targets (AVX2 `haswell` and AVX-512 `znver4-sse4a`).
"""

import hashlib

import numpy as np
import pytest
import vapoursynth as vs

from golden import Case, grid, sweep
from helpers import assert_same_clip, diff, props, repack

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
            vs.YUV420PH,
            vs.YUV420PS,
            vs.YUV444P16,
            vs.RGB24,
            vs.RGBS,
        ],
        args=(
            grid(sigma_spatial=[1.0, 2.0, 5.0], sigma_color=[0.02, 0.08])
            + [
                dict(radius=[2, 2, 2]),
                dict(radius=14),
                dict(sigma_spatial=[3.0, 1.5], sigma_color=[0.02, 0.05]),
                dict(planes=[0]),
                dict(planes=[1, 2]),
            ]
        ),
        geometries=["odd", "tiny"],
    )
    + [
        Case(vs.GRAY16, args=dict(sigma_spatial=3.0, sigma_color=0.04), variant="ref"),
        Case(vs.YUV420P8, args=dict(sigma_spatial=2.5, sigma_color=0.05), variant="ref"),
        Case(vs.YUV420PS, args=dict(sigma_spatial=3.0, sigma_color=0.03), variant="ref"),
        Case(vs.GRAYH, args=dict(sigma_spatial=2.0, sigma_color=0.04), variant="ref"),
    ]
)


@pytest.mark.parametrize("case", CASES, ids=str)
def test_golden_bilateral_direct(golden, make_clip, case):
    src = make_clip(case.fmt, case.geometry)
    kwargs = dict(case.args)
    if case.variant == "ref":
        kwargs["ref"] = src.vszip.BoxBlur(hradius=3, vradius=3)
    is_float = vs.core.get_video_format(case.fmt).sample_type == vs.FLOAT
    golden.check(
        "bilateral_direct",
        case,
        src.vszip.BilateralDirect(**kwargs),
        extrema_abs=1e-5 if is_float else 1,
        avg_abs=1e-7,
    )


# --- exact numpy oracle -----------------------------------------------------


def _dense_clamped_bilateral_oracle(
    src: np.ndarray,
    guide: np.ndarray,
    x0: int,
    y0: int,
    rad: int,
    sigma_s: float,
    sigma_c: float,
    peak: float = 1.0,
) -> float:
    h, w = src.shape
    c0 = float(guide[y0, x0])
    sp_inv = -0.5 / (sigma_s * sigma_s)
    sc_inv = -0.5 / (sigma_c * sigma_c * peak * peak)
    dys = np.arange(-rad, rad + 1, dtype=np.int64)
    dxs = np.arange(-rad, rad + 1, dtype=np.int64)
    cys = np.clip(y0 + dys, 0, h - 1)
    cxs = np.clip(x0 + dxs, 0, w - 1)
    wy = np.exp((dys.astype(np.float64) ** 2) * sp_inv)
    wx = np.exp((dxs.astype(np.float64) ** 2) * sp_inv)
    g_patch = guide[np.ix_(cys, cxs)].astype(np.float64)
    s_patch = src[np.ix_(cys, cxs)].astype(np.float64)
    wc = np.exp(((g_patch - c0) ** 2) * sc_inv)
    w_tot = (wy[:, None] * wx[None, :]) * wc
    return float(np.sum(w_tot * s_patch) / np.sum(w_tot))


def _make_grays_clip(core, arr: np.ndarray):
    h, w = arr.shape
    base = core.std.BlankClip(width=w, height=h, format=vs.GRAYS, length=1)

    def _fill(n, f):
        fout = f.copy()
        np.copyto(np.asarray(fout[0]), arr.astype(np.float32))
        return fout

    return core.std.ModifyFrame(base, base, _fill)


@pytest.mark.parametrize("rad", [1, 2])
@pytest.mark.parametrize("use_ref", [False, True], ids=["noref", "ref"])
def test_exact_small_radius_matches_oracle(core, rad, use_ref):
    # For radius <= 2 the full (2r+1)^2 square is evaluated, so output must
    # match the independent dense f64 oracle across interior, edges, and corners.
    rng = np.random.default_rng(100 + rad * 7 + int(use_ref))
    src_arr = rng.uniform(0.05, 0.95, (19, 37)).astype(np.float32)
    guide_arr = rng.uniform(0.1, 0.9, (19, 37)).astype(np.float32)
    src_clip = _make_grays_clip(core, src_arr)
    kw = dict(sigma_spatial=1.5, sigma_color=0.08, radius=rad)
    if use_ref:
        kw["ref"] = _make_grays_clip(core, guide_arr)
    got = np.asarray(src_clip.vszip.BilateralDirect(**kw).get_frame(0)[0])
    assert np.isfinite(got).all()
    g_ref = guide_arr if use_ref else src_arr
    for y0 in (0, 1, 9, 18):
        for x0 in (0, 1, 15, 16, 35, 36):
            exp = _dense_clamped_bilateral_oracle(src_arr, g_ref, x0, y0, rad, 1.5, 0.08)
            assert abs(float(got[y0, x0]) - exp) <= 2e-6, f"({x0},{y0}): got={got[y0,x0]} exp={exp}"


@pytest.mark.parametrize("case_id", ["narrow", "broad_rejected"])
def test_radius_128_129_boundary(core, case_id):
    if case_id == "narrow":
        # Narrow sigma: taps beyond r=128 fall below -24 log2 cutoff, so r=128
        # and r=129 must be bit-identical even at corners.
        src_arr = np.zeros((16, 32), dtype=np.float32)
        src_arr[0, 0] = 1.0
        src_arr[15, 31] = 0.8
        src_clip = _make_grays_clip(core, src_arr)
        guide_clip = core.std.BlankClip(width=32, height=16, format=vs.GRAYS, color=[0.0], length=1)
        f128 = src_clip.vszip.BilateralDirect(ref=guide_clip, sigma_spatial=2.0, sigma_color=0.1, radius=128)
        f129 = src_clip.vszip.BilateralDirect(ref=guide_clip, sigma_spatial=2.0, sigma_color=0.1, radius=129)
        assert_same_clip(f128, f129)
        return

    # Broad sigma with radius > 128 (explicit or via default round(3*sigma)) is
    # rejected up front rather than dropping into an impractical scalar path.
    tiny = core.std.BlankClip(width=16, height=16, format=vs.GRAYS, length=1)
    with pytest.raises(vs.Error, match="BilateralRecursive"):
        tiny.vszip.BilateralDirect(sigma_spatial=48.0, sigma_color=0.25, radius=129)
    with pytest.raises(vs.Error, match="BilateralRecursive"):
        tiny.vszip.BilateralDirect(sigma_spatial=43.0, sigma_color=0.25)
    # Explicit radius <= 128 at broad sigma still builds and runs via the table path.
    assert tiny.vszip.BilateralDirect(sigma_spatial=48.0, sigma_color=0.25, radius=128).get_frame(0) is not None


# --- behavioral contract ----------------------------------------------------


def test_passthrough_and_skip_ref(core, make_clip):
    src = make_clip(vs.YUV420P16)
    src_tagged = core.std.SetFrameProp(src, prop="_B2DTag", intval=99)

    calls = 0

    def _count(n, f):
        nonlocal calls
        calls += 1
        return f

    ref = core.std.ModifyFrame(src, src, _count)
    for kw in (dict(sigma_spatial=0.0), dict(sigma_color=0.0), dict(planes=[])):
        out = src_tagged.vszip.BilateralDirect(ref=ref, **kw)
        assert_same_clip(out, src_tagged)
        assert props(out)["_B2DTag"] == 99
        assert calls == 0

    # Enabling one plane must request ref.
    _ = src_tagged.vszip.BilateralDirect(ref=ref, planes=[0]).get_frame(0)
    assert calls == 1


def test_planes_aliasing_and_self_ref(make_clip):
    src = make_clip(vs.YUV420P16)
    out = src.vszip.BilateralDirect(sigma_spatial=3.0, sigma_color=0.05)
    for p in range(3):
        assert diff(out, src, plane=p) > 0.0

    luma_only = src.vszip.BilateralDirect(sigma_spatial=3.0, sigma_color=0.05, planes=[0])
    assert diff(luma_only, src, plane=0) > 0.0
    assert diff(luma_only, src, plane=1) == 0.0
    assert diff(luma_only, src, plane=2) == 0.0

    # Passing the same clip as `ref` matches default self-guide bit-for-bit.
    assert_same_clip(
        src.vszip.BilateralDirect(sigma_spatial=3.0, sigma_color=0.05, ref=src),
        out,
    )
    # A separate clip with identical pixels also matches bit-for-bit.
    clone = src.std.CopyFrameProps(src)
    assert_same_clip(
        src.vszip.BilateralDirect(sigma_spatial=3.0, sigma_color=0.05, ref=clone),
        out,
    )


def test_stride_handling(make_clip):
    cropped = make_clip(vs.GRAY16).std.Crop(left=27)
    args = dict(sigma_spatial=3.0, sigma_color=0.04)
    assert_same_clip(cropped.vszip.BilateralDirect(**args), repack(cropped).vszip.BilateralDirect(**args))


def test_large_radius_heap_ring(make_clip):
    # radius=30 needs 61 * 144 = 8784 floats (> 8192 stack ring) even without
    # `ref`, so both halves exercise the heap ring-buffer path.
    src = make_clip(vs.GRAY16)
    out = src.vszip.BilateralDirect(sigma_spatial=10.0, sigma_color=0.05, radius=30)
    assert diff(out, src) > 0.0
    out_ref = src.vszip.BilateralDirect(sigma_spatial=10.0, sigma_color=0.05, radius=30, ref=src.vszip.BoxBlur(hradius=2, vradius=2))
    assert diff(out_ref, src) > 0.0


@pytest.mark.parametrize(
    ("args", "msg"),
    [
        (dict(sigma_spatial=-1.0), "sigma_spatial"),
        (dict(sigma_spatial=1e7), "sigma_spatial"),
        (dict(sigma_spatial=[1, 2, 3, 4]), "too many elements"),
        (dict(sigma_color=-0.5), "sigma_color"),
        (dict(sigma_color=1e7), "sigma_color"),
        (dict(sigma_color=[0.02, 0.02, 0.02, 0.02]), "too many elements"),
        (dict(radius=0), "radius must be 1"),
        (dict(radius=-2), "radius must be 1"),
        (dict(radius=1_000_001), "radius must be 1"),
        (dict(radius=[3, 3, 3, 3]), "too many elements"),
        (dict(planes=[3]), "plane index"),
    ],
)
def test_validation_errors(make_clip, args, msg):
    with pytest.raises(vs.Error, match=msg):
        make_clip(vs.YUV420P16).vszip.BilateralDirect(**args)


def test_ref_mismatch_errors(core, make_clip):
    src = make_clip(vs.YUV420P16)
    with pytest.raises(vs.Error, match="same format and dimensions"):
        src.vszip.BilateralDirect(ref=make_clip(vs.YUV420P8))
    with pytest.raises(vs.Error, match="same format and dimensions"):
        src.vszip.BilateralDirect(ref=core.std.BlankClip(width=src.width + 2, height=src.height, format=vs.YUV420P16, length=src.num_frames))
    with pytest.raises(vs.Error, match="fewer frames"):
        (src + src).vszip.BilateralDirect(ref=src[:1])


# --- cross-ISA bit-exactness ------------------------------------------------


def _clip_sha256(clip: vs.VideoNode) -> str:
    h = hashlib.sha256()
    for n in range(clip.num_frames):
        f = clip.get_frame(n)
        for p in range(f.format.num_planes):
            h.update(np.ascontiguousarray(np.asarray(f[p])).tobytes())
    return h.hexdigest()


_XISA_CASES = [
    ("u8", vs.YUV420P8, dict(sigma_spatial=3.0, sigma_color=0.04)),
    ("u10", vs.YUV420P10, dict(sigma_spatial=2.5, sigma_color=0.03)),
    ("u16", vs.YUV420P16, dict(sigma_spatial=3.0, sigma_color=0.02)),
    ("f16", vs.GRAYH, dict(sigma_spatial=2.0, sigma_color=0.05)),
    ("f32", vs.YUV420PS, dict(sigma_spatial=3.0, sigma_color=0.03)),
    ("u16_ref", vs.YUV420P16, dict(sigma_spatial=3.0, sigma_color=0.04, _ref=True)),
]

# Verified across haswell (AVX2 FMA, V=8), znver4-sse4a (AVX-512 FMA, V=16 via SDE),
# and x86_64 (SSE2 no-FMA, V=4). AVX2 and AVX-512 are 100% bit-identical.
_XISA_HASHES_FMA: dict[str, str] = {
    "u8": "93984b69bfddde3247ab3a96943afd7f8ee54cd54315ab6704f53a61ac96a932",
    "u10": "bbb2ba5f5442ceee121d0d27f9024b3b8bc9c49e84a62696cfd32945eb7e53bc",
    "u16": "ddf000470d203d8e8b921f307fad1e58570138c99e2110365965a9b56fd68bd8",
    "f16": "0bb0645c95184d46bd05806f7ff4e049152805520e855b980d469f313edd3653",
    "f32": "ea7720efcab46ba8d0ec4560b5dd67d8cb6d5e4f1c2cae3ec2d5c640b9dbdad1",
    "u16_ref": "2913ec7338d82a94cbf967359e0650ebb5982c066bafbd1383ca63fe6c59c425",
}
_XISA_HASHES_NO_FMA: dict[str, str] = {
    "u8": "93984b69bfddde3247ab3a96943afd7f8ee54cd54315ab6704f53a61ac96a932",
    "u10": "9c835a33d066fb47df8a4ba089f9a7b4d399607cd793ed6c5e16d9149777d33c",
    "u16": "5964051d6373a05f429aa7d40bcf7a1d85e863983b8e1186c7fb018bcc8c8b1e",
    "f16": "534e73c0bd0facc9a96edc115d9bf4fffad5eed36614b252d5715dc39f5b5068",
    "f32": "090a823889f2a8f2f5bf9b545ea961e62a0223c0e2c0b519da3275c7575a21f0",
    "u16_ref": "2b2674adcab9acf375705d5b27d6a1b805404f519b49c300689073b72be37ebf",
}


@pytest.fixture(scope="module")
def xisa_expected(make_clip) -> dict[str, str]:
    """Select one table per build from `f32` (which differs between FMA and
    non-FMA), so every case in the run must agree with that single ISA table."""
    src = make_clip(vs.YUV420PS, "odd")
    got = _clip_sha256(src.vszip.BilateralDirect(sigma_spatial=3.0, sigma_color=0.03))
    if got == _XISA_HASHES_FMA["f32"]:
        return _XISA_HASHES_FMA
    if got == _XISA_HASHES_NO_FMA["f32"]:
        return _XISA_HASHES_NO_FMA
    raise AssertionError(f"f32 probe hash {got} matches neither FMA nor no-FMA table")


@pytest.mark.parametrize(("cid", "fmt", "kw"), _XISA_CASES, ids=[c[0] for c in _XISA_CASES])
def test_cross_isa_determinism(make_clip, xisa_expected, cid, fmt, kw):
    src = make_clip(fmt, "odd")
    args = {k: v for k, v in kw.items() if k != "_ref"}
    if kw.get("_ref"):
        args["ref"] = src.vszip.BoxBlur(hradius=2, vradius=2)
    got = _clip_sha256(src.vszip.BilateralDirect(**args))
    assert got == xisa_expected[cid], f"{cid}: got {got}, expected {xisa_expected[cid]}"
