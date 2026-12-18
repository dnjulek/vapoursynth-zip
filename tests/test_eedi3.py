import numpy as np
import pytest
import vapoursynth as vs

from golden import Case, grid, sweep
from helpers import assert_same_clip, diff, max_abs_diff, repack

# EEDI3 / EEDI3H (Zig SIMD port of eedi3m's EEDI3). Edge-directed
# interpolation: the missing field is reconstructed by a DP that finds the
# best non-crossing warping between neighbour lines. EEDI3 interpolates rows
# (vertical), EEDI3H interpolates columns (horizontal) by running the very same
# kernel over a transposed copy, so EEDI3H is bit-exact to T+EEDI3+T. The
# plugin accepts 8-16 bit integer and 32-bit float on any planar/gray format;
# every plane is interpolated independently. Int clips run the identical f32
# cost/DP pipeline at native pixel scale (beta/gamma/vthresh scaled by
# 1 << (bits-8) like eedi3m) with stores rounded half-up and clamped to
# [0, peak]. All math is deterministic, so goldens are stable. Output differs
# from eedi3m only by documented, accepted divergences (always-padded cost3 at
# borders, f32 vs int rounding inside the cost/vcheck heuristics — a small
# fraction of near-tie pixels) and by `hp` actually doing half-pel (eedi3m's
# `hp` is a no-op).
#
# dh=False requires the interpolated axis (height for EEDI3, width for EEDI3H)
# to be mod 2, so the base 640x320 "full" geometry is used for goldens; the
# "odd"/"tiny" geometries would make that axis odd and are rejected.
FLOAT_FMTS = [vs.GRAYS, vs.YUV420PS, vs.YUV444PS, vs.RGBS]
INT_FMTS = [vs.GRAY8, vs.GRAY16, vs.YUV420P10, vs.RGB24]

CASES = (
    sweep(
        base_fmt=vs.GRAYS,
        base_args=dict(field=1),
        formats=FLOAT_FMTS,
        args=(
            grid(field=[0])
            + grid(dh=[True])  # double height; field stays 0/1
            + grid(nrad=[0, 3], mdis=[40])
            + grid(hp=[True])  # real half-pel (eedi3m ignores hp)
            + grid(vcheck=[0, 1, 3])
            + grid(alpha=[0.4], beta=[0.3], gamma=[40.0])
            + grid(gamma=[0.0])
        ),
    )
    + [
        # double-rate (bob): output has 2x frames, frame 0 is interpolated
        Case(vs.GRAYS, args=dict(field=2)),
        Case(vs.YUV420PS, args=dict(field=3, dh=False)),
        # strong edge connection
        Case(vs.GRAYS, args=dict(field=1, alpha=0.9, beta=0.05, gamma=2.0, mdis=30)),
    ]
    # integer path: same kernel at native scale + quantized stores; sweep the
    # int formats on the base args and the store-quantization-heavy modes on
    # GRAY8 (hp/vcheck quantize in extra places, dh copies the kept field).
    + sweep(
        base_fmt=vs.GRAY8,
        base_args=dict(field=1),
        formats=INT_FMTS,
        args=(
            grid(dh=[True])
            + grid(hp=[True])
            + grid(vcheck=[0, 3])
            + grid(nrad=[0], mdis=[40])
        ),
    )
    + [Case(vs.GRAY16, args=dict(field=2))]
)

# EEDI3H mirrors EEDI3 but on the width axis (640 is even, so dh=False is fine).
CASES_H = (
    sweep(
        base_fmt=vs.GRAYS,
        base_args=dict(field=1),
        formats=FLOAT_FMTS,
        args=(
            grid(field=[0])
            + grid(dh=[True])
            + grid(nrad=[3], mdis=[40])
            + grid(hp=[True])
            + grid(vcheck=[0, 3])
        ),
    )
    + [Case(vs.GRAYS, args=dict(field=2))]
    + sweep(
        base_fmt=vs.GRAY8,
        base_args=dict(field=1),
        formats=[vs.GRAY8, vs.GRAY16, vs.YUV420P10],
        args=grid(hp=[True]) + grid(vcheck=[0]),
    )
)


@pytest.fixture(scope="module")
def grays(make_clip):
    return make_clip(vs.GRAYS)


@pytest.fixture(scope="module")
def yuv(make_clip):
    return make_clip(vs.YUV444PS)


@pytest.mark.parametrize("case", CASES, ids=str)
def test_golden_eedi3(golden, make_clip, case):
    src = make_clip(case.fmt, case.geometry)
    golden.check("eedi3", case, src.vszip.EEDI3(**case.args))


@pytest.mark.parametrize("case", CASES_H, ids=str)
def test_golden_eedi3h(golden, make_clip, case):
    src = make_clip(case.fmt, case.geometry)
    golden.check("eedi3h", case, src.vszip.EEDI3H(**case.args))


# --- behavioral contract ----------------------------------------------------


def test_field_doubles_height(grays):
    out = grays.vszip.EEDI3(field=1, dh=True)
    assert (out.width, out.height) == (grays.width, grays.height * 2)


def test_dh_false_keeps_dimensions(grays):
    out = grays.vszip.EEDI3(field=1)
    assert (out.width, out.height) == (grays.width, grays.height)


def test_double_rate_doubles_frames(grays):
    clip = grays.std.Loop(4)  # 4 frames -> 8 after bobbing
    out = clip.vszip.EEDI3(field=2)
    assert out.num_frames == clip.num_frames * 2


def test_eedi3h_doubles_width(grays):
    out = grays.vszip.EEDI3H(field=1, dh=True)
    assert (out.width, out.height) == (grays.width * 2, grays.height)


@pytest.mark.parametrize("fmt", [vs.GRAYS, vs.GRAY8, vs.GRAY16])
def test_eedi3h_matches_transpose_eedi3(make_clip, fmt):
    # EEDI3H runs the identical kernel on a transposed copy, so it is bit-exact
    # to Transpose -> EEDI3 -> Transpose for every option combination and
    # sample type (the int path quantizes at the same logical points).
    src = make_clip(fmt)
    for kw in (dict(field=1), dict(field=0, vcheck=0), dict(field=1, dh=True),
               dict(field=1, hp=True, vcheck=3), dict(field=1, nrad=3, mdis=40)):
        h = src.vszip.EEDI3H(**kw)
        t = src.std.Transpose().vszip.EEDI3(**kw).std.Transpose()
        assert max_abs_diff(h, t) == 0.0, kw


def test_all_planes_processed(yuv):
    out = yuv.vszip.EEDI3(field=1)
    for p in range(3):
        assert diff(out, yuv, plane=p) > 0.0  # every plane interpolated


def test_higher_mdis_changes_output(grays):
    lo = grays.vszip.EEDI3(field=1, mdis=1)
    hi = grays.vszip.EEDI3(field=1, mdis=40)
    assert max_abs_diff(lo, hi) > 0.0


def test_hp_is_implemented(grays):
    # unlike eedi3m (where hp is a no-op), vszip actually does half-pel steps
    assert max_abs_diff(grays.vszip.EEDI3(field=1, hp=True), grays.vszip.EEDI3(field=1, hp=False)) > 0.0


def test_vcheck_changes_output(grays):
    assert max_abs_diff(grays.vszip.EEDI3(field=1, vcheck=0), grays.vszip.EEDI3(field=1, vcheck=3)) > 0.0


def test_float_output_is_finite(make_clip):
    # the 4-tap cubic legitimately overshoots the nominal range (ringing), like
    # eedi3m, and is intentionally not clamped; just assert nothing blows up.
    out = make_clip(vs.YUV444PS).vszip.EEDI3(field=1)
    for p in range(3):
        s = out.std.PlaneStats(plane=p).get_frame(0).props
        assert -2.0 < s["PlaneStatsMin"] <= s["PlaneStatsMax"] < 2.0


@pytest.mark.parametrize("fmt,bits", [(vs.GRAY8, 8), (vs.YUV420P10, 10), (vs.GRAY16, 16)])
def test_int_output_format_preserved(make_clip, fmt, bits):
    # int output keeps the input format; unlike float, cubic overshoot is
    # clamped to [0, peak] on store (verified against eedi3m's int path).
    src = make_clip(fmt)
    out = src.vszip.EEDI3(field=1, vcheck=3)
    assert out.format.id == src.format.id
    f = out.std.PlaneStats().get_frame(0).props
    assert 0 <= f["PlaneStatsMin"] <= f["PlaneStatsMax"] <= (1 << bits) - 1


def test_stride_handling(grays):
    # odd width (cropped) exercises the scalar tail of the per-line kernel; the
    # height stays even so dh=False is valid.
    cropped = grays.std.Crop(left=19)
    out_a = cropped.vszip.EEDI3(field=1, mdis=10)
    out_b = repack(cropped).vszip.EEDI3(field=1, mdis=10)
    assert_same_clip(out_a, out_b)


# --- sclip / mclip ----------------------------------------------------------


@pytest.mark.parametrize("fmt", [vs.GRAYS, vs.GRAY8])
def test_sclip_changes_vcheck_output(make_clip, fmt):
    # with vcheck>0 the reliability check blends toward `cint`; sclip supplies a
    # custom cint, so a non-trivial sclip changes the result (float and int).
    src = make_clip(fmt)
    sclip = src.std.BoxBlur(hradius=4, vradius=4)
    with_sclip = src.vszip.EEDI3(field=1, vcheck=3, sclip=sclip)
    no_sclip = src.vszip.EEDI3(field=1, vcheck=3)
    assert max_abs_diff(with_sclip, no_sclip) > 0.0


@pytest.mark.parametrize("fmt,thr", [(vs.GRAYS, 0.1), (vs.GRAY8, 26)])
def test_mclip_gray_accepted_and_masks(make_clip, fmt, thr):
    # a gray mask restricts edge-directed interpolation to nonzero pixels; an
    # empty mask (all zero) forces plain cubic everywhere -> differs from the
    # full edge-directed result. Runs on float and int clips (the mask itself
    # is always converted to Gray8 internally).
    src = make_clip(fmt)
    edge = src.std.Prewitt().std.Binarize(thr).std.Maximum()
    empty = src.std.BlankClip(color=[0])
    masked = src.vszip.EEDI3(field=1, mclip=edge)
    cubic = src.vszip.EEDI3(field=1, mclip=empty)
    assert max_abs_diff(masked, cubic) > 0.0


def test_mclip_float_gray_is_converted(grays):
    # a non-8-bit (float) gray mask is converted internally; it must run.
    edge = grays.std.Prewitt().std.Binarize(0.1)
    grays.vszip.EEDI3(field=1, mclip=edge).get_frame(0)


@pytest.mark.parametrize("fmt", [vs.YUV420PS, vs.YUV420P16, vs.YUV422PS])
@pytest.mark.parametrize("horiz", [False, True])
@pytest.mark.parametrize("dh", [False, True])
def test_mclip_subsampled_chroma_or_downsample(make_clip, fmt, horiz, dh):
    # A single full-res Gray mclip drives every plane; subsampled chroma planes
    # spatially OR-downsample each 2^subsampling_w x 2^subsampling_h luma block
    # onto the chroma grid (matching vszipvk).
    src = make_clip(fmt).std.Crop(right=640 - 192, bottom=320 - 128)
    w, h = src.width, src.height
    rng = np.random.default_rng(42)
    m_arr = (rng.random((h, w)) < 0.03).astype(np.uint8) * 255
    # Put activity exclusively in the bottom-right quadrant too so a buggy
    # top-left crop would see an all-zero mask on chroma.
    m_arr[: h // 2, : w // 2] = 0

    m_base = vs.core.std.BlankClip(width=w, height=h, format=vs.GRAY8, length=1, color=[0])

    def fill_luma(n, f):
        fout = f.copy()
        np.copyto(np.asarray(fout[0]), m_arr)
        return fout

    m_luma = vs.core.std.ModifyFrame(m_base, m_base, fill_luma)

    sw = 1 << src.format.subsampling_w
    sh = 1 << src.format.subsampling_h
    cw, ch = w // sw, h // sh
    m_chroma_arr = (m_arr.reshape(ch, sh, cw, sw) != 0).any(axis=(1, 3)).astype(np.uint8) * 255
    mc_base = vs.core.std.BlankClip(width=cw, height=ch, format=vs.GRAY8, length=1, color=[0])

    def fill_chroma(n, f):
        fout = f.copy()
        np.copyto(np.asarray(fout[0]), m_chroma_arr)
        return fout

    m_chroma = vs.core.std.ModifyFrame(mc_base, mc_base, fill_chroma)

    fn = (lambda c, **kw: c.vszip.EEDI3H(**kw)) if horiz else (lambda c, **kw: c.vszip.EEDI3(**kw))
    yuv_out = fn(src, field=1, dh=dh, vcheck=2, mclip=m_luma).get_frame(0)
    for plane in (1, 2):
        c_plane = vs.core.std.ShufflePlanes(src, planes=plane, colorfamily=vs.GRAY)
        ref_plane = fn(c_plane, field=1, dh=dh, vcheck=2, mclip=m_chroma).get_frame(0)
        assert np.array_equal(np.asarray(yuv_out[plane]), np.asarray(ref_plane[0]))


@pytest.mark.parametrize("horiz", [False, True])
def test_odd_chroma_axis_runs_vcheck_on_last_interior_line(make_clip, horiz):
    # YUV420 with interpolated axis = 10 has chroma axis = 5 (odd): with field=0
    # and dh=False there are 3 interpolated chroma lines (0, 2, 4), so interior
    # line 2 has both neighbours (0 and 4) and must be vchecked. With an empty
    # mclip (dmap=0 everywhere), vcheck replaces interior interpolated lines with
    # sclip exactly.
    base = make_clip(vs.YUV420PS)
    src = base.std.Crop(right=640 - 10, bottom=320 - 64) if horiz else base.std.Crop(right=640 - 64, bottom=320 - 10)
    sclip = vs.core.std.BlankClip(src, color=[0.25, 0.25, 0.25])
    mclip = vs.core.std.BlankClip(width=src.width, height=src.height, format=vs.GRAY8, length=1, color=[0])
    fn = (lambda c, **kw: c.vszip.EEDI3H(**kw)) if horiz else (lambda c, **kw: c.vszip.EEDI3(**kw))
    out = fn(src, field=0, vcheck=2, sclip=sclip, mclip=mclip).get_frame(0)
    for plane in (1, 2):
        arr = np.asarray(out[plane])
        line = arr[:, 2] if horiz else arr[2, :]
        assert np.all(line == 0.25)


# --- validation / format rejection ------------------------------------------


@pytest.mark.parametrize("fmt", [vs.GRAYH, vs.GRAY32])
def test_unsupported_format_rejected(fmt):
    # f16 and 17+ bit int are not supported (same envelope as eedi3m).
    # BlankClip: resize can't even produce GRAY32.
    clip = vs.core.std.BlankClip(format=fmt, width=64, height=64)
    with pytest.raises(vs.Error, match="8-16 bit integer and 32-bit float"):
        clip.vszip.EEDI3(field=1).get_frame(0)


@pytest.mark.parametrize(
    ("args", "msg"),
    [
        (dict(field=4), "field must be"),
        (dict(field=-1), "field must be"),
        (dict(field=2, dh=True), "field must be 0 or 1 when dh"),
        (dict(field=1, alpha=1.5), "alpha"),
        (dict(field=1, beta=-0.1), "beta"),
        (dict(field=1, alpha=0.8, beta=0.8), "alpha . beta"),
        (dict(field=1, gamma=-1.0), "gamma"),
        (dict(field=1, nrad=4), "nrad"),
        (dict(field=1, mdis=0), "mdis"),
        (dict(field=1, mdis=41), "mdis"),
        (dict(field=1, vcheck=4), "vcheck"),
        (dict(field=1, vcheck=2, vthresh0=0.0), "vthresh"),
    ],
)
def test_param_validation(grays, args, msg):
    with pytest.raises(vs.Error, match=msg):
        grays.vszip.EEDI3(**args).get_frame(0)


def test_odd_axis_rejected_without_dh(make_clip):
    # EEDI3 needs even height, EEDI3H needs even width when dh=False
    odd_h = make_clip(vs.GRAYS).std.Crop(bottom=1)
    with pytest.raises(vs.Error, match="height must be mod 2"):
        odd_h.vszip.EEDI3(field=1).get_frame(0)
    odd_w = make_clip(vs.GRAYS).std.Crop(right=1)
    with pytest.raises(vs.Error, match="width must be mod 2"):
        odd_w.vszip.EEDI3H(field=1).get_frame(0)


def test_mclip_must_be_gray(yuv):
    with pytest.raises(vs.Error, match="mclip must be Gray"):
        yuv.vszip.EEDI3(field=1, mclip=yuv).get_frame(0)


def test_mclip_dimension_mismatch_rejected(grays):
    wrong = grays.std.AddBorders(right=2).std.Binarize(0.1)
    with pytest.raises(vs.Error, match="mclip's dimensions"):
        grays.vszip.EEDI3(field=1, mclip=wrong).get_frame(0)


def test_sclip_mismatch_rejected(grays):
    wrong = grays.std.AddBorders(right=2)
    with pytest.raises(vs.Error, match="sclip"):
        grays.vszip.EEDI3(field=1, vcheck=2, sclip=wrong).get_frame(0)


@pytest.mark.parametrize(
    "fmt",
    [vs.GRAYS, vs.YUV420PS, vs.YUV422PS, vs.YUV444PS, vs.RGBS,
     vs.GRAY8, vs.GRAY10, vs.GRAY16, vs.YUV420P8, vs.YUV422P10, vs.YUV444P16, vs.RGB24],
)
def test_all_supported_formats_run(make_clip, fmt):
    make_clip(fmt).vszip.EEDI3(field=1).get_frame(0)
