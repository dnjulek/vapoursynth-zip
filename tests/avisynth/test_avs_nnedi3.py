"""NNEDI3 vs vszip."""

import random

import numpy as np
import pytest

import harness as H
from avsrt import AvsError

FMTS = ["Y8", "YV12", "YUV444P10", "YUV420P16", "Y32", "YUV420PS"]


def same(avs_clip, vs_clip, props=(), order=None):
    assert avs_clip.num_frames == vs_clip.num_frames
    assert (avs_clip.width, avs_clip.height) == (vs_clip.width, vs_clip.height)
    ns = list(range(avs_clip.num_frames)) if order is None else order
    for n, x, y in zip(ns, [avs_clip.frame(n) for n in ns], H.vs_frames(vs_clip, ns)):
        H.compare_planes(x, y, what=f"frame {n}")
        H.compare_props(x, y, props, what=f"frame {n}")


@pytest.mark.parametrize("fmt", FMTS)
@pytest.mark.parametrize(
    "args",
    [
        {"field": 0},
        {"field": 1},
        {"field": 1, "dh": True},
        {"field": 0, "dh": True, "pscrn": 0},
        {"field": 1, "pscrn": 1, "nsize": 4, "nns": 0},
        {"field": 1, "pscrn": 4, "nsize": 0, "nns": 2, "qual": 2, "etype": 1},
        {"field": 1, "int16_predictor": False},
    ],
)
def test_nnedi3(env, fmt, args):
    pair = H.Pair(env, fmt, H.make_frames(fmt, w=64, h=48, n=2))
    a, v = H.run_both(env, pair, "NNEDI3", args)
    same(a, v, props=["_FieldBased"])


@pytest.mark.parametrize("field", [2, 3])
def test_nnedi3_bob(env, field):
    fmt = "YV12"
    pair = H.Pair(env, fmt, H.make_frames(fmt, w=64, h=48, n=3))
    a, v = H.run_both(env, pair, "NNEDI3", {"field": field})
    assert a.fps == (48, 1)
    assert v.fps.numerator == 48 and v.fps.denominator == 1
    same(a, v, props=["_FieldBased"])
    order = list(range(a.num_frames))
    random.Random(9).shuffle(order)
    same(a, v, order=order + [0, 5, 0])


def test_nnedi3_planes_and_props(env):
    fmt = "YUV420P16"
    pair = H.Pair(env, fmt, H.make_frames(fmt, w=64, h=48, n=2), props={"_FieldBased": 2, "_Field": 1})
    a, v = H.run_both(env, pair, "NNEDI3", {"field": 2, "planes": [0]})
    same(a, v, props=["_FieldBased"])
    assert "_Field" not in a.frame(0).props


def test_nnedi3_alpha(env):
    base = H.make_frames("YV12", w=32, h=24, n=1)
    alpha = np.arange(32 * 24, dtype=np.uint8).reshape(24, 32)
    frames = [base[0] + [alpha]]
    src = env.source(frames, "YUVA420")
    out = env.invoke("avszip_NNEDI3", src, field=1)
    # Alpha plane (index 3) copied verbatim when dh=False.
    f = out.frame(0)
    assert np.array_equal(f.planes[3], alpha)
    with pytest.raises(AvsError, match="alpha"):
        env.invoke("avszip_NNEDI3", src, field=1, dh=True)


def test_nnedi3_errors(env):
    env.eval(
        'src = BlankClip(pixel_type="YV12", length=2, width=64, height=48)\n'
        'odd = BlankClip(pixel_type="YV24", length=2, width=64, height=47)',
        want_clip=False,
    )
    with pytest.raises(AvsError, match="field must be 0, 1, 2, or 3"):
        env.eval("src.avszip_NNEDI3(4)")
    with pytest.raises(AvsError, match="field must be 0 or 1 when dh"):
        env.eval("src.avszip_NNEDI3(2, dh=true)")
    with pytest.raises(AvsError, match="height must be mod 2"):
        env.eval("odd.avszip_NNEDI3(0)")
    with pytest.raises(AvsError, match="all planes must be processed when dh=True"):
        env.eval("src.avszip_NNEDI3(1, dh=true, planes=[0])")
    with pytest.raises(AvsError, match="pscrn"):
        env.eval("src.avszip_NNEDI3(1, pscrn=5)")
