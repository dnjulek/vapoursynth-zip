"""DFTTest vs vszip: bit-exact across formats, parameters, curves, temporal
window edges, cropped sources, alpha passthrough, request order, and errors."""

import random

import numpy as np
import pytest

import harness as H
from avsrt import AvsError

FMTS = ["Y8", "Y10", "Y16", "Y32", "YV12", "YUV420P10", "YUV420P16", "YUV444PS", "RGBP", "RGBPS"]


def same(avs_clip, vs_clip, order=None, planes=None):
    assert avs_clip.num_frames == vs_clip.num_frames
    assert (avs_clip.width, avs_clip.height) == (vs_clip.width, vs_clip.height)
    ns = list(range(avs_clip.num_frames)) if order is None else order
    for n, x, y in zip(ns, [avs_clip.frame(n) for n in ns], H.vs_frames(vs_clip, ns)):
        H.compare_planes(x, y, 0.0, what=f"frame {n}", planes=planes)


@pytest.mark.parametrize("fmt", FMTS)
def test_formats(env, fmt):
    pair = H.Pair(env, fmt, H.make_frames(fmt, w=80, h=64, n=5))
    a, v = H.run_both(env, pair, "DFTTest", {})
    same(a, v)


@pytest.mark.parametrize(
    "args",
    [
        {"tbsize": 1},
        {"tbsize": 5},
        {"tbsize": 7},
        {"sosize": 0},
        {"sosize": 8},
        {"sosize": 14},
        {"ftype": 0, "sigma": 12.0, "f0beta": 0.5},
        {"ftype": 0, "sigma": 8.0, "f0beta": 0.7},
        {"ftype": 1, "sigma": 12.0},
        {"ftype": 2, "sigma": 0.8},
        {"ftype": 3, "sigma": 0.5, "sigma2": 1.2, "pmin": 1.0, "pmax": 100.0},
        {"ftype": 4, "sigma": 1.0, "pmin": 1.0, "pmax": 200.0},
        {"zmean": False},
        {"swin": 4, "twin": 4, "sbeta": 3.0, "tbeta": 2.0},
        {"slocation": [0.0, 2.0, 0.5, 8.0, 1.0, 16.0], "ssystem": 0},
        {"slocation": [0.0, 2.0, 0.5, 8.0, 1.0, 16.0], "ssystem": 1},
        {"ssx": [0.0, 4.0, 1.0, 12.0], "ssy": [0.0, 6.0, 1.0, 10.0], "sst": [0.0, 5.0, 1.0, 15.0]},
    ],
)
def test_parameters(env, args):
    fmt = "Y32"
    pair = H.Pair(env, fmt, H.make_frames(fmt, w=72, h=56, n=5))
    a, v = H.run_both(env, pair, "DFTTest", args)
    same(a, v)


@pytest.mark.parametrize("planes", [[0], [1, 2], [0, 2]])
def test_planes(env, planes):
    fmt = "YUV420P16"
    pair = H.Pair(env, fmt, H.make_frames(fmt, w=80, h=64, n=3))
    a, v = H.run_both(env, pair, "DFTTest", {"planes": planes})
    same(a, v)


def test_cropped_source(env):
    """Horizontally cropped planes have unaligned starts and foreign pitches."""
    fmt = "YV12"
    pair = H.Pair(env, fmt, H.make_frames(fmt, w=128, h=80, n=3))
    env.set_clip("src", pair.avs)
    a = env.eval("src.Crop(6, 2, -26, -6).avszip_DFTTest(tbsize=3)")
    v = H.vszip().DFTTest(H.core.std.Crop(pair.vs, 6, 26, 2, 6), tbsize=3)
    same(a, v)


def test_alpha_passes_through(env):
    fmt = "YUV420P16"
    pair = H.Pair(env, fmt, H.make_frames(fmt, w=64, h=64, n=3))
    env.set_clip("src", pair.avs)
    a = env.eval("src.AddAlphaPlane(1234).avszip_DFTTest()")
    v = H.vszip().DFTTest(pair.vs)
    same(a, v, planes=[0, 1, 2])
    for n in range(a.num_frames):
        alpha = a.frame(n).planes[3]
        assert (alpha == 1234).all()


def test_request_order(env):
    fmt = "Y16"
    pair = H.Pair(env, fmt, H.make_frames(fmt, w=64, h=48, n=7))
    a, v = H.run_both(env, pair, "DFTTest", {"tbsize": 5})
    order = list(range(7))
    random.Random(11).shuffle(order)
    same(a, v, order=order + [6, 0, 3, 3])


@pytest.mark.parametrize(
    ("call", "msg"),
    [
        ("g.avszip_DFTTest(ftype=5)", "ftype must be"),
        ("g.avszip_DFTTest(pmin=-1.0)", "pmin/pmax must be >= 0"),
        ("g.avszip_DFTTest(sbsize=8)", "sbsize must be 16"),
        ("g.avszip_DFTTest(sosize=13)", "divisor of sbsize"),
        ("g.avszip_DFTTest(tbsize=4)", "tbsize must be odd"),
        ("g.avszip_DFTTest(tbsize=9)", "tbsize must be odd, 1..7"),
        ("g.avszip_DFTTest(swin=12)", "swin/twin must be 0..11"),
        ("g.avszip_DFTTest(f0beta=0.0)", "f0beta must be > 0"),
        ("g.avszip_DFTTest(ssystem=2)", "ssystem must be 0 or 1"),
        ("g.avszip_DFTTest(slocation=[0.0, 1.0, 1.0])", "non-zero multiple of 2"),
        ("g.avszip_DFTTest(slocation=[0.5, 1.0, 1.0, 2.0])", "cover the full"),
        ("g.avszip_DFTTest(slocation=[0.0, 1.0, 0.0, 2.0, 1.0, 4.0])", "duplicate"),
        ("g.avszip_DFTTest(swin=6, sosize=0, zmean=true)", "zero DC"),
        ("tiny.avszip_DFTTest()", "too small"),
    ],
)
def test_errors(env, call, msg):
    env.eval(
        'g = BlankClip(pixel_type="Y32", length=3, width=64, height=48)\n'
        'tiny = BlankClip(pixel_type="Y8", length=3, width=13, height=13)',
        want_clip=False,
    )
    with pytest.raises(AvsError, match=msg) as e:
        env.eval(call)
    assert str(e.value).startswith("avszip_DFTTest:")


@pytest.mark.parametrize("tbsize", [3, 7])
def test_last_frames_of_the_longest_clip(tbsize):
    H.assert_long_clip_edges(f"{{c}}.avszip_DFTTest(tbsize={tbsize})")
