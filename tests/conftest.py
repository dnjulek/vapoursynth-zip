"""Shared fixtures for the vszip test suite.

The suite drives the freshly built plugin in-process (no vspipe). Build it
first with `zig build`, or point VSZIP_LIB at an existing library.
"""

import os
import sys
from pathlib import Path

import pytest
import vapoursynth as vs

REPO_ROOT = Path(__file__).resolve().parents[1]
IMAGE = Path(__file__).resolve().parent / "image.png"


def pytest_addoption(parser):
    parser.addoption(
        "--update-goldens",
        action="store_true",
        default=False,
        help="regenerate tests/goldens/*.json from the current build instead of comparing",
    )


def pytest_configure(config):
    from golden import GoldenStore

    config._golden_store = GoldenStore(config.getoption("--update-goldens"))


def pytest_runtest_logreport(report):
    # module file names that had at least one skipped test (stale-golden
    # detection must not blame keys those tests would have checked)
    if report.skipped:
        mod = Path(report.nodeid.split("::", 1)[0]).name
        _SKIPPED_MODULES.add(mod)


_SKIPPED_MODULES: set[str] = set()
_DESELECTED = [False]


def pytest_deselected(items):
    if items:
        _DESELECTED[0] = True


def _is_full_run(config) -> bool:
    """No -k/-m/--lf deselection and no narrower path or node-id arguments."""
    if config.option.keyword or config.option.markexpr or _DESELECTED[0]:
        return False
    tests_dir = Path(__file__).resolve().parent
    for arg in config.args:
        if "::" in arg:
            return False
        p = Path(arg)
        p = (p if p.is_absolute() else Path(config.invocation_params.dir) / p).resolve()
        if p not in (tests_dir, tests_dir.parent):
            return False
    return True


def pytest_sessionfinish(session, exitstatus):
    store = getattr(session.config, "_golden_store", None)
    if store is None:
        return
    if exitstatus in (pytest.ExitCode.OK, pytest.ExitCode.TESTS_FAILED) and _is_full_run(session.config):
        stale = store.stale(_SKIPPED_MODULES)
        if stale and store.update:
            store.prune(stale)
        elif stale:
            tr = session.config.pluginmanager.get_plugin("terminalreporter")
            lines = ["stale golden data (run a full `pytest --update-goldens` to prune):"]
            for name, keys in stale.items():
                if keys is None:
                    lines.append(f"  goldens/{name}.json: no test module refers to it")
                else:
                    shown = ", ".join(keys[:5]) + (f", ... (+{len(keys) - 5})" if len(keys) > 5 else "")
                    lines.append(f"  goldens/{name}.json: {len(keys)} unchecked key(s): {shown}")
            if tr is not None:
                tr.write_line("")
                for line in lines:
                    tr.write_line(line, red=True)
            session.exitstatus = pytest.ExitCode.TESTS_FAILED
    store.save()


@pytest.fixture(scope="session")
def golden(request):
    return request.config._golden_store


def _plugin_path() -> Path:
    env = os.environ.get("VSZIP_LIB")
    if env:
        return Path(env)
    if sys.platform == "win32":
        return REPO_ROOT / "zig-out" / "bin" / "vszip.dll"
    suffix = "dylib" if sys.platform == "darwin" else "so"
    return REPO_ROOT / "zig-out" / "lib" / f"libvszip.{suffix}"


def _load_vszip() -> vs.Core:
    core = vs.core
    path = _plugin_path().resolve()
    if not hasattr(core, "vszip"):
        if not path.is_file():
            pytest.exit(
                f"vszip plugin not found at {path}; run `zig build` first or set VSZIP_LIB",
                returncode=2,
            )
        core.std.LoadPlugin(str(path))
    loaded = Path(core.vszip.plugin_path).resolve()
    if loaded != path:
        raise RuntimeError(
            f"vszip already loaded from {loaded}, but tests requested {path}; "
            "disable the autoloaded copy or set VSZIP_LIB to the intended build")
    return core


@pytest.fixture(scope="session")
def core() -> vs.Core:
    return _load_vszip()


@pytest.fixture(scope="session")
def vulkan_gpu(core: vs.Core) -> bool:
    """True when vszip is built with Vulkan support and a usable compute device exists."""
    if not hasattr(core.vszip, "GaussBlur"):
        pytest.skip("vszip built without Vulkan support (-Dvulkan=false)")
    try:
        clip = core.std.BlankClip(width=16, height=16, format=vs.GRAY8, length=1).std.GPUUpload()
        _ = core.vszip.GaussBlur(clip, sigma=1.0).std.GPUDownload().get_frame(0)
    except vs.Error as e:
        pytest.skip(f"no usable Vulkan compute device on this host: {e}")
    return True


@pytest.fixture(scope="session")
def src_rgb(core: vs.Core) -> vs.VideoNode:
    """Single-frame 640x320 RGB24 crop of the test image."""
    clip = core.vszip.ImageRead(str(IMAGE))
    return clip.std.Crop(left=clip.width - 640, bottom=clip.height - 320)


@pytest.fixture(scope="session")
def to_gray(src_rgb: vs.VideoNode):
    """Factory: the source as a GRAY clip in the given format."""

    def convert(fmt: int) -> vs.VideoNode:
        return src_rgb.resize.Bilinear(format=fmt, matrix=1).std.RemoveFrameProps("_Matrix")

    return convert


@pytest.fixture(scope="session")
def to_yuv(src_rgb: vs.VideoNode):
    """Factory: the source as a YUV clip in the given format."""

    def convert(fmt: int) -> vs.VideoNode:
        return src_rgb.resize.Bilinear(format=fmt, matrix=1)

    return convert


def _convert(src_rgb: vs.VideoNode, fmt: int) -> vs.VideoNode:
    f = vs.core.get_video_format(fmt)
    if f.color_family == vs.GRAY:
        return src_rgb.resize.Bilinear(format=fmt, matrix=1).std.RemoveFrameProps("_Matrix")
    if f.color_family == vs.YUV:
        return src_rgb.resize.Bilinear(format=fmt, matrix=1)
    return src_rgb if fmt == src_rgb.format.id else src_rgb.resize.Bilinear(format=fmt)


def _geometry(clip: vs.VideoNode, geometry: str) -> vs.VideoNode:
    """Geometry variants for golden cases. `odd` shaves the subsampling-mod
    minimum off each axis so width/height stop being multiples of the SIMD
    vector length; `tiny` is smaller than any vector register, forcing the
    scalar tail paths (cropped from an interior region, not a flat corner)."""
    f = clip.format
    wmod, hmod = 1 << f.subsampling_w, 1 << f.subsampling_h
    if geometry == "full":
        return clip
    if geometry == "odd":
        return clip.std.Crop(right=wmod, bottom=hmod)
    if geometry == "tiny":
        return clip.std.CropAbs(width=13 - 13 % wmod, height=7 - 7 % hmod, left=200, top=100)
    raise ValueError(f"unknown geometry {geometry!r}")


@pytest.fixture(scope="session")
def make_clip(src_rgb: vs.VideoNode):
    """Factory: the source image in any format/geometry, cached per session."""
    cache: dict[tuple, vs.VideoNode] = {}

    def make(fmt: int, geometry: str = "full") -> vs.VideoNode:
        key = (int(fmt), geometry)
        if key not in cache:
            cache[key] = _geometry(_convert(src_rgb, fmt), geometry)
        return cache[key]

    return make


@pytest.fixture(scope="session")
def temporal_rgb(core: vs.Core) -> vs.VideoNode:
    """3-frame 640x320 RGB24 clip; each frame is the crop shifted down one row,
    giving deterministic inter-frame motion for temporal filters."""
    img = core.vszip.ImageRead(str(IMAGE))
    frames = [
        img.std.Crop(left=img.width - 640, top=n, bottom=img.height - 320 - n)
        for n in range(3)
    ]
    return frames[0] + frames[1] + frames[2]


@pytest.fixture(scope="session")
def make_temporal_clip(temporal_rgb: vs.VideoNode):
    """Factory: the 3-frame shifted clip in any format/geometry, cached per
    session. Point resize preserves the dot-crawl-like detail the temporal
    filters (Checkmate, CombMask) react to."""
    cache: dict[tuple, vs.VideoNode] = {}

    def make(fmt: int, geometry: str = "full") -> vs.VideoNode:
        key = (int(fmt), geometry)
        if key not in cache:
            f = vs.core.get_video_format(fmt)
            clip = temporal_rgb.resize.Point(format=fmt, matrix=1)
            if f.color_family == vs.GRAY:
                clip = clip.std.RemoveFrameProps("_Matrix")
            cache[key] = _geometry(clip, geometry)
        return cache[key]

    return make
