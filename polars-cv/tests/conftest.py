"""
Pytest configuration and fixtures for polars-cv tests.
"""

from __future__ import annotations

import io
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Iterator

import numpy as np
import polars as pl
import pytest

#: Set to ``1`` by a lane that tests an *installed wheel* (the ``test-wheels``
#: job of ``.github/workflows/wheels.yml``). The package under test is then the
#: one in site-packages: the checkout's ``python/`` stays off ``sys.path``,
#: ``plugin_required`` asks the installed package for its extension, and a
#: ``polars_cv`` that still resolves to the checkout refuses the run.
_TEST_INSTALLED = os.environ.get("POLARS_CV_TEST_INSTALLED") == "1"

# Add the python source to the path for testing without installation
python_src = Path(__file__).parent.parent / "python"
if not _TEST_INSTALLED:
    sys.path.insert(0, str(python_src))

# Every test sees the `.cv`/`.contour`/`.point`/`.bbox` namespaces, which
# importing the package registers: no test file may depend on another having
# imported it first (`test_expression_params.py` did, and failed run alone).
# Pure Python; importing it loads no compiled code.
import polars_cv  # noqa: E402, F401

from . import _eager  # noqa: E402

# Streaming is the project's default execution engine (see
# docs/user-guide/concepts/streaming.md), and polars' too for lazy queries since
# 2.0: the plugin only runs multi-threaded when the streaming engine slices input
# into morsels, and the two engines chunk a plugin's inputs differently, so bugs
# at chunk boundaries hide under whichever engine a bare `.collect()` happens to
# pick. The suite pins every bare `.collect()` to streaming explicitly (not
# relying on polars' default), and a second CI lane runs it under `in-memory`
# for the dual-path guarantee.
#
# `setdefault` lets a lane that exports POLARS_ENGINE_AFFINITY explicitly win
# (the in-memory lane sets it before pytest starts), and `set_engine_affinity`
# reloads polars' cached view of the variable in case polars was imported before
# this ran. Tests that pass `engine=` explicitly (the streaming-vs-in-memory
# equivalence checks) are unaffected — the variable only changes the *default*.
#
# It is the default of *lazy* queries alone: polars runs an eager
# `DataFrame.select` in memory whatever it says. So the suite queries the plugin
# lazily, and an eager query of it fails its test unless the test says what it
# needs one for (`tests/_eager.py`).
_ENGINE_AFFINITY = os.environ.setdefault("POLARS_ENGINE_AFFINITY", "streaming")
pl.Config.set_engine_affinity(_ENGINE_AFFINITY)  # type: ignore[arg-type]
_eager.install()

# No git a test starts reads the developer's or the machine's configuration:
# the tests that build a throwaway repository commit in it, and a global
# `commit.gpgsign=true` (or a hook path, a template directory, an alias) made
# those commits fail or behave differently from one machine to the next. Set
# for the whole process, so every subprocess inherits it, xdist workers
# included; a repository's own `.git/config` is still read, which is all the
# scans of this checkout (`git ls-files`, `git rev-parse`) need. This is the
# one place the suite configures git: a test passes no `-c` identity of its
# own (`test_git_reads_no_user_or_system_configuration`).
GIT_ISOLATION = {
    "GIT_CONFIG_GLOBAL": os.devnull,
    "GIT_CONFIG_NOSYSTEM": "1",
    "GIT_AUTHOR_NAME": "polars-cv tests",
    "GIT_AUTHOR_EMAIL": "tests@polars-cv.invalid",
    "GIT_COMMITTER_NAME": "polars-cv tests",
    "GIT_COMMITTER_EMAIL": "tests@polars-cv.invalid",
}
os.environ.update(GIT_ISOLATION)

if TYPE_CHECKING:
    pass


# --- Parity declarations (tests/_parity.py) ---------------------------------

#: Set when ``--parity-report`` is given, on the process that receives every
#: report: the plain session, or the xdist controller (workers only tag items).
_parity_recorder = None


def pytest_addoption(parser: pytest.Parser) -> None:
    from tests import _parity

    _parity.addoption(parser)


def _text_defaults_to_utf8() -> bool:
    """Whether ``open()``/``read_text()`` without ``encoding=`` read UTF-8."""
    import locale

    return bool(sys.flags.utf8_mode) or locale.getencoding().lower() in (
        "utf-8",
        "utf8",
    )


def pytest_configure(config: pytest.Config) -> None:
    global _parity_recorder
    from tests import _parity

    # The source scans, golden files and generators read and write UTF-8
    # text without naming the encoding. Under a legacy default (cp1252 on
    # Windows) they mis-read it and fail one by one, or pass on garbled
    # text: refuse the run instead.
    if not _text_defaults_to_utf8():
        raise pytest.UsageError(
            "the suite reads its sources as UTF-8 by default: run Python in "
            "UTF-8 mode (set PYTHONUTF8=1, or python -X utf8 -m pytest)"
        )

    if (
        _TEST_INSTALLED
        and python_src.resolve() in Path(polars_cv.__file__).resolve().parents
    ):
        raise pytest.UsageError(
            "POLARS_CV_TEST_INSTALLED=1, but polars_cv is imported from the "
            f"checkout ({polars_cv.__file__}), not from an installed wheel"
        )

    path = config.getoption("--parity-report")
    if path and not hasattr(config, "workerinput"):
        _parity_recorder = _parity.Recorder(Path(path).resolve())


def pytest_collection_modifyitems(config: pytest.Config, items: list) -> None:
    from tests import _parity

    _parity.tag(items)
    if _parity_recorder is not None:
        _parity_recorder.collection(items)


@pytest.hookimpl(wrapper=True)
def pytest_runtest_setup(item: pytest.Item):  # noqa: ANN201
    from tests import _parity

    if _parity.is_declared(item):
        item.stash[_REACH] = reach = _parity.Reach()
        reach.start()
    return (yield)


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item: pytest.Item):  # noqa: ANN201
    from tests import _parity

    result = yield
    reach = item.stash.get(_REACH, None)
    if reach is not None:
        reach.stop()
        if not reach.reached:
            raise AssertionError(_parity.unreached(item))
    return result


_REACH = pytest.StashKey["object"]()


def pytest_runtest_logreport(report: pytest.TestReport) -> None:
    if _parity_recorder is not None:
        _parity_recorder.report(report)


def pytest_sessionfinish(session: pytest.Session) -> None:
    if _parity_recorder is not None:
        _parity_recorder.write()


@pytest.fixture(scope="session", autouse=True)
def _every_query_returns_the_schema_it_planned() -> Iterator[None]:
    """Hold every ``collect`` and ``collect_all`` of the suite, eager ones
    included, to ``collect_schema()``.

    A plugin function declares its output type apart from the code that makes
    it, and Polars trusts the declaration. Polars' own suite and GeoPolars'
    have the same fixture. Patched once for the session, not through each
    test's ``monkeypatch``, which would then be set up before, and undone
    after, the test's own fixtures.
    """
    from polars.lazyframe.engine import _LocalEngine

    collect, collect_all = _LocalEngine.collect, _LocalEngine.collect_all

    def check(lf: pl.LazyFrame, out: object) -> None:
        # A background query hands back a handle, with nothing to compare.
        if isinstance(out, pl.DataFrame):
            planned = lf.collect_schema()
            assert out.schema == planned, (
                f"planned {dict(planned)}, but the query returned {dict(out.schema)}"
            )

    def checked_collect(self: Any, lf: pl.LazyFrame, **kwargs: Any) -> Any:
        out = collect(self, lf, **kwargs)
        check(lf, out)
        return out

    def checked_collect_all(self: Any, lfs: Any, **kwargs: Any) -> Any:
        lfs = list(lfs)
        outs = collect_all(self, lfs, **kwargs)
        for lf, out in zip(lfs, outs, strict=True):
            check(lf, out)
        return outs

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_LocalEngine, "collect", checked_collect)
        patch.setattr(_LocalEngine, "collect_all", checked_collect_all)
        yield


def _plugin_available() -> bool:
    """Check if the compiled plugin is available."""
    if _TEST_INSTALLED:
        from importlib.util import find_spec

        return find_spec("polars_cv._lib") is not None
    lib_path = Path(__file__).parent.parent / "python" / "polars_cv"
    so_files = list(lib_path.glob("*.so")) + list(lib_path.glob("*.pyd"))
    return len(so_files) > 0


# Skip, rather than fail, when the compiled extension is absent. This is a
# `skipif` and not a named marker, so it cannot be selected with `-k`/`-m`;
# tests carrying it drop out on their own when the plugin is not built.
plugin_required = pytest.mark.skipif(
    not _plugin_available(),
    reason="Requires compiled plugin (run maturin develop first)",
)


def make_test_png(
    width: int = 10, height: int = 10, color: tuple[int, int, int] = (255, 0, 0)
) -> bytes:
    """
    Create a test PNG image (module-level; importable by test files that
    build images outside a fixture context).

    Args:
        width: Image width.
        height: Image height.
        color: RGB color tuple.

    Returns:
        PNG bytes.
    """
    try:
        from PIL import Image

        img = Image.new("RGB", (width, height), color)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()
    except ImportError:
        pytest.skip("PIL/Pillow required for this test")
        return b""


#: PIL mode per channel count. 2 channels is grayscale+alpha, which is what the
#: ``ColorChannels`` shape produces from RGBA and which nothing
#: fed through a sink before the schema-parity matrix existed.
_MODE_FOR_CHANNELS = {1: "L", 2: "LA", 3: "RGB", 4: "RGBA"}


def make_image_png(
    height: int = 8,
    width: int = 8,
    channels: int = 3,
    *,
    sixteen_bit: bool = False,
    seed: int = 0,
) -> bytes:
    """Encode a deterministic PNG with an exact channel count.

    ``create_test_png``/``make_test_png`` only make flat RGB images. The schema
    matrix needs every channel count the alpha rules distinguish (1, 2, 3, 4)
    and a 16-bit path for the ``u16`` decode, at sizes it chooses, with varying
    pixel content so operations like ``equalize_histogram`` and ``canny`` have
    something to act on.
    """
    try:
        from PIL import Image
    except ImportError:
        pytest.skip("PIL/Pillow required for this test")
        return b""

    buf = io.BytesIO()
    if sixteen_bit:
        rng = np.random.default_rng(seed)
        arr = rng.integers(0, 65535, size=(height, width), dtype=np.uint16)
        Image.fromarray(arr).save(buf, format="PNG")
        return buf.getvalue()

    mode = _MODE_FOR_CHANNELS.get(channels)
    if mode is None:
        raise ValueError(f"unsupported channel count for a PNG: {channels}")

    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 256, size=(height, width, channels), dtype=np.uint8)
    if channels == 1:
        arr = arr[:, :, 0]
    Image.fromarray(arr, mode=mode).save(buf, format="PNG")
    return buf.getvalue()


def make_rect_png(height: int = 100, width: int = 200, channels: int = 3) -> bytes:
    """A black image with one white filled rectangle.

    Contour pipelines need an image that thresholds into a small, predictable
    number of regions. Noise thresholds into hundreds of one-pixel contours,
    which is slow and makes any downstream assertion depend on the RNG.
    """
    try:
        from PIL import Image
    except ImportError:
        pytest.skip("PIL/Pillow required for this test")
        return b""

    arr = np.zeros((height, width, channels), dtype=np.uint8)
    arr[height // 4 : 3 * height // 4, width // 4 : 3 * width // 4] = 255
    if channels == 1:
        arr = arr[:, :, 0]
    buf = io.BytesIO()
    Image.fromarray(arr, mode=_MODE_FOR_CHANNELS[channels]).save(buf, format="PNG")
    return buf.getvalue()


def make_webp_tagged_at(start: int) -> bytes:
    """A 24x16 WebP with EXIF orientation 6, whose EXIF chunk begins at byte *start*.

    WebP keeps that chunk behind the pixels. The room up to it is a chunk of an
    unknown name, which every reader passes over.
    """
    from PIL import Image

    exif = Image.Exif()
    exif[0x0112] = 6
    buf = io.BytesIO()
    Image.new("RGB", (24, 16), (9, 90, 200)).save(buf, format="WEBP", exif=exif)
    data = buf.getvalue()
    at = data.index(b"EXIF")
    room = start - at - 8
    body = data[8:at] + b"junk" + room.to_bytes(4, "little") + bytes(room) + data[at:]
    return b"RIFF" + len(body).to_bytes(4, "little") + body


def make_ring_png(height: int = 100, width: int = 200, channels: int = 3) -> bytes:
    """A black image with one white rectangle that has a rectangular hole.

    ``make_rect_png``'s solid block cannot tell ``extract_contours(mode=)``
    apart: with no enclosed background region, "external" and "all" find the
    same single border. A ring has a second border to find, so the mode
    genuinely changes the result.
    """
    try:
        from PIL import Image
    except ImportError:
        pytest.skip("PIL/Pillow required for this test")
        return b""

    arr = np.zeros((height, width, channels), dtype=np.uint8)
    arr[height // 8 : 7 * height // 8, width // 8 : 7 * width // 8] = 255
    arr[3 * height // 8 : 5 * height // 8, 3 * width // 8 : 5 * width // 8] = 0
    if channels == 1:
        arr = arr[:, :, 0]
    buf = io.BytesIO()
    Image.fromarray(arr, mode=_MODE_FOR_CHANNELS[channels]).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture
def image_png() -> Callable[..., bytes]:
    """Fixture form of :func:`make_image_png`."""
    return make_image_png


@pytest.fixture
def ring_png() -> Callable[..., bytes]:
    """Fixture form of :func:`make_ring_png`."""
    return make_ring_png


@pytest.fixture
def rect_png() -> Callable[..., bytes]:
    """Fixture form of :func:`make_rect_png`."""
    return make_rect_png


@pytest.fixture
def create_test_png() -> Callable[[int, int, tuple[int, int, int]], bytes]:
    """
    Factory fixture for creating test PNG images.

    Returns:
        A callable that creates PNG bytes for a given width, height, and color
        (default 100x100 gray, kept for existing fixture users).
    """

    def _create(
        width: int = 100,
        height: int = 100,
        color: tuple[int, int, int] = (128, 128, 128),
    ) -> bytes:
        return make_test_png(width, height, color)

    return _create


@pytest.fixture
def encode_png() -> Callable[[np.ndarray], bytes]:
    """
    Encode a numpy array as PNG bytes.

    Returns:
        A callable that encodes a numpy array as PNG bytes.
    """

    def _encode(arr: np.ndarray) -> bytes:
        """
        Encode numpy array as PNG bytes.

        Args:
            arr: NumPy array with shape (H, W, 3) or (H, W) and dtype uint8.

        Returns:
            PNG bytes.
        """
        try:
            from PIL import Image

            img = Image.fromarray(arr)
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            return buf.getvalue()
        except ImportError:
            pytest.skip("PIL/Pillow required for this test")
            return b""

    return _encode


@pytest.fixture
def sample_image_bytes() -> bytes:
    """Create minimal valid PNG bytes for testing."""
    # Minimal 1x1 red PNG
    # This is a valid PNG that can be decoded by image libraries
    return bytes(
        [
            0x89,
            0x50,
            0x4E,
            0x47,
            0x0D,
            0x0A,
            0x1A,
            0x0A,  # PNG signature
            0x00,
            0x00,
            0x00,
            0x0D,
            0x49,
            0x48,
            0x44,
            0x52,  # IHDR chunk
            0x00,
            0x00,
            0x00,
            0x01,
            0x00,
            0x00,
            0x00,
            0x01,  # 1x1
            0x08,
            0x02,
            0x00,
            0x00,
            0x00,  # 8-bit RGB
            0x90,
            0x77,
            0x53,
            0xDE,  # CRC
            0x00,
            0x00,
            0x00,
            0x0C,
            0x49,
            0x44,
            0x41,
            0x54,  # IDAT chunk
            0x08,
            0xD7,
            0x63,
            0xF8,
            0xCF,
            0xC0,
            0x00,
            0x00,  # Compressed data
            0x00,
            0x03,
            0x00,
            0x01,  # Compressed data cont.
            0x00,
            0x18,
            0xDD,
            0x8D,
            0xB4,  # CRC
            0x00,
            0x00,
            0x00,
            0x00,
            0x49,
            0x45,
            0x4E,
            0x44,  # IEND chunk
            0xAE,
            0x42,
            0x60,
            0x82,  # CRC
        ]
    )
