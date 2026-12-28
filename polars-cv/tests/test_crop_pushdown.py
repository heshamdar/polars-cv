"""Under ``decode_from_plan="approximate"``, a pipeline that starts with ``crop``
decodes a PNG only down to the crop's last row. The crop still runs, so the
result must equal slicing the full decode, for every PNG mode: those the
partial decoder takes (8/16-bit gray, gray+alpha, RGB, RGBA) and those it
declines (palette, transparency key), which decode in full.

A leading ``crop_clip`` or ``crop_pad`` gives its rows too, a per-row window each
row's own, a window behind a filter gives the rows the filter reaches
(``neighborhood_window_pushdown`` puts a ``crop_halo`` first), and several
windows sharing one decode give the lowest of theirs. (A JPEG needs no option:
``test_jpeg_crop.py``.)
"""

from __future__ import annotations

import io

import numpy as np
import polars as pl
import pytest
from PIL import Image

from polars_cv import Pipeline, numpy_from_struct
from tests._rows import tall

from .conftest import plugin_required

pytestmark = plugin_required

RNG = np.random.default_rng(20261117)
# The pushdown is opt-in: it never reads the rows below the crop.
APPROX = Pipeline().source("image_bytes", decode_from_plan="approximate")


def _png(mode: str, h: int, w: int) -> tuple[bytes, np.ndarray]:
    """A noisy PNG in Pillow ``mode`` and the array the full decode gives."""
    if mode == "I;16":
        arr = RNG.integers(0, 65535, (h, w), dtype=np.uint16)
        img = Image.fromarray(arr)  # uint16, 2-D: mode I;16
    else:
        channels = {"L": 1, "LA": 2, "RGB": 3, "RGBA": 4, "P": 1}[mode]
        arr = RNG.integers(0, 256, (h, w, channels), dtype=np.uint8)
        img = Image.fromarray(arr.squeeze(-1) if channels == 1 else arr)
        img = img.convert(mode)
    buf = io.BytesIO()
    img.save(buf, "PNG")
    data = buf.getvalue()
    full = (
        pl.LazyFrame({"img": [data]})
        .select(pl.col("img").cv.pipe(Pipeline().source("image_bytes")).sink("tensor"))
        .collect()
    )
    return data, numpy_from_struct(full.to_series()[0])


def _cropped(data: bytes, **crop) -> np.ndarray:
    pipe = APPROX.crop(**crop)
    out = (
        pl.LazyFrame({"img": [data]})
        .select(pl.col("img").cv.pipe(pipe).sink("tensor"))
        .collect()
    )
    return numpy_from_struct(out.to_series()[0])


@pytest.mark.parametrize("mode", ["L", "LA", "RGB", "RGBA", "I;16", "P"])
@pytest.mark.parametrize("seed", range(6))
def test_a_leading_crop_equals_slicing_the_full_decode(mode: str, seed: int) -> None:
    h, w = int(RNG.integers(2, 90)), int(RNG.integers(1, 90))
    data, full = _png(mode, h, w)
    top = int(RNG.integers(0, h - 1))
    height = int(RNG.integers(1, h - top))
    left = int(RNG.integers(0, w))
    width = int(RNG.integers(1, w - left + 1))
    got = _cropped(data, top=top, left=left, height=height, width=width)
    want = full[top : top + height, left : left + width]
    assert got.dtype == want.dtype
    np.testing.assert_array_equal(got, want)


def test_a_crop_to_the_last_row_and_without_a_height() -> None:
    data, full = _png("RGB", 40, 30)
    np.testing.assert_array_equal(_cropped(data, top=5, height=35), full[5:40])
    np.testing.assert_array_equal(_cropped(data, top=5), full[5:])


def test_a_per_row_crop_decodes_down_to_each_rows_window() -> None:
    data, full = _png("RGB", 40, 30)
    pipe = APPROX.crop(top=pl.col("t"), height=6)
    out = (
        tall(pl.LazyFrame({"img": [data] * 3, "t": [0, 10, 34]}))
        .select(pl.col("img").cv.pipe(pipe).sink("tensor"))
        .collect()
    )
    for row, t in zip(out.to_series(), [0, 10, 34]):
        np.testing.assert_array_equal(numpy_from_struct(row), full[t : t + 6])
    # Of a file cut off halfway, only the windows that need the rest fail.
    cut, whole = _cut()
    rows = (
        tall(pl.LazyFrame({"img": [cut] * 3, "t": [90, 380, 0]}))
        .select(o=pl.col("img").cv.pipe(pipe.on_error("null")).sink("tensor"))
        .collect()["o"]
    )
    assert rows.head(3).is_null().to_list() == [False, True, False]
    np.testing.assert_array_equal(numpy_from_struct(rows[0]), whole[90:96])


def test_a_crop_after_another_op_is_not_pushed_down() -> None:
    data, full = _png("RGB", 40, 30)
    pipe = APPROX.flip_v().crop(top=2, height=5)
    out = (
        pl.LazyFrame({"img": [data]})
        .select(pl.col("img").cv.pipe(pipe).sink("tensor"))
        .collect()
    )
    np.testing.assert_array_equal(
        numpy_from_struct(out.to_series()[0]), full[::-1][2:7]
    )


def _error(data: bytes, pipe: Pipeline) -> str:
    with pytest.raises(pl.exceptions.ComputeError) as raised:
        pl.LazyFrame({"img": [data]}).select(
            pl.col("img").cv.pipe(pipe).sink("tensor")
        ).collect()
    return str(raised.value)


def test_an_image_over_the_decode_budget_is_refused_with_a_leading_crop() -> None:
    """The full decode refuses a 12000 x 12000 RGBA image (over its
    allocation budget) before reading pixels; reading only the crop's rows
    must not let it through."""
    import struct
    import zlib

    def chunk(kind: bytes, body: bytes) -> bytes:
        crc = struct.pack(">I", zlib.crc32(kind + body))
        return struct.pack(">I", len(body)) + kind + body + crc

    width = height = 12000
    rows = b"".join(b"\0" + bytes(width * 4) for _ in range(4))  # data for 4 rows
    header = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    data = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(rows))
        + chunk(b"IEND", b"")
    )
    source = Pipeline().source("image_bytes")
    assert "Memory limit exceeded" in _error(data, source)
    cropped = APPROX.crop(top=0, left=0, height=2, width=10)
    assert "Memory limit exceeded" in _error(data, cropped)


def test_a_crop_past_the_right_edge_reports_the_images_shape() -> None:
    data, full = _png("RGB", 40, 30)
    error = _error(data, APPROX.crop(top=0, left=20, height=5, width=20))
    assert str(list(full.shape)) in error, error


def test_damage_below_the_crop_fails_unless_the_decode_may_skip_it() -> None:
    """A PNG cut off after its first rows: the full decode fails, and so does
    a leading crop by default. Under "approximate" the rows below the crop
    are never read, so the row decodes."""
    data, full = _png("RGB", 400, 300)
    cut = data[: len(data) // 2]
    off = Pipeline().source("image_bytes").crop(top=0, height=5)
    assert "decode" in _error(cut, off).lower()
    np.testing.assert_array_equal(_cropped(cut, top=0, height=5), full[:5])


# --- A clipped window, a window behind a filter, and windows sharing a decode
#
# Each is compared with the full decode ("off"): the same array, or the same
# refusal. A PNG cut off below the rows a window needs is what shows the
# shortened decode ran at all: the full decode fails on it.

OFF = Pipeline().source("image_bytes")


def _outcome(data: bytes, expr: pl.Expr) -> list[np.ndarray] | str:
    """Every output's array, or the error the query raises."""
    try:
        out = pl.LazyFrame({"img": [data]}).select(out=expr).collect()["out"]
    except pl.exceptions.ComputeError as error:
        return str(error)
    row = out[0]
    if out.dtype == pl.Struct and "data" not in row:
        return [numpy_from_struct(field) for field in row.values()]
    return [numpy_from_struct(row)]


def _same(got: list[np.ndarray] | str, want: list[np.ndarray] | str) -> None:
    if isinstance(want, str) or isinstance(got, str):
        assert got == want
        return
    assert len(got) == len(want)
    for g, w in zip(got, want):
        assert g.dtype == w.dtype
        np.testing.assert_array_equal(g, w)


def _window(h: int, w: int) -> tuple[str, dict[str, int]]:
    """A random ``crop``, ``crop_clip`` or ``crop_pad`` window, some reaching
    past an edge or lying wholly outside a ``h`` x ``w`` image."""
    kind = RNG.integers(0, 3)
    if kind == 0:
        top, left = int(RNG.integers(0, h)), int(RNG.integers(0, w))
        size = {
            "height": int(RNG.integers(1, h + 3)),
            "width": int(RNG.integers(1, w + 3)),
        }
        return "crop", {"top": top, "left": left, **size}
    top, left = int(RNG.integers(-h, h + 3)), int(RNG.integers(-w, w + 3))
    size = {"height": int(RNG.integers(0, h + 3)), "width": int(RNG.integers(0, w + 3))}
    return ("crop_clip", "crop_pad")[kind - 1], {"top": top, "left": left, **size}


def _windowed(source: Pipeline, op: str, window: dict[str, int]) -> Pipeline:
    return getattr(source, op)(**window)


@pytest.mark.parametrize("mode", ["L", "RGB", "I;16"])
@pytest.mark.parametrize("seed", range(40))
def test_a_leading_window_is_the_full_decodes(mode: str, seed: int) -> None:
    h, w = int(RNG.integers(2, 40)), int(RNG.integers(1, 40))
    data, _ = _png(mode, h, w)
    op, window = _window(h, w)
    got, want = (
        _outcome(
            data,
            pl.col("img")
            .cv.pipe(_windowed(s, op, window))
            .sink("tensor", compact=True),
        )
        for s in (APPROX, OFF)
    )
    _same(got, want)


@pytest.mark.parametrize("seed", range(60))
def test_windows_sharing_a_decode_are_the_full_decodes(seed: int) -> None:
    h, w = int(RNG.integers(2, 40)), int(RNG.integers(1, 40))
    data, _ = _png("RGB", h, w)
    windows = [_window(h, w) for _ in range(int(RNG.integers(2, 5)))]

    def graph(source: Pipeline) -> pl.Expr:
        branches = [
            pl.col("img").cv.pipe(_windowed(source, op, window)).alias(f"w{i}")
            for i, (op, window) in enumerate(windows)
        ]
        return (
            branches[0]
            .merge_pipe(*branches[1:])
            .sink(
                dict.fromkeys((f"w{i}" for i in range(len(windows))), "tensor"),
                compact=True,
            )
        )

    got, want = _outcome(data, graph(APPROX)), _outcome(data, graph(OFF))
    if isinstance(want, str):
        # Which refused window a graph reports is not fixed between two
        # graphs; that each names the image's own shape is.
        assert isinstance(got, str)
        assert f"[{h}, {w}, 3]" in got and f"[{h}, {w}, 3]" in want
    else:
        _same(got, want)


def _cut() -> tuple[bytes, np.ndarray]:
    """A PNG cut off halfway (its first rows are sound), and its full pixels."""
    data, full = _png("RGB", 400, 300)
    return data[: len(data) // 2], full


def test_a_clipped_window_reads_only_its_rows() -> None:
    cut, full = _cut()
    window = {"top": -3, "left": -2, "height": 9, "width": 40}
    assert "decode" in _error(cut, OFF.crop_clip(**window)).lower()
    got = _outcome(
        cut, pl.col("img").cv.pipe(APPROX.crop_clip(**window)).sink("tensor")
    )
    _same(got, [full[:6, :38]])


def test_a_window_behind_a_filter_reads_only_the_rows_the_filter_reaches() -> None:
    cut, _ = _cut()
    sound, _ = _png("RGB", 400, 300)
    blurred = lambda source: (  # noqa: E731
        pl.col("img")
        .cv.pipe(source.blur(1.0).crop(top=0, left=10, height=5, width=20))
        .sink("tensor", compact=True)
    )
    assert "decode" in _error(cut, OFF.blur(1.0).crop(top=0, height=5)).lower()
    assert isinstance(_outcome(cut, blurred(APPROX)), list)
    _same(_outcome(sound, blurred(APPROX)), _outcome(sound, blurred(OFF)))


def test_windows_sharing_a_decode_read_only_the_widest() -> None:
    cut, full = _cut()

    def graph(*readers: Pipeline) -> pl.Expr:
        branches = [
            pl.col("img").cv.pipe(reader).alias(f"w{i}")
            for i, reader in enumerate(readers)
        ]
        return (
            branches[0]
            .merge_pipe(*branches[1:])
            .sink(
                dict.fromkeys((f"w{i}" for i in range(len(readers))), "tensor"),
                compact=True,
            )
        )

    a = APPROX.crop(top=0, left=0, height=5, width=20)
    b = APPROX.crop_clip(top=3, left=100, height=6, width=400)
    _same(_outcome(cut, graph(a, b)), [full[:5, :20], full[3:9, 100:]])
    # A reader of the whole image keeps the full decode, which fails here.
    for whole in (APPROX, APPROX.flip_h()):
        assert "decode" in str(_outcome(cut, graph(a, b, whole))).lower()
