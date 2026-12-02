"""Under ``decode_from_plan="approximate"``, a pipeline that starts with ``crop``
decodes a PNG only down to the crop's last row (the compiled graph's
``rows_needed``). The crop still runs, so the
result must equal slicing the full decode, for every PNG mode: those the
partial decoder takes (8/16-bit gray, gray+alpha, RGB, RGBA) and those it
declines (palette, transparency key), which decode in full.
"""

from __future__ import annotations

import io

import numpy as np
import polars as pl
import pytest
from PIL import Image

from polars_cv import Pipeline, numpy_from_struct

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
    full = pl.DataFrame({"img": [data]}).select(
        pl.col("img").cv.pipe(Pipeline().source("image_bytes")).sink("tensor")
    )
    return data, numpy_from_struct(full.to_series()[0])


def _cropped(data: bytes, **crop) -> np.ndarray:
    pipe = APPROX.crop(**crop)
    out = pl.DataFrame({"img": [data]}).select(
        pl.col("img").cv.pipe(pipe).sink("tensor")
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


def test_a_per_row_crop_decodes_each_row_in_full() -> None:
    data, full = _png("RGB", 40, 30)
    pipe = APPROX.crop(top=pl.col("t"), height=6)
    out = pl.DataFrame({"img": [data] * 3, "t": [0, 10, 34]}).select(
        pl.col("img").cv.pipe(pipe).sink("tensor")
    )
    for row, t in zip(out.to_series(), [0, 10, 34]):
        np.testing.assert_array_equal(numpy_from_struct(row), full[t : t + 6])


def test_a_crop_after_another_op_is_not_pushed_down() -> None:
    data, full = _png("RGB", 40, 30)
    pipe = APPROX.flip_v().crop(top=2, height=5)
    out = pl.DataFrame({"img": [data]}).select(
        pl.col("img").cv.pipe(pipe).sink("tensor")
    )
    np.testing.assert_array_equal(
        numpy_from_struct(out.to_series()[0]), full[::-1][2:7]
    )


def _error(data: bytes, pipe: Pipeline) -> str:
    with pytest.raises(pl.exceptions.ComputeError) as raised:
        pl.DataFrame({"img": [data]}).select(pl.col("img").cv.pipe(pipe).sink("tensor"))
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
