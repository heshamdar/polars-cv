"""``source(channels="rgb")``: one decode layout for a column of mixed images.

A column holding gray, gray + alpha, RGB and RGBA files decodes to
``[H, W, C]`` with each file's own ``C``. ``channels="rgb"`` decodes every
image to ``[H, W, 3]``, as ``PIL.Image.convert("RGB")`` does (gray repeated in
all three channels, alpha dropped), and the planner knows ``C = 3`` before a
row runs, so one pipeline can resize, stack and sink the whole column.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
from PIL import Image

from polars_cv import Pipeline, numpy_from_struct

from .conftest import plugin_required

pytestmark = plugin_required

H, W = 6, 10


def _pixels(channels: int, dtype: type = np.uint8) -> np.ndarray:
    """A distinct value in every channel of every pixel."""
    top = np.iinfo(dtype).max
    values = np.arange(H * W * channels, dtype=np.uint64) * 7919 % (top + 1)
    shape = (H, W) if channels == 1 else (H, W, channels)
    return values.astype(dtype).reshape(shape)


MODES = {"L": 1, "LA": 2, "RGB": 3, "RGBA": 4}


def _encoded(mode: str, fmt: str = "PNG") -> bytes:
    img = Image.fromarray(_pixels(MODES[mode]), mode)
    buf = io.BytesIO()
    img.save(buf, format=fmt, **({"quality": 95} if fmt == "JPEG" else {}))
    return buf.getvalue()


def _decoded(rows: list[bytes], **source: Any) -> list[np.ndarray]:
    lf = pl.LazyFrame({"img": rows}, schema={"img": pl.Binary})
    pipe = Pipeline().source("image_bytes", **source)
    out = lf.select(o=pl.col("img").cv.pipe(pipe).sink("tensor")).collect()["o"]
    return [numpy_from_struct(v) for v in out]


def _as_pil_rgb(data: bytes) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))


def test_every_png_layout_decodes_as_pil_converts_it_to_rgb() -> None:
    rows = [_encoded(mode) for mode in MODES]
    for data, got in zip(rows, _decoded(rows, channels="rgb"), strict=True):
        assert got.shape == (H, W, 3)
        np.testing.assert_array_equal(got, _as_pil_rgb(data))


def test_stored_keeps_each_files_channels() -> None:
    rows = [_encoded(mode) for mode in MODES]
    for explicit in ({}, {"channels": "stored"}):
        shapes = [a.shape for a in _decoded(rows, **explicit)]
        assert shapes == [(H, W, c) for c in MODES.values()]


def test_a_gray_jpeg_repeats_the_gray_the_stored_decode_gives() -> None:
    """JPEG decoders differ by a level here and there, so the reference is
    polars-cv's own stored decode, repeated."""
    data = _encoded("L", "JPEG")
    (stored,) = _decoded([data])
    (rgb,) = _decoded([data], channels="rgb")
    assert stored.shape == (H, W, 1)
    np.testing.assert_array_equal(rgb, np.repeat(stored, 3, axis=2))


def test_a_scaled_jpeg_decode_is_converted_too() -> None:
    big = np.tile(_pixels(1), (16, 16))
    buf = io.BytesIO()
    Image.fromarray(big, "L").save(buf, format="JPEG", quality=95)
    data = buf.getvalue()
    (stored,) = _decoded([data], decode_max_size=24)
    (rgb,) = _decoded([data], decode_max_size=24, channels="rgb")
    assert stored.shape[2] == 1 and stored.shape[:2] != big.shape
    np.testing.assert_array_equal(rgb, np.repeat(stored, 3, axis=2))


def test_sixteen_bit_gray_stays_sixteen_bit() -> None:
    gray = _pixels(1, np.uint16)
    buf = io.BytesIO()
    Image.fromarray(gray).save(buf, format="PNG")
    (got,) = _decoded([buf.getvalue()], channels="rgb")
    assert got.dtype == np.uint16
    np.testing.assert_array_equal(got, np.repeat(gray[..., None], 3, axis=2))


def test_the_planner_knows_three_channels() -> None:
    """With a dtype and a resize, the whole shape is planned, so a mixed
    column fills a fixed-size array sink in one pipeline."""
    rows = [_encoded(mode) for mode in MODES]
    df = pl.DataFrame({"img": rows}, schema={"img": pl.Binary})
    pipe = (
        Pipeline()
        .source("image_bytes", channels="rgb", dtype="u8")
        .resize(height=4, width=5)
    )
    lazy = df.lazy().select(o=pl.col("img").cv.pipe(pipe).sink("array"))
    want = pl.Array(pl.UInt8, (4, 5, 3))
    assert lazy.collect_schema()["o"] == want
    out = lazy.collect()
    assert out.schema["o"] == want
    assert out["o"].to_numpy().shape == (len(MODES), 4, 5, 3)


def test_without_it_the_channel_count_is_unknown() -> None:
    pipe = Pipeline().source("image_bytes", dtype="u8").resize(height=4, width=5)
    with pytest.raises(ValueError, match="needs the full output shape"):
        pl.col("img").cv.pipe(pipe).sink("array")


def test_file_path_and_auto_sources(tmp_path: Path) -> None:
    paths = []
    for mode in MODES:
        path = tmp_path / f"{mode}.png"
        path.write_bytes(_encoded(mode))
        paths.append(str(path))
    want = [_as_pil_rgb(Path(p).read_bytes()) for p in paths]
    roots = [str(tmp_path)]
    lf = pl.LazyFrame(
        {"p": paths, "b": [Path(p).read_bytes() for p in paths]},
        schema={"p": pl.String, "b": pl.Binary},
    )
    pipes = {
        "file_path": (
            "p",
            Pipeline().source("file_path", channels="rgb", allowed_roots=roots),
        ),
        "auto path": ("p", Pipeline().source(channels="rgb", allowed_roots=roots)),
        "auto bytes": ("b", Pipeline().source(channels="rgb")),
    }
    for name, (column, pipe) in pipes.items():
        out = lf.select(o=pl.col(column).cv.pipe(pipe).sink("tensor")).collect()["o"]
        for got, expected in zip(out, want, strict=True):
            np.testing.assert_array_equal(
                numpy_from_struct(got), expected, err_msg=name
            )


def test_an_auto_source_refuses_a_column_that_decodes_no_image() -> None:
    lists = pl.DataFrame({"x": [[[1, 2, 3]]]}, schema={"x": pl.List(pl.List(pl.UInt8))})
    pipe = Pipeline().source(channels="rgb")
    query = lists.lazy().select(o=pl.col("x").cv.pipe(pipe).sink("tensor"))
    msg = r"channels=\"rgb\" applies to an image decode.*as 'list'"
    with pytest.raises(Exception, match=msg):
        query.collect_schema()
    # A blob column is binary, like encoded images: its bytes decide, per batch.
    blob = (
        pl.LazyFrame(
            {"x": [[[1, 2], [3, 4]]]}, schema={"x": pl.List(pl.List(pl.UInt8))}
        )
        .select(b=pl.col("x").cv.pipe(Pipeline().source("list")).sink("blob"))
        .collect()
    )
    with pytest.raises(Exception, match=r"applies to an image decode.*as 'blob'"):
        blob.lazy().select(o=pl.col("b").cv.pipe(pipe).sink("tensor")).collect()


@pytest.mark.parametrize("fmt", ["list", "array", "raw", "blob", "tensor", "contour"])
def test_a_source_that_decodes_no_image_does_not_take_it(fmt: str) -> None:
    with pytest.raises(Exception, match="'channels' does not apply"):
        Pipeline().source(fmt, channels="rgb")
