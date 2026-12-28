"""`crops()`: every region of a row cropped from one decode, resized, stacked.

Held at the user-facing entry point (`Pipeline.crops` through `.cv.pipe`),
against pixels taken directly from the source array: each region becomes the
crop of its pixel window (edges rounded outwards, clipped to the image), in
order, as one `[K, height, width(, C)]` buffer per row.
"""

from __future__ import annotations

import io

import numpy as np
import polars as pl
import pytest

from polars_cv import Pipeline, numpy_from_column
from tests._rows import tall

from .conftest import plugin_required

pytestmark = plugin_required

H, W = 40, 60
IMAGE = (np.arange(H * W * 3) % 251).astype(np.uint8).reshape(H, W, 3)
SOURCE = Pipeline().source("image_bytes", dtype="u8")


def _png(array: np.ndarray) -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(array).save(buf, format="PNG")
    return buf.getvalue()


PNG = _png(IMAGE)


def _box(x: float, y: float, w: float, h: float) -> dict:
    """A bbox in the f64 `{x, y, width, height}` schema the bbox reader takes."""
    return {"x": float(x), "y": float(y), "width": float(w), "height": float(h)}


def _crops(df: pl.DataFrame, column: str, **kwargs) -> list[np.ndarray]:
    pipe = SOURCE.crops(regions=pl.col(column), **kwargs)
    out = df.lazy().select(c=pl.col("img").cv.pipe(pipe).sink("tensor")).collect()
    return numpy_from_column(out["c"])


def test_each_region_is_its_pixel_window_in_order() -> None:
    """Resized to its own size with "nearest", each crop is the window."""
    boxes = [_box(2, 3, 10, 8), _box(30, 20, 10, 8), _box(0, 0, 10, 8)]
    df = pl.DataFrame({"img": [PNG], "b": [boxes]})
    [stack] = _crops(df, "b", height=8, width=10, filter="nearest")
    assert stack.shape == (3, 8, 10, 3)
    for crop, (x, y) in zip(stack, [(2, 3), (30, 20), (0, 0)], strict=True):
        np.testing.assert_array_equal(crop, IMAGE[y : y + 8, x : x + 10])


def test_edges_round_outwards_and_clip_to_the_image() -> None:
    """A fractional box covers every pixel it touches; a box past the edge
    keeps the part inside."""
    df = pl.DataFrame(
        {"img": [PNG], "b": [[_box(2.5, 3.2, 4.0, 4.0), _box(55, 35, 20, 20)]]}
    )
    # Windows [3, 8) x [2, 7) and [35, 40) x [55, 60): both 5 x 5.
    [stack] = _crops(df, "b", height=5, width=5, filter="nearest")
    np.testing.assert_array_equal(stack[0], IMAGE[3:8, 2:7])
    np.testing.assert_array_equal(stack[1], IMAGE[35:40, 55:60])


def test_a_resized_crop_matches_resizing_the_window() -> None:
    """The crop is the engine's own resize of the window."""
    box = _box(4, 6, 30, 20)
    df = pl.DataFrame({"img": [PNG], "b": [[box]]})
    [stack] = _crops(df, "b", height=7, width=9, filter="bilinear")
    window = SOURCE.crop(top=6, left=4, height=20, width=30).resize(
        height=7, width=9, filter="bilinear"
    )
    alone = numpy_from_column(
        df.lazy().select(c=pl.col("img").cv.pipe(window).sink("tensor")).collect()["c"]
    )[0]
    np.testing.assert_array_equal(stack[0], alone)


def test_one_bbox_per_row_and_a_null_row() -> None:
    df = tall(pl.DataFrame({"img": [PNG, PNG], "b": [_box(1, 1, 4, 4), None]}))
    stacks = _crops(df, "b", height=2, width=2)
    assert [s.shape for s in stacks[:2]] == [(1, 2, 2, 3), (0, 2, 2, 3)]


def test_a_contour_is_cropped_by_its_bounding_box() -> None:
    triangle = {
        "exterior": [{"x": 1.0, "y": 2.0}, {"x": 11.0, "y": 2.0}, {"x": 6.0, "y": 9.0}],
        "holes": [],
        "is_closed": True,
    }
    line = {
        "exterior": [{"x": 20.0, "y": 10.0}, {"x": 30.0, "y": 14.0}],
        "holes": [],
        "is_closed": False,
    }
    df = pl.DataFrame({"img": [PNG], "c": [[triangle, line]]})
    [stack] = _crops(df, "c", height=7, width=10, filter="nearest")
    np.testing.assert_array_equal(stack[0], IMAGE[2:9, 1:11])
    assert stack.shape == (2, 7, 10, 3)


def test_a_grayscale_image_stacks_without_a_channel_axis() -> None:
    gray = IMAGE[..., 0]
    lf = pl.LazyFrame({"img": [_png(gray)], "b": [[_box(5, 5, 6, 4)]]})
    pipe = SOURCE.channel_select(0, keepdims=False).crops(
        regions=pl.col("b"), height=4, width=6, filter="nearest"
    )
    [stack] = numpy_from_column(
        lf.select(c=pl.col("img").cv.pipe(pipe).sink("tensor")).collect()["c"]
    )
    assert stack.shape == (1, 4, 6)
    np.testing.assert_array_equal(stack[0], gray[5:9, 5:11])


def test_the_planned_schema_is_what_runs_and_explodes_to_one_row_per_crop() -> None:
    df = pl.DataFrame(
        {
            "img": [PNG, PNG],
            "b": [[_box(0, 0, 8, 8), _box(8, 8, 8, 8)], [_box(1, 1, 2, 2)]],
        }
    )
    q = df.lazy().select(
        "b",
        c=pl.col("img")
        .cv.pipe(SOURCE.crops(regions=pl.col("b"), height=3, width=3))
        .sink("list"),
    )
    planned = q.collect_schema()
    out = q.collect()
    assert out.schema == planned
    assert planned["c"] == pl.List(pl.List(pl.List(pl.List(pl.UInt8))))
    exploded = out.explode("b", "c")
    assert exploded.height == 3


def test_per_row_sizes() -> None:
    df = tall(
        pl.DataFrame({"img": [PNG, PNG], "b": [[_box(0, 0, 9, 9)]] * 2, "s": [2, 5]})
    )
    stacks = _crops(df, "b", height=pl.col("s"), width=pl.col("s"))
    assert [s.shape for s in stacks[:2]] == [(1, 2, 2, 3), (1, 5, 5, 3)]


def test_a_region_outside_the_image_is_the_rows_error() -> None:
    df = pl.DataFrame({"img": [PNG], "b": [[_box(100, 0, 5, 5)]]})
    with pytest.raises(pl.exceptions.ComputeError, match="no pixel inside the 40x60"):
        _crops(df, "b", height=2, width=2)


@pytest.mark.parametrize("field", ["height", "width"])
def test_a_zero_size_is_refused_where_it_is_written(field: str) -> None:
    sizes = {"height": 2, "width": 2, field: 0}
    with pytest.raises(ValueError, match=f"crops: {field}=0"):
        SOURCE.crops(regions=pl.col("b"), **sizes)
