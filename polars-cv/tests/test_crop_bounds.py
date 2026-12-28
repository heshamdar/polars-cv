"""A window reaching past the image's edge.

``crop`` refuses it, ``crop_clip`` keeps the part inside the image and
``crop_pad`` keeps the requested size, filling outside with ``value``: one op
per behaviour, each with only the fields it reads. Checked against NumPy
slicing and ``np.pad``.
"""

from __future__ import annotations

import io

import numpy as np
import polars as pl
import pytest
from PIL import Image

from polars_cv import OptFlags, Pipeline, numpy_from_struct
from tests._rows import tall

from .conftest import plugin_required

pytestmark = plugin_required

H, W = 12, 31
IMAGE = (np.arange(H * W * 3, dtype=np.uint32) % 251).astype(np.uint8).reshape(H, W, 3)


def _png(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, "PNG")
    return buf.getvalue()


def _run(pipe: Pipeline, **columns: list) -> list[np.ndarray]:
    rows = len(next(iter(columns.values()))) if columns else 1
    frame = tall(pl.LazyFrame({"img": [_png(IMAGE)] * rows, **columns}))
    out = frame.select(pl.col("img").cv.pipe(pipe).sink("tensor")).collect().to_series()
    return [numpy_from_struct(row) for row in out.head(rows)]


def _crop(**kwargs) -> Pipeline:
    return Pipeline().source("image_bytes").crop(**kwargs)


def _crop_clip(**kwargs) -> Pipeline:
    return Pipeline().source("image_bytes").crop_clip(**kwargs)


def _pad_reference(
    top: int, left: int, height: int, width: int, value: int
) -> np.ndarray:
    """The window ``[top, top + height) x [left, left + width)`` of the image
    on an infinite canvas of ``value``."""
    big = max(H, W) + height + width
    canvas = np.pad(IMAGE, ((big, big), (big, big), (0, 0)), constant_values=value)
    return canvas[big + top : big + top + height, big + left : big + left + width]


class TestClip:
    def test_a_strip_past_the_right_edge_keeps_the_part_inside(self) -> None:
        (got,) = _run(_crop_clip(left=8, width=24))
        np.testing.assert_array_equal(got, IMAGE[:, 8:32])
        assert got.shape == (H, 23, 3)

    def test_a_negative_offset_clips_at_zero(self) -> None:
        (got,) = _run(_crop_clip(top=-3, left=-4, height=8, width=10))
        np.testing.assert_array_equal(got, IMAGE[0:5, 0:6])

    def test_a_window_inside_is_unchanged(self) -> None:
        (got,) = _run(_crop_clip(top=1, left=2, height=4, width=5))
        np.testing.assert_array_equal(got, IMAGE[1:5, 2:7])

    def test_per_row_offsets(self) -> None:
        got = _run(
            _crop_clip(left=pl.col("l"), width=24),
            l=[0, 8, 20],
        )
        for row, left in zip(got, [0, 8, 20]):
            np.testing.assert_array_equal(row, IMAGE[:, left : left + 24])

    def test_a_window_entirely_outside_is_refused(self) -> None:
        with pytest.raises(pl.exceptions.ComputeError, match="entirely outside"):
            _run(_crop_clip(left=40, width=4))


def _crop_pad(**kwargs) -> Pipeline:
    return Pipeline().source("image_bytes").crop_pad(**kwargs)


class TestPad:
    """``crop_pad``: the window at its requested size, outside the image
    filled with ``value``. Its own op, so the size it pads to is required
    and the fill exists only where it is read."""

    @pytest.mark.parametrize(
        ("top", "left", "height", "width"),
        [
            (0, 8, 12, 24),
            (-2, -3, 5, 6),
            (10, 29, 4, 4),
            (-1, -1, H + 2, W + 2),
            (2, 3, 4, 5),
        ],
    )
    def test_matches_np_pad(self, top, left, height, width) -> None:
        (got,) = _run(
            _crop_pad(top=top, left=left, height=height, width=width, value=7)
        )
        assert got.shape == (height, width, 3)
        np.testing.assert_array_equal(got, _pad_reference(top, left, height, width, 7))

    def test_value_defaults_to_zero(self) -> None:
        (got,) = _run(_crop_pad(left=28, height=H, width=6))
        np.testing.assert_array_equal(got, _pad_reference(0, 28, H, 6, 0))

    def test_a_window_entirely_outside_is_all_padding(self) -> None:
        (got,) = _run(_crop_pad(left=40, height=3, width=4, value=9))
        np.testing.assert_array_equal(got, np.full((3, 4, 3), 9, np.uint8))

    def test_a_per_row_fill(self) -> None:
        got = _run(_crop_pad(left=29, height=2, width=4, value=pl.col("v")), v=[3, 200])
        for row, value in zip(got, [3, 200]):
            np.testing.assert_array_equal(row, _pad_reference(0, 29, 2, 4, value))

    def test_the_lazy_schema_knows_the_padded_size(self) -> None:
        frame = pl.DataFrame({"img": [_png(IMAGE)]}).lazy()
        pipe = (
            Pipeline()
            .source("image_bytes", dtype="u8")
            .crop_pad(left=8, height=12, width=24)
            # A decoded image's channel count is unknown at plan time.
            .channel_select(0, keepdims=False)
        )
        query = frame.select(pl.col("img").cv.pipe(pipe).sink("array"))
        schema = query.collect_schema()
        assert schema["img"] == pl.Array(pl.UInt8, (12, 24))
        assert query.collect().schema == schema


class TestRefused:
    def test_a_negative_offset_is_refused_by_crop(self) -> None:
        """``crop`` keeps a window inside the image: its offsets are sizes,
        so a negative one is refused by its type, naming the field."""
        with pytest.raises(ValueError, match=r"'top'.*cannot be negative"):
            _crop(top=-1, height=2)

    def test_a_negative_per_row_offset_is_refused_by_crop(self) -> None:
        with pytest.raises(
            pl.exceptions.ComputeError, match=r"left: .*cannot be negative"
        ):
            _run(_crop(left=pl.col("l"), width=4), l=[-2])

    @pytest.mark.parametrize(
        "build",
        [
            lambda p: p.crop_clip(top=-1, height=2, width=2),
            lambda p: p.crop_pad(top=-1, height=2, width=2),
        ],
    )
    def test_a_window_on_a_1d_buffer_is_refused_not_panicked(self, build) -> None:
        """A window is over the image plane. A 1-D buffer has none: refused
        as the pipeline is built (the rank is known), where it used to reach
        the engine and panic placing the window."""
        frame = pl.LazyFrame(
            {"a": pl.Series([[1, 2, 3, 4]], dtype=pl.Array(pl.UInt8, 4))}
        )
        with pytest.raises((ValueError, pl.exceptions.ComputeError)) as err:
            frame.select(
                pl.col("a").cv.pipe(build(Pipeline().source("array"))).sink("list")
            ).collect()
        assert "panicked" not in str(err.value), str(err.value)
        assert "[H, W]" in str(err.value), str(err.value)

    @pytest.mark.parametrize("source", ["image_bytes", "array"])
    @pytest.mark.parametrize(
        ("window", "says"),
        [
            (
                lambda p: p.crop(top=8, left=2, height=20, width=4),
                "crop window 8..28 on axis 0 lies outside the input of shape",
            ),
            (
                lambda p: p.crop(top=2, left=29, height=4, width=3),
                "crop window 29..32 on axis 1 lies outside the input of shape",
            ),
            (
                lambda p: p.crop(top=50, left=0, height=4, width=4),
                "crop window 50..54 on axis 0 lies outside the input of shape",
            ),
            (
                lambda p: p.crop(top=H + 1, left=0),
                "crop window 13..end on axis 0 lies outside the input of shape",
            ),
            # Outside the image, but not by more than the filters reach.
            (
                lambda p: p.crop_clip(top=H + 1, left=0, height=4, width=4),
                "crop window 13..17 on axis 0 lies entirely outside the input of shape",
            ),
        ],
        ids=["past the bottom", "past the right", "below", "to the end", "clipped"],
    )
    @pytest.mark.parametrize(
        "filters",
        [
            lambda p: p.blur(1.0),
            lambda p: p.erode(ksize=5).blur(1.0),
            lambda p: p.blur(1.0).invert().rank_filter(height=5, width=3),
        ],
        ids=["one", "two", "with a pointwise op between"],
    )
    def test_a_window_taken_before_a_filter_is_refused_as_written(
        self, source: str, window, says: str, filters
    ) -> None:
        """The optimizer reads the window, and the pixels the filters reach
        past it, before the filters. One the image does not hold is refused in
        the words of the crop as written: its own bounds, and the shape of the
        image, not of what the optimizer keeps of it."""
        if source == "array":
            column = pl.Series([IMAGE.tolist()], dtype=pl.Array(pl.UInt8, (H, W, 3)))
        else:
            column = pl.Series([_png(IMAGE)])
        frame = pl.LazyFrame({"img": column})
        expr = pl.col("img").cv.pipe(window(filters(Pipeline().source(source))))
        said = []
        for flags in (OptFlags.none(), OptFlags.all()):
            with pytest.raises(pl.exceptions.ComputeError) as err:
                frame.select(expr.sink("tensor", opt_flags=flags)).collect()
            said.append(str(err.value))
        assert says in said[0], said[0]
        assert said[1] == said[0]
