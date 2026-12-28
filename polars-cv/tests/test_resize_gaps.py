"""
Tests filling gaps in resize operation coverage.

Covers: all filter types (nearest, bilinear, lanczos3), resize_scale with
various scale factors, and edge cases.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import polars as pl
import pytest

from polars_cv import OptFlags, Pipeline, numpy_from_struct
from tests.conftest import plugin_required


@pytest.fixture
def test_image_png(encode_png: Callable) -> bytes:
    """A 64×64 RGB test image."""
    rng = np.random.default_rng(42)
    img = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
    return encode_png(img)


# ---------------------------------------------------------------------------
# Filter types
# ---------------------------------------------------------------------------


@plugin_required
class TestResizeFilterTypes:
    """Test resize with each supported filter type."""

    @pytest.mark.parametrize("filter_name", ["nearest", "bilinear", "lanczos3"])
    def test_resize_with_filter(self, test_image_png: bytes, filter_name: str) -> None:
        """Each filter type should produce correct output dimensions."""
        lf = pl.LazyFrame({"img": [test_image_png]})
        pipe = (
            Pipeline()
            .source("image_bytes")
            .resize(height=32, width=48, filter=filter_name)
        )
        result = lf.select(out=pl.col("img").cv.pipe(pipe).sink("tensor")).collect()
        arr = numpy_from_struct(result.row(0)[0])
        assert arr.shape == (32, 48, 3)

    def test_invalid_filter_raises(self) -> None:
        """Invalid filter name should raise ValueError at pipeline build time."""
        with pytest.raises(ValueError, match="unknown FilterType"):
            Pipeline().source("image_bytes").resize(
                height=32, width=32, filter="cubic_magic"
            )


# ---------------------------------------------------------------------------
# resize_scale
# ---------------------------------------------------------------------------


@plugin_required
class TestResizeScale:
    """Test resize_scale with various scale factors."""

    def test_uniform_upscale(self, test_image_png: bytes) -> None:
        """scale=2.0 should double both dimensions."""
        lf = pl.LazyFrame({"img": [test_image_png]})
        pipe = Pipeline().source("image_bytes").resize_scale(scale=2.0)
        result = lf.select(out=pl.col("img").cv.pipe(pipe).sink("tensor")).collect()
        arr = numpy_from_struct(result.row(0)[0])
        assert arr.shape == (128, 128, 3)

    def test_uniform_downscale(self, test_image_png: bytes) -> None:
        """scale=0.5 should halve both dimensions."""
        lf = pl.LazyFrame({"img": [test_image_png]})
        pipe = Pipeline().source("image_bytes").resize_scale(scale=0.5)
        result = lf.select(out=pl.col("img").cv.pipe(pipe).sink("tensor")).collect()
        arr = numpy_from_struct(result.row(0)[0])
        assert arr.shape == (32, 32, 3)

    def test_asymmetric_scale(self, test_image_png: bytes) -> None:
        """scale_x and scale_y can differ."""
        lf = pl.LazyFrame({"img": [test_image_png]})
        pipe = Pipeline().source("image_bytes").resize_scale(scale_x=0.5, scale_y=2.0)
        result = lf.select(out=pl.col("img").cv.pipe(pipe).sink("tensor")).collect()
        arr = numpy_from_struct(result.row(0)[0])
        assert arr.shape == (128, 32, 3)

    def test_scale_1_is_identity(self, test_image_png: bytes) -> None:
        """scale=1.0 should produce identical dimensions."""
        lf = pl.LazyFrame({"img": [test_image_png]})
        pipe = Pipeline().source("image_bytes").resize_scale(scale=1.0)
        result = lf.select(out=pl.col("img").cv.pipe(pipe).sink("tensor")).collect()
        arr = numpy_from_struct(result.row(0)[0])
        assert arr.shape == (64, 64, 3)

    def test_very_small_scale(self, test_image_png: bytes) -> None:
        """Very small scale factor should produce a small image (≥ 1px)."""
        lf = pl.LazyFrame({"img": [test_image_png]})
        pipe = Pipeline().source("image_bytes").resize_scale(scale=0.05)
        result = lf.select(out=pl.col("img").cv.pipe(pipe).sink("tensor")).collect()
        arr = numpy_from_struct(result.row(0)[0])
        assert arr.shape[0] >= 1
        assert arr.shape[1] >= 1


# ---------------------------------------------------------------------------
# resize_to_height / resize_to_width / resize_max / resize_min
# ---------------------------------------------------------------------------


@plugin_required
class TestResizeAspectPreserving:
    """Test aspect-ratio-preserving resize variants."""

    def test_resize_to_height(self, encode_png: Callable) -> None:
        """resize_to_height should set height, scale width proportionally."""
        img = np.zeros((100, 200, 3), dtype=np.uint8)
        png = encode_png(img)
        lf = pl.LazyFrame({"img": [png]})
        pipe = Pipeline().source("image_bytes").resize_to_height(height=50)
        result = lf.select(out=pl.col("img").cv.pipe(pipe).sink("tensor")).collect()
        arr = numpy_from_struct(result.row(0)[0])
        assert arr.shape[0] == 50
        assert arr.shape[1] == 100  # 200 * (50/100)

    def test_resize_to_width(self, encode_png: Callable) -> None:
        """resize_to_width should set width, scale height proportionally."""
        img = np.zeros((100, 200, 3), dtype=np.uint8)
        png = encode_png(img)
        lf = pl.LazyFrame({"img": [png]})
        pipe = Pipeline().source("image_bytes").resize_to_width(width=100)
        result = lf.select(out=pl.col("img").cv.pipe(pipe).sink("tensor")).collect()
        arr = numpy_from_struct(result.row(0)[0])
        assert arr.shape[1] == 100
        assert arr.shape[0] == 50  # 100 * (100/200)

    def test_resize_max(self, encode_png: Callable) -> None:
        """resize_max should constrain largest dimension."""
        img = np.zeros((100, 200, 3), dtype=np.uint8)
        png = encode_png(img)
        lf = pl.LazyFrame({"img": [png]})
        pipe = Pipeline().source("image_bytes").resize_max(100)
        result = lf.select(out=pl.col("img").cv.pipe(pipe).sink("tensor")).collect()
        arr = numpy_from_struct(result.row(0)[0])
        assert max(arr.shape[0], arr.shape[1]) == 100
        assert arr.shape == (50, 100, 3)

    def test_resize_min(self, encode_png: Callable) -> None:
        """resize_min should constrain smallest dimension."""
        img = np.zeros((100, 200, 3), dtype=np.uint8)
        png = encode_png(img)
        lf = pl.LazyFrame({"img": [png]})
        pipe = Pipeline().source("image_bytes").resize_min(200)
        result = lf.select(out=pl.col("img").cv.pipe(pipe).sink("tensor")).collect()
        arr = numpy_from_struct(result.row(0)[0])
        assert min(arr.shape[0], arr.shape[1]) == 200
        assert arr.shape == (200, 400, 3)


# ---------------------------------------------------------------------------
# Reference: nearest vs bilinear quality
# ---------------------------------------------------------------------------


@plugin_required
class TestResizeFilterQuality:
    """Verify that nearest and bilinear produce visibly different results."""

    def test_nearest_vs_bilinear_differ(self, encode_png: Callable) -> None:
        """Nearest and bilinear should produce different pixel values."""
        rng = np.random.default_rng(42)
        img = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
        png = encode_png(img)
        lf = pl.LazyFrame({"img": [png]})

        pipe_nearest = (
            Pipeline()
            .source("image_bytes")
            .resize(height=128, width=128, filter="nearest")
        )
        pipe_bilinear = (
            Pipeline()
            .source("image_bytes")
            .resize(height=128, width=128, filter="bilinear")
        )

        r1 = lf.select(out=pl.col("img").cv.pipe(pipe_nearest).sink("tensor")).collect()
        r2 = lf.select(
            out=pl.col("img").cv.pipe(pipe_bilinear).sink("tensor")
        ).collect()

        arr1 = numpy_from_struct(r1.row(0)[0])
        arr2 = numpy_from_struct(r2.row(0)[0])

        # Both should be 128×128×3
        assert arr1.shape == arr2.shape == (128, 128, 3)
        # They should differ (bilinear interpolates, nearest doesn't)
        assert not np.array_equal(arr1, arr2)


# ---------------------------------------------------------------------------
# Channel count
# ---------------------------------------------------------------------------


@plugin_required
class TestResizeChannelLimit:
    """The resampler takes one to four interleaved channels.

    More is refused by the op's contract with an error naming the limit: at
    plan time when the channel count is known there, per row when it is not.
    The kernel below it has no pixel type for more and would panic.
    """

    RESIZES = {
        "resize": lambda p: p.resize(height=8, width=8),
        "resize_scale": lambda p: p.resize_scale(scale=2.0),
        "resize_max": lambda p: p.resize_max(max_size=8),
        "letterbox": lambda p: p.letterbox(height=8, width=8),
    }

    @pytest.mark.parametrize("op", sorted(RESIZES))
    def test_five_channels_are_refused_when_known_at_plan_time(self, op: str) -> None:
        img = np.arange(4 * 5 * 5, dtype=np.uint8).reshape(4, 5, 5)
        lf = pl.LazyFrame({"x": [img]}, schema={"x": pl.Array(pl.UInt8, (4, 5, 5))})
        pipe = self.RESIZES[op](Pipeline().source("array", dtype="u8"))
        with pytest.raises(pl.exceptions.ComputeError, match="at most 4 channels"):
            lf.with_columns(o=pl.col("x").cv.pipe(pipe).sink("tensor")).collect()

    @pytest.mark.parametrize("op", sorted(RESIZES))
    def test_five_channels_are_refused_per_row(self, op: str) -> None:
        img = np.arange(4 * 5 * 5, dtype=np.uint8).reshape(4, 5, 5)
        lf = pl.LazyFrame(
            {"x": [img.tolist()]}, schema={"x": pl.List(pl.List(pl.List(pl.UInt8)))}
        )
        pipe = self.RESIZES[op](Pipeline().source("list", dtype="u8"))
        with pytest.raises(pl.exceptions.ComputeError, match="at most 4 channels"):
            lf.with_columns(o=pl.col("x").cv.pipe(pipe).sink("tensor")).collect()

    @pytest.mark.parametrize("flags", [OptFlags.all(), OptFlags.none()])
    def test_five_channels_are_refused_at_the_size_they_have(
        self, flags: OptFlags
    ) -> None:
        """A resize to the size its input has changes nothing, and the plan
        removes it only where it knows how many channels there are."""
        img = np.arange(4 * 5 * 5, dtype=np.uint8).reshape(4, 5, 5)
        lf = pl.LazyFrame(
            {"x": [img.tolist()]}, schema={"x": pl.List(pl.List(pl.List(pl.UInt8)))}
        )
        pipe = Pipeline().source("list", dtype="u8").assert_shape(dims=[4, 5, None])
        same = pipe.resize(height=4, width=5)
        with pytest.raises(pl.exceptions.ComputeError, match="at most 4 channels"):
            lf.select(
                pl.col("x").cv.pipe(same).sink("tensor", opt_flags=flags)
            ).collect()
