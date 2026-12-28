"""
Tests for operations wired straight through to the engine: maximum, minimum,
histogram, and channel_merge.

Each exercises a Python builder that maps onto a view-buffer / graph operation,
validating the Python API and behavior against a NumPy reference so the
Python↔Rust wiring stays honest.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable

import numpy as np
import polars as pl
import pytest

from tests.conftest import plugin_required

if TYPE_CHECKING:
    pass


# Check if plugin is available
# Mark tests with plugin_required marker
# --- Fixtures ---


@pytest.fixture
def sample_images() -> tuple[np.ndarray, np.ndarray]:
    """
    Two sample images for binary operations testing.

    Returns:
        tuple: Two RGB images with shape (100, 100, 3) and dtype uint8.
    """
    rng = np.random.default_rng(123)
    img1 = rng.integers(0, 256, (100, 100, 3), dtype=np.uint8)
    img2 = rng.integers(0, 256, (100, 100, 3), dtype=np.uint8)
    return img1, img2


@pytest.fixture
def grayscale_image() -> np.ndarray:
    """
    Grayscale test image for histogram operations.

    Returns:
        np.ndarray: Grayscale image with shape (100, 100) and dtype uint8.
    """
    rng = np.random.default_rng(42)
    return rng.integers(0, 256, (100, 100), dtype=np.uint8)


# --- Reference Tests (NumPy baseline) ---


class TestMaximumMinimumReference:
    """Establish expected behavior for maximum/minimum using NumPy as reference."""

    def test_maximum_reference(
        self, sample_images: tuple[np.ndarray, np.ndarray]
    ) -> None:
        """
        NumPy reference: element-wise maximum.

        Expected behavior: Max of corresponding elements at every position.
        """
        img1, img2 = sample_images

        result = np.maximum(img1, img2)

        assert result.shape == img1.shape
        assert result.dtype == img1.dtype
        # Result should be >= both inputs at every position
        assert np.all(result >= img1)
        assert np.all(result >= img2)

    def test_minimum_reference(
        self, sample_images: tuple[np.ndarray, np.ndarray]
    ) -> None:
        """
        NumPy reference: element-wise minimum.

        Expected behavior: Min of corresponding elements at every position.
        """
        img1, img2 = sample_images

        result = np.minimum(img1, img2)

        assert result.shape == img1.shape
        assert result.dtype == img1.dtype
        # Result should be <= both inputs at every position
        assert np.all(result <= img1)
        assert np.all(result <= img2)

    def test_maximum_minimum_inverse(
        self, sample_images: tuple[np.ndarray, np.ndarray]
    ) -> None:
        """
        Maximum and minimum should partition the data.

        For any position: max(a, b) >= min(a, b)
        """
        img1, img2 = sample_images

        max_result = np.maximum(img1, img2)
        min_result = np.minimum(img1, img2)

        assert np.all(max_result >= min_result)

    def test_maximum_with_constant(self) -> None:
        """
        Maximum with constant array (like relu).
        """
        img = np.array([[10, 50, 100], [0, 255, 128]], dtype=np.uint8)
        zeros = np.zeros_like(img)

        result = np.maximum(img, zeros)

        # For uint8, this is identity since already >= 0
        np.testing.assert_array_equal(result, img)


class TestHistogramReference:
    """Establish expected behavior for histogram operations using NumPy."""

    def test_histogram_counts_reference(self, grayscale_image: np.ndarray) -> None:
        """
        Compute histogram counts.

        Expected: Array of bin counts with shape (bins,).
        """
        bins = 256
        counts, edges = np.histogram(
            grayscale_image.flatten(), bins=bins, range=(0, 256)
        )

        assert counts.shape == (bins,)
        assert counts.sum() == grayscale_image.size
        assert len(edges) == bins + 1

    def test_histogram_normalized_reference(self, grayscale_image: np.ndarray) -> None:
        """
        Compute normalized histogram (sums to 1.0).
        """
        bins = 256
        counts, _ = np.histogram(grayscale_image.flatten(), bins=bins, range=(0, 256))
        normalized = counts.astype(np.float64) / counts.sum()

        assert normalized.shape == (bins,)
        assert np.isclose(normalized.sum(), 1.0)
        assert normalized.min() >= 0.0
        assert normalized.max() <= 1.0

    def test_histogram_fewer_bins_reference(self, grayscale_image: np.ndarray) -> None:
        """
        Histogram with fewer bins aggregates values.
        """
        bins = 8
        counts, edges = np.histogram(
            grayscale_image.flatten(), bins=bins, range=(0, 256)
        )

        assert counts.shape == (bins,)
        assert counts.sum() == grayscale_image.size

        # Verify bin width
        bin_width = (256 - 0) / bins
        assert np.isclose(bin_width, 32.0)

    def test_histogram_custom_range_reference(
        self, grayscale_image: np.ndarray
    ) -> None:
        """
        Histogram with custom value range.
        """
        bins = 10
        value_range = (50, 200)
        counts, edges = np.histogram(
            grayscale_image.flatten(), bins=bins, range=value_range
        )

        assert counts.shape == (bins,)
        assert edges[0] == value_range[0]
        assert edges[-1] == value_range[1]


# --- polars-cv Integration Tests ---


@plugin_required
class TestMaximumMinimumPolarsCV:
    """
    Tests that compare polars-cv maximum/minimum operations against NumPy reference.

    These tests verify that the Python API is correctly wired to the Rust backend.
    """

    def test_maximum_matches_reference(
        self,
        sample_images: tuple[np.ndarray, np.ndarray],
        encode_png: Callable[[np.ndarray], bytes],
    ) -> None:
        """polars-cv maximum should match NumPy np.maximum."""
        from polars_cv import Pipeline, numpy_from_struct

        img1, img2 = sample_images

        # NumPy reference
        expected = np.maximum(img1, img2)

        # polars-cv implementation
        lf = pl.LazyFrame(
            {
                "img1": [encode_png(img1)],
                "img2": [encode_png(img2)],
            }
        )

        pipe1 = Pipeline().source("image_bytes")
        pipe2 = Pipeline().source("image_bytes")

        expr1 = pl.col("img1").cv.pipe(pipe1)
        expr2 = pl.col("img2").cv.pipe(pipe2)

        result = lf.select(output=expr1.maximum(expr2).sink("tensor")).collect()
        actual = numpy_from_struct(result.row(0)[0])

        np.testing.assert_array_equal(actual, expected)

    def test_minimum_matches_reference(
        self,
        sample_images: tuple[np.ndarray, np.ndarray],
        encode_png: Callable[[np.ndarray], bytes],
    ) -> None:
        """polars-cv minimum should match NumPy np.minimum."""
        from polars_cv import Pipeline, numpy_from_struct

        img1, img2 = sample_images

        # NumPy reference
        expected = np.minimum(img1, img2)

        # polars-cv implementation
        lf = pl.LazyFrame(
            {
                "img1": [encode_png(img1)],
                "img2": [encode_png(img2)],
            }
        )

        pipe1 = Pipeline().source("image_bytes")
        pipe2 = Pipeline().source("image_bytes")

        expr1 = pl.col("img1").cv.pipe(pipe1)
        expr2 = pl.col("img2").cv.pipe(pipe2)

        result = lf.select(output=expr1.minimum(expr2).sink("tensor")).collect()
        actual = numpy_from_struct(result.row(0)[0])

        np.testing.assert_array_equal(actual, expected)

    def test_maximum_minimum_chain(
        self,
        encode_png: Callable[[np.ndarray], bytes],
    ) -> None:
        """Test chaining maximum and minimum operations."""
        from polars_cv import Pipeline, numpy_from_struct

        # Create test images with known values
        img1 = np.array([[10, 200], [50, 100]], dtype=np.uint8)
        img2 = np.array([[100, 100], [100, 100]], dtype=np.uint8)
        img3 = np.array([[50, 150], [75, 75]], dtype=np.uint8)

        # Extend to 3-channel for PNG encoding
        img1_rgb = np.stack([img1] * 3, axis=-1)
        img2_rgb = np.stack([img2] * 3, axis=-1)
        img3_rgb = np.stack([img3] * 3, axis=-1)

        # NumPy reference: clamp img1 between img2 (min) and img3 (max-ish)
        # max(min(img1, img3), img2) = clamp img1 to [img2, img3]
        expected = np.maximum(np.minimum(img1_rgb, img3_rgb), img2_rgb)

        lf = pl.LazyFrame(
            {
                "img1": [encode_png(img1_rgb)],
                "img2": [encode_png(img2_rgb)],
                "img3": [encode_png(img3_rgb)],
            }
        )

        pipe = Pipeline().source("image_bytes")

        expr1 = pl.col("img1").cv.pipe(pipe)
        expr2 = pl.col("img2").cv.pipe(pipe)
        expr3 = pl.col("img3").cv.pipe(pipe)

        # Chain: minimum(img1, img3) then maximum with img2
        result = lf.select(
            output=expr1.minimum(expr3).maximum(expr2).sink("tensor")
        ).collect()
        actual = numpy_from_struct(result.row(0)[0])

        np.testing.assert_array_equal(actual, expected)

    def test_maximum_with_self(
        self,
        sample_images: tuple[np.ndarray, np.ndarray],
        encode_png: Callable[[np.ndarray], bytes],
    ) -> None:
        """Maximum with itself should return the same image."""
        from polars_cv import Pipeline, numpy_from_struct

        img1, _ = sample_images

        lf = pl.LazyFrame({"img": [encode_png(img1)]})

        pipe = Pipeline().source("image_bytes")

        expr = pl.col("img").cv.pipe(pipe)

        result = lf.select(output=expr.maximum(expr).sink("tensor")).collect()
        actual = numpy_from_struct(result.row(0)[0])

        np.testing.assert_array_equal(actual, img1)


@plugin_required
class TestHistogramPolarsCV:
    """
    Tests for polars-cv histogram operations.

    These tests validate that histogram() is properly exposed and matches NumPy.
    """

    def test_histogram_counts_matches_reference(
        self,
        grayscale_image: np.ndarray,
        encode_png: Callable[[np.ndarray], bytes],
    ) -> None:
        """polars-cv histogram counts should match NumPy histogram."""
        from polars_cv import Pipeline

        # NumPy reference
        expected_counts, _ = np.histogram(
            grayscale_image.flatten(), bins=256, range=(0, 256)
        )

        # polars-cv implementation
        # Encode as grayscale PNG
        gray_rgb = np.stack([grayscale_image] * 3, axis=-1)
        lf = pl.LazyFrame({"img": [encode_png(gray_rgb)]})

        # Histogram should transition to vector domain and return counts
        pipe = (
            Pipeline()
            .source("image_bytes")
            .grayscale()
            .histogram(bins=256, output="counts")
        )

        result = lf.select(output=pl.col("img").cv.pipe(pipe).sink()).collect()

        # Extract the list result
        actual_counts = np.array(result.row(0)[0])

        np.testing.assert_array_equal(actual_counts, expected_counts)

    def test_histogram_normalized_matches_reference(
        self,
        grayscale_image: np.ndarray,
        encode_png: Callable[[np.ndarray], bytes],
    ) -> None:
        """polars-cv normalized histogram should sum to 1.0."""
        from polars_cv import Pipeline

        # NumPy reference
        expected_counts, _ = np.histogram(
            grayscale_image.flatten(), bins=256, range=(0, 256)
        )
        expected_normalized = expected_counts.astype(np.float64) / expected_counts.sum()

        # polars-cv implementation
        gray_rgb = np.stack([grayscale_image] * 3, axis=-1)
        lf = pl.LazyFrame({"img": [encode_png(gray_rgb)]})

        pipe = (
            Pipeline()
            .source("image_bytes")
            .grayscale()
            .histogram(bins=256, output="normalized")
        )

        result = lf.select(output=pl.col("img").cv.pipe(pipe).sink()).collect()
        actual_normalized = np.array(result.row(0)[0])

        np.testing.assert_allclose(actual_normalized, expected_normalized, rtol=1e-10)
        assert np.isclose(actual_normalized.sum(), 1.0)

    def test_histogram_fewer_bins(
        self,
        grayscale_image: np.ndarray,
        encode_png: Callable[[np.ndarray], bytes],
    ) -> None:
        """Histogram with fewer bins should aggregate values correctly."""
        from polars_cv import Pipeline

        bins = 8

        # NumPy reference
        expected_counts, _ = np.histogram(
            grayscale_image.flatten(), bins=bins, range=(0, 256)
        )

        # polars-cv implementation
        gray_rgb = np.stack([grayscale_image] * 3, axis=-1)
        lf = pl.LazyFrame({"img": [encode_png(gray_rgb)]})

        pipe = (
            Pipeline()
            .source("image_bytes")
            .grayscale()
            .histogram(bins=bins, range=(0, 256), output="counts")
        )

        result = lf.select(output=pl.col("img").cv.pipe(pipe).sink()).collect()
        actual_counts = np.array(result.row(0)[0])

        assert len(actual_counts) == bins
        np.testing.assert_array_equal(actual_counts, expected_counts)

    def test_histogram_custom_range(
        self,
        grayscale_image: np.ndarray,
        encode_png: Callable[[np.ndarray], bytes],
    ) -> None:
        """
        Histogram with custom range: values outside it are in no bin, as in
        NumPy (they used to be clipped into the first/last bins).
        """
        from polars_cv import Pipeline

        value_range = (50, 200)
        bins = 10

        # polars-cv implementation
        gray_rgb = np.stack([grayscale_image] * 3, axis=-1)
        lf = pl.LazyFrame({"img": [encode_png(gray_rgb)]})

        pipe = (
            Pipeline()
            .source("image_bytes")
            .grayscale()
            .histogram(bins=bins, range=value_range, output="counts")
        )

        result = lf.select(output=pl.col("img").cv.pipe(pipe).sink()).collect()
        actual_counts = np.array(result.row(0)[0])

        expected, _ = np.histogram(grayscale_image, bins=bins, range=value_range)
        np.testing.assert_array_equal(actual_counts, expected)
        assert actual_counts.sum() < grayscale_image.size

    def test_histogram_edges_output(
        self,
        grayscale_image: np.ndarray,
        encode_png: Callable[[np.ndarray], bytes],
    ) -> None:
        """Histogram with edges output should return bin edges."""
        from polars_cv import Pipeline

        bins = 16

        # NumPy reference
        _, expected_edges = np.histogram(
            grayscale_image.flatten(), bins=bins, range=(0, 256)
        )

        # polars-cv implementation
        gray_rgb = np.stack([grayscale_image] * 3, axis=-1)
        lf = pl.LazyFrame({"img": [encode_png(gray_rgb)]})

        pipe = (
            Pipeline()
            .source("image_bytes")
            .grayscale()
            .histogram(bins=bins, range=(0, 256), output="edges")
        )

        result = lf.select(output=pl.col("img").cv.pipe(pipe).sink()).collect()
        actual_edges = np.array(result.row(0)[0])

        assert len(actual_edges) == bins + 1
        np.testing.assert_allclose(actual_edges, expected_edges)

    def test_histogram_quantized_output(
        self,
        grayscale_image: np.ndarray,
        encode_png: Callable[[np.ndarray], bytes],
    ) -> None:
        """Histogram with quantized output should replace pixels with bin indices."""
        from polars_cv import Pipeline, numpy_from_struct

        bins = 8

        # NumPy reference: quantize pixels to bin indices
        bin_indices = (grayscale_image.astype(np.float32) / (256 / bins)).astype(
            np.uint32
        )
        bin_indices = np.clip(bin_indices, 0, bins - 1)

        # polars-cv implementation
        gray_rgb = np.stack([grayscale_image] * 3, axis=-1)
        lf = pl.LazyFrame({"img": [encode_png(gray_rgb)]})

        pipe = (
            Pipeline()
            .source("image_bytes")
            .grayscale()
            .histogram(bins=bins, range=(0, 256), output="quantized")
        )

        result = lf.select(output=pl.col("img").cv.pipe(pipe).sink("tensor")).collect()
        actual = numpy_from_struct(result.row(0)[0])

        # Grayscale output has shape (H, W, 1), squeeze to (H, W)
        actual = actual.squeeze()

        assert actual.shape == grayscale_image.shape
        assert actual.min() >= 0
        assert actual.max() < bins
        # Values should match reference quantization
        np.testing.assert_array_equal(actual, bin_indices)

    def test_histogram_custom_edges(
        self,
        encode_png: Callable[[np.ndarray], bytes],
    ) -> None:
        """Histogram with explicit list of bin edges."""
        from polars_cv import Pipeline

        # Image with values 10, 20, 30, 40
        arr = np.array([[10, 20], [30, 40]], dtype=np.uint8)
        arr = np.stack([arr] * 3, axis=-1)
        lf = pl.LazyFrame({"img": [encode_png(arr)]})

        # Edges: [0, 15, 25, 50]
        # Bins: [0, 15), [15, 25), [25, 50]
        # 10 -> bin 0
        # 20 -> bin 1
        # 30, 40 -> bin 2
        edges = [0.0, 15.0, 25.0, 50.0]
        pipe = (
            Pipeline()
            .source("image_bytes")
            .grayscale()
            .histogram(bins=edges, output="counts")
        )

        result = lf.select(out=pl.col("img").cv.pipe(pipe).sink()).collect()
        counts = result["out"][0].to_list()

        assert len(counts) == 3
        assert counts == [1, 1, 2]

    def test_histogram_closed_interval(
        self,
        encode_png: Callable[[np.ndarray], bytes],
    ) -> None:
        """Histogram closed interval parameter."""
        from polars_cv import Pipeline

        arr = np.array([[10, 20], [30, 40]], dtype=np.uint8)
        arr = np.stack([arr] * 3, axis=-1)
        lf = pl.LazyFrame({"img": [encode_png(arr)]})

        edges = [10.0, 20.0, 30.0, 40.0]

        # Left closed: [10, 20), [20, 30), [30, 40]
        # 10 -> bin 0
        # 20 -> bin 1
        # 30, 40 -> bin 2
        pipe_left = (
            Pipeline()
            .source("image_bytes")
            .grayscale()
            .histogram(bins=edges, closed="left", output="counts")
        )
        result_left = lf.select(out=pl.col("img").cv.pipe(pipe_left).sink()).collect()
        assert result_left["out"][0].to_list() == [1, 1, 2]

        # Right closed: [10, 20], (20, 30], (30, 40]
        # 10, 20 -> bin 0
        # 30 -> bin 1
        # 40 -> bin 2
        pipe_right = (
            Pipeline()
            .source("image_bytes")
            .grayscale()
            .histogram(bins=edges, closed="right", output="counts")
        )
        result_right = lf.select(out=pl.col("img").cv.pipe(pipe_right).sink()).collect()
        assert result_right["out"][0].to_list() == [2, 1, 1]

    def test_histogram_buckets_output(
        self,
        encode_png: Callable[[np.ndarray], bytes],
    ) -> None:
        """Histogram buckets output format."""
        from polars_cv import Pipeline

        arr = np.array([[10, 20], [30, 40]], dtype=np.uint8)
        arr = np.stack([arr] * 3, axis=-1)
        lf = pl.LazyFrame({"img": [encode_png(arr)]})

        edges = [0.0, 25.0, 50.0]
        pipe = (
            Pipeline()
            .source("image_bytes")
            .grayscale()
            .histogram(bins=edges, output="buckets")
        )

        result = lf.select(out=pl.col("img").cv.pipe(pipe).sink()).collect()
        buckets = result["out"][0]

        assert len(buckets) == 2

        assert buckets[0]["lower_edge"] == 0.0
        assert buckets[0]["upper_edge"] == 25.0
        assert buckets[0]["count"] == 2
        assert buckets[0]["normalized"] == 0.5

        assert buckets[1]["lower_edge"] == 25.0
        assert buckets[1]["upper_edge"] == 50.0
        assert buckets[1]["count"] == 2
        assert buckets[1]["normalized"] == 0.5


@plugin_required
class TestChannelMergePolarsCV:
    """channel_merge stacks single-channel buffers into a multi-channel image.

    It is the inverse of channel_select and the multi-input counterpart exposed
    on LazyPipelineExpr (like apply_mask). These tests verify the Python API is
    correctly wired to the Rust GraphStep::ChannelMerge executor.
    """

    def test_channel_merge_reconstructs_image(
        self,
        sample_images: tuple[np.ndarray, np.ndarray],
        encode_png: Callable[[np.ndarray], bytes],
    ) -> None:
        """Splitting an RGB image and re-merging in order returns the original."""
        from polars_cv import Pipeline, numpy_from_struct

        img, _ = sample_images  # (100, 100, 3) uint8
        lf = pl.LazyFrame({"img": [encode_png(img)]})

        base = Pipeline().source("image_bytes")

        def sel(index: int) -> pl.Expr:
            return pl.col("img").cv.pipe(base.channel_select(index=index))

        result = lf.select(
            out=sel(0).channel_merge(sel(1), sel(2)).sink("tensor")
        ).collect()
        actual = numpy_from_struct(result.row(0)[0])

        assert actual.shape == img.shape
        np.testing.assert_array_equal(actual, img)

    def test_channel_merge_reorders_channels(
        self,
        sample_images: tuple[np.ndarray, np.ndarray],
        encode_png: Callable[[np.ndarray], bytes],
    ) -> None:
        """Merging in reversed channel order yields a BGR image (like channel_swap)."""
        from polars_cv import Pipeline, numpy_from_struct

        img, _ = sample_images
        lf = pl.LazyFrame({"img": [encode_png(img)]})

        base = Pipeline().source("image_bytes")

        def sel(index: int) -> pl.Expr:
            return pl.col("img").cv.pipe(base.channel_select(index=index))

        result = lf.select(
            out=sel(2).channel_merge(sel(1), sel(0)).sink("tensor")
        ).collect()
        actual = numpy_from_struct(result.row(0)[0])

        np.testing.assert_array_equal(actual, img[:, :, ::-1])

    def test_channel_merge_joins_channel_axes(
        self,
        sample_images: tuple[np.ndarray, np.ndarray],
        encode_png: Callable[[np.ndarray], bytes],
    ) -> None:
        """Each operand brings its own channels: ``[H, W, 3]`` and ``[H, W]``
        give ``[H, W, 4]`` (an alpha channel), and ``[H, W, 1]`` counts one."""
        from polars_cv import Pipeline, numpy_from_struct

        img, _ = sample_images
        lf = pl.LazyFrame({"img": [encode_png(img)]})
        photo = pl.col("img").cv.pipe(Pipeline().source("image_bytes", dtype="u8"))
        alpha = photo.pipe(Pipeline().channel_select(1))
        gray = photo.pipe(Pipeline().grayscale())  # [H, W, 1]

        rgba = numpy_from_struct(
            lf.select(o=photo.channel_merge(alpha).sink("tensor")).collect().item()
        )
        np.testing.assert_array_equal(rgba, np.dstack([img, img[:, :, 1]]))
        both = alpha.channel_merge(gray, photo).sink("tensor")
        out = numpy_from_struct(lf.select(o=both).collect().item())
        assert out.shape == (*img.shape[:2], 5)
        np.testing.assert_array_equal(out[..., 0], img[:, :, 1])
        np.testing.assert_array_equal(out[..., 2:], img)
