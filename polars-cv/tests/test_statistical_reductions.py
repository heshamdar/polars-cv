"""
Tests for statistical reduction operations in polars-cv.

These tests verify that ``reduce`` (by name), reduce_argmax, reduce_argmin,
extract_shape, and statistics work correctly.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable

import numpy as np
import polars as pl
import pytest

from polars_cv import Pipeline
from tests.conftest import plugin_required

if TYPE_CHECKING:
    pass


@plugin_required
class TestGlobalReductions:
    """Tests for global reduction operations (axis=None)."""

    @pytest.fixture
    def sample_image_bytes(self, encode_png: Callable[[np.ndarray], bytes]) -> bytes:
        """Create a test image with known values."""
        # Create a simple gradient image for predictable statistics
        arr = np.arange(0, 100, dtype=np.uint8).reshape(10, 10)
        arr = np.stack([arr, arr, arr], axis=-1)  # RGB
        return encode_png(arr)

    @pytest.fixture
    def known_values_image(self, encode_png: Callable[[np.ndarray], bytes]) -> bytes:
        """Create image with known min/max/mean."""
        # Create 2x2 image: [0, 100, 200, 50] for easy verification
        arr = np.array([[0, 100], [200, 50]], dtype=np.uint8)
        arr = np.stack([arr, arr, arr], axis=-1)
        return encode_png(arr)

    def test_reduce_max_global(self, known_values_image: bytes) -> None:
        """Test global maximum reduction."""
        from polars_cv.pipeline import Pipeline

        pipe = Pipeline().source("image_bytes").grayscale().reduce("max")
        lf = pl.LazyFrame({"image": [known_values_image]})
        result = lf.select(max_val=pl.col("image").cv.pipe(pipe).sink()).collect()

        # Maximum value in our test image is 200
        assert result["max_val"][0] == 200.0

    def test_reduce_min_global(self, known_values_image: bytes) -> None:
        """Test global minimum reduction."""
        from polars_cv.pipeline import Pipeline

        pipe = Pipeline().source("image_bytes").grayscale().reduce("min")
        lf = pl.LazyFrame({"image": [known_values_image]})
        result = lf.select(min_val=pl.col("image").cv.pipe(pipe).sink()).collect()

        # Minimum value in our test image is 0
        assert result["min_val"][0] == 0.0

    def test_reduce_mean_global(self, known_values_image: bytes) -> None:
        """Test global mean reduction."""
        from polars_cv.pipeline import Pipeline

        pipe = Pipeline().source("image_bytes").grayscale().reduce("mean")
        lf = pl.LazyFrame({"image": [known_values_image]})
        result = lf.select(mean_val=pl.col("image").cv.pipe(pipe).sink()).collect()

        # Mean of [0, 100, 200, 50] = 87.5
        expected_mean = (0 + 100 + 200 + 50) / 4.0
        assert abs(result["mean_val"][0] - expected_mean) < 0.01

    def test_reduce_std_population(self, known_values_image: bytes) -> None:
        """Test population standard deviation (ddof=0)."""
        from polars_cv.pipeline import Pipeline

        pipe = Pipeline().source("image_bytes").grayscale().reduce("std")
        lf = pl.LazyFrame({"image": [known_values_image]})
        result = lf.select(std_val=pl.col("image").cv.pipe(pipe).sink()).collect()

        # Calculate expected population std
        values = np.array([0, 100, 200, 50], dtype=np.float64)
        expected_std = np.std(values, ddof=0)
        assert abs(result["std_val"][0] - expected_std) < 0.1

    def test_reduce_std_sample(self, known_values_image: bytes) -> None:
        """Test sample standard deviation (ddof=1)."""
        from polars_cv.pipeline import Pipeline

        pipe = Pipeline().source("image_bytes").grayscale().reduce("sample_std")
        lf = pl.LazyFrame({"image": [known_values_image]})
        result = lf.select(std_val=pl.col("image").cv.pipe(pipe).sink()).collect()

        # Calculate expected sample std
        values = np.array([0, 100, 200, 50], dtype=np.float64)
        expected_std = np.std(values, ddof=1)
        assert abs(result["std_val"][0] - expected_std) < 0.1

    def test_reduce_sum_global(self, known_values_image: bytes) -> None:
        """Test global sum reduction."""
        from polars_cv.pipeline import Pipeline

        pipe = Pipeline().source("image_bytes").grayscale().reduce("sum")
        lf = pl.LazyFrame({"image": [known_values_image]})
        result = lf.select(sum_val=pl.col("image").cv.pipe(pipe).sink()).collect()

        # Sum of [0, 100, 200, 50] = 350
        expected_sum = float(0 + 100 + 200 + 50)
        assert result["sum_val"][0] == expected_sum


@plugin_required
class TestAxisReductions:
    """Tests for axis-based reduction operations."""

    @pytest.fixture
    def simple_image(self, encode_png: Callable[[np.ndarray], bytes]) -> bytes:
        """Create a simple 3x3 grayscale-like RGB image."""
        arr = np.array(
            [
                [10, 20, 30],
                [40, 50, 60],
                [70, 80, 90],
            ],
            dtype=np.uint8,
        )
        arr = np.stack([arr, arr, arr], axis=-1)
        return encode_png(arr)

    def test_reduce_max_axis_0(self, simple_image: bytes) -> None:
        """Test max reduction along axis 0 (height)."""
        from polars_cv.pipeline import Pipeline

        pipe = (
            Pipeline()
            .source("image_bytes", dtype="u8")
            .grayscale()
            .reduce("max", axis=0)
        )
        lf = pl.LazyFrame({"image": [simple_image]})
        result = lf.select(output=pl.col("image").cv.pipe(pipe).sink("list")).collect()

        # Max along height: [70, 80, 90]
        output_list = result["output"][0].to_list()
        # Output is a 1D array with shape (3,)
        assert len(output_list) == 3

    def test_reduce_mean_axis_1(self, simple_image: bytes) -> None:
        """Test mean reduction along axis 1 (width)."""
        from polars_cv.pipeline import Pipeline

        pipe = Pipeline().source("image_bytes").grayscale().reduce("mean", axis=1)
        lf = pl.LazyFrame({"image": [simple_image]})
        result = lf.select(output=pl.col("image").cv.pipe(pipe).sink("list")).collect()

        # Mean along width: [20, 50, 80]
        output_list = result["output"][0].to_list()
        assert len(output_list) == 3


@plugin_required
class TestArgReductions:
    """Tests for argmax/argmin reduction operations."""

    @pytest.fixture
    def simple_image(self, encode_png: Callable[[np.ndarray], bytes]) -> bytes:
        """Create a simple image for arg testing."""
        arr = np.array(
            [
                [10, 90, 30],
                [40, 50, 60],
                [70, 80, 20],
            ],
            dtype=np.uint8,
        )
        arr = np.stack([arr, arr, arr], axis=-1)
        return encode_png(arr)

    def test_reduce_argmax_axis(self, simple_image: bytes) -> None:
        """Test argmax along an axis."""
        from polars_cv.pipeline import Pipeline

        pipe = Pipeline().source("image_bytes").grayscale().reduce_argmax(axis=1)
        lf = pl.LazyFrame({"image": [simple_image]})
        result = lf.select(output=pl.col("image").cv.pipe(pipe).sink("list")).collect()

        # Argmax along axis 1 (width):
        # Row 0: max at col 1 (90) -> 1
        # Row 1: max at col 2 (60) -> 2
        # Row 2: max at col 1 (80) -> 1
        output_list = result["output"][0].to_list()
        assert len(output_list) == 3

    def test_reduce_argmin_axis(self, simple_image: bytes) -> None:
        """Test argmin along an axis."""
        from polars_cv.pipeline import Pipeline

        pipe = Pipeline().source("image_bytes").grayscale().reduce_argmin(axis=0)
        lf = pl.LazyFrame({"image": [simple_image]})
        result = lf.select(output=pl.col("image").cv.pipe(pipe).sink("list")).collect()

        # Argmin along axis 0 (height):
        # Col 0: min at row 0 (10) -> 0
        # Col 1: min at row 1 (50) -> 1
        # Col 2: min at row 2 (20) -> 2
        output_list = result["output"][0].to_list()
        assert len(output_list) == 3


@plugin_required
class TestExtractShape:
    """Tests for shape extraction operation."""

    @pytest.fixture
    def sample_image(self, encode_png: Callable[[np.ndarray], bytes]) -> bytes:
        """Create a test image with known dimensions."""
        arr = np.zeros((50, 75, 3), dtype=np.uint8)
        return encode_png(arr)

    def test_extract_shape_basic(self, sample_image: bytes) -> None:
        """Test basic shape extraction."""
        from polars_cv.pipeline import Pipeline

        pipe = Pipeline().source("image_bytes").extract_shape()
        lf = pl.LazyFrame({"image": [sample_image]})
        result = lf.select(shape=pl.col("image").cv.pipe(pipe).sink()).collect()

        # Shape should be [height, width, channels] = [50, 75, 3]
        shape_list = result["shape"][0].to_list()
        assert shape_list == [50.0, 75.0, 3.0]

    def test_extract_shape_after_resize(self, sample_image: bytes) -> None:
        """Test shape extraction after resize operation."""
        from polars_cv.pipeline import Pipeline

        pipe = (
            Pipeline()
            .source("image_bytes")
            .resize(height=100, width=200)
            .extract_shape()
        )
        lf = pl.LazyFrame({"image": [sample_image]})
        result = lf.select(shape=pl.col("image").cv.pipe(pipe).sink()).collect()

        shape_list = result["shape"][0].to_list()
        assert shape_list == [100.0, 200.0, 3.0]

    def test_extract_shape_grayscale(self, sample_image: bytes) -> None:
        """Test shape extraction after grayscale conversion."""
        from polars_cv.pipeline import Pipeline

        pipe = Pipeline().source("image_bytes").grayscale().extract_shape()
        lf = pl.LazyFrame({"image": [sample_image]})
        result = lf.select(shape=pl.col("image").cv.pipe(pipe).sink()).collect()

        # Grayscale adds a channel dimension of 1
        shape_list = result["shape"][0].to_list()
        assert shape_list == [50.0, 75.0, 1.0]


@plugin_required
class TestStatisticsMethod:
    """Tests for the statistics() convenience method."""

    @pytest.fixture
    def sample_image(self, encode_png: Callable[[np.ndarray], bytes]) -> bytes:
        """Create a test image."""
        rng = np.random.default_rng(42)
        arr = rng.integers(0, 256, (50, 50, 3), dtype=np.uint8)
        return encode_png(arr)

    def test_statistics_default(self, sample_image: bytes) -> None:
        """Test statistics() with default parameters."""
        from polars_cv.pipeline import Pipeline

        pipe = Pipeline().source("image_bytes").grayscale()
        lf = pl.LazyFrame({"image": [sample_image]})

        img_expr = pl.col("image").cv.pipe(pipe)
        stats_expr = img_expr.statistics()

        result = lf.select(stats=stats_expr.sink()).collect()

        # Should have mean, std, min, max fields
        stats_struct = result["stats"][0]
        assert "mean" in stats_struct
        assert "std" in stats_struct
        assert "min" in stats_struct
        assert "max" in stats_struct

    def test_statistics_custom_include(self, sample_image: bytes) -> None:
        """Test statistics() with custom include list."""
        from polars_cv.pipeline import Pipeline

        pipe = Pipeline().source("image_bytes").grayscale()
        lf = pl.LazyFrame({"image": [sample_image]})

        img_expr = pl.col("image").cv.pipe(pipe)
        stats_expr = img_expr.statistics(include=["mean", "sum"])

        result = lf.select(stats=stats_expr.sink()).collect()

        stats_struct = result["stats"][0]
        assert "mean" in stats_struct
        assert "sum" in stats_struct
        # Should not have std, min, max
        assert "std" not in stats_struct
        assert "min" not in stats_struct
        assert "max" not in stats_struct

    def test_statistics_invalid_stat(self, sample_image: bytes) -> None:
        """Test that invalid statistics raise ValueError."""
        from polars_cv.pipeline import Pipeline

        pipe = Pipeline().source("image_bytes")
        img_expr = pl.col("image").cv.pipe(pipe)

        with pytest.raises(ValueError, match="unknown reduction 'invalid_stat'"):
            img_expr.statistics(include=["invalid_stat"])


@plugin_required
class TestStatisticsComposition:
    """``statistics(prefix=)`` merged with other outputs."""

    @pytest.fixture
    def sample_image(self, encode_png: Callable[[np.ndarray], bytes]) -> bytes:
        """Create a test image."""
        rng = np.random.default_rng(42)
        arr = rng.integers(0, 256, (50, 50, 3), dtype=np.uint8)
        return encode_png(arr)

    def test_statistics_are_composable(self, sample_image: bytes) -> None:
        """``statistics()`` merges with other outputs into one struct."""
        from polars_cv.pipeline import Pipeline

        pipe = Pipeline().source("image_bytes")
        lf = pl.LazyFrame({"image": [sample_image]})

        # Create an aliased image node
        img = pl.col("image").cv.pipe(pipe).alias("img")
        gray = img.pipe(Pipeline().grayscale()).alias("gray")

        # Get stats for the grayscale image
        stats = gray.statistics(include=["mean", "max"], prefix="stat_")

        # Merge and sink together
        merged = gray.merge_pipe(stats)
        result = lf.select(
            output=merged.sink(
                {
                    "gray": "tensor",
                    "stat_mean": None,
                    "stat_max": None,
                }
            )
        ).collect()

        output_struct = result["output"][0]
        assert "gray" in output_struct
        assert "stat_mean" in output_struct
        assert "stat_max" in output_struct


@plugin_required
class TestReductionDomainTransitions:
    """Tests verifying correct domain transitions for reductions."""

    def test_reduction_on_wrong_domain_raises(
        self, encode_png: Callable[[np.ndarray], bytes]
    ) -> None:
        """Test that reductions on wrong domain raise ValueError."""
        from polars_cv.pipeline import Pipeline

        # Create a contour pipeline (wrong domain for reduction)
        arr = np.array([[0, 0, 255], [0, 255, 255], [0, 0, 255]], dtype=np.uint8)
        image_bytes = encode_png(np.stack([arr, arr, arr], axis=-1))

        # First verify normal reduction works on buffer
        pipe_valid = Pipeline().source("image_bytes").reduce("mean")
        lf = pl.LazyFrame({"image": [image_bytes]})
        result = lf.select(pl.col("image").cv.pipe(pipe_valid).sink()).collect()
        assert result is not None

        # Now test that reduction fails after domain change to contour.
        # The accepted set is "buffer or vector" — a reduction consumes any
        # numeric container (a perceptual hash is a vector), but not geometry.
        with pytest.raises(ValueError, match="expects buffer or vector input"):
            Pipeline().source("image_bytes").grayscale().threshold(
                128
            ).extract_contours().reduce("mean")


@plugin_required
class TestMultipleRows:
    """Tests verifying reductions work correctly with multiple rows."""

    def test_reduction_multiple_images(
        self, encode_png: Callable[[np.ndarray], bytes]
    ) -> None:
        """Test reductions work on DataFrames with multiple images."""
        from polars_cv.pipeline import Pipeline

        # Create images with different known values
        img1 = np.full((10, 10, 3), 100, dtype=np.uint8)
        img2 = np.full((10, 10, 3), 200, dtype=np.uint8)
        img3 = np.full((10, 10, 3), 50, dtype=np.uint8)

        lf = pl.LazyFrame(
            {"image": [encode_png(img1), encode_png(img2), encode_png(img3)]}
        )

        pipe = Pipeline().source("image_bytes").reduce("mean")
        result = lf.select(mean=pl.col("image").cv.pipe(pipe).sink()).collect()

        # All pixels in each image are the same, so mean = pixel value
        assert result["mean"].to_list() == [100.0, 200.0, 50.0]


# ---------------------------------------------------------------------------
# Each statistic is the engine's Reduction of that name (`reduce`)
# ---------------------------------------------------------------------------


@plugin_required
def test_each_statistic_computes_its_own_reduction(encode_png: "Callable") -> None:
    """Each statistic name must compute *that* statistic.

    A name maps to the engine's ``Reduction`` of that spelling (through the
    ``reduce`` op), so a mix-up there — ``"mean"`` computing a max — would
    pass any test that only checks a name is accepted.

    The reason it passes the suite is that most fixtures paint a constant
    image, where mean, min and max are all the same number. This uses a
    gradient chosen so every statistic has a different value, which is the only
    thing that can distinguish them.
    """
    # A squared ramp over a 16x16 grey image (0..255, skewed low): mean ~84.7,
    # median 63.5, min 0, max 255 and a standard deviation near 75 — values no
    # two of which coincide. A linear ramp's median *is* its mean.
    ramp = (
        (np.arange(256, dtype=np.uint32) ** 2 // 255).astype(np.uint8).reshape(16, 16)
    )
    lf = pl.LazyFrame({"image": [encode_png(ramp)]})
    expected = {
        "mean": float(ramp.mean()),
        "min": float(ramp.min()),
        "max": float(ramp.max()),
        "sum": float(ramp.sum()),
        "std": float(ramp.std()),
        "sample_std": float(ramp.std(ddof=1)),
        "median": float(np.median(ramp)),
        "count": float(ramp.size),
    }
    expected["p90"] = float(np.percentile(ramp, 90))
    # Every statistic the engine names, so a new one needs its value here.
    from polars_cv._types import Statistic

    assert {s.value for s in Statistic} <= set(expected), sorted(expected)
    assert len(set(expected.values())) == len(expected), (
        "two statistics coincide on this image, so it cannot tell them apart"
    )

    gray = Pipeline().source("image_bytes").grayscale()
    out = lf.with_columns(
        stats=pl.col("image").cv.pipe(gray).statistics(include=sorted(expected)).sink()
    ).collect()
    produced = out["stats"].to_list()[0]

    for stat, want in expected.items():
        # `std` and `sample_std` differ by ~0.2% on 256 samples, so the
        # tolerance must be tighter than that to tell them apart.
        assert produced[stat] == pytest.approx(want, rel=1e-9), (
            f"'{stat}' produced {produced[stat]}, expected {want} — "
            f"the '{stat}' reduction is computing a different statistic"
        )


# ---------------------------------------------------------------------------
# Statistics of one buffer share its sum: each is still its own reduction
# ---------------------------------------------------------------------------


@plugin_required
@pytest.mark.parametrize("dtype", ["u8", "f32", "f64"])
@pytest.mark.parametrize("masked", [False, True])
def test_statistics_together_are_each_statistic_alone(
    encode_png: "Callable", dtype: str, masked: bool
) -> None:
    """``sum``, ``mean`` and the standard deviations of one buffer add its
    values up once between them. Asked for together, in any order, each is
    bit for bit the statistic asked for alone; so is a reduction that reads
    the buffer after another step, which has a sum of its own."""
    rng = np.random.default_rng(7)
    images = [rng.integers(0, 256, (23, 31, 3), dtype=np.uint8) for _ in range(3)]
    lf = pl.LazyFrame({"image": [encode_png(image) for image in images]})
    base = pl.col("image").cv.pipe(
        Pipeline().source("image_bytes", dtype="u8").cast(dtype).scale(1 / 3)
    )
    mask = base.pipe(Pipeline().grayscale().threshold(40)) if masked else None
    names = ["std", "sum", "sample_std", "mean", "min", "max", "median", "count"]

    def alone(expr: pl.Expr) -> list[float]:
        return lf.select(out=expr).collect()["out"].to_list()

    scaled = base.pipe(Pipeline().scale(2.0).reduce("sum")).alias("scaled_sum")
    for order in (names, names[::-1]):
        whole = base.pipe(Pipeline().reduce("mean")).alias("whole_mean")
        together = base.statistics(order, mask=mask).merge_pipe(scaled, whole)
        got = lf.select(out=together.sink()).collect()["out"].struct.unnest()
        for name in order:
            values = base if mask is None else base.masked_select(mask)
            want = alone(values.pipe(Pipeline().reduce(name)).sink())
            assert got[name].to_numpy().tobytes() == np.array(want).tobytes(), name
        want = alone(base.pipe(Pipeline().scale(2.0).reduce("sum")).sink())
        assert got["scaled_sum"].to_list() == want
        assert got["scaled_sum"].to_list() != got["sum"].to_list()
        # Under a mask the statistics read the selected values and this
        # reads the whole buffer: two buffers, two sums.
        want = alone(base.pipe(Pipeline().reduce("mean")).sink())
        assert got["whole_mean"].to_list() == want
