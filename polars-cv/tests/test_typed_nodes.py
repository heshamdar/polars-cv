"""
Tests for typed pipeline nodes - multi-domain seamless pipelines.

This module contains two test classes:
1. TestMultiPhaseWorkaround - Current approach requiring materialization between domains
2. TestSeamlessPipeline - Target approach with unified multi-domain pipelines

The seamless multi-domain pipeline feature has landed, so TestSeamlessPipeline runs live (no xfail).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import polars as pl
import pytest

import polars_cv
from polars_cv import CONTOUR_SCHEMA, Pipeline, numpy_from_struct
from tests._rows import tall

if TYPE_CHECKING:
    from collections.abc import Callable


# ============================================================
# Fixtures
# ============================================================


@pytest.fixture
def sample_image_bytes(encode_png: Callable[[np.ndarray], bytes]) -> bytes:
    """A 100x100 white square on black, for the resize/threshold/contour tests.

    Delegates to conftest's guarded ``encode_png`` (which carries the Pillow
    skip) instead of calling Pillow here; the bytes are identical to the old
    local build since ``encode_png`` is the same ``Image.fromarray`` path.
    """
    img = np.zeros((100, 100), dtype=np.uint8)
    img[25:75, 25:75] = 255  # White square in center
    return encode_png(img)


@pytest.fixture
def sample_df(sample_image_bytes: bytes) -> pl.DataFrame:
    """DataFrame with test image."""
    return pl.DataFrame({"image": [sample_image_bytes]})


# ============================================================
# Reference Tests: Multi-Phase Workaround (Current Approach)
# ============================================================


class TestMultiPhaseWorkaround:
    """
    Tests demonstrating the CURRENT workaround approach.

    This requires breaking pipelines into phases with materialization
    at domain boundaries. Each phase produces intermediate columns.
    """

    def test_phase1_resize_and_threshold(self, sample_df: pl.DataFrame) -> None:
        """Phase 1: Resize image and apply threshold."""
        pipe = (
            Pipeline()
            .source("image_bytes")
            .resize(height=50, width=50)
            .grayscale()
            .threshold(128)
        )

        result = (
            sample_df.lazy()
            .with_columns(thresholded=pl.col("image").cv.pipe(pipe).sink("tensor"))
            .collect()
        )

        arr = numpy_from_struct(result["thresholded"][0])
        assert arr.shape == (50, 50, 1)
        assert np.any(arr == 255)  # Has white pixels
        assert np.any(arr == 0)  # Has black pixels

    def test_phase2_extract_contours_with_native_sink(
        self, sample_df: pl.DataFrame
    ) -> None:
        """
        Phase 2: Extract contours from thresholded image with native sink.

        This now works because we have native sink support for contour outputs.
        """
        pipe = (
            Pipeline()
            .source("image_bytes")
            .grayscale()
            .threshold(128)
            .extract_contours()
        )

        result = (
            sample_df.lazy()
            .with_columns(contours=pl.col("image").cv.pipe(pipe).sink())
            .collect()
        )

        # Should return a struct with contour data
        assert result["contours"] is not None
        # The contour data should be a struct (not null)
        contour_data = result["contours"][0]
        assert contour_data is not None

    def test_full_workflow_with_existing_contours(
        self, sample_df: pl.DataFrame
    ) -> None:
        """
        Full workflow using pre-existing contour column.

        This works because we start with contours in the DataFrame,
        rather than extracting them from an image.
        """
        # Create contour data manually (simulating what extract would produce)
        contour_data = {
            "exterior": [
                {"x": 12.5, "y": 12.5},
                {"x": 37.5, "y": 12.5},
                {"x": 37.5, "y": 37.5},
                {"x": 12.5, "y": 37.5},
            ],
            "holes": [],
            "is_closed": True,
        }

        df = sample_df.with_columns(pl.lit(contour_data).alias("contour")).cast(
            {"contour": CONTOUR_SCHEMA}
        )

        # Now we can use contour source
        img_pipe = (
            Pipeline().source("image_bytes").resize(height=50, width=50).grayscale()
        )
        contour_pipe = Pipeline().source("contour").rasterize(width=50, height=50)

        img = pl.col("image").cv.pipe(img_pipe).alias("resized")
        mask = pl.col("contour").cv.pipe(contour_pipe).alias("mask")

        masked = img.apply_mask(mask).alias("masked")

        result_expr = masked.sink(
            {
                "resized": "tensor",
                "mask": "tensor",
                "masked": "tensor",
            }
        )

        result = df.lazy().with_columns(outputs=result_expr).collect()

        # Verify all outputs present
        resized = numpy_from_struct(result["outputs"].struct.field("resized")[0])
        mask_arr = numpy_from_struct(result["outputs"].struct.field("mask")[0])
        masked_arr = numpy_from_struct(result["outputs"].struct.field("masked")[0])

        assert resized.shape == (50, 50, 1)
        assert mask_arr.shape == (50, 50, 1)
        assert masked_arr.shape == (50, 50, 1)

        # Verify mask has non-zero values (contour was rasterized)
        assert np.any(mask_arr > 0)


# ============================================================
# Target Tests: Seamless Multi-Domain Pipeline (To Implement)
# ============================================================


class TestSeamlessPipeline:
    """
    Tests for the TARGET seamless multi-domain pipeline approach.

    These tests verify the typed node system where pipelines can
    transition between different data domains (buffer, contour, scalar).
    """

    def test_extract_contours_with_native_sink(self, sample_df: pl.DataFrame) -> None:
        """Extract contours and output as a native list of contour structs."""
        pipe = (
            Pipeline()
            .source("image_bytes")
            .grayscale()
            .threshold(128)
            .extract_contours()
        )

        result = (
            sample_df.lazy()
            .with_columns(contours=pl.col("image").cv.pipe(pipe).sink())
            .collect()
        )

        # Verify output is not null and contains at least one contour.
        assert result["contours"] is not None
        assert result["contours"].dtype.base_type() == pl.List
        assert result["contours"].list.len()[0] > 0
        first_exterior = result["contours"].list.get(0).struct.field("exterior")[0]
        assert first_exterior is not None

    def test_image_to_contour_to_mask_seamless(self, sample_df: pl.DataFrame) -> None:
        """
        Complete seamless pipeline: image → threshold → extract → rasterize → mask.

        All domain transitions happen within a single unified pipeline.
        """
        # Define the image processing pipeline
        img_pipe = (
            Pipeline().source("image_bytes").resize(height=50, width=50).grayscale()
        )
        img = pl.col("image").cv.pipe(img_pipe).alias("resized")

        # Define contour extraction pipeline (from same image)
        # extract_contours transitions: Buffer → Contour
        # rasterize transitions: Contour → Buffer
        contour_pipe = (
            Pipeline()
            .source("image_bytes")
            .resize(height=50, width=50)
            .grayscale()
            .threshold(128)
            .extract_contours()  # Buffer → Contour
            .rasterize(width=50, height=50)  # Contour → Buffer (explicit dimensions)
        )
        mask = pl.col("image").cv.pipe(contour_pipe).alias("mask")

        # Apply mask to resized image
        masked = img.apply_mask(mask).alias("masked")

        # Multi-output sink
        result_expr = masked.sink(
            {
                "resized": "tensor",
                "mask": "tensor",
                "masked": "tensor",
            }
        )

        result = sample_df.lazy().with_columns(outputs=result_expr).collect()

        # Verify outputs
        resized = numpy_from_struct(result["outputs"].struct.field("resized")[0])
        mask_arr = numpy_from_struct(result["outputs"].struct.field("mask")[0])
        masked_arr = numpy_from_struct(result["outputs"].struct.field("masked")[0])

        assert resized.shape == (50, 50, 1)
        assert mask_arr.shape == (50, 50, 1)
        assert masked_arr.shape == (50, 50, 1)

        # Verify mask has the expected pattern (white square in center)
        assert np.any(mask_arr > 0)  # Has white pixels
        assert np.any(mask_arr == 0)  # Has black pixels

    def test_rasterize_with_shape_reference(self, sample_df: pl.DataFrame) -> None:
        """
        Test rasterize with shape= parameter inferring dimensions from another pipeline.

        This is a convenience feature that infers output dimensions from another
        LazyPipelineExpr, avoiding manual dimension specification.
        """
        # Define the image processing pipeline
        img_pipe = (
            Pipeline().source("image_bytes").resize(height=50, width=50).grayscale()
        )
        img = pl.col("image").cv.pipe(img_pipe).alias("resized")

        # Define contour extraction pipeline using shape=img to infer dimensions
        contour_pipe = (
            Pipeline()
            .source("image_bytes")
            .resize(height=50, width=50)
            .grayscale()
            .threshold(128)
            .extract_contours()  # Buffer → Contour
            .rasterize(shape=img)  # Contour → Buffer (infer dimensions from img)
        )
        mask = pl.col("image").cv.pipe(contour_pipe).alias("mask")

        # Multi-output sink
        merged = img.merge_pipe(mask)
        result_expr = merged.sink(
            {
                "resized": "tensor",
                "mask": "tensor",
            }
        )

        result = sample_df.lazy().with_columns(outputs=result_expr).collect()

        # Verify outputs have same dimensions
        resized = numpy_from_struct(result["outputs"].struct.field("resized")[0])
        mask_arr = numpy_from_struct(result["outputs"].struct.field("mask")[0])

        assert resized.shape == (50, 50, 1)
        assert mask_arr.shape == (50, 50, 1)

    def test_mixed_domain_multi_output(self, sample_df: pl.DataFrame) -> None:
        """
        Multi-output with DIFFERENT domains in a single sink.

        - resized: Buffer → numpy
        - contours: Contour → native list[struct]
        - area: Vector (one value per contour) → native list[float]
        """
        img_pipe = (
            Pipeline().source("image_bytes").resize(height=50, width=50).grayscale()
        )
        img = pl.col("image").cv.pipe(img_pipe).alias("resized")

        contour_pipe = (
            Pipeline()
            .source("image_bytes")
            .grayscale()
            .threshold(128)
            .extract_contours()
        )
        contours = pl.col("image").cv.pipe(contour_pipe).alias("contours")

        # Stats pipeline: extract contours then compute per-contour areas
        stats_pipe = (
            Pipeline()
            .source("image_bytes")
            .grayscale()
            .threshold(128)
            .extract_contours()
            .area()  # Contour → Vector (one area per contour)
        )
        area = pl.col("image").cv.pipe(stats_pipe).alias("area")

        # Merge all branches before sinking mixed-type outputs
        merged = area.merge_pipe(img, contours)

        # Sink with mixed types
        result_expr = merged.sink(
            {
                "resized": "tensor",  # Buffer → Binary
                "contours": None,  # Contour → List[Struct]
                "area": None,  # Vector → List[Float64]
            }
        )

        result = sample_df.lazy().with_columns(outputs=result_expr).collect()

        # Verify mixed-type outputs
        resized = numpy_from_struct(result["outputs"].struct.field("resized")[0])
        assert resized.shape == (50, 50, 1)

        # Contour output is now list[struct] with at least one contour.
        contours_series = result["outputs"].struct.field("contours")
        assert contours_series.dtype.base_type() == pl.List
        assert contours_series.list.len()[0] > 0
        first_exterior = contours_series.list.get(0).struct.field("exterior")[0]
        assert first_exterior is not None

        # area() measures every extracted contour: one value per contour.
        area_vals = result["outputs"].struct.field("area")[0]
        assert area_vals is not None
        assert len(area_vals) == contours_series.list.len()[0]
        assert all(v > 0 for v in area_vals)

    def test_domain_validation_error(self) -> None:
        """
        Invalid domain transition should raise clear error.

        e.g., calling resize() after extract_contours() should fail
        because resize expects Buffer but receives Contour.
        """
        with pytest.raises(ValueError, match="expects buffer.*but.*contour"):
            Pipeline().source("image_bytes").extract_contours().resize(
                height=50, width=50
            )

    def test_area_returns_per_contour_list(self, sample_df: pl.DataFrame) -> None:
        """area() yields one value per extracted contour as native List(Float64)."""
        pipe = (
            Pipeline()
            .source("image_bytes")
            .grayscale()
            .threshold(128)
            .extract_contours()
            .area()
        )

        result = (
            sample_df.lazy()
            .with_columns(area=pl.col("image").cv.pipe(pipe).sink())
            .collect()
        )

        # Vector domain: List(Float64), not Binary and not a bare scalar.
        assert result["area"].dtype == pl.List(pl.Float64)
        areas = result["area"][0]
        assert areas is not None
        assert len(areas) > 0
        # Every measured contour has positive area.
        assert all(v > 0 for v in areas)

    def test_rasterize_after_extract_produces_buffer(
        self, sample_df: pl.DataFrame
    ) -> None:
        """
        Rasterize after extract_contours should produce a Buffer that can be
        encoded as numpy/png.
        """
        pipe = (
            Pipeline()
            .source("image_bytes")
            .grayscale()
            .threshold(128)
            .extract_contours()  # Buffer → Contour
            .rasterize(width=50, height=50)  # Contour → Buffer
        )

        result = (
            sample_df.lazy()
            .with_columns(mask=pl.col("image").cv.pipe(pipe).sink("tensor"))
            .collect()
        )

        # Should be NdArrayType over the struct (data, dtype, shape fields)
        assert isinstance(result["mask"].dtype, polars_cv.NdArrayType)
        assert isinstance(result["mask"].ext.storage().dtype, pl.Struct)
        arr = numpy_from_struct(result["mask"][0])
        assert arr.shape == (50, 50, 1)

    def test_contour_transforms_preserve_domain(self, sample_df: pl.DataFrame) -> None:
        """
        Contour transforms (translate, scale) should keep us in Contour domain.
        """
        pipe = (
            Pipeline()
            .source("image_bytes")
            .grayscale()
            .threshold(128)
            .extract_contours()  # Buffer → Contour
            .translate(dx=10, dy=10)  # Contour → Contour
            .scale_contour(sx=0.5, sy=0.5)  # Contour → Contour
        )

        result = (
            sample_df.lazy()
            .with_columns(contours=pl.col("image").cv.pipe(pipe).sink())
            .collect()
        )

        # Output remains a contour list, and each entry is a contour struct.
        assert result["contours"].dtype.base_type() == pl.List
        assert result["contours"].list.len()[0] > 0
        contour_data = result["contours"].list.get(0)[0]
        assert contour_data is not None
        # Check that exterior points exist and are transformed
        # (the original square is centered around 50,50 with width 50)
        # After translate(10,10) and scale(0.5,0.5 from centroid):
        # the contour should be smaller and offset
        first_exterior = result["contours"].list.get(0).struct.field("exterior")[0]
        assert first_exterior is not None


class TestMergePipeBranches:
    """Tests for merge_pipe() method to combine branching pipelines."""

    def test_merge_pipe_basic_branches(self, sample_df: pl.DataFrame) -> None:
        """Merge two branches from shared backbone."""
        gray_pipe = Pipeline().source("image_bytes").grayscale()
        gray = pl.col("image").cv.pipe(gray_pipe).alias("gray")

        blurred_pipe = Pipeline().source("image_bytes").grayscale().blur(5)
        blurred = pl.col("image").cv.pipe(blurred_pipe).alias("blurred")

        threshold_pipe = Pipeline().source("image_bytes").grayscale().threshold(128)
        threshold = pl.col("image").cv.pipe(threshold_pipe).alias("threshold")

        # Merge branches
        result = blurred.merge_pipe(threshold, gray)
        expr = result.sink(
            {
                "gray": "tensor",
                "blurred": "tensor",
                "threshold": "tensor",
            }
        )

        df = sample_df.lazy().with_columns(outputs=expr).collect()
        # All three outputs should be present
        assert "gray" in df["outputs"].struct.fields
        assert "blurred" in df["outputs"].struct.fields
        assert "threshold" in df["outputs"].struct.fields

        # Each output should have valid data
        gray_arr = numpy_from_struct(df["outputs"].struct.field("gray")[0])
        blurred_arr = numpy_from_struct(df["outputs"].struct.field("blurred")[0])
        threshold_arr = numpy_from_struct(df["outputs"].struct.field("threshold")[0])

        assert gray_arr is not None
        assert blurred_arr is not None
        assert threshold_arr is not None

    def test_merge_pipe_already_upstream_node(self, sample_df: pl.DataFrame) -> None:
        """Merging a node that's already upstream is safe (deduplicated)."""
        gray_pipe = Pipeline().source("image_bytes").grayscale()
        gray = pl.col("image").cv.pipe(gray_pipe).alias("gray")

        # Create blurred from gray using binary op (makes gray upstream)
        blurred_pipe = Pipeline().source("image_bytes").grayscale().blur(5)
        blurred = pl.col("image").cv.pipe(blurred_pipe).alias("blurred")

        # gray is effectively the same processing, merge it anyway
        result = blurred.merge_pipe(gray)
        expr = result.sink(
            {
                "gray": "tensor",
                "blurred": "tensor",
            }
        )

        df = sample_df.lazy().with_columns(outputs=expr).collect()
        assert "gray" in df["outputs"].struct.fields
        assert "blurred" in df["outputs"].struct.fields

    def test_merge_pipe_outputs_every_branch(self, sample_df: pl.DataFrame) -> None:
        """One format on a merged node is each branch's, under its alias."""
        pipe1 = Pipeline().source("image_bytes").grayscale()
        pipe2 = Pipeline().source("image_bytes").blur(5)

        img1 = pl.col("image").cv.pipe(pipe1).alias("gray")
        img2 = pl.col("image").cv.pipe(pipe2).alias("blurred")

        merged = img1.merge_pipe(img2)
        expr = merged.sink("tensor")

        # Execute both ways and compare
        direct_pipe = Pipeline().source("image_bytes").grayscale()
        df = (
            sample_df.lazy()
            .with_columns(
                merged=expr,
                direct=pl.col("image").cv.pipe(direct_pipe).sink("tensor"),
            )
            .collect()
        )
        assert set(df["merged"].struct.fields) == {"gray", "blurred"}
        assert df["merged"][0]["gray"] == df["direct"][0]

    def test_merge_pipe_preserves_aliases(self, sample_df: pl.DataFrame) -> None:
        """All aliased nodes remain accessible after merge."""
        pipe_a = Pipeline().source("image_bytes").resize(height=50, width=50)
        pipe_b = Pipeline().source("image_bytes").resize(height=100, width=100)

        a = pl.col("image").cv.pipe(pipe_a).alias("small")
        b = pl.col("image").cv.pipe(pipe_b).alias("large")

        merged = a.merge_pipe(b)
        expr = merged.sink(
            {
                "small": "tensor",
                "large": "tensor",
            }
        )

        df = sample_df.lazy().with_columns(outputs=expr).collect()

        small_arr = numpy_from_struct(df["outputs"].struct.field("small")[0])
        large_arr = numpy_from_struct(df["outputs"].struct.field("large")[0])

        # Verify dimensions match expectations
        assert small_arr.shape[0] == 50  # height
        assert small_arr.shape[1] == 50  # width
        assert large_arr.shape[0] == 100
        assert large_arr.shape[1] == 100


class TestRasterizeShapeReference:
    """rasterize(shape=<expr>) takes its dimensions from another node."""

    def _png(self, w: int, h: int) -> bytes:
        import io

        from PIL import Image

        arr = np.zeros((h, w), dtype=np.uint8)
        arr[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4] = 255
        buf = io.BytesIO()
        Image.fromarray(arr, "L").save(buf, format="PNG")
        return buf.getvalue()

    def test_single_output_pulls_shape_node_into_graph(self) -> None:
        # Sinking ONLY the mask: the referenced node must still be collected
        # and executed first (upstream wiring), even though it has no output.
        lf = pl.LazyFrame({"image": [self._png(40, 30)]})
        ref = pl.col("image").cv.pipe(
            Pipeline().source("image_bytes").resize(height=12, width=20)
        )
        mask_pipe = (
            Pipeline()
            .source("image_bytes")
            .grayscale()
            .threshold(128)
            .extract_contours()
            .rasterize(shape=ref)
        )
        out = lf.with_columns(
            mask=pl.col("image").cv.pipe(mask_pipe).sink("tensor")
        ).collect()
        assert numpy_from_struct(out["mask"][0]).shape == (12, 20, 1)

    def test_shape_reference_follows_per_row_dynamic_size(self) -> None:
        # The referenced node resizes per row; each row's mask must match.
        lf = tall(
            pl.LazyFrame(
                {
                    "image": [self._png(40, 30), self._png(40, 30)],
                    "h": [8, 16],
                    "w": [10, 24],
                }
            )
        )
        ref = pl.col("image").cv.pipe(
            Pipeline()
            .source("image_bytes")
            .resize(height=pl.col("h"), width=pl.col("w"))
        )
        mask_pipe = (
            Pipeline()
            .source("image_bytes")
            .grayscale()
            .threshold(128)
            .extract_contours()
            .rasterize(shape=ref)
        )
        out = lf.with_columns(
            mask=pl.col("image").cv.pipe(mask_pipe).sink("tensor")
        ).collect()
        assert numpy_from_struct(out["mask"][0]).shape == (8, 10, 1)
        assert numpy_from_struct(out["mask"][1]).shape == (16, 24, 1)

    def test_unknown_shape_reference_errors_at_compile(self) -> None:
        import json

        from polars_cv import _plugin
        from polars_cv._graph import PipelineGraph

        graph = PipelineGraph()
        pipe = (
            Pipeline()
            .source("image_bytes")
            .grayscale()
            .threshold(128)
            .extract_contours()
            .rasterize(width=8, height=8)
        )
        graph.add_node("n0", pipe, column=pl.col("image"))
        graph.set_output("n0", "tensor")
        spec = json.loads(graph._to_json())
        # Doctor the rasterize op into a dangling shape reference.
        for op in spec["nodes"]["n0"]["ops"]:
            if op["op"] == "rasterize":
                op["size"] = "ghost"
        expr = _plugin.call(
            "vb_graph",
            args=[pl.col("image")],
            kwargs={"graph_json": json.dumps(spec)},
        )
        lf = pl.LazyFrame({"image": [self._png(16, 16)]})
        with pytest.raises(pl.exceptions.ComputeError, match="'ghost'"):
            lf.with_columns(out=expr).collect()
