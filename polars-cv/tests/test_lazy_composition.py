"""
Tests for lazy pipeline composition.

These tests verify the LazyPipelineExpr class and graph-based pipeline fusion.
Tests in TestLazyCompositionExecution MUST actually execute the plugin to verify
that binary operations are correctly implemented in the Rust backend.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable

import numpy as np
import polars as pl
import pytest

from polars_cv import LazyPipelineExpr, OptFlags, Pipeline, numpy_from_struct

if TYPE_CHECKING:
    pass


# Import plugin_required marker from conftest
from tests.conftest import plugin_required


class TestLazyPipelineExpr:
    """Tests for the LazyPipelineExpr class."""

    def test_pipe_returns_lazy_expr(self) -> None:
        """Verify .cv.pipe() returns LazyPipelineExpr, not pl.Expr."""
        pipe = Pipeline().source("image_bytes").resize(height=100, width=200)
        result = pl.col("image").cv.pipe(pipe)

        assert isinstance(result, LazyPipelineExpr)
        assert not isinstance(result, pl.Expr)

    def test_lazy_expr_has_node_id(self) -> None:
        """LazyPipelineExpr should have a unique node ID."""
        pipe = Pipeline().source("image_bytes")
        expr1 = pl.col("image").cv.pipe(pipe)
        expr2 = pl.col("image").cv.pipe(pipe)

        assert expr1.node_id != expr2.node_id

    def test_lazy_expr_repr(self) -> None:
        """LazyPipelineExpr repr should include guidance."""
        pipe = Pipeline().source("image_bytes")
        expr = pl.col("image").cv.pipe(pipe)

        repr_str = repr(expr)
        assert "LazyPipelineExpr" in repr_str
        assert "sink" in repr_str.lower()

    def test_lazy_expr_preserves_column(self) -> None:
        """LazyPipelineExpr should preserve the column reference."""
        pipe = Pipeline().source("image_bytes")
        col = pl.col("my_column")
        expr = col.cv.pipe(pipe)

        assert expr.column is col

    def test_lazy_expr_preserves_pipeline(self) -> None:
        """LazyPipelineExpr should preserve the pipeline."""
        pipe = Pipeline().source("image_bytes").resize(height=100, width=200)
        expr = pl.col("image").cv.pipe(pipe)

        assert expr.pipeline is pipe


class TestLazyComposition:
    """Tests for composing LazyPipelineExpr instances."""

    def test_apply_mask_creates_new_lazy_expr(self) -> None:
        """apply_mask should return a new LazyPipelineExpr."""
        img_pipe = Pipeline().source("image_bytes")
        mask_pipe = Pipeline().source("image_bytes")

        img = pl.col("image").cv.pipe(img_pipe)
        mask = pl.col("mask").cv.pipe(mask_pipe)

        result = img.apply_mask(mask)

        assert isinstance(result, LazyPipelineExpr)
        assert result.node_id != img.node_id
        assert result.node_id != mask.node_id

    def test_apply_mask_depends_on_both_inputs(self) -> None:
        """apply_mask depends on the image it reads and on its mask."""
        img_pipe = Pipeline().source("image_bytes")
        mask_pipe = Pipeline().source("image_bytes")

        img = pl.col("image").cv.pipe(img_pipe)
        mask = pl.col("mask").cv.pipe(mask_pipe)

        result = img.apply_mask(mask)

        assert result._dependencies() == [img, mask]

    def test_add_composition(self) -> None:
        """add should compose two LazyPipelineExpr instances."""
        pipe1 = Pipeline().source("image_bytes")
        pipe2 = Pipeline().source("image_bytes")

        expr1 = pl.col("img1").cv.pipe(pipe1)
        expr2 = pl.col("img2").cv.pipe(pipe2)

        result = expr1.add(expr2)

        assert isinstance(result, LazyPipelineExpr)
        assert result._dependencies() == [expr1, expr2]

    def test_subtract_composition(self) -> None:
        """subtract should compose two LazyPipelineExpr instances."""
        pipe1 = Pipeline().source("image_bytes")
        pipe2 = Pipeline().source("image_bytes")

        expr1 = pl.col("img1").cv.pipe(pipe1)
        expr2 = pl.col("img2").cv.pipe(pipe2)

        result = expr1.subtract(expr2)

        assert isinstance(result, LazyPipelineExpr)
        assert result._dependencies() == [expr1, expr2]

    def test_multiply_composition(self) -> None:
        """multiply should compose two LazyPipelineExpr instances."""
        pipe1 = Pipeline().source("image_bytes")
        pipe2 = Pipeline().source("image_bytes")

        expr1 = pl.col("img1").cv.pipe(pipe1)
        expr2 = pl.col("img2").cv.pipe(pipe2)

        result = expr1.multiply(expr2)

        assert isinstance(result, LazyPipelineExpr)

    def test_divide_composition(self) -> None:
        """divide should compose two LazyPipelineExpr instances."""
        pipe1 = Pipeline().source("image_bytes")
        pipe2 = Pipeline().source("image_bytes")

        expr1 = pl.col("img1").cv.pipe(pipe1)
        expr2 = pl.col("img2").cv.pipe(pipe2)

        result = expr1.divide(expr2)

        assert isinstance(result, LazyPipelineExpr)

    def test_chained_composition(self) -> None:
        """Multiple operations can be chained."""
        pipe1 = Pipeline().source("image_bytes")
        pipe2 = Pipeline().source("image_bytes")
        pipe3 = Pipeline().source("image_bytes")

        expr1 = pl.col("img1").cv.pipe(pipe1)
        expr2 = pl.col("img2").cv.pipe(pipe2)
        expr3 = pl.col("img3").cv.pipe(pipe3)

        # Chain: (expr1 + expr2) * expr3
        result = expr1.add(expr2).multiply(expr3)

        assert isinstance(result, LazyPipelineExpr)
        # Depends on the expr1+expr2 intermediate and on expr3
        assert len(result._dependencies()) == 2
        assert result._dependencies()[1] is expr3

    def test_apply_contour_mask(self) -> None:
        """apply_contour_mask creates rasterize node automatically."""
        img_pipe = Pipeline().source("image_bytes")
        # Contour source now requires dimensions for rasterization
        contour_pipe = Pipeline().source("contour").rasterize(width=100, height=100)

        img = pl.col("image").cv.pipe(img_pipe)
        contour = pl.col("contour").cv.pipe(contour_pipe)

        result = img.apply_contour_mask(contour)

        assert isinstance(result, LazyPipelineExpr)


class TestDependencyGraph:
    """Tests for dependency graph collection."""

    def test_collect_single_node(self) -> None:
        """Single node should return just itself."""
        pipe = Pipeline().source("image_bytes")
        expr = pl.col("image").cv.pipe(pipe)

        graph = expr._collect_dependency_graph()

        assert len(graph) == 1
        assert graph[0] is expr

    def test_collect_two_nodes(self) -> None:
        """Two composed nodes should return both in order."""
        pipe1 = Pipeline().source("image_bytes")
        pipe2 = Pipeline().source("image_bytes")

        expr1 = pl.col("img1").cv.pipe(pipe1)
        expr2 = pl.col("img2").cv.pipe(pipe2)
        result = expr1.add(expr2)

        graph = result._collect_dependency_graph()

        # Should have expr1, expr2, and result (in some valid topological order)
        assert len(graph) == 3
        # Result should be last (it depends on the others)
        assert graph[-1] is result

    def test_collect_deduplicates(self) -> None:
        """Shared dependencies should only appear once."""
        pipe = Pipeline().source("image_bytes")

        a = pl.col("a").cv.pipe(pipe)
        b = a.add(a)  # 'a' used twice, but should appear once

        graph = b._collect_dependency_graph()

        # Should have: a, b
        assert len(graph) == 2


class TestPipelineGraphSerialization:
    """Tests for pipeline graph serialization."""

    def test_graph_to_json_single_node(self) -> None:
        """Single node graph can be serialized."""
        from polars_cv._graph import PipelineGraph

        pipe = Pipeline().source("image_bytes")

        graph = PipelineGraph()
        graph.add_node("node1", pipe, pl.col("image"))
        graph.set_output("node1", "tensor")

        json_str = graph._to_json()

        import json

        parsed = json.loads(json_str)

        # The wire names nodes by position, not by their build-time ids.
        assert list(parsed["nodes"]) == ["n0"]
        # Unified format uses "outputs" with "_output" key for single output
        assert "outputs" in parsed
        assert "_output" in parsed["outputs"]
        assert parsed["outputs"]["_output"]["node"] == "n0"
        assert parsed["outputs"]["_output"]["sink"]["format"] == "tensor"

    def test_graph_topological_order(self) -> None:
        """Graph should compute correct topological order."""
        from polars_cv._graph import PipelineGraph

        pipe = Pipeline().source("image_bytes")

        graph = PipelineGraph()
        graph.add_node("c", Pipeline().blur(1.0), input="b")
        graph.add_node("b", Pipeline().grayscale(), input="a")
        graph.add_node("a", pipe, pl.col("a"))
        graph.set_output("c", "tensor")

        # Each node after the node it reads.
        assert graph.topological_order() == ["a", "b", "c"]

    def test_graph_roots_decode_their_columns(self) -> None:
        """Each root decodes its own plugin input."""
        from polars_cv._graph import PipelineGraph

        pipe = Pipeline().source("image_bytes")

        graph = PipelineGraph()
        graph.add_node("node1", pipe, pl.col("col_a"))
        graph.add_node("node2", pipe, pl.col("col_b"))
        graph.set_output("node2", "tensor")

        nodes = graph._to_dict()["nodes"]
        assert {k: n["input"]["decode"]["column"] for k, n in nodes.items()} == {
            "n0": 0,
            "n1": 1,
        }

    def test_graph_deduplicates_same_column(self) -> None:
        """Same column used by multiple nodes should be deduplicated."""
        from polars_cv._graph import PipelineGraph

        pipe = Pipeline().source("image_bytes")

        graph = PipelineGraph()
        graph.add_node("node1", pipe, pl.col("same_col"))
        graph.add_node("node2", pipe, pl.col("same_col"))
        graph.set_output("node2", "tensor")

        # Only one unique input column
        assert len(graph._slot_table()) == 1
        # Both nodes decode the same input
        nodes = graph._to_dict()["nodes"]
        assert nodes["n0"]["input"] == nodes["n1"]["input"]


@plugin_required
class TestLazyCompositionExecution:
    """
    Tests that verify binary operations EXECUTE correctly through the plugin.

    These tests will FAIL until binary operations are implemented in the Rust backend.
    This is the expected and correct behavior - tests should fail for unimplemented features.
    """

    def test_apply_mask_execution(
        self,
        create_test_png: Callable[[int, int, tuple[int, int, int]], bytes],
    ) -> None:
        """apply_mask should execute and produce correct output."""
        # Create a color image and a grayscale mask (as 3-channel for simplicity)
        img_bytes = create_test_png(100, 100, (200, 100, 50))
        # Mask: white (255) means keep, black (0) means zero out
        mask_bytes = create_test_png(100, 100, (255, 255, 255))

        lf = pl.LazyFrame(
            {
                "image": [img_bytes],
                "mask": [mask_bytes],
            }
        )

        img_pipe = Pipeline().source("image_bytes")
        mask_pipe = Pipeline().source("image_bytes").grayscale()

        img = pl.col("image").cv.pipe(img_pipe)
        mask = pl.col("mask").cv.pipe(mask_pipe)

        result_expr = img.apply_mask(mask).sink("tensor")

        # This will FAIL until apply_mask is implemented in execute.rs
        result = lf.select(output=result_expr).collect()
        output = numpy_from_struct(result.row(0)[0])

        assert output.shape == (100, 100, 3)
        assert output.dtype == np.uint8

    def test_add_execution(
        self,
        create_test_png: Callable[[int, int, tuple[int, int, int]], bytes],
    ) -> None:
        """add should execute and produce correct output."""
        img1_bytes = create_test_png(100, 100, (100, 100, 100))
        img2_bytes = create_test_png(100, 100, (50, 50, 50))

        lf = pl.LazyFrame(
            {
                "img1": [img1_bytes],
                "img2": [img2_bytes],
            }
        )

        pipe1 = Pipeline().source("image_bytes")
        pipe2 = Pipeline().source("image_bytes")

        expr1 = pl.col("img1").cv.pipe(pipe1)
        expr2 = pl.col("img2").cv.pipe(pipe2)

        result_expr = expr1.add(expr2).sink("tensor")

        # This will FAIL until add is implemented in execute.rs
        result = lf.select(output=result_expr).collect()
        output = numpy_from_struct(result.row(0)[0])

        assert output.shape == (100, 100, 3)
        assert output.dtype == np.uint8
        # Verify addition: 100 + 50 = 150
        np.testing.assert_array_equal(output[0, 0], [150, 150, 150])

    def test_subtract_execution(
        self,
        create_test_png: Callable[[int, int, tuple[int, int, int]], bytes],
    ) -> None:
        """subtract should execute and produce correct output."""
        img1_bytes = create_test_png(100, 100, (150, 150, 150))
        img2_bytes = create_test_png(100, 100, (50, 50, 50))

        lf = pl.LazyFrame(
            {
                "img1": [img1_bytes],
                "img2": [img2_bytes],
            }
        )

        pipe1 = Pipeline().source("image_bytes")
        pipe2 = Pipeline().source("image_bytes")

        expr1 = pl.col("img1").cv.pipe(pipe1)
        expr2 = pl.col("img2").cv.pipe(pipe2)

        result_expr = expr1.subtract(expr2).sink("tensor")

        # This will FAIL until subtract is implemented in execute.rs
        result = lf.select(output=result_expr).collect()
        output = numpy_from_struct(result.row(0)[0])

        assert output.shape == (100, 100, 3)
        assert output.dtype == np.uint8
        # Verify subtraction: 150 - 50 = 100
        np.testing.assert_array_equal(output[0, 0], [100, 100, 100])

    def test_multiply_execution(
        self,
        create_test_png: Callable[[int, int, tuple[int, int, int]], bytes],
    ) -> None:
        """multiply should execute and produce correct output."""
        img1_bytes = create_test_png(100, 100, (100, 100, 100))
        img2_bytes = create_test_png(100, 100, (128, 128, 128))

        lf = pl.LazyFrame(
            {
                "img1": [img1_bytes],
                "img2": [img2_bytes],
            }
        )

        pipe1 = Pipeline().source("image_bytes")
        pipe2 = Pipeline().source("image_bytes")

        expr1 = pl.col("img1").cv.pipe(pipe1)
        expr2 = pl.col("img2").cv.pipe(pipe2)

        result_expr = expr1.multiply(expr2).sink("tensor")

        # This will FAIL until multiply is implemented in execute.rs
        result = lf.select(output=result_expr).collect()
        output = numpy_from_struct(result.row(0)[0])

        assert output.shape == (100, 100, 3)
        assert output.dtype == np.uint8

    def test_divide_execution(
        self,
        create_test_png: Callable[[int, int, tuple[int, int, int]], bytes],
    ) -> None:
        """divide should execute and produce correct output."""
        img1_bytes = create_test_png(100, 100, (200, 200, 200))
        img2_bytes = create_test_png(100, 100, (100, 100, 100))

        lf = pl.LazyFrame(
            {
                "img1": [img1_bytes],
                "img2": [img2_bytes],
            }
        )

        pipe1 = Pipeline().source("image_bytes")
        pipe2 = Pipeline().source("image_bytes")

        expr1 = pl.col("img1").cv.pipe(pipe1)
        expr2 = pl.col("img2").cv.pipe(pipe2)

        result_expr = expr1.divide(expr2).sink("tensor")

        result = lf.select(output=result_expr).collect()
        output = numpy_from_struct(result.row(0)[0])

        # divide is true division: u8 operands promote to f32 (200 / 100 = 2.0).
        assert output.shape == (100, 100, 3)
        assert output.dtype == np.float32
        np.testing.assert_allclose(output, 2.0, atol=1e-5)

    def test_chained_composition_execution(
        self,
        create_test_png: Callable[[int, int, tuple[int, int, int]], bytes],
    ) -> None:
        """Chained operations (add then multiply) should execute correctly."""
        img1_bytes = create_test_png(100, 100, (50, 50, 50))
        img2_bytes = create_test_png(100, 100, (50, 50, 50))
        img3_bytes = create_test_png(100, 100, (128, 128, 128))

        lf = pl.LazyFrame(
            {
                "img1": [img1_bytes],
                "img2": [img2_bytes],
                "img3": [img3_bytes],
            }
        )

        pipe1 = Pipeline().source("image_bytes")
        pipe2 = Pipeline().source("image_bytes")
        pipe3 = Pipeline().source("image_bytes")

        expr1 = pl.col("img1").cv.pipe(pipe1)
        expr2 = pl.col("img2").cv.pipe(pipe2)
        expr3 = pl.col("img3").cv.pipe(pipe3)

        # Chain: (expr1 + expr2) * expr3
        result_expr = expr1.add(expr2).multiply(expr3).sink("tensor")

        # This will FAIL until both add and multiply are implemented
        result = lf.select(output=result_expr).collect()
        output = numpy_from_struct(result.row(0)[0])

        assert output.shape == (100, 100, 3)
        assert output.dtype == np.uint8

    def test_apply_contour_mask_execution(
        self,
        create_test_png: Callable[[int, int, tuple[int, int, int]], bytes],
    ) -> None:
        """Apply a rasterized contour as mask to an image."""
        img_bytes = create_test_png(100, 100, (200, 100, 50))

        # Create a simple square contour using CONTOUR_SCHEMA format
        contour_data = {
            "exterior": [
                {"x": 25.0, "y": 25.0},
                {"x": 25.0, "y": 75.0},
                {"x": 75.0, "y": 75.0},
                {"x": 75.0, "y": 25.0},
            ],
            "holes": [],
            "is_closed": True,
        }

        lf = pl.LazyFrame(
            {
                "image": [img_bytes],
                "contour": [contour_data],
            }
        )

        img_pipe = Pipeline().source("image_bytes")
        # Contour source with explicit dimensions rasterizes the contour to a mask
        contour_pipe = Pipeline().source("contour").rasterize(width=100, height=100)

        img = pl.col("image").cv.pipe(img_pipe)
        # The contour source already produces a rasterized mask
        mask = pl.col("contour").cv.pipe(contour_pipe)

        # Use apply_mask directly (contour source already rasterizes)
        result_expr = img.apply_mask(mask).sink("tensor")

        result = lf.select(output=result_expr).collect()
        output = numpy_from_struct(result.row(0)[0])

        assert output.shape == (100, 100, 3)
        # Pixels outside contour should be zeroed
        assert np.all(output[0, 0] == 0)
        # Pixels inside contour should have original values
        assert np.any(output[50, 50] > 0)

    def test_contour_source_with_shape_inference(
        self,
        create_test_png: Callable[[int, int, tuple[int, int, int]], bytes],
    ) -> None:
        """Contour source with shape= infers dimensions from another LazyPipelineExpr."""
        img_bytes = create_test_png(120, 80, (200, 100, 50))

        # Create a contour that spans most of the image
        contour_data = {
            "exterior": [
                {"x": 10.0, "y": 10.0},
                {"x": 10.0, "y": 70.0},
                {"x": 110.0, "y": 70.0},
                {"x": 110.0, "y": 10.0},
            ],
            "holes": [],
            "is_closed": True,
        }

        lf = pl.LazyFrame(
            {
                "image": [img_bytes],
                "contour": [contour_data],
            }
        )

        # Define the image pipeline first
        img_pipe = Pipeline().source("image_bytes")
        img = pl.col("image").cv.pipe(img_pipe)

        # Contour source with shape= infers dimensions from the image
        contour_pipe = Pipeline().source("contour").rasterize(shape=img)
        mask = pl.col("contour").cv.pipe(contour_pipe)

        # Apply the mask
        result_expr = img.apply_mask(mask).sink("tensor")

        result = lf.select(output=result_expr).collect()
        output = numpy_from_struct(result.row(0)[0])

        # Image is 120x80 (WxH), so output should be (80, 120, 3) in HWC
        assert output.shape == (80, 120, 3)
        # Pixels outside contour should be zeroed
        assert np.all(output[0, 0] == 0)
        # Pixels inside contour (center) should have original values
        assert np.any(output[40, 60] > 0)

    def test_contour_source_shape_reference_only(
        self,
        create_test_png: Callable[[int, int, tuple[int, int, int]], bytes],
    ) -> None:
        """A shape node referenced ONLY by ``shape=`` must still be collected.

        Every other test consumes the shape node as an operand too (masking
        with it), which puts it in the dependency graph by that route. When
        ``shape=`` is its only reference, the graph must still contain it —
        the reference is what makes it a dependency.
        """
        img_bytes = create_test_png(120, 80, (200, 100, 50))
        contour_data = {
            "exterior": [
                {"x": 10.0, "y": 10.0},
                {"x": 10.0, "y": 70.0},
                {"x": 110.0, "y": 70.0},
                {"x": 110.0, "y": 10.0},
            ],
            "holes": [],
            "is_closed": True,
        }
        lf = pl.LazyFrame({"image": [img_bytes], "contour": [contour_data]})

        img = pl.col("image").cv.pipe(Pipeline().source("image_bytes"))
        mask = pl.col("contour").cv.pipe(
            Pipeline().source("contour").rasterize(shape=img)
        )

        graph = mask.graph("tensor")
        assert img._node_id in graph._nodes, (
            "the shape reference must be part of the graph"
        )
        # ...and the wire names it by the id its node goes by there.
        nodes = graph._to_dict()["nodes"]
        (raster,) = [n for n in nodes.values() if n["ops"]]
        assert raster["ops"][0]["size"] in nodes

        output = numpy_from_struct(
            lf.select(out=mask.sink("tensor")).collect().row(0)[0]
        )
        # Dimensions come from the referenced image: 120x80 (WxH) -> (80, 120).
        assert output.shape[:2] == (80, 120)

    def test_apply_contour_mask_convenience(
        self,
        create_test_png: Callable[[int, int, tuple[int, int, int]], bytes],
    ) -> None:
        """apply_contour_mask convenience method auto-infers dimensions."""
        img_bytes = create_test_png(100, 100, (200, 100, 50))

        # Create a simple square contour
        contour_data = {
            "exterior": [
                {"x": 25.0, "y": 25.0},
                {"x": 25.0, "y": 75.0},
                {"x": 75.0, "y": 75.0},
                {"x": 75.0, "y": 25.0},
            ],
            "holes": [],
            "is_closed": True,
        }

        lf = pl.LazyFrame(
            {
                "image": [img_bytes],
                "contour": [contour_data],
            }
        )

        img_pipe = Pipeline().source("image_bytes")
        # For apply_contour_mask, we don't need dimensions - they're inferred
        contour_pipe = (
            Pipeline().source("contour").rasterize(width=1, height=1)
        )  # Dummy dims

        img = pl.col("image").cv.pipe(img_pipe)
        contour = pl.col("contour").cv.pipe(contour_pipe)

        # apply_contour_mask should auto-infer dimensions from the image
        result_expr = img.apply_contour_mask(contour).sink("tensor")

        result = lf.select(output=result_expr).collect()
        output = numpy_from_struct(result.row(0)[0])

        assert output.shape == (100, 100, 3)
        # Pixels outside contour should be zeroed
        assert np.all(output[0, 0] == 0)
        # Pixels inside contour should have original values
        assert np.any(output[50, 50] > 0)

    @pytest.mark.parametrize("fill", [None, 0])
    def test_apply_contour_mask_keeps_the_contours_paint(
        self,
        create_test_png: Callable[[int, int, tuple[int, int, int]], bytes],
        fill: int | None,
    ) -> None:
        """The contour pipeline's own paint is kept; only its canvas changes.

        An inverted paint (``fill_value=0, background=255``) masks the
        exterior. A bare ``source("contour")`` needs no dummy canvas and takes
        ``rasterize()``'s defaults.
        """
        img_bytes = create_test_png(100, 100, (200, 100, 50))
        square = [(25.0, 25.0), (25.0, 75.0), (75.0, 75.0), (75.0, 25.0)]
        lf = pl.LazyFrame(
            {
                "image": [img_bytes],
                "contour": [
                    {
                        "exterior": [{"x": x, "y": y} for x, y in square],
                        "holes": [],
                        "is_closed": True,
                    }
                ],
            }
        )
        contour_pipe = (
            Pipeline().source("contour")
            if fill is None
            else Pipeline()
            .source("contour")
            .rasterize(width=1, height=1, fill_value=fill, background=255)
        )
        img = pl.col("image").cv.pipe(Pipeline().source("image_bytes"))
        contour = pl.col("contour").cv.pipe(contour_pipe)
        output = numpy_from_struct(
            lf.select(o=img.apply_contour_mask(contour).sink("tensor"))
            .collect()
            .row(0)[0]
        )
        inside, outside = output[50, 50], output[0, 0]
        if fill is None:
            assert np.all(outside == 0) and np.all(inside == (200, 100, 50))
        else:
            assert np.all(inside == 0) and np.all(outside == (200, 100, 50))

    @pytest.mark.parametrize("form", ["contours", "rasterized", "continued"])
    def test_apply_contour_mask_keeps_the_contours_ops(
        self,
        create_test_png: Callable[[int, int, tuple[int, int, int]], bytes],
        form: str,
    ) -> None:
        """Every op of the contour pipeline runs; only the canvas is replaced.

        The mask used to be rebuilt from the pipeline's first op alone, so a
        ``translate`` before (or instead of) ``rasterize`` was silently dropped,
        and a contour node continued from another node lost its input.
        """
        img_bytes = create_test_png(20, 20, (200, 100, 50))
        square = [(2.0, 2.0), (6.0, 2.0), (6.0, 6.0), (2.0, 6.0)]
        lf = pl.LazyFrame(
            {
                "image": [img_bytes],
                "contour": [
                    {"exterior": [{"x": x, "y": y} for x, y in square], "holes": []}
                ],
            }
        )
        translated = Pipeline().source("contour").translate(dx=10.0, dy=10.0)
        contour = {
            "contours": pl.col("contour").cv.pipe(translated),
            "rasterized": pl.col("contour").cv.pipe(
                translated.rasterize(width=1, height=1)
            ),
            "continued": pl.col("contour")
            .cv.pipe(Pipeline().source("contour"))
            .translate(dx=10.0, dy=10.0),
        }[form]
        img = pl.col("image").cv.pipe(Pipeline().source("image_bytes"))
        output = numpy_from_struct(
            lf.select(o=img.apply_contour_mask(contour).sink("tensor"))
            .collect()
            .row(0)[0]
        )
        kept = np.argwhere(output[..., 0])
        assert kept.min(axis=0).tolist() == [12, 12]
        assert kept.max(axis=0).tolist() == [15, 15]

    def test_apply_contour_mask_refuses_a_mask_it_cannot_recanvas(self) -> None:
        """A contour pipeline that does not end in contours or ``rasterize``
        has no canvas to replace: refused, not partly rebuilt."""
        img = pl.col("image").cv.pipe(Pipeline().source("image_bytes"))
        blurred = pl.col("contour").cv.pipe(
            Pipeline().source("contour").rasterize(width=4, height=4).blur(1.0)
        )
        with pytest.raises(ValueError, match="apply_contour_mask"):
            img.apply_contour_mask(blurred)


@plugin_required
class TestGeneratedLazyWrappers:
    """Smoke tests for the lazy wrappers covering each newly added family.

    The full wrapper set is guarded structurally by
    test_lazy_pipeline_method_parity; these verify a representative chain
    from each family actually executes through .pipe() continuations.
    """

    def _df(self, w: int = 16, h: int = 16) -> pl.DataFrame:
        import io

        from PIL import Image

        arr = np.linspace(0, 255, h * w * 3).reshape(h, w, 3).astype(np.uint8)
        buf = io.BytesIO()
        Image.fromarray(arr, "RGB").save(buf, format="PNG")
        return pl.DataFrame({"img": [buf.getvalue()]})

    def _base(self, df: pl.DataFrame) -> LazyPipelineExpr:
        return pl.col("img").cv.pipe(Pipeline().source("image_bytes"))

    def test_resize_family_chain(self) -> None:
        df = self._df()
        expr = self._base(df).grayscale().resize(height=8, width=4).sink("tensor")
        out = df.lazy().with_columns(out=expr).collect()
        assert numpy_from_struct(out["out"][0]).shape == (8, 4, 1)

    def test_pad_chain(self) -> None:
        df = self._df()
        expr = self._base(df).pad(top=2, bottom=2, left=1, right=1).sink("tensor")
        out = df.lazy().with_columns(out=expr).collect()
        assert numpy_from_struct(out["out"][0]).shape == (20, 18, 3)

    def test_rotate_chain(self) -> None:
        df = self._df(w=8, h=16)
        expr = self._base(df).rotate(90).sink("tensor")
        out = df.lazy().with_columns(out=expr).collect()
        assert numpy_from_struct(out["out"][0]).shape == (8, 16, 3)

    def test_reduction_chain(self) -> None:
        df = self._df()
        expr = self._base(df).extract_shape().sink()
        out = df.lazy().with_columns(out=expr).collect()
        assert list(out["out"][0]) == [16.0, 16.0, 3.0]

    def test_contour_measure_chain(self) -> None:
        df = self._df()
        expr = (
            self._base(df).grayscale().threshold(100).extract_contours().area().sink()
        )
        out = df.lazy().with_columns(out=expr).collect()
        assert out["out"].dtype == pl.List(pl.Float64)

    def test_histogram_chain(self) -> None:
        df = self._df()
        expr = self._base(df).grayscale().histogram(bins=8).sink()
        out = df.lazy().with_columns(out=expr).collect()
        # Default output mode is buckets: one struct per bin.
        assert len(out["out"][0]) == 8

    def test_shape_hints_survive_lazy_chaining(self) -> None:
        # Shape knowledge now replays through .pipe() continuations: an array
        # sink needs (H, W, C) at plan time, satisfied here entirely by the
        # lazily-chained resize + grayscale (no explicit shape= argument).
        df = self._df()
        expr = (
            pl.col("img")
            .cv.pipe(Pipeline().source("image_bytes", dtype="u8"))
            .resize(height=6, width=5)
            .grayscale()
            .sink("array")
        )
        out = df.lazy().with_columns(out=expr).collect()
        assert out["out"].dtype == pl.Array(pl.Array(pl.Array(pl.UInt8, 1), 5), 6)

    def test_assert_shape_on_lazy_expr(self) -> None:
        # assert_shape used to be Pipeline-only; through the hint replay it
        # now works mid-chain (here: asserting channels for an array sink).
        df = self._df()
        expr = (
            pl.col("img")
            .cv.pipe(Pipeline().source("image_bytes", dtype="u8"))
            .resize(height=6, width=5)
            .assert_shape(channels=3)
            .sink("array")
        )
        out = df.lazy().with_columns(out=expr).collect()
        assert out["out"].dtype == pl.Array(pl.Array(pl.Array(pl.UInt8, 3), 5), 6)


class TestPipelineGraphRefusals:
    """The low-level ``PipelineGraph`` route refuses what ``.sink()`` never
    produces, rather than emitting a graph the plugin would misread."""

    def _graph(self):
        from polars_cv._graph import PipelineGraph

        graph = PipelineGraph()
        graph.add_node(
            node_id="_node_0",
            pipeline=Pipeline().source("image_bytes").grayscale(),
            column=pl.col("img"),
        )
        return graph

    def test_an_unknown_output_is_refused(self) -> None:
        with pytest.raises(ValueError, match="'nope' not found"):
            self._graph().set_output("nope", "tensor")
        with pytest.raises(ValueError, match="nope"):
            self._graph().set_multi_output({"nope": "tensor"})

    def test_a_graph_with_no_output_is_refused(self) -> None:
        with pytest.raises(ValueError, match="[Nn]o output"):
            self._graph().optimize(OptFlags.all()).to_expr()

    def test_an_unoptimized_graph_is_refused(self) -> None:
        graph = self._graph()
        graph.set_output("_node_0", "tensor")
        with pytest.raises(RuntimeError, match="optimization phase"):
            graph.to_expr()

    def test_a_node_reading_nothing_is_refused_where_it_is_added(self) -> None:
        from polars_cv._graph import PipelineGraph

        graph = PipelineGraph()
        with pytest.raises(ValueError, match="node 'n0' must read a column or another"):
            graph.add_node("n0", Pipeline().source("image_bytes"))
        with pytest.raises(ValueError, match="node 'n1' must read a column or another"):
            graph.add_node("n1", Pipeline(), pl.col("x"), input="n0")


def test_a_lazy_expr_displays_its_guidance(capsys: pytest.CaptureFixture[str]) -> None:
    expr = pl.col("img").cv.pipe(Pipeline().source("image_bytes")).alias("img")
    expr._ipython_display_()
    out = capsys.readouterr().out
    assert "alias='img'" in out and ".sink(format)" in out


@plugin_required
class TestCompositionAppliesTheOperandOnce:
    """``apply_mask``, ``channel_merge`` and ``merge_pipe`` take the left
    operand's *output*: its ops run once, in its own node. They used to clone
    its pipeline into the composed node, so a node fed by another node ran its
    ops a second time on its own output (``add_constant(50)`` added 100)."""

    @pytest.fixture
    def df(self, create_test_png: Callable[..., bytes]) -> pl.DataFrame:
        return pl.DataFrame({"image": [create_test_png(8, 8, (40, 80, 120))]})

    @staticmethod
    def _gray() -> LazyPipelineExpr:
        img = pl.col("image").cv.pipe(Pipeline().source("image_bytes", dtype="u8"))
        return img.pipe(Pipeline().grayscale().channel_select(0, keepdims=False))

    @staticmethod
    def _run(df: pl.DataFrame, expr: LazyPipelineExpr) -> np.ndarray:
        return numpy_from_struct(
            df.lazy().select(o=expr.sink("tensor")).collect().item()
        )

    def test_channel_merge(self, df: pl.DataFrame) -> None:
        gray = self._gray()
        brighter = gray.pipe(Pipeline().add_constant(50))
        same_dtype = gray.pipe(Pipeline().add_constant(0))
        merged = self._run(df, brighter.channel_merge(same_dtype))
        np.testing.assert_array_equal(merged[..., 0], self._run(df, brighter))

    def test_apply_mask(self, df: pl.DataFrame) -> None:
        gray = self._gray()
        brighter = gray.pipe(Pipeline().add_constant(50))
        # 1.0 everywhere: a float buffer takes its mask in [0, 1].
        keep_all = gray.pipe(Pipeline().threshold(0).scale(1 / 255))
        masked = self._run(df, brighter.apply_mask(keep_all))
        np.testing.assert_array_equal(masked, self._run(df, brighter))

    def test_merge_pipe(self, df: pl.DataFrame) -> None:
        gray = self._gray().alias("gray")
        brighter = gray.pipe(Pipeline().add_constant(50)).alias("brighter")
        merged = (
            df.lazy()
            .select(o=brighter.merge_pipe(gray).sink("tensor"))
            .collect()
            .item()
        )
        np.testing.assert_array_equal(
            numpy_from_struct(merged["brighter"]), self._run(df, brighter)
        )
