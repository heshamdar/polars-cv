"""
Integration tests for contour plugin operations.

These tests verify that all contour operations exposed in the Python frontend
are actually implemented and working correctly in the Rust backend.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl
import pytest

from polars_cv.geometry import CONTOUR_SCHEMA, POINT_SCHEMA
from tests._rows import assert_names_row, tall
from tests.conftest import plugin_required

if TYPE_CHECKING:
    from collections.abc import Callable


# Mark all tests in this module as requiring the plugin
@pytest.fixture
def square_contour() -> dict:
    """Create a 100x100 square contour at origin."""
    return {
        "exterior": [
            {"x": 0.0, "y": 0.0},
            {"x": 100.0, "y": 0.0},
            {"x": 100.0, "y": 100.0},
            {"x": 0.0, "y": 100.0},
        ],
        "holes": [],
        "is_closed": True,
    }


@pytest.fixture
def triangle_contour() -> dict:
    """Create a triangle contour."""
    return {
        "exterior": [
            {"x": 50.0, "y": 0.0},
            {"x": 100.0, "y": 100.0},
            {"x": 0.0, "y": 100.0},
        ],
        "holes": [],
        "is_closed": True,
    }


@pytest.fixture
def l_shape_contour() -> dict:
    """Create an L-shaped (non-convex) contour."""
    return {
        "exterior": [
            {"x": 0.0, "y": 0.0},
            {"x": 100.0, "y": 0.0},
            {"x": 100.0, "y": 50.0},
            {"x": 50.0, "y": 50.0},
            {"x": 50.0, "y": 100.0},
            {"x": 0.0, "y": 100.0},
        ],
        "holes": [],
        "is_closed": True,
    }


@pytest.fixture
def contour_with_hole() -> dict:
    """Create a contour with a hole."""
    return {
        "exterior": [
            {"x": 0.0, "y": 0.0},
            {"x": 100.0, "y": 0.0},
            {"x": 100.0, "y": 100.0},
            {"x": 0.0, "y": 100.0},
        ],
        "holes": [
            [
                {"x": 25.0, "y": 25.0},
                {"x": 75.0, "y": 25.0},
                {"x": 75.0, "y": 75.0},
                {"x": 25.0, "y": 75.0},
            ]
        ],
        "is_closed": True,
    }


@pytest.fixture
def square_df(square_contour: dict) -> pl.DataFrame:
    """Create a DataFrame with a square contour."""
    return pl.DataFrame(
        {"contour": [square_contour]}, schema={"contour": CONTOUR_SCHEMA}
    )


@pytest.fixture
def multi_contour_df(
    square_contour: dict, triangle_contour: dict, l_shape_contour: dict
) -> pl.DataFrame:
    """Create a DataFrame with multiple contours."""
    return pl.DataFrame(
        {"contour": [square_contour, triangle_contour, l_shape_contour]},
        schema={"contour": CONTOUR_SCHEMA},
    )


@plugin_required
class TestContourArea:
    """Tests for contour.area() operation."""

    def test_area_square(self, square_df: pl.DataFrame) -> None:
        """Area of 100x100 square should be 10000."""
        result = (
            square_df.lazy()
            .with_columns(area=pl.col("contour").contour.area())
            .collect()
        )
        assert result["area"][0] == pytest.approx(10000.0)

    def test_area_triangle(self, triangle_contour: dict) -> None:
        """Area of right triangle should be 0.5 * base * height."""
        lf = pl.LazyFrame(
            {"contour": [triangle_contour]}, schema={"contour": CONTOUR_SCHEMA}
        )
        result = lf.with_columns(area=pl.col("contour").contour.area()).collect()
        # Triangle with base 100 and height 100 -> area = 5000
        assert result["area"][0] == pytest.approx(5000.0, rel=0.01)

    def test_area_with_hole(self, contour_with_hole: dict) -> None:
        """Area with hole subtracts the hole area from the exterior."""
        lf = pl.LazyFrame(
            {"contour": [contour_with_hole]}, schema={"contour": CONTOUR_SCHEMA}
        )
        result = lf.with_columns(area=pl.col("contour").contour.area()).collect()
        assert result["area"][0] == pytest.approx(7500.0, rel=0.01)


@plugin_required
class TestContourPerimeter:
    """Tests for contour.perimeter() operation."""

    def test_perimeter_square(self, square_df: pl.DataFrame) -> None:
        """Perimeter of 100x100 square should be 400."""
        result = (
            square_df.lazy()
            .with_columns(perimeter=pl.col("contour").contour.perimeter())
            .collect()
        )
        assert result["perimeter"][0] == pytest.approx(400.0)

    def test_perimeter_triangle(self, triangle_contour: dict) -> None:
        """Perimeter of triangle."""
        lf = pl.LazyFrame(
            {"contour": [triangle_contour]}, schema={"contour": CONTOUR_SCHEMA}
        )
        result = lf.with_columns(
            perimeter=pl.col("contour").contour.perimeter()
        ).collect()
        # Triangle with vertices at (50,0), (100,100), (0,100)
        # Sides: ~111.8, 100, ~111.8 -> ~323.6
        assert result["perimeter"][0] > 300.0
        assert result["perimeter"][0] < 350.0


@plugin_required
class TestContourWinding:
    """Tests for contour.winding() operation."""

    def test_winding_returns_string(self, square_df: pl.DataFrame) -> None:
        """Winding should return 'cw' or 'ccw'."""
        result = (
            square_df.lazy()
            .with_columns(winding=pl.col("contour").contour.winding())
            .collect()
        )
        assert result["winding"][0] in ("cw", "ccw")

    def test_winding_consistency(self, multi_contour_df: pl.DataFrame) -> None:
        """All contours should have a valid winding direction."""
        result = (
            multi_contour_df.lazy()
            .with_columns(winding=pl.col("contour").contour.winding())
            .collect()
        )
        for winding in result["winding"]:
            assert winding in ("cw", "ccw")


@plugin_required
class TestContourIsConvex:
    """Tests for contour.is_convex() operation."""

    def test_square_is_convex(self, square_df: pl.DataFrame) -> None:
        """Square should be convex."""
        result = (
            square_df.lazy()
            .with_columns(is_convex=pl.col("contour").contour.is_convex())
            .collect()
        )
        assert result["is_convex"][0] is True

    def test_triangle_is_convex(self, triangle_contour: dict) -> None:
        """Triangle should be convex."""
        lf = pl.LazyFrame(
            {"contour": [triangle_contour]}, schema={"contour": CONTOUR_SCHEMA}
        )
        result = lf.with_columns(
            is_convex=pl.col("contour").contour.is_convex()
        ).collect()
        assert result["is_convex"][0] is True

    def test_l_shape_not_convex(self, l_shape_contour: dict) -> None:
        """L-shape should not be convex."""
        lf = pl.LazyFrame(
            {"contour": [l_shape_contour]}, schema={"contour": CONTOUR_SCHEMA}
        )
        result = lf.with_columns(
            is_convex=pl.col("contour").contour.is_convex()
        ).collect()
        assert result["is_convex"][0] is False


@plugin_required
class TestContourCentroid:
    """Tests for contour.centroid() operation."""

    def test_centroid_square(self, square_df: pl.DataFrame) -> None:
        """Centroid of 100x100 square at origin should be (50, 50)."""
        result = (
            square_df.lazy()
            .with_columns(centroid=pl.col("contour").contour.centroid())
            .collect()
        )
        centroid = result["centroid"][0]
        assert centroid["x"] == pytest.approx(50.0)
        assert centroid["y"] == pytest.approx(50.0)

    def test_centroid_returns_struct(self, square_df: pl.DataFrame) -> None:
        """Centroid should return a struct with x and y fields."""
        result = (
            square_df.lazy()
            .with_columns(centroid=pl.col("contour").contour.centroid())
            .collect()
        )
        assert result["centroid"].dtype == pl.Struct(
            [pl.Field("x", pl.Float64), pl.Field("y", pl.Float64)]
        )


@plugin_required
class TestContourBoundingBox:
    """Tests for contour.bounding_box() operation."""

    def test_bbox_square(self, square_df: pl.DataFrame) -> None:
        """Bounding box of 100x100 square at origin."""
        result = (
            square_df.lazy()
            .with_columns(bbox=pl.col("contour").contour.bounding_box())
            .collect()
        )
        bbox = result["bbox"][0]
        assert bbox["x"] == pytest.approx(0.0)
        assert bbox["y"] == pytest.approx(0.0)
        assert bbox["width"] == pytest.approx(100.0)
        assert bbox["height"] == pytest.approx(100.0)

    def test_bbox_returns_struct(self, square_df: pl.DataFrame) -> None:
        """Bounding box should return a struct with x, y, width, height."""
        result = (
            square_df.lazy()
            .with_columns(bbox=pl.col("contour").contour.bounding_box())
            .collect()
        )
        expected_dtype = pl.Struct(
            [
                pl.Field("x", pl.Float64),
                pl.Field("y", pl.Float64),
                pl.Field("width", pl.Float64),
                pl.Field("height", pl.Float64),
            ]
        )
        assert result["bbox"].dtype == expected_dtype


@plugin_required
class TestContourConvexHull:
    """Tests for contour.convex_hull() operation."""

    def test_convex_hull_returns_contour(self, square_df: pl.DataFrame) -> None:
        """Convex hull should return a contour."""
        result = (
            square_df.lazy()
            .with_columns(hull=pl.col("contour").contour.convex_hull())
            .collect()
        )
        # Should return same type as input
        assert result["hull"].dtype == result["contour"].dtype

    def test_convex_hull_l_shape(self, l_shape_contour: dict) -> None:
        """Convex hull of L-shape should be a valid contour."""
        lf = pl.LazyFrame(
            {"contour": [l_shape_contour]}, schema={"contour": CONTOUR_SCHEMA}
        )
        result = lf.with_columns(hull=pl.col("contour").contour.convex_hull()).collect()
        # Just verify it executes without error
        assert result["hull"].is_not_null().all()


@plugin_required
class TestContourFlip:
    """Tests for contour.flip() operation."""

    def test_flip_returns_contour(self, square_df: pl.DataFrame) -> None:
        """Flip should return a contour."""
        result = (
            square_df.lazy()
            .with_columns(flipped=pl.col("contour").contour.flip())
            .collect()
        )
        assert result["flipped"].dtype == result["contour"].dtype


@plugin_required
class TestContourTranslate:
    """Tests for contour.translate() operation."""

    def test_translate_returns_contour(self, square_df: pl.DataFrame) -> None:
        """Translate should return a contour."""
        result = (
            square_df.lazy()
            .with_columns(
                translated=pl.col("contour").contour.translate(dx=10.0, dy=20.0)
            )
            .collect()
        )
        assert result["translated"].dtype == result["contour"].dtype

    def test_translate_moves_points(self, square_df: pl.DataFrame) -> None:
        """Translate should actually move the contour points."""
        result = (
            square_df.lazy()
            .with_columns(
                translated=pl.col("contour").contour.translate(dx=10.0, dy=20.0)
            )
            .collect()
        )
        translated = result["translated"][0]
        exterior = translated["exterior"]

        # Original first point was (0, 0), should now be (10, 20)
        assert exterior[0]["x"] == pytest.approx(10.0)
        assert exterior[0]["y"] == pytest.approx(20.0)

        # Original second point was (100, 0), should now be (110, 20)
        assert exterior[1]["x"] == pytest.approx(110.0)
        assert exterior[1]["y"] == pytest.approx(20.0)

    def test_translate_zero_is_identity(self, square_df: pl.DataFrame) -> None:
        """Translate by (0, 0) should not change points."""
        result = (
            square_df.lazy()
            .with_columns(
                translated=pl.col("contour").contour.translate(dx=0.0, dy=0.0)
            )
            .collect()
        )
        translated = result["translated"][0]
        exterior = translated["exterior"]

        assert exterior[0]["x"] == pytest.approx(0.0)
        assert exterior[0]["y"] == pytest.approx(0.0)


@plugin_required
class TestContourScale:
    """Tests for contour.scale() operation."""

    def test_scale_returns_contour(self, square_df: pl.DataFrame) -> None:
        """Scale should return a contour."""
        result = (
            square_df.lazy()
            .with_columns(scaled=pl.col("contour").contour.scale(sx=0.5, sy=0.5))
            .collect()
        )
        assert result["scaled"].dtype == result["contour"].dtype

    def test_scale_halves_dimensions(self, square_df: pl.DataFrame) -> None:
        """Scaling by 0.5 should halve the bounding box dimensions."""
        # Original: 100x100 square, centroid at (50, 50)
        # After 0.5 scale: points should be halfway between centroid and original
        result = (
            square_df.lazy()
            .with_columns(
                scaled=pl.col("contour").contour.scale(
                    sx=0.5, sy=0.5, origin="centroid"
                )
            )
            .collect()
        )
        scaled = result["scaled"][0]
        exterior = scaled["exterior"]

        # After scaling around centroid (50,50):
        # (0,0) -> (25,25), (100,0) -> (75,25), etc.
        # All points should be 0.5 * distance from centroid
        for point in exterior:
            # Distance from center (50, 50) should be halved
            x, y = point["x"], point["y"]
            # All points should be within the scaled bounds
            assert 25.0 <= x <= 75.0
            assert 25.0 <= y <= 75.0

    def test_scale_one_is_identity(self, square_df: pl.DataFrame) -> None:
        """Scaling by (1, 1) should not change points."""
        result = (
            square_df.lazy()
            .with_columns(
                scaled=pl.col("contour").contour.scale(
                    sx=1.0, sy=1.0, origin="centroid"
                )
            )
            .collect()
        )
        scaled = result["scaled"][0]
        exterior = scaled["exterior"]

        assert exterior[0]["x"] == pytest.approx(0.0)
        assert exterior[0]["y"] == pytest.approx(0.0)

    def test_origin_scaling(self, square_df: pl.DataFrame) -> None:
        """Scaling with different origins should change the points."""
        result = (
            square_df.lazy()
            .with_columns(
                scaled=pl.col("contour").contour.scale(sx=0.1, sy=0.1, origin="origin")
            )
            .collect()
        )
        scaled = result["scaled"][0]
        exterior = scaled["exterior"]
        print(result)
        assert exterior[0]["x"] == pytest.approx(0)
        assert exterior[0]["y"] == pytest.approx(0)
        assert exterior[1]["x"] == pytest.approx(10)
        assert exterior[1]["y"] == pytest.approx(0)


@plugin_required
class TestContourSimplify:
    """Tests for contour.simplify() operation."""

    def test_simplify_returns_contour(self, square_df: pl.DataFrame) -> None:
        """Simplify should return a contour."""
        result = (
            square_df.lazy()
            .with_columns(simplified=pl.col("contour").contour.simplify(tolerance=1.0))
            .collect()
        )
        assert result["simplified"].dtype == result["contour"].dtype

    def test_simplify_preserves_corners(self, square_df: pl.DataFrame) -> None:
        """Simplify with low tolerance should preserve corner points."""
        result = (
            square_df.lazy()
            .with_columns(simplified=pl.col("contour").contour.simplify(tolerance=0.1))
            .collect()
        )
        simplified = result["simplified"][0]
        exterior = simplified["exterior"]

        # A square should still have 4 points after low-tolerance simplification
        assert len(exterior) >= 3  # At least 3 points for a valid polygon


@plugin_required
class TestContourNormalize:
    """Tests for contour.normalize() operation."""

    def test_normalize_returns_contour(self, square_df: pl.DataFrame) -> None:
        """Normalize should return a contour."""
        result = (
            square_df.lazy()
            .with_columns(
                normalized=pl.col("contour").contour.normalize(width=100, height=100)
            )
            .collect()
        )
        assert result["normalized"].dtype == result["contour"].dtype

    def test_normalize_scales_to_unit_range(self, square_df: pl.DataFrame) -> None:
        """Normalize should scale coordinates to [0, 1] range."""
        result = (
            square_df.lazy()
            .with_columns(
                normalized=pl.col("contour").contour.normalize(width=100, height=100)
            )
            .collect()
        )
        normalized = result["normalized"][0]
        exterior = normalized["exterior"]

        # All coordinates should be in [0, 1] range
        for point in exterior:
            assert 0.0 <= point["x"] <= 1.0
            assert 0.0 <= point["y"] <= 1.0

        # Corner at (0, 0) should still be (0, 0)
        assert exterior[0]["x"] == pytest.approx(0.0)
        assert exterior[0]["y"] == pytest.approx(0.0)

        # Corner at (100, 100) should become (1, 1)
        has_max_corner = any(
            point["x"] == pytest.approx(1.0) and point["y"] == pytest.approx(1.0)
            for point in exterior
        )
        assert has_max_corner


@plugin_required
class TestContourToAbsolute:
    """Tests for contour.to_absolute() operation."""

    def test_to_absolute_returns_contour(self, square_df: pl.DataFrame) -> None:
        """to_absolute should return a contour."""
        result = (
            square_df.lazy()
            .with_columns(
                absolute=pl.col("contour").contour.to_absolute(width=100, height=100)
            )
            .collect()
        )
        assert result["absolute"].dtype == result["contour"].dtype


@plugin_required
class TestContourEnsureWinding:
    """Tests for contour.ensure_winding() operation."""

    def test_ensure_winding_ccw_returns_contour(self, square_df: pl.DataFrame) -> None:
        """ensure_winding should return a contour."""
        result = (
            square_df.lazy()
            .with_columns(ensured=pl.col("contour").contour.ensure_winding("ccw"))
            .collect()
        )
        assert result["ensured"].dtype == result["contour"].dtype

    def test_ensure_winding_cw_returns_contour(self, square_df: pl.DataFrame) -> None:
        """ensure_winding with 'cw' should return a contour."""
        result = (
            square_df.lazy()
            .with_columns(ensured=pl.col("contour").contour.ensure_winding("cw"))
            .collect()
        )
        assert result["ensured"].dtype == result["contour"].dtype


@plugin_required
class TestContourContainsPoint:
    """Tests for contour.contains_point() operation."""

    def test_point_inside(self, square_contour: dict) -> None:
        """Point at (50, 50) should be inside 100x100 square."""
        lf = pl.LazyFrame(
            {
                "contour": [square_contour],
                "point": [{"x": 50.0, "y": 50.0}],
            },
            schema={"contour": CONTOUR_SCHEMA, "point": POINT_SCHEMA},
        )
        result = lf.with_columns(
            contains=pl.col("contour").contour.contains_point(pl.col("point"))
        ).collect()
        assert result["contains"][0] is True

    def test_point_outside(self, square_contour: dict) -> None:
        """Point at (150, 50) should be outside 100x100 square."""
        lf = pl.LazyFrame(
            {
                "contour": [square_contour],
                "point": [{"x": 150.0, "y": 50.0}],
            },
            schema={"contour": CONTOUR_SCHEMA, "point": POINT_SCHEMA},
        )
        result = lf.with_columns(
            contains=pl.col("contour").contour.contains_point(pl.col("point"))
        ).collect()
        assert result["contains"][0] is False

    def test_multiple_points(self, square_contour: dict) -> None:
        """Test multiple points at once."""
        lf = tall(
            pl.LazyFrame(
                {
                    "contour": [square_contour, square_contour, square_contour],
                    "point": [
                        {"x": 50.0, "y": 50.0},  # Inside
                        {"x": 150.0, "y": 50.0},  # Outside
                        {"x": 0.0, "y": 0.0},  # On boundary (corner)
                    ],
                },
                schema={"contour": CONTOUR_SCHEMA, "point": POINT_SCHEMA},
            )
        )
        result = lf.with_columns(
            contains=pl.col("contour").contour.contains_point(pl.col("point"))
        ).collect()
        assert result["contains"][0] is True  # Inside
        assert result["contains"][1] is False  # Outside
        # On boundary - could be either depending on implementation


@plugin_required
class TestContourIoU:
    """Tests for contour.iou() operation."""

    def test_iou_identical(self, square_contour: dict) -> None:
        """IoU of identical contours should be 1.0."""
        lf = pl.LazyFrame(
            {"a": [square_contour], "b": [square_contour]},
            schema={"a": CONTOUR_SCHEMA, "b": CONTOUR_SCHEMA},
        )
        result = lf.with_columns(iou=pl.col("a").contour.iou(pl.col("b"))).collect()
        assert result["iou"][0] == pytest.approx(1.0)


@plugin_required
class TestContourDice:
    """Tests for contour.dice() operation."""

    def test_dice_identical(self, square_contour: dict) -> None:
        """Dice of identical contours should be 1.0."""
        lf = pl.LazyFrame(
            {"a": [square_contour], "b": [square_contour]},
            schema={"a": CONTOUR_SCHEMA, "b": CONTOUR_SCHEMA},
        )
        result = lf.with_columns(dice=pl.col("a").contour.dice(pl.col("b"))).collect()
        assert result["dice"][0] == pytest.approx(1.0)


@plugin_required
class TestContourHausdorff:
    """Tests for contour.hausdorff_distance() operation."""

    def test_hausdorff_identical(self, square_contour: dict) -> None:
        """Hausdorff distance of identical contours should be 0."""
        lf = pl.LazyFrame(
            {"a": [square_contour], "b": [square_contour]},
            schema={"a": CONTOUR_SCHEMA, "b": CONTOUR_SCHEMA},
        )
        result = lf.with_columns(
            hausdorff=pl.col("a").contour.hausdorff_distance(pl.col("b"))
        ).collect()
        assert result["hausdorff"][0] == pytest.approx(0.0)


@plugin_required
class TestContourNullHandling:
    """Tests for null handling in contour operations."""

    def test_area_with_null(self, square_contour: dict) -> None:
        """Area should return null for null input."""
        lf = pl.LazyFrame(
            {"contour": [square_contour, None]}, schema={"contour": CONTOUR_SCHEMA}
        )
        result = lf.with_columns(area=pl.col("contour").contour.area()).collect()
        assert result["area"][0] == pytest.approx(10000.0)
        assert result["area"][1] is None

    def test_centroid_with_null(self, square_contour: dict) -> None:
        """Centroid returns a null *row* for null input, like every accessor.

        This changed deliberately. `centroid` built its output as two parallel
        f64 columns wrapped in a struct, so a null contour produced a non-null
        struct whose fields were null — while `test_area_with_null` directly
        above asserts a null row for the same input. The two accessors
        disagreed about what a null contour means.

        Routing every accessor through `map_contours` settles it one way: null
        in, null out. It is also the only answer that survives the set arity,
        where a null row must be a null list rather than a list of null structs.
        """
        lf = pl.LazyFrame(
            {"contour": [square_contour, None]}, schema={"contour": CONTOUR_SCHEMA}
        )
        result = lf.with_columns(
            centroid=pl.col("contour").contour.centroid()
        ).collect()
        # Non-null contour should have valid centroid
        assert result["centroid"][0]["x"] is not None
        assert result["centroid"][0]["y"] is not None
        assert result["centroid"][1] is None


@plugin_required
class TestContourMultipleOperations:
    """Tests for applying multiple operations at once."""

    def test_multiple_ops_together(self, multi_contour_df: pl.DataFrame) -> None:
        """Multiple contour operations should work together."""
        result = (
            multi_contour_df.lazy()
            .with_columns(
                area=pl.col("contour").contour.area(),
                perimeter=pl.col("contour").contour.perimeter(),
                centroid=pl.col("contour").contour.centroid(),
                bbox=pl.col("contour").contour.bounding_box(),
                is_convex=pl.col("contour").contour.is_convex(),
                winding=pl.col("contour").contour.winding(),
            )
            .collect()
        )

        # Verify all columns exist
        assert "area" in result.columns
        assert "perimeter" in result.columns
        assert "centroid" in result.columns
        assert "bbox" in result.columns
        assert "is_convex" in result.columns
        assert "winding" in result.columns

        # Verify all rows have values
        assert len(result) == 3
        assert result["area"].null_count() == 0
        assert result["perimeter"].null_count() == 0


# ---------------------------------------------------------------------------
# `scale` means the same thing on both surfaces when asked explicitly
# ---------------------------------------------------------------------------


@plugin_required
@pytest.mark.parametrize("origin", ["origin", "centroid", "bbox_center"])
def test_graph_and_namespace_scale_agree_for_an_explicit_origin(origin: str) -> None:
    """`Pipeline.scale_contour(origin=)` must match `.contour.scale(origin=)`.

    The graph path used to hardcode `ScaleOrigin::Centroid` with no parameter
    at all, so the two same-named surfaces could not even be compared: the
    namespace defaulted to `"origin"` and the pipeline was permanently
    centroid-relative. Now that both take the parameter, every variant must
    mean the same thing on both.
    """
    from polars_cv import Pipeline
    from polars_cv.geometry import CONTOUR_SCHEMA

    square = {
        "exterior": [
            {"x": 2.0, "y": 2.0},
            {"x": 4.0, "y": 2.0},
            {"x": 4.0, "y": 4.0},
            {"x": 2.0, "y": 4.0},
        ],
        "holes": [],
    }
    lf = pl.LazyFrame({"c": [square]}, schema={"c": CONTOUR_SCHEMA})

    namespace = (
        lf.select(r=pl.col("c").contour.scale(2.0, 2.0, origin=origin))
        .collect()["r"]
        .to_list()[0]
    )
    namespace_pts = sorted((p["x"], p["y"]) for p in namespace["exterior"])

    pipe = (
        Pipeline()
        .source("contour")
        .rasterize(width=16, height=16)
        .extract_contours()
        .scale_contour(sx=2.0, sy=2.0, origin=origin)
    )
    graph = lf.select(r=pl.col("c").cv.pipe(pipe).sink()).collect()["r"].to_list()[0]
    graph_pts = sorted((p["x"], p["y"]) for p in graph[0]["exterior"])

    # The graph path rasterizes and re-extracts, so vertices land on pixel
    # boundaries rather than exactly on the analytic corners; compare the
    # bounding extent, which the origin choice moves by whole units.
    assert (
        min(p[0] for p in graph_pts),
        min(p[1] for p in graph_pts),
    ) == pytest.approx(
        (min(p[0] for p in namespace_pts), min(p[1] for p in namespace_pts)), abs=1.5
    ), f"origin={origin!r}: graph {graph_pts} vs namespace {namespace_pts}"


@plugin_required
class TestNonFiniteCoordinates:
    """A NaN or infinite coordinate has no position: every geometry function
    refuses it, naming the row, as it does a null one. A NaN vertex panicked
    ``convex_hull``/``iou``/``dice``/``simplify``, gave ``hausdorff_distance``
    ``f64::MAX`` and finite but wrong bboxes, windings and convexity."""

    BAD = {
        "exterior": [
            {"x": 0.0, "y": 0.0},
            {"x": float("nan"), "y": 0.0},
            {"x": 4.0, "y": 4.0},
        ],
        "holes": [],
        "is_closed": True,
    }

    @pytest.mark.parametrize(
        "make",
        [
            lambda c, o, p: c.area(),
            lambda c, o, p: c.perimeter(),
            lambda c, o, p: c.centroid(),
            lambda c, o, p: c.bounding_box(),
            lambda c, o, p: c.winding(),
            lambda c, o, p: c.is_convex(),
            lambda c, o, p: c.convex_hull(),
            lambda c, o, p: c.simplify(0.5),
            lambda c, o, p: c.iou(o),
            lambda c, o, p: c.dice(o),
            lambda c, o, p: c.hausdorff_distance(o),
            lambda c, o, p: c.contains_point(p),
        ],
    )
    @pytest.mark.parametrize("bad", [float("nan"), float("inf")])
    def test_every_contour_function_refuses_it(
        self, make: Callable, bad: float, square_contour: dict
    ) -> None:
        contour = {**self.BAD, "exterior": [dict(v) for v in self.BAD["exterior"]]}
        contour["exterior"][1]["x"] = bad
        df = pl.DataFrame(
            {"c": [square_contour, contour], "o": [square_contour] * 2},
            schema={"c": CONTOUR_SCHEMA, "o": CONTOUR_SCHEMA},
        ).with_columns(p=pl.struct(x=pl.lit(1.0), y=pl.lit(1.0)))
        expr = make(pl.col("c").contour, pl.col("o"), pl.col("p"))
        # Refused on every engine, naming the row within its batch.
        with pytest.raises(pl.exceptions.ComputeError, match=r"non-finite x") as err:
            df.lazy().select(expr).collect()
        assert_names_row(str(err.value), 1, 2)

    def test_a_point_with_a_nan_coordinate_is_refused(
        self, square_contour: dict
    ) -> None:
        lf = pl.LazyFrame(
            {"c": [square_contour], "p": [{"x": float("nan"), "y": 1.0}]},
            schema={"c": CONTOUR_SCHEMA, "p": POINT_SCHEMA},
        )
        with pytest.raises(pl.exceptions.ComputeError, match="non-finite x"):
            lf.select(pl.col("c").contour.contains_point(pl.col("p"))).collect()


@plugin_required
class TestBoundaryDistances:
    """Point-to-edge boundary distances: the reporter's two tracings of one
    100 x 100 square, at 4 and 400 vertices, are one outline."""

    @staticmethod
    def _square(points_per_side: int) -> dict:
        side = [i * 100 / points_per_side for i in range(points_per_side)]
        ring = (
            [{"x": s, "y": 0.0} for s in side]
            + [{"x": 100.0, "y": s} for s in side]
            + [{"x": 100 - s, "y": 100.0} for s in side]
            + [{"x": 0.0, "y": 100 - s} for s in side]
        )
        return {"exterior": ring, "holes": [], "is_closed": True}

    def _df(self) -> pl.DataFrame:
        return pl.DataFrame(
            {"a": [self._square(1)], "b": [self._square(100)]},
            schema={"a": CONTOUR_SCHEMA, "b": CONTOUR_SCHEMA},
        )

    def test_one_outline_at_two_densities_is_at_distance_zero(self) -> None:
        df = self._df()
        assert (
            df.lazy()
            .select(pl.col("a").contour.hausdorff_distance(pl.col("b")))
            .collect()
            .item()
            == 50.0
        )
        got = (
            df.lazy()
            .select(pl.col("a").contour.boundary_distances(pl.col("b")))
            .collect()
            .item()
        )
        assert got == {
            "mean_a_to_b": 0.0,
            "mean_b_to_a": 0.0,
            "assd": 0.0,
            "hd": 0.0,
            "hd95": 0.0,
        }

    def test_a_uniform_offset(self) -> None:
        inner = [
            {"x": 1.0, "y": 1.0},
            {"x": 9.0, "y": 1.0},
            {"x": 9.0, "y": 9.0},
            {"x": 1.0, "y": 9.0},
        ]
        lf = pl.LazyFrame(
            {
                "a": [{"exterior": inner, "holes": [], "is_closed": True}],
                "b": [self._square(1)],
            },
            schema={"a": CONTOUR_SCHEMA, "b": CONTOUR_SCHEMA},
        )
        got = (
            lf.select(
                pl.col("a")
                .contour.scale(10.0, 10.0, origin="origin")
                .contour.boundary_distances(pl.col("b"), sample_step=1.0)
            )
            .collect()
            .item()
        )
        assert got["mean_a_to_b"] == pytest.approx(10.0)

    def test_a_per_row_step(self) -> None:
        df = self._df().with_columns(step=pl.Series([2.0]))
        got = (
            df.lazy()
            .select(
                pl.col("a").contour.boundary_distances(
                    pl.col("b"), sample_step=pl.col("step")
                )
            )
            .collect()
            .item()
        )
        assert got["hd"] == pytest.approx(0.0)

    @pytest.mark.parametrize("step", [0.0, -1.0])
    def test_a_non_positive_step_is_refused(self, step: float) -> None:
        with pytest.raises(Exception, match="sample_step"):
            self._df().lazy().select(
                pl.col("a").contour.boundary_distances(pl.col("b"), sample_step=step)
            ).collect()

    @staticmethod
    def _truncated() -> pl.DataFrame:
        """A region cut off by the left image edge, and its annotation.

        The object fills x 0..50, y 20..80 of a 100 x 100 image, so its
        outline runs up the frame; the annotation traces only the real
        boundary, as an open line. Per-row image sizes, as real data has.
        """
        from polars_cv.geometry import contour_from_coords

        outline = [[20.0, 0.0], [20.0, 50.0], [80.0, 50.0], [80.0, 0.0]]  # [y, x]
        return (
            pl.LazyFrame(
                {"pred": [outline], "gt": [outline], "w": [100.0], "h": [100.0]}
            )
            .with_columns(
                pred=contour_from_coords(pl.col("pred"), order="yx"),
                gt=contour_from_coords(pl.col("gt"), order="yx", closed=False),
            )
            .collect()
        )

    @staticmethod
    def _frame(inset: float = 0.0) -> pl.Expr:
        return pl.struct(
            (pl.col("w") * 0 + inset).alias("x"),
            (pl.col("h") * 0 + inset).alias("y"),
            (pl.col("w") - 2 * inset).alias("width"),
            (pl.col("h") - 2 * inset).alias("height"),
        )

    def test_frame_boundary_is_not_measured(self) -> None:
        df = self._truncated()
        without = (
            df.lazy()
            .select(
                pl.col("pred").contour.boundary_distances(pl.col("gt"), sample_step=1.0)
            )
            .collect()
            .item()
        )
        assert without["hd"] == pytest.approx(30.0)  # the frame side, as error
        got = (
            df.lazy()
            .select(
                pl.col("pred").contour.boundary_distances(
                    pl.col("gt"), sample_step=1.0, frame=self._frame()
                )
            )
            .collect()
            .item()
        )
        assert got == {
            "mean_a_to_b": 0.0,
            "mean_b_to_a": 0.0,
            "assd": 0.0,
            "hd": 0.0,
            "hd95": 0.0,
        }

    @pytest.mark.parametrize("gt_x", [0.25, 1.0])
    def test_gt_just_inside_the_frame_does_not_spike(self, gt_x: float) -> None:
        """An annotation drawn a little inside the image edge, against a
        prediction cut by it, is ``gt_x`` away — not measured across the
        region to the prediction's far edges (~30 px) in the GT→pred
        direction, as when the prediction's frame side was removed."""
        from polars_cv.geometry import contour_from_coords

        pred = [[20.0, 0.0], [20.0, 50.0], [80.0, 50.0], [80.0, 0.0]]  # [y, x]
        gt = [[20.0, gt_x], [20.0, 50.0], [80.0, 50.0], [80.0, gt_x]]
        df = (
            pl.LazyFrame({"pred": [pred], "gt": [gt], "w": [100.0], "h": [100.0]})
            .with_columns(
                pred=contour_from_coords(pl.col("pred"), order="yx"),
                gt=contour_from_coords(pl.col("gt"), order="yx"),
            )
            .collect()
        )
        got = (
            df.lazy()
            .select(
                pl.col("pred").contour.boundary_distances(
                    pl.col("gt"), sample_step=1.0, frame=self._frame()
                )
            )
            .collect()
            .item()
        )
        assert got["mean_b_to_a"] <= gt_x + 1e-9
        assert got["hd"] == pytest.approx(gt_x)
        assert got["hd95"] <= gt_x + 1e-9

    def test_sets_are_measured_as_one_boundary(self) -> None:
        """``set_boundary_distances`` reads each side's contours as one
        boundary (a multi-region mask's surface), where
        ``boundary_distances`` pairs them."""
        from polars_cv.geometry import contour_set_from_coords

        sq = lambda x: [[x, 0], [x + 10, 0], [x + 10, 10], [x, 10]]  # noqa: E731
        df = (
            pl.LazyFrame(
                {"a": [[sq(0), sq(50)], [sq(0)], []], "b": [[sq(0)], [sq(0)], [sq(0)]]},
                schema={
                    "a": pl.List(pl.List(pl.List(pl.Float64))),
                    "b": pl.List(pl.List(pl.List(pl.Float64))),
                },
            )
            .with_columns(
                a=contour_set_from_coords(pl.col("a")),
                b=contour_set_from_coords(pl.col("b")),
            )
            .collect()
        )
        got = (
            df.lazy()
            .select(
                pl.col("a").contour.set_boundary_distances(pl.col("b"), sample_step=1.0)
            )
            .collect()
            .to_series()
        )
        assert got.dtype == pl.Struct(
            {
                k: pl.Float64
                for k in ("mean_a_to_b", "mean_b_to_a", "assd", "hd", "hd95")
            }
        )
        two, one, empty = got.to_list()
        assert two["hd"] == pytest.approx(50.0)  # the extra region, to the nearest
        assert two["mean_b_to_a"] == 0.0
        assert one["hd"] == 0.0
        assert empty is None  # an empty mask has no boundary
        # A lone contour is a set of one.
        single = (
            df.slice(1, 1)
            .with_columns(a=pl.col("a").list.first(), b=pl.col("b").list.first())
            .lazy()
            .select(pl.col("a").contour.set_boundary_distances(pl.col("b")))
            .collect()
            .item()
        )
        assert single["hd"] == 0.0

    def test_a_literal_frame_broadcasts(self) -> None:
        frame = pl.struct(
            pl.lit(0.0).alias("x"),
            pl.lit(0.0).alias("y"),
            pl.lit(100.0).alias("width"),
            pl.lit(100.0).alias("height"),
        )
        got = (
            self._truncated()
            .lazy()
            .select(
                pl.col("pred").contour.boundary_distances(
                    pl.col("gt"), sample_step=1.0, frame=frame
                )
            )
            .collect()
            .item()
        )
        assert got["hd"] == 0.0

    def test_a_null_frame_is_a_null_result(self) -> None:
        got = (
            self._truncated()
            .lazy()
            .select(
                pl.col("pred").contour.boundary_distances(
                    pl.col("gt"), frame=pl.when(False).then(self._frame())
                )
            )
            .collect()
            .item()
        )
        assert got is None

    def test_an_empty_frame_is_refused(self) -> None:
        with pytest.raises(pl.exceptions.ComputeError, match="positive width"):
            self._truncated().lazy().select(
                pl.col("pred").contour.boundary_distances(
                    pl.col("gt"), frame=self._frame(inset=50.0)
                )
            ).collect()
