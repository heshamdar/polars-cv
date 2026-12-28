"""Points and contours from plain coordinate lists, and back.

Geometry is often stored as ``[y, x]`` (row, column) or ``[x, y]`` pairs and
nested lists of rings; getting it into ``POINT_SCHEMA``/``CONTOUR_SCHEMA`` used
to mean hand-building the struct, holes and ``is_closed`` included, each time.
"""

from __future__ import annotations

import polars as pl
import pytest

from polars_cv import CONTOUR_SCHEMA, CONTOUR_SET_SCHEMA, POINT_SCHEMA
from polars_cv.geometry import (
    contour_from_coords,
    contour_set_from_coords,
    point_from_coords,
)

from ._rows import assert_names_row
from .conftest import plugin_required

_L_YX = [[0, 0], [0, 10], [10, 10]]  # (row, col): x 0 -> 10, then y 0 -> 10
_L_XY = [{"x": 0.0, "y": 0.0}, {"x": 10.0, "y": 0.0}, {"x": 10.0, "y": 10.0}]


@plugin_required
class TestPointFromCoords:
    def test_yx_and_xy(self) -> None:
        lf = pl.LazyFrame({"p": [[2.0, 1.0], None]})
        assert lf.select(
            point_from_coords(pl.col("p"), order="yx")
        ).collect().to_series().to_list() == [
            {"x": 1.0, "y": 2.0},
            None,
        ]
        out = lf.select(point_from_coords(pl.col("p"), order="xy")).collect()
        assert out.schema["p"] == POINT_SCHEMA
        assert out.item(0, 0) == {"x": 2.0, "y": 1.0}

    def test_integer_and_array_coordinates(self) -> None:
        ints = pl.LazyFrame({"p": [[3, 4]]})
        assert ints.select(point_from_coords(pl.col("p"))).collect().item() == {
            "x": 3.0,
            "y": 4.0,
        }
        arr = pl.LazyFrame({"p": [[3.0, 4.0]]}, schema={"p": pl.Array(pl.Float64, 2)})
        assert arr.select(point_from_coords(pl.col("p"))).collect().item() == {
            "x": 3.0,
            "y": 4.0,
        }

    @pytest.mark.parametrize("bad", [[1.0], [1.0, 2.0, 3.0]])
    def test_a_pair_of_the_wrong_length_is_refused(self, bad: list[float]) -> None:
        lf = pl.LazyFrame({"p": [[1.0, 2.0], bad]})
        with pytest.raises(pl.exceptions.ComputeError, match=r"exactly 2 numbers") as e:
            lf.select(point_from_coords(pl.col("p"))).collect()
        assert_names_row(str(e.value), 1, 2)

    def test_a_null_coordinate_is_refused(self) -> None:
        lf = pl.LazyFrame({"p": [[1.0, None]]})
        with pytest.raises(pl.exceptions.ComputeError, match="null"):
            lf.select(point_from_coords(pl.col("p"))).collect()

    @pytest.mark.parametrize("bad", [float("nan"), float("inf")])
    def test_a_non_finite_coordinate_is_refused(self, bad: float) -> None:
        # Every geometry reader refuses a non-finite coordinate, so building
        # one only moved the error to whichever function read it first.
        lf = pl.LazyFrame({"p": [[1.0, bad]]})
        with pytest.raises(pl.exceptions.ComputeError, match="non-finite"):
            lf.select(point_from_coords(pl.col("p"))).collect()
        rings = pl.LazyFrame({"c": [[[0.0, 0.0], [bad, 1.0], [1.0, 1.0]]]})
        with pytest.raises(pl.exceptions.ComputeError, match="non-finite"):
            rings.select(contour_from_coords(pl.col("c"))).collect()

    def test_an_unknown_order_is_refused(self) -> None:
        with pytest.raises(ValueError, match="order"):
            point_from_coords(pl.col("p"), order="zx")


@plugin_required
class TestContourFromCoords:
    def test_a_closed_contour_from_yx_pairs(self) -> None:
        lf = pl.LazyFrame({"c": [_L_YX]})
        out = lf.select(contour_from_coords(pl.col("c"), order="yx")).collect()
        assert out.schema["c"] == CONTOUR_SCHEMA
        assert out.item() == {"exterior": _L_XY, "holes": [], "is_closed": True}

    def test_an_open_polyline(self) -> None:
        lf = pl.LazyFrame({"c": [_L_YX]})
        line = lf.select(
            contour_from_coords(pl.col("c"), order="yx", closed=False)
        ).collect()
        assert line.item()["is_closed"] is False
        assert line.lazy().select(
            pl.col("c").contour.perimeter()
        ).collect().item() == pytest.approx(20.0)

    def test_a_contour_set(self) -> None:
        lf = pl.LazyFrame({"c": [[_L_YX, _L_YX[:2]], [], None]})
        out = lf.select(contour_set_from_coords(pl.col("c"), order="yx")).collect()
        assert out.schema["c"] == CONTOUR_SET_SCHEMA
        rows = out.to_series().to_list()
        assert [len(r) if r is not None else None for r in rows] == [2, 0, None]
        assert rows[0][1]["exterior"] == _L_XY[:2]


@plugin_required
class TestToCoords:
    def test_a_point_round_trips(self) -> None:
        df = pl.DataFrame(
            {"p": [{"x": 1.0, "y": 2.0}, None]}, schema={"p": POINT_SCHEMA}
        )
        out = df.lazy().select(pl.col("p").point.to_coords(order="yx")).collect()
        assert out.schema["p"] == pl.Array(pl.Float64, 2)
        assert out.to_series().to_list() == [[2.0, 1.0], None]
        back = out.lazy().select(point_from_coords(pl.col("p"), order="yx")).collect()
        assert back.to_series().to_list() == df.to_series().to_list()

    def test_a_contour_and_a_set_round_trip(self) -> None:
        lf = pl.LazyFrame({"c": [_L_YX]})
        contour = lf.select(contour_from_coords(pl.col("c"), order="yx")).collect()
        coords = (
            contour.lazy().select(pl.col("c").contour.to_coords(order="yx")).collect()
        )
        assert coords.schema["c"] == pl.List(pl.Array(pl.Float64, 2))
        assert coords.item().to_list() == [[0.0, 0.0], [0.0, 10.0], [10.0, 10.0]]
        sets = (
            pl.LazyFrame({"c": [[_L_YX]]})
            .select(contour_set_from_coords(pl.col("c"), order="xy"))
            .collect()
        )
        assert sets.lazy().select(pl.col("c").contour.to_coords()).collect().schema[
            "c"
        ] == pl.List(pl.List(pl.Array(pl.Float64, 2)))

    def test_a_point_set(self) -> None:
        lf = pl.LazyFrame(
            {"p": [[{"x": 1.0, "y": 2.0}, {"x": 3.0, "y": 4.0}]]},
            schema={"p": pl.List(POINT_SCHEMA)},
        )
        out = lf.select(pl.col("p").point.to_coords()).collect()
        assert out.item().to_list() == [[1.0, 2.0], [3.0, 4.0]]

    def test_a_contour_with_holes_is_refused(self) -> None:
        square = [{"x": 0.0, "y": 0.0}, {"x": 9.0, "y": 0.0}, {"x": 9.0, "y": 9.0}]
        lf = pl.LazyFrame(
            {"c": [{"exterior": square, "holes": [square], "is_closed": True}]},
            schema={"c": CONTOUR_SCHEMA},
        )
        with pytest.raises(pl.exceptions.ComputeError, match="holes"):
            lf.select(pl.col("c").contour.to_coords()).collect()


class TestBBoxFromCoords:
    """Boxes in the three common layouts, into ``BBOX_SCHEMA`` (x, y, w, h)."""

    WANT = {"x": 10.0, "y": 20.0, "width": 30.0, "height": 40.0}

    @pytest.mark.parametrize(
        ("fmt", "coords"),
        [
            ("xyxy", [10, 20, 40, 60]),
            ("xywh", [10, 20, 30, 40]),
            ("cxcywh", [25, 40, 30, 40]),
        ],
    )
    def test_each_format_from_a_list_column(self, fmt: str, coords: list) -> None:
        from polars_cv.geometry import BBOX_SCHEMA, bbox_from_coords

        df = pl.DataFrame({"b": [coords]})
        out = df.select(bbox_from_coords("b", format=fmt))
        assert out.schema.dtypes() == [BBOX_SCHEMA]
        assert out.item() == self.WANT

    def test_from_an_array_column_and_from_four_columns(self) -> None:
        from polars_cv.geometry import bbox_from_coords

        df = pl.DataFrame(
            {"b": [[10.0, 20.0, 40.0, 60.0]]},
            schema={"b": pl.Array(pl.Float64, 4)},
        ).with_columns(x1=pl.lit(10), y1=pl.lit(20), x2=pl.lit(40), y2=pl.lit(60))
        assert df.select(bbox_from_coords("b", format="xyxy")).item() == self.WANT
        four = df.select(
            bbox_from_coords(("x1", "y1", "x2", "y2"), format="xyxy").alias("box")
        )
        assert four.item() == self.WANT
        assert four.columns == ["box"]

    def test_a_null_box_is_a_null_struct(self) -> None:
        from polars_cv.geometry import bbox_from_coords

        df = pl.DataFrame({"b": [None, [0, 0, 1, 1]]}, schema={"b": pl.List(pl.Int64)})
        out = df.select(bbox_from_coords("b", format="xyxy")).to_series()
        assert out.to_list()[0] is None

    def test_the_format_is_required_and_checked(self) -> None:
        from polars_cv.geometry import bbox_from_coords

        with pytest.raises(TypeError):
            bbox_from_coords("b")  # type: ignore[call-arg]  # ty: ignore[missing-argument]
        with pytest.raises(ValueError, match="format must be one of"):
            bbox_from_coords("b", format="yxyx")  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type]

    def test_a_box_of_the_wrong_length_is_refused(self) -> None:
        from polars_cv.geometry import bbox_from_coords

        df = pl.DataFrame({"b": [[0, 0, 1]]})
        with pytest.raises(pl.exceptions.ComputeError, match="width 4"):
            df.select(bbox_from_coords("b", format="xyxy"))
        with pytest.raises(ValueError, match="4 columns"):
            bbox_from_coords(("a", "b", "c"), format="xyxy")
