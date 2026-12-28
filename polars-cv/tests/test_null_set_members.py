"""A null member of a contour or bbox set: one rule, every function.

The rule (the same one Polars applies to a list's nulls):

- **member-wise** results (a measure, a transform, a test per member) put a
  null in the null member's place, so they line up with the set as stored;
- **set-wise** results (a union, the largest few, distances between sets)
  ignore it, as an aggregation ignores nulls;
- **index-returning** results (pairwise IoU, correspondences) keep its
  place: an index names the member as stored, and the null member's row
  is null;
- a result with **no null to give** (a crop stack, a member-wise result
  inside a pipeline, a pipeline's raw contour set) refuses it.

Each case runs on ``[A, null, C]`` and on ``[A, C]``, and compares: a
member-wise result is the second with a null inserted at position 1, a
set-wise one is the second unchanged. The case tables are held complete
against the namespaces' public methods, so a new accessor must say which
kind it is.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import polars as pl
import pytest

from polars_cv import Pipeline
from polars_cv.geometry.bbox import BBoxNamespace
from polars_cv.geometry.contours import ContourNamespace
from polars_cv.geometry.schemas import (
    BBOX_SCHEMA,
    CONTOUR_SCHEMA,
    CONTOUR_SET_SCHEMA,
    POINT_SCHEMA,
)
from tests.conftest import make_image_png, plugin_required

pytestmark = plugin_required


def _square(x0: float, y0: float, size: float) -> dict:
    ring = [
        {"x": x0, "y": y0},
        {"x": x0 + size, "y": y0},
        {"x": x0 + size, "y": y0 + size},
        {"x": x0, "y": y0 + size},
    ]
    return {"exterior": ring, "holes": [], "is_closed": True}


def _line(x0: float) -> dict:
    ring = [{"x": x0, "y": 0.0}, {"x": 2.0, "y": 2.0}, {"x": 0.0, "y": x0}]
    return {"exterior": ring, "holes": [], "is_closed": False}


def _box(x: float, y: float, w: float, h: float) -> dict:
    return {"x": x, "y": y, "width": w, "height": h}


A, C = _square(0, 0, 10), _square(20, 20, 6)
LINE_A, LINE_C = _line(6.0), _line(4.0)
BOX_A, BOX_C = _box(0, 0, 10, 10), _box(20, 20, 6, 6)
HEATMAP = (np.arange(32 * 32, dtype=np.float64).reshape(32, 32) / 1024).tolist()


def _frame(with_null: bool) -> pl.DataFrame:
    """One row: sets with a null member in the middle, or without it."""

    def members(a, c):
        return [a, None, c] if with_null else [a, c]

    return pl.DataFrame(
        {
            "s": [members(A, C)],
            "lines": [members(LINE_A, LINE_C)],
            "boxes": [members(BOX_A, BOX_C)],
            "other": [[C, _square(1, 1, 8)]],
            "other_boxes": [[BOX_C, _box(1, 1, 8, 8)]],
            "single": [_square(0, 0, 8)],
            "pt": [{"x": 5.0, "y": 5.0}],
            "img": [HEATMAP],
        },
        schema={
            "s": CONTOUR_SET_SCHEMA,
            "lines": CONTOUR_SET_SCHEMA,
            "boxes": pl.List(BBOX_SCHEMA),
            "other": CONTOUR_SET_SCHEMA,
            "other_boxes": pl.List(BBOX_SCHEMA),
            "single": CONTOUR_SCHEMA,
            "pt": POINT_SCHEMA,
            "img": pl.List(pl.List(pl.Float64)),
        },
    )


def _result(expr: pl.Expr, with_null: bool) -> object:
    return _frame(with_null).lazy().select(r=expr).collect()["r"].to_list()[0]


Case = Callable[[], pl.Expr]

# A result per member, in its place.
CONTOUR_MEMBER_WISE: dict[str, Case] = {
    "area": lambda: pl.col("s").contour.area(),
    "perimeter": lambda: pl.col("s").contour.perimeter(),
    "centroid": lambda: pl.col("s").contour.centroid(),
    "bounding_box": lambda: pl.col("s").contour.bounding_box(),
    "is_convex": lambda: pl.col("s").contour.is_convex(),
    "winding": lambda: pl.col("s").contour.winding(),
    "contains_point": lambda: pl.col("s").contour.contains_point(pl.col("pt")),
    "iou": lambda: pl.col("s").contour.iou(pl.col("single")),
    "dice": lambda: pl.col("s").contour.dice(pl.col("single")),
    "hausdorff_distance": lambda: pl.col("s").contour.hausdorff_distance(
        pl.col("single")
    ),
    "boundary_distances": lambda: pl.col("s").contour.boundary_distances(
        pl.col("single"), sample_step=0.5
    ),
    "translate": lambda: pl.col("s").contour.translate(1.0, 2.0),
    "scale": lambda: pl.col("s").contour.scale(2.0, 2.0),
    "simplify": lambda: pl.col("s").contour.simplify(0.5),
    "convex_hull": lambda: pl.col("s").contour.convex_hull(),
    "smooth": lambda: pl.col("s").contour.smooth(iterations=2),
    "densify": lambda: pl.col("s").contour.densify(1.5),
    "normalize": lambda: pl.col("s").contour.normalize(100, 100),
    "to_absolute": lambda: pl.col("s").contour.to_absolute(100, 100),
    "flip": lambda: pl.col("s").contour.flip(),
    "to_coords": lambda: pl.col("s").contour.to_coords(order="yx"),
    "ensure_winding": lambda: pl.col("s").contour.ensure_winding("ccw"),
    "close": lambda: pl.col("lines").contour.close(),
    "close_along_border": lambda: pl.col("lines").contour.close_along_border(10, 10),
    "label_reduce": lambda: pl.col("s").contour.label_reduce(pl.col("img")),
}

# One result for the set, which ignores the null member.
CONTOUR_SET_WISE: dict[str, Case] = {
    "largest": lambda: pl.col("s").contour.largest(k=1),
    "boundary": lambda: pl.col("s").contour.boundary(),
    "offset": lambda: pl.col("s").contour.offset(1.5),
    "union_all": lambda: pl.col("s").contour.union_all(),
    "stroke": lambda: pl.col("lines").contour.stroke(width=2.0),
    "set_boundary_distances": lambda: pl.col("s").contour.set_boundary_distances(
        pl.col("other"), sample_step=0.5
    ),
    "union": lambda: pl.col("s").contour.union(pl.col("other")),
    "intersection": lambda: pl.col("s").contour.intersection(pl.col("other")),
    "difference": lambda: pl.col("s").contour.difference(pl.col("other")),
    "symmetric_difference": lambda: pl.col("s").contour.symmetric_difference(
        pl.col("other")
    ),
}

CONTOUR_INDEXED = {"pairwise_iou", "correspond", "correspond_by_coverage"}
CONTOUR_EXEMPT = {
    "on_null": "a policy setter, not an expression",
    "on_error": "a policy setter, not an expression",
    "single": "refuses a set outright",
}

BBOX_MEMBER_WISE: dict[str, Case] = {
    "area": lambda: pl.col("boxes").bbox.area(),
    "to_coords": lambda: pl.col("boxes").bbox.to_coords("xyxy"),
    "to_contour": lambda: pl.col("boxes").bbox.to_contour(),
    "translate": lambda: pl.col("boxes").bbox.translate(dx=1.0, dy=2.0),
    "scale": lambda: pl.col("boxes").bbox.scale(sx=2.0, sy=2.0),
    "normalize": lambda: pl.col("boxes").bbox.normalize(width=8.0, height=8.0),
    "to_absolute": lambda: pl.col("boxes").bbox.to_absolute(width=8.0, height=8.0),
    "clip": lambda: pl.col("boxes").bbox.clip(width=3.0, height=3.0),
    "pad": lambda: pl.col("boxes").bbox.pad(1.0),
    "expand": lambda: pl.col("boxes").bbox.expand(2.0),
}
BBOX_INDEXED = {"pairwise_iou", "correspond"}
BBOX_REFUSED = {
    "nms": "returns positions ranked by score, which a null box has none of"
}
BBOX_EXEMPT = {
    "on_null": "a policy setter, not an expression",
    "on_error": "a policy setter, not an expression",
}


def _public_methods(cls: type) -> set[str]:
    return {m for m in dir(cls) if not m.startswith("_")}


@pytest.mark.parametrize(
    ("cls", "tables", "label"),
    [
        (
            ContourNamespace,
            [CONTOUR_MEMBER_WISE, CONTOUR_SET_WISE, CONTOUR_INDEXED, CONTOUR_EXEMPT],
            ".contour",
        ),
        (
            BBoxNamespace,
            [BBOX_MEMBER_WISE, BBOX_INDEXED, BBOX_REFUSED, BBOX_EXEMPT],
            ".bbox",
        ),
    ],
)
def test_every_accessor_says_what_a_null_member_means(cls, tables, label) -> None:
    """A new accessor is classified here, so its null-member rule is tested."""
    covered = set().union(*(set(t) for t in tables))
    methods = _public_methods(cls)
    assert not methods - covered, (
        f"{label} accessors not classified: {sorted(methods - covered)}"
    )
    assert not covered - methods, (
        f"{label} entries for missing accessors: {sorted(covered - methods)}"
    )


@pytest.mark.parametrize(
    "case",
    [*CONTOUR_MEMBER_WISE.values(), *BBOX_MEMBER_WISE.values()],
    ids=[
        *(f"contour.{k}" for k in CONTOUR_MEMBER_WISE),
        *(f"bbox.{k}" for k in BBOX_MEMBER_WISE),
    ],
)
def test_a_member_wise_result_is_null_in_the_null_members_place(case: Case) -> None:
    with_null, without = _result(case(), True), _result(case(), False)
    assert len(with_null) == 3
    assert with_null == [without[0], None, without[1]]


@pytest.mark.parametrize("case", CONTOUR_SET_WISE.values(), ids=list(CONTOUR_SET_WISE))
def test_a_set_wise_result_ignores_the_null_member(case: Case) -> None:
    assert _result(case(), True) == _result(case(), False)


@pytest.mark.parametrize(
    ("left", "right"),
    [("s", "other"), ("boxes", "other_boxes")],
    ids=["contour", "bbox"],
)
def test_pairwise_iou_keeps_the_null_members_row(left: str, right: str) -> None:
    ns = "contour" if left == "s" else "bbox"
    expr = getattr(pl.col(left), ns).pairwise_iou(pl.col(right))
    with_null, without = _result(expr, True), _result(expr, False)
    assert with_null == [without[0], None, without[1]]


@pytest.mark.parametrize(
    ("left", "right"),
    [("s", "other"), ("boxes", "other_boxes")],
    ids=["contour", "bbox"],
)
def test_correspond_reports_positions_in_the_set_as_stored(
    left: str, right: str
) -> None:
    ns = "contour" if left == "s" else "bbox"
    expr = getattr(pl.col(left), ns).correspond(pl.col(right), threshold=0.5)
    with_null, without = _result(expr, True), _result(expr, False)
    # A matches the right set's 8x8 square (position 1, IoU 0.64) and C its C
    # (position 0); C sits at 2 with the null, at 1 without.
    assert without["right_idx"] == [1, 0]
    assert with_null["right_idx"] == [1, None, 0]
    assert with_null["overlap"] == [without["overlap"][0], None, without["overlap"][1]]
    assert with_null["duplicate"] == [
        without["duplicate"][0],
        None,
        without["duplicate"][1],
    ]


def test_correspond_by_coverage_reports_positions_in_the_set_as_stored() -> None:
    expr = pl.col("s").contour.correspond_by_coverage(pl.col("other"), tolerance=1.0)
    with_null, without = _result(expr, True), _result(expr, False)
    for field in ("right_idx", "overlap", "duplicate"):
        assert with_null[field] == [without[field][0], None, without[field][1]], field


def test_a_null_on_the_right_is_never_matched_and_its_column_is_null() -> None:
    lf = pl.LazyFrame(
        {"pred": [[C]], "gt": [[A, None, C]]},
        schema={"pred": CONTOUR_SET_SCHEMA, "gt": CONTOUR_SET_SCHEMA},
    )
    got = (
        lf.select(
            m=pl.col("pred").contour.correspond(pl.col("gt"), threshold=0.5),
            iou=pl.col("pred").contour.pairwise_iou(pl.col("gt")),
        )
        .collect()
        .row(0, named=True)
    )
    assert got["m"]["right_idx"] == [2]
    assert got["iou"][0][1] is None


def test_nms_refuses_a_null_box() -> None:
    lf = pl.LazyFrame(
        {"b": [[BOX_A, None]], "s": [[0.5, 0.4]]},
        schema={"b": pl.List(BBOX_SCHEMA), "s": pl.List(pl.Float64)},
    )
    with pytest.raises(pl.exceptions.ComputeError, match="box 1 of the row is null"):
        lf.select(pl.col("b").bbox.nms(pl.col("s"))).collect()


def test_a_member_wise_pipeline_step_refuses_a_set_with_a_null_member() -> None:
    expr = pl.col("s").cv.pipe(Pipeline().source("contour").area()).sink()
    with pytest.raises(
        pl.exceptions.ComputeError, match=r"1 contour\(s\) of the row's set are null"
    ):
        _frame(True).lazy().select(expr).collect()
    assert len(_frame(False).lazy().select(r=expr).collect()["r"][0]) == 2


def test_a_pipelines_raw_contour_set_refuses_a_null_member() -> None:
    expr = pl.col("s").cv.pipe(Pipeline().source("contour")).sink()
    with pytest.raises(pl.exceptions.ComputeError, match="no null member to put"):
        _frame(True).lazy().select(expr).collect()


def test_crops_refuses_a_null_region() -> None:
    lf = pl.LazyFrame(
        {"img": [make_image_png(32, 32, 3, seed=3)], "r": [[BOX_A, None]]},
        schema={"img": pl.Binary, "r": pl.List(BBOX_SCHEMA)},
    )
    pipe = (
        Pipeline().source("image_bytes").crops(regions=pl.col("r"), height=8, width=8)
    )
    with pytest.raises(pl.exceptions.ComputeError, match="region 1 of the row is null"):
        lf.select(pl.col("img").cv.pipe(pipe).sink("tensor")).collect()
