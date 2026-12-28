"""Plan == exec for the standalone namespace accessors.

``.cv.width()``, ``.contour.area()``, ``.point.distance()``,
``.bbox.pairwise_iou()`` and the rest do **not** go through ``vb_graph``. They
are their own ``#[polars_expr]`` functions, each declaring its output type with
``output_type=`` or ``output_type_func=`` in ``src/namespaces/contour.rs``, ``namespaces/point.rs``,
``image_metadata.rs`` and ``read_bytes.rs`` — a second, entirely separate
plan/runtime pair from the pipeline graph's.

Nothing tested that pair. ``polars_cv/geometry/AGENTS.md`` says so directly:
there is no generated stub and no parity test for these namespaces, so
declared types can drift from what the functions return. This file is that
test.

The case table is completeness-asserted against the namespaces' real public
methods, so a new accessor cannot be added without either a case or an
explicit exemption.
"""

from __future__ import annotations

import polars as pl
import pytest

from polars_cv import BBoxType, ContourType, PointType
from polars_cv.expressions import CvNamespace
from polars_cv.geometry.bbox import BBoxNamespace
from polars_cv.geometry.contours import ContourNamespace
from polars_cv.geometry.points import PointNamespace
from polars_cv.geometry.schemas import (
    BBOX_SCHEMA,
    CONTOUR_SCHEMA,
    CONTOUR_SET_SCHEMA,
    POINT_SCHEMA,
    POINT_SET_SCHEMA,
)
from tests._schema_parity import assert_plan_equals_exec
from tests.conftest import make_image_png, make_rect_png, plugin_required

# ---------------------------------------------------------------------------
# Fixtures shaped like each namespace's input column
# ---------------------------------------------------------------------------


def _square(x0: float, y0: float, size: float) -> dict:
    ring = [
        {"x": x0, "y": y0},
        {"x": x0 + size, "y": y0},
        {"x": x0 + size, "y": y0 + size},
        {"x": x0, "y": y0 + size},
    ]
    return {"exterior": ring, "holes": [], "is_closed": True}


def _open_line(x0: float) -> dict:
    """An open polyline from the top edge of a 10 x 10 frame to its left edge."""
    ring = [{"x": x0, "y": 0.0}, {"x": 2.0, "y": 2.0}, {"x": 0.0, "y": x0}]
    return {"exterior": ring, "holes": [], "is_closed": False}


def _contour_df() -> pl.DataFrame:
    """Contours, points and bboxes side by side, with nulls interleaved.

    Nulls are placed first as well as later: these accessors parse struct
    columns row by row, and a leading null is where a parser that reaches for
    row 0 comes apart.
    """
    return pl.DataFrame(
        {
            "a": [None, _square(0, 0, 10), _square(2, 2, 6)],
            "b": [_square(1, 1, 8), None, _square(0, 0, 10)],
            "o": [None, _open_line(6.0), _open_line(4.0)],
            "pa": [None, {"x": 1.0, "y": 2.0}, {"x": 3.0, "y": 4.0}],
            "pb": [{"x": 5.0, "y": 6.0}, None, {"x": 7.0, "y": 8.0}],
            "ba": [
                None,
                {"x": 0.0, "y": 0.0, "width": 4.0, "height": 4.0},
                {"x": 1.0, "y": 1.0, "width": 2.0, "height": 2.0},
            ],
            "bb": [
                {"x": 0.0, "y": 0.0, "width": 3.0, "height": 3.0},
                None,
                {"x": 2.0, "y": 2.0, "width": 5.0, "height": 5.0},
            ],
            # pairwise_iou operates on *sets* per row, so
            # they need list-valued columns rather than a single struct.
            "aset": [None, [_square(0, 0, 10), _square(4, 4, 4)], [_square(1, 1, 3)]],
            "bset": [[_square(0, 0, 8)], None, [_square(1, 1, 3), _square(5, 5, 2)]],
            "baset": [
                None,
                [{"x": 0.0, "y": 0.0, "width": 4.0, "height": 4.0}],
                [{"x": 1.0, "y": 1.0, "width": 2.0, "height": 2.0}],
            ],
            "bbset": [
                [{"x": 0.0, "y": 0.0, "width": 3.0, "height": 3.0}],
                None,
                [{"x": 2.0, "y": 2.0, "width": 5.0, "height": 5.0}],
            ],
            # One score per box of `baset`, for `nms`.
            "bscores": [None, [0.5], [0.25]],
        },
        schema={
            "a": CONTOUR_SCHEMA,
            "b": CONTOUR_SCHEMA,
            "o": CONTOUR_SCHEMA,
            "pa": POINT_SCHEMA,
            "pb": POINT_SCHEMA,
            "ba": BBOX_SCHEMA,
            "bb": BBOX_SCHEMA,
            "aset": CONTOUR_SET_SCHEMA,
            "bset": CONTOUR_SET_SCHEMA,
            "baset": pl.List(BBOX_SCHEMA),
            "bbset": pl.List(BBOX_SCHEMA),
            "bscores": pl.List(pl.Float64),
        },
    )


def _image_df() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "img": [
                None,
                make_image_png(6, 9, 3, seed=1),
                make_image_png(4, 4, 4, seed=2),
            ]
        },
        schema={"img": pl.Binary},
    )


# ---------------------------------------------------------------------------
# Case tables, completeness-asserted below
# ---------------------------------------------------------------------------

#: ``.cv`` metadata accessors (header-only reads, no decode).
CV_CASES: dict[str, object] = {
    "width": lambda: pl.col("img").cv.width(),
    "height": lambda: pl.col("img").cv.height(),
    "channels": lambda: pl.col("img").cv.channels(),
    "image_dtype": lambda: pl.col("img").cv.image_dtype(),
    "image_info": lambda: pl.col("img").cv.image_info(),
}

#: ``.cv`` members that are not metadata accessors.
CV_EXEMPT = {
    "pipe": "the graph entry point, covered by every other parity file",
    "read_bytes": "path-column reader, covered separately below",
}

CONTOUR_CASES: dict[str, object] = {
    "area": lambda: pl.col("a").contour.area(),
    "perimeter": lambda: pl.col("a").contour.perimeter(),
    "centroid": lambda: pl.col("a").contour.centroid(),
    "bounding_box": lambda: pl.col("a").contour.bounding_box(),
    "is_convex": lambda: pl.col("a").contour.is_convex(),
    "winding": lambda: pl.col("a").contour.winding(),
    "contains_point": lambda: pl.col("a").contour.contains_point(pl.col("pb")),
    "iou": lambda: pl.col("a").contour.iou(pl.col("b")),
    "dice": lambda: pl.col("a").contour.dice(pl.col("b")),
    "hausdorff_distance": lambda: pl.col("a").contour.hausdorff_distance(pl.col("b")),
    "boundary_distances": lambda: pl.col("a").contour.boundary_distances(
        pl.col("b"), sample_step=0.5
    ),
    "set_boundary_distances": lambda: pl.col("a").contour.set_boundary_distances(
        pl.col("b"), sample_step=0.5
    ),
    "translate": lambda: pl.col("a").contour.translate(1.0, 2.0),
    "scale": lambda: pl.col("a").contour.scale(2.0, 2.0),
    "simplify": lambda: pl.col("a").contour.simplify(0.5),
    "convex_hull": lambda: pl.col("a").contour.convex_hull(),
    "smooth": lambda: pl.col("a").contour.smooth(iterations=2),
    "densify": lambda: pl.col("a").contour.densify(1.5),
    "normalize": lambda: pl.col("a").contour.normalize(100, 100),
    "to_absolute": lambda: pl.col("a").contour.to_absolute(100, 100),
    "flip": lambda: pl.col("a").contour.flip(),
    "to_coords": lambda: pl.col("a").contour.to_coords(order="yx"),
    "close_along_border": lambda: pl.col("o").contour.close_along_border(10, 10),
    "ensure_winding": lambda: pl.col("a").contour.ensure_winding("ccw"),
    "pairwise_iou": lambda: pl.col("aset").contour.pairwise_iou(pl.col("bset")),
    "largest": lambda: pl.col("aset").contour.largest(k=1),
    # Set-level, like `largest`: always a set of lines.
    "boundary": lambda: pl.col("aset").contour.boundary(),
    "close": lambda: pl.col("o").contour.close(),
    # Set-level: a region can split or merge, so always a set.
    "offset": lambda: pl.col("aset").contour.offset(1.5),
    "union_all": lambda: pl.col("aset").contour.union_all(),
    # Set-level: the strokes' union, regions and lines alike.
    "stroke": lambda: pl.col("o").contour.stroke(width=2.0),
    # Set-level on both sides, like `pairwise_iou`: always a set.
    "union": lambda: pl.col("aset").contour.union(pl.col("bset")),
    "intersection": lambda: pl.col("aset").contour.intersection(pl.col("bset")),
    "difference": lambda: pl.col("aset").contour.difference(pl.col("bset")),
    "symmetric_difference": lambda: pl.col("aset").contour.symmetric_difference(
        pl.col("bset")
    ),
    # A lone contour is a set of one, the only size `single` accepts.
    "single": lambda: pl.col("a").contour.single(label=pl.lit("row")),
    "correspond": lambda: pl.col("aset").contour.correspond(
        pl.col("bset"), threshold=0.5
    ),
    "correspond_by_coverage": lambda: pl.col("aset").contour.correspond_by_coverage(
        pl.col("bset"), tolerance=1.0
    ),
}
CONTOUR_EXEMPT = {
    "on_null": "a policy setter, not an expression",
    "on_error": "a policy setter, not an expression",
    "label_reduce": "needs a paired image column; covered in test_schema_parity_ops",
}

POINT_CASES: dict[str, object] = {
    "x": lambda: pl.col("pa").point.x(),
    "y": lambda: pl.col("pa").point.y(),
    "distance": lambda: pl.col("pa").point.distance(pl.col("pb")),
    "manhattan_distance": lambda: pl.col("pa").point.manhattan_distance(pl.col("pb")),
    "angle_to": lambda: pl.col("pa").point.angle_to(pl.col("pb")),
    "midpoint": lambda: pl.col("pa").point.midpoint(pl.col("pb")),
    "interpolate": lambda: pl.col("pa").point.interpolate(pl.col("pb"), t=0.5),
    "translate": lambda: pl.col("pa").point.translate(1.0, 2.0),
    "scale": lambda: pl.col("pa").point.scale(2.0, 2.0),
    "rotate": lambda: pl.col("pa").point.rotate(45.0),
    "normalize": lambda: pl.col("pa").point.normalize(100, 100),
    "to_absolute": lambda: pl.col("pa").point.to_absolute(100, 100),
    "within_bbox": lambda: pl.col("pa").point.within_bbox(pl.col("ba")),
    "to_coords": lambda: pl.col("pa").point.to_coords(order="yx"),
    "distance_to_contour": lambda: pl.col("pa").point.distance_to_contour(pl.col("a")),
    "signed_distance_to_contour": lambda: pl.col("pa").point.signed_distance_to_contour(
        pl.col("a")
    ),
    "nearest_point_on_contour": lambda: pl.col("pa").point.nearest_point_on_contour(
        pl.col("a")
    ),
}
POINT_EXEMPT = {
    "on_null": "a policy setter, not an expression",
    "on_error": "a policy setter, not an expression",
}

BBOX_CASES: dict[str, object] = {
    "pairwise_iou": lambda: pl.col("baset").bbox.pairwise_iou(pl.col("bbset")),
    "correspond": lambda: pl.col("baset").bbox.correspond(
        pl.col("bbset"), threshold=0.5
    ),
    "nms": lambda: pl.col("baset").bbox.nms(pl.col("bscores"), iou_threshold=0.5),
    # The per-box accessors, on one box per row (`ba`, nulls first);
    # `test_bbox_accessors_over_a_box_set` sweeps them over `baset`.
    "area": lambda: pl.col("ba").bbox.area(),
    "to_coords": lambda: pl.col("ba").bbox.to_coords("xyxy"),
    "to_contour": lambda: pl.col("ba").bbox.to_contour(),
    "translate": lambda: pl.col("ba").bbox.translate(dx=1.0, dy=2.0),
    "scale": lambda: pl.col("ba").bbox.scale(sx=2.0, sy=2.0),
    "normalize": lambda: pl.col("ba").bbox.normalize(width=8.0, height=8.0),
    "to_absolute": lambda: pl.col("ba").bbox.to_absolute(width=8.0, height=8.0),
    "clip": lambda: pl.col("ba").bbox.clip(width=3.0, height=3.0),
    "pad": lambda: pl.col("ba").bbox.pad(1.0),
    "expand": lambda: pl.col("ba").bbox.expand(2.0),
}

#: `.bbox` accessors that already read a set per row.
BBOX_SET_LEVEL = {"pairwise_iou", "correspond", "nms"}
BBOX_EXEMPT = {
    "on_null": "a policy setter, not an expression",
    "on_error": "a policy setter, not an expression",
}


def _public_methods(cls: type) -> set[str]:
    return {m for m in dir(cls) if not m.startswith("_")}


@pytest.mark.parametrize(
    ("cls", "cases", "exempt", "label"),
    [
        (CvNamespace, CV_CASES, CV_EXEMPT, ".cv"),
        (ContourNamespace, CONTOUR_CASES, CONTOUR_EXEMPT, ".contour"),
        (PointNamespace, POINT_CASES, POINT_EXEMPT, ".point"),
        (BBoxNamespace, BBOX_CASES, BBOX_EXEMPT, ".bbox"),
    ],
)
def test_namespace_case_table_is_complete(cls, cases, exempt, label) -> None:
    """Every public accessor needs a parity case or an explicit exemption.

    These namespaces have no generated stub and no other parity test, so this
    completeness check is the only thing standing between a new accessor and
    zero coverage of its declared output type.
    """
    methods = _public_methods(cls)
    covered = set(cases) | set(exempt)
    missing = methods - covered
    stale = covered - methods
    assert not missing, f"{label} accessors with no parity case: {sorted(missing)}"
    assert not stale, (
        f"{label} cases for accessors that no longer exist: {sorted(stale)}"
    )


# ---------------------------------------------------------------------------
# The parity sweeps
# ---------------------------------------------------------------------------


@plugin_required
@pytest.mark.parametrize("name", sorted(CV_CASES))
def test_cv_metadata_accessors(name: str) -> None:
    """Header-only metadata reads declare UInt32/String; execution must agree."""
    assert_plan_equals_exec(_image_df(), CV_CASES[name]())


@plugin_required
@pytest.mark.parametrize("name", sorted(CONTOUR_CASES))
def test_contour_accessors(name: str) -> None:
    assert_plan_equals_exec(_contour_df(), CONTOUR_CASES[name]())


def _inferred_contour_df() -> pl.DataFrame:
    """`_contour_df` with its contour columns' dtypes left to polars.

    Every ``holes`` is empty, so polars infers ``holes: List(Null)``: a layout
    the readers accept but the canonical contour struct is not.
    """
    df = _contour_df()
    contour_columns = ("a", "b", "o", "aset", "bset")
    return df.with_columns(
        pl.Series(name, df[name].to_list()) for name in contour_columns
    )


def _contour_elem(dtype: pl.DataType) -> pl.DataType | None:
    """The contour struct a result holds, or ``None`` for a non-contour one."""
    elem = dtype.inner if isinstance(dtype, pl.List) else dtype
    if isinstance(elem, pl.Struct) and "exterior" in {f.name for f in elem.fields}:
        return elem
    return None


@plugin_required
@pytest.mark.parametrize("name", sorted(CONTOUR_CASES))
def test_contour_results_publish_the_canonical_struct(name: str) -> None:
    """A contour result is the canonical contour struct, whatever came in.

    A result held in the input's own layout cannot carry what the input
    lacked: an inferred ``holes: List(Null)`` holds no hole a union makes,
    and a struct without ``is_closed`` turns ``boundary()``'s lines back
    into regions. Casting to it either loses data or fails, so the one
    declaration (``namespaces::schema::contour_fields``) is the only output layout.
    """
    df = _inferred_contour_df()
    assert df.schema["a"] != CONTOUR_SCHEMA, "the fixture must not be canonical"
    series = assert_plan_equals_exec(df, CONTOUR_CASES[name]())
    elem = _contour_elem(series.dtype)
    assert elem is None or elem == CONTOUR_SCHEMA, f"{name} published {elem}"


@plugin_required
def test_a_line_stays_a_line_from_a_column_without_is_closed() -> None:
    """``boundary()`` of a column with only ``exterior`` gives open lines."""
    point = pl.Struct({"x": pl.Float64, "y": pl.Float64})
    lf = pl.LazyFrame(
        {"c": [{"exterior": _square(0, 0, 4)["exterior"]}]},
        schema={"c": pl.Struct({"exterior": pl.List(point)})},
    )
    lines = lf.select(pl.col("c").contour.boundary()).collect().item()
    assert [line["is_closed"] for line in lines] == [False]


@plugin_required
def test_a_hole_a_union_makes_survives_a_column_without_holes() -> None:
    """A U and a bar across its mouth enclose a hole: the result keeps it."""
    point = pl.Struct({"x": pl.Float64, "y": pl.Float64})

    def ring(pts: list[tuple[float, float]]) -> dict:
        return {"exterior": [{"x": x, "y": y} for x, y in pts]}

    u = ring([(0, 0), (9, 0), (9, 9), (6, 9), (6, 3), (3, 3), (3, 9), (0, 9)])
    bar = ring([(0, 6), (9, 6), (9, 9), (0, 9)])
    lf = pl.LazyFrame(
        {"c": [[u, bar]]},
        schema={"c": pl.List(pl.Struct({"exterior": pl.List(point)}))},
    )
    (merged,) = lf.select(pl.col("c").contour.union_all()).collect().item()
    assert len(merged["holes"]) == 1


#: Accessors whose set-arity spelling is not "the same case over a set column",
#: with the reason. Everything else is swept in both arities.
SET_ARITY_EXEMPT = {
    # Already set-level: `aset`/`bset` *is* their single-arity case. The reverse
    # repack — a lone contour read as a set of one — is covered by
    # `test_set_level_accessors_take_a_lone_contour`.
    "pairwise_iou": "already takes sets on both sides",
    "largest": "set-level: `aset` is its case, and a lone contour is a set of one",
    "boundary": "set-level: `aset` is its case, and its result is always a set",
    "offset": "set-level: `aset` is its case, and its result is always a set",
    "union_all": "set-level: `aset` is its case, and its result is always a set",
    "union": "already takes sets on both sides",
    "intersection": "already takes sets on both sides",
    "difference": "already takes sets on both sides",
    "symmetric_difference": "already takes sets on both sides",
    "close": "its case reads the open-line column `o`; the set spelling is the "
    "pipeline's, in test_open_contours_pipeline.py",
    "single": "refuses every set size but one (the sweep's sets hold two); its set "
    "cases are `TestContourSingle` in test_contour_ops_gaps.py",
    "correspond": "already takes sets on both sides",
    "correspond_by_coverage": "already takes sets on both sides",
    "set_boundary_distances": "already takes sets on both sides",
    # Two contour operands, so the shared frame would make *both* sides sets,
    # which is refused by construction. Swept as set x single below instead.
    "iou": "two contour operands; swept as set x single below",
    "dice": "two contour operands; swept as set x single below",
    "hausdorff_distance": "two contour operands; swept as set x single below",
    "boundary_distances": "two contour operands; swept as set x single below",
}

#: The broadcast accessors, and the operand order each is swept in.
BROADCAST_CASES: dict[str, object] = {
    "iou": lambda left, right: left.contour.iou(right),
    "dice": lambda left, right: left.contour.dice(right),
    "hausdorff_distance": lambda left, right: left.contour.hausdorff_distance(right),
    "boundary_distances": lambda left, right: left.contour.boundary_distances(right),
}


def _contour_set_df() -> pl.DataFrame:
    """`_contour_df` with the contour columns holding *sets*, same names.

    Rebinding the columns rather than rewriting the case lambdas is what lets
    the single-arity table be swept unchanged: the expression under test is
    literally the same one, pointed at a `List(CONTOUR_SCHEMA)` column. A second
    hand-written table would be free to drift from the first.
    """
    return pl.DataFrame(
        {
            "a": [None, [_square(0, 0, 10), _square(4, 4, 4)], [_square(2, 2, 6)]],
            "b": [[_square(1, 1, 8)], None, [_square(0, 0, 10)]],
            "o": [None, [_open_line(6.0), _open_line(3.0)], []],
            "pb": [{"x": 5.0, "y": 6.0}, None, {"x": 7.0, "y": 8.0}],
            "aset": [None, [_square(0, 0, 10), _square(4, 4, 4)], [_square(1, 1, 3)]],
            "bset": [[_square(0, 0, 8)], None, [_square(1, 1, 3), _square(5, 5, 2)]],
        },
        schema={
            "a": CONTOUR_SET_SCHEMA,
            "b": CONTOUR_SET_SCHEMA,
            "o": CONTOUR_SET_SCHEMA,
            "pb": POINT_SCHEMA,
            "aset": CONTOUR_SET_SCHEMA,
            "bset": CONTOUR_SET_SCHEMA,
        },
    )


def test_set_arity_exemptions_name_real_accessors() -> None:
    """An exemption for an accessor that no longer exists is a stale claim."""
    stale = set(SET_ARITY_EXEMPT) - set(CONTOUR_CASES)
    assert not stale, f"set-arity exemptions for absent cases: {sorted(stale)}"
    assert set(BROADCAST_CASES) <= set(CONTOUR_CASES)


@plugin_required
@pytest.mark.parametrize("name", sorted(set(CONTOUR_CASES) - set(SET_ARITY_EXEMPT)))
def test_contour_accessors_over_a_contour_set(name: str) -> None:
    """Every accessor must declare, and produce, `List(elem)` for a set column.

    This is the guard for the arity mechanism. The accessors used to declare a
    *constant* output type and parse a single contour, so a set column failed at
    execution — and had any one of them been made list-aware by hand, nothing
    would have checked that its declared type moved with it. Sweeping the whole
    case table in both arities means an accessor that skips `contour_accessor!`
    fails here rather than shipping a schema its data contradicts.
    """
    series = assert_plan_equals_exec(_contour_set_df(), CONTOUR_CASES[name]())
    assert isinstance(series.dtype, pl.List), (
        f"{name} over a contour-set column planned {series.dtype}, which is not "
        f"a list — one result per contour is the contract"
    )


@plugin_required
@pytest.mark.parametrize("name", sorted(BROADCAST_CASES))
def test_broadcast_accessors_set_against_single(name: str) -> None:
    """A set on either side broadcasts to one result per contour in the set."""
    build = BROADCAST_CASES[name]
    df = _contour_df()
    for expr in (
        build(pl.col("aset"), pl.col("b")),
        build(pl.col("a"), pl.col("bset")),
    ):
        series = assert_plan_equals_exec(df, expr)
        assert isinstance(series.dtype, pl.List), (
            f"{name} broadcast against a set planned {series.dtype}"
        )


@plugin_required
@pytest.mark.parametrize("name", sorted(BROADCAST_CASES))
def test_broadcast_refuses_a_set_on_both_sides(name: str) -> None:
    """Set x set has two meanings and no default, so it must not be guessed.

    An N x M matrix (`pairwise_iou`) and an index-wise pairing are different
    answers. Picking one silently is the failure mode this repository removes
    fallbacks for, so the refusal is part of the contract.
    """
    build = BROADCAST_CASES[name]
    with pytest.raises(Exception, match="both"):
        _contour_df().lazy().select(out=build(pl.col("aset"), pl.col("bset"))).collect()


@plugin_required
def test_set_level_accessors_take_a_lone_contour() -> None:
    """`pairwise_iou` reads a single contour as a set of one.

    The mirror of every other accessor taking a set: one repack, used in both
    directions, so a column does not have to be reshaped to reach an accessor.
    """
    df = _contour_df()
    for expr in (
        pl.col("a").contour.pairwise_iou(pl.col("bset")),
        pl.col("aset").contour.pairwise_iou(pl.col("b")),
    ):
        assert_plan_equals_exec(df, expr)


@plugin_required
@pytest.mark.parametrize("name", sorted(POINT_CASES))
def test_point_accessors(name: str) -> None:
    assert_plan_equals_exec(_contour_df(), POINT_CASES[name]())


def _point_set_df() -> pl.DataFrame:
    """`_contour_df`'s point columns as point *sets* (``POINT_SET_SCHEMA``),
    same names, so the single-arity ``POINT_CASES`` sweep unchanged; their
    contour and bbox operands stay single, which a set broadcasts against."""
    pts = [{"x": 1.0, "y": 2.0}, {"x": 3.0, "y": 4.0}]
    return pl.DataFrame(
        {
            "pa": [None, pts, [], [{"x": 5.0, "y": 6.0}]],
            "pb": [
                {"x": 5.0, "y": 6.0},
                None,
                {"x": 1.0, "y": 1.0},
                {"x": 7.0, "y": 8.0},
            ],
            "a": [_square(0, 0, 10), _square(0, 0, 10), None, _square(2, 2, 6)],
            "ba": [{"x": 0.0, "y": 0.0, "width": 4.0, "height": 4.0}] * 4,
        },
        schema={
            "pa": POINT_SET_SCHEMA,
            "pb": POINT_SCHEMA,
            "a": CONTOUR_SCHEMA,
            "ba": BBOX_SCHEMA,
        },
    )


@plugin_required
@pytest.mark.parametrize("name", sorted(POINT_CASES))
def test_point_accessors_over_a_point_set(name: str) -> None:
    """Every `.point` accessor declares, and produces, `List(elem)` for a set,
    one value per point in input order — the contour arity rule."""
    series = assert_plan_equals_exec(_point_set_df(), POINT_CASES[name]())
    assert isinstance(series.dtype, pl.List), (
        f"{name} over a point-set column planned {series.dtype}, not a list"
    )


#: The `.point` accessors with a second point operand, which broadcast either way.
POINT_BROADCAST_CASES: dict[str, object] = {
    name: case
    for name, case in {
        "distance": lambda a, b: a.point.distance(b),
        "manhattan_distance": lambda a, b: a.point.manhattan_distance(b),
        "angle_to": lambda a, b: a.point.angle_to(b),
        "midpoint": lambda a, b: a.point.midpoint(b),
        "interpolate": lambda a, b: a.point.interpolate(b, t=0.25),
    }.items()
}


@plugin_required
@pytest.mark.parametrize("name", sorted(POINT_BROADCAST_CASES))
def test_point_broadcast_either_way(name: str) -> None:
    """A set on either side broadcasts against the other side's single point,
    each result keeping its operands' order (``angle_to``/``interpolate`` are
    not symmetric)."""
    build = POINT_BROADCAST_CASES[name]
    df = pl.DataFrame(
        {
            "s": [[{"x": 1.0, "y": 2.0}, {"x": 3.0, "y": 5.0}]],
            "p": [{"x": 4.0, "y": 6.0}],
        },
        schema={"s": POINT_SET_SCHEMA, "p": POINT_SCHEMA},
    )
    exploded = df.explode("s", empty_as_null=False)
    for left, right, by_row in (
        ("s", "p", build(pl.col("s"), pl.col("p"))),
        ("p", "s", build(pl.col("p"), pl.col("s"))),
    ):
        got = assert_plan_equals_exec(df, by_row).to_list()[0]
        want = (
            exploded.lazy()
            .select(build(pl.col(left), pl.col(right)))
            .collect()
            .to_series()
            .to_list()
        )
        assert got == want, f"{name}({left}, {right})"


@plugin_required
@pytest.mark.parametrize("name", sorted(POINT_BROADCAST_CASES))
def test_point_broadcast_refuses_a_set_on_both_sides(name: str) -> None:
    lf = pl.LazyFrame(
        {"s": [[{"x": 1.0, "y": 2.0}]], "t": [[{"x": 0.0, "y": 0.0}]]},
        schema={"s": POINT_SET_SCHEMA, "t": POINT_SET_SCHEMA},
    )
    with pytest.raises(Exception, match="both"):
        lf.select(POINT_BROADCAST_CASES[name](pl.col("s"), pl.col("t"))).collect()


@plugin_required
def test_a_point_set_measured_against_a_contour() -> None:
    """The reporter's case: several points per row against one contour."""
    square = [
        {"x": 0.0, "y": 0.0},
        {"x": 10.0, "y": 0.0},
        {"x": 10.0, "y": 10.0},
        {"x": 0.0, "y": 10.0},
    ]
    lf = pl.LazyFrame(
        {
            "c": [{"exterior": square, "holes": [], "is_closed": True}],
            "pts": [[{"x": 5.0, "y": 20.0}, {"x": 5.0, "y": 30.0}]],
        },
        schema={"c": CONTOUR_SCHEMA, "pts": POINT_SET_SCHEMA},
    )
    got = (
        lf.select(pl.col("pts").point.distance_to_contour(pl.col("c"))).collect().item()
    )
    assert got.to_list() == [10.0, 20.0]


@plugin_required
def test_point_coordinates_read_any_spelling() -> None:
    """`x()`/`y()` read the coordinate fields the plugin's point reader does,
    ``X``/``Y`` included."""
    lf = pl.LazyFrame({"p": [{"X": 1.0, "Y": 2.0}]})
    assert lf.select(pl.col("p").point.x()).collect().item() == 1.0
    assert lf.select(pl.col("p").point.y()).collect().item() == 2.0


@plugin_required
@pytest.mark.parametrize("name", sorted(BBOX_CASES))
def test_bbox_accessors(name: str) -> None:
    assert_plan_equals_exec(_contour_df(), BBOX_CASES[name]())


@plugin_required
def test_read_bytes_declares_binary(tmp_path) -> None:
    """``.cv.read_bytes()`` is a path column in, Binary out."""
    paths = []
    for i in range(2):
        p = tmp_path / f"f{i}.png"
        p.write_bytes(make_rect_png(8, 8, 3))
        paths.append(str(p))

    df = pl.DataFrame({"p": [None, *paths]}, schema={"p": pl.String})
    series = assert_plan_equals_exec(
        df, pl.col("p").cv.read_bytes(allowed_roots=[str(tmp_path)])
    )
    assert series.dtype == pl.Binary


@plugin_required
def test_null_first_is_not_special_for_the_accessors() -> None:
    """The same accessor over a leading null and a leading value must agree.

    These functions parse a struct column row by row, and three separate
    point-struct parsers exist in the Rust plugin with different missing-field
    behaviour. A leading null is where those differ soonest.
    """
    good = _square(0, 0, 10)
    leading_null = pl.DataFrame({"a": [None, good, good]}, schema={"a": CONTOUR_SCHEMA})
    leading_value = pl.DataFrame(
        {"a": [good, None, good]}, schema={"a": CONTOUR_SCHEMA}
    )

    for expr_name, build in (
        ("area", lambda: pl.col("a").contour.area()),
        ("centroid", lambda: pl.col("a").contour.centroid()),
        ("bounding_box", lambda: pl.col("a").contour.bounding_box()),
    ):
        first = assert_plan_equals_exec(leading_null, build(), name="o").dtype
        second = assert_plan_equals_exec(leading_value, build(), name="o").dtype
        assert first == second, (
            f"{expr_name}: leading-null column planned {first}, "
            f"leading-value column planned {second}"
        )


# ---------------------------------------------------------------------------
# Tagged inputs: every accessor accepts a polars-cv extension type
# ---------------------------------------------------------------------------

#: The struct columns of ``_contour_df`` and the extension type each one tags.
#: The set columns stay plain: a tag names one contour/point/box, not a list.
_TAGGED_COLUMNS = {
    "a": ContourType,
    "b": ContourType,
    "pa": PointType,
    "pb": PointType,
    "ba": BBoxType,
    "bb": BBoxType,
}

_GEOMETRY_CASES = {
    **{f".contour.{k}": v for k, v in CONTOUR_CASES.items()},
    **{f".point.{k}": v for k, v in POINT_CASES.items()},
    **{f".bbox.{k}": v for k, v in BBOX_CASES.items()},
}


def _tagged_contour_df() -> pl.DataFrame:
    df = _contour_df()
    return df.with_columns(
        pl.col(name).ext.to(cls()) for name, cls in _TAGGED_COLUMNS.items()
    )


def test_tagged_fixture_really_is_tagged() -> None:
    """Guard the guard: a fixture that silently lost its tags would make the
    sweep below compare plain input with plain input."""
    schema = _tagged_contour_df().schema
    for name, cls in _TAGGED_COLUMNS.items():
        assert isinstance(schema[name], cls), (name, schema[name])


@plugin_required
@pytest.mark.parametrize("name", sorted(_GEOMETRY_CASES))
def test_accessors_accept_tagged_inputs(name: str) -> None:
    """A tagged column computes exactly what its plain struct computes.

    Driven from the same case tables the completeness check pins, so a new
    accessor is swept with tagged inputs the moment it gets its parity case.
    Outputs are plain structs either way: tags are accepted on input, and
    only ``sink("tensor")`` emits one.
    """
    build = _GEOMETRY_CASES[name]
    tagged = assert_plan_equals_exec(_tagged_contour_df(), build())
    plain = assert_plan_equals_exec(_contour_df(), build())
    assert tagged.dtype == plain.dtype
    assert tagged.to_list() == plain.to_list()


@plugin_required
def test_a_tagged_contour_is_a_pipeline_source() -> None:
    """``source("contour")`` rasterizes a tagged contour like the plain one."""
    from polars_cv import Pipeline

    pipe = Pipeline().source("contour").rasterize(width=16, height=16)
    expr = pl.col("a").cv.pipe(pipe).sink("list")
    tagged = assert_plan_equals_exec(_tagged_contour_df(), expr)
    plain = assert_plan_equals_exec(_contour_df(), expr)
    assert tagged.to_list() == plain.to_list()


#: Arguments a pipeline op's own check refuses, for each op-backed accessor
#: with such a rule (``GeometryOp::check``).
_REFUSED_ARGS = {
    "offset": {"distance": float("inf")},
    "densify": {"max_segment_length": 0.0},
    "stroke": {"width": 0.0},
    "largest": {"k": 0},
}


def test_every_checked_op_backed_accessor_has_a_refused_case() -> None:
    """Guard the guard: every listed argument really is one the pipeline op
    refuses at build, so the comparison below compares two refusals."""
    from polars_cv import Pipeline

    for method, kwargs in _REFUSED_ARGS.items():
        with pytest.raises(ValueError):
            getattr(Pipeline().source("contour"), method)(**kwargs)


@plugin_required
@pytest.mark.parametrize("method", sorted(_REFUSED_ARGS))
def test_an_op_backed_accessor_refuses_at_build_as_its_op_does(method: str) -> None:
    """``.contour.<op>`` is the pipeline op's definition: a literal its check
    refuses is refused as the expression is written, not when it runs."""
    from polars_cv import Pipeline

    kwargs = _REFUSED_ARGS[method]
    with pytest.raises(ValueError) as pipeline:
        getattr(Pipeline().source("contour"), method)(**kwargs)
    reason = str(pipeline.value).split(": ")[-1]
    with pytest.raises(ValueError, match=reason[:30].replace("(", r"\(")):
        getattr(pl.col("c").contour, method)(**kwargs)


def _contour_operand_ops() -> list[dict]:
    """The lazy-only ops combining two contour sets, from the catalogue."""
    import json

    from polars_cv._lib import op_catalog

    return [
        op
        for op in json.loads(op_catalog())
        if op["visibility"] == "lazy_only"
        and [d["input"] for d in op["domains"]] == ["contour"]
    ]


def test_each_contour_set_operation_is_its_pipeline_op() -> None:
    """``.contour.union`` and the other set operations are the pipeline ops,
    not a second declaration of them: generated from the same catalogue entry
    (one doc text), with no geometry function of their own."""
    import json

    from polars_cv._lib import geom_catalog
    from polars_cv.lazy import LazyPipelineExpr

    ops = _contour_operand_ops()
    assert {op["python"] for op in ops} == {
        "union",
        "intersection",
        "difference",
        "symmetric_difference",
    }
    functions = {f["name"] for f in json.loads(geom_catalog())}
    for op in ops:
        name = op["python"]
        assert f"contour_{name}" not in functions, f"{name} is declared twice"
        # Both docstrings are rendered from the op's one catalogue text.
        summary = " ".join(op["doc"].split("\n\n")[1].split())
        for surface in (ContourNamespace, LazyPipelineExpr):
            assert summary in " ".join(getattr(surface, name).__doc__.split()), name


@plugin_required
def test_a_contour_set_operation_keeps_the_accessors_error_policy() -> None:
    """``on_error("null")`` nulls a row the op refuses (a line), as for every
    accessor; by default the row fails the expression."""
    lf = pl.LazyFrame(
        {"a": [_square(0, 0, 4), _open_line(6.0)], "b": [_square(2, 2, 4)] * 2},
        schema={"a": CONTOUR_SCHEMA, "b": CONTOUR_SCHEMA},
    )
    out = (
        lf.select(pl.col("a").contour.on_error("null").union(pl.col("b")))
        .collect()
        .to_series()
    )
    assert out.null_count() == 1 and out[0] is not None
    with pytest.raises(pl.exceptions.ComputeError, match="open contour"):
        lf.select(pl.col("a").contour.union(pl.col("b"))).collect()


@plugin_required
@pytest.mark.parametrize("operand", ["pa", "ba"])
def test_a_wrong_column_type_raises_under_every_error_policy(operand: str) -> None:
    """A column no row can be read as contours is the column's error: it
    raises under ``on_error("null")`` too, as every accessor's does, rather
    than nulling every row (the set ops run through a pipeline, whose contour
    source used to treat it as a row's error)."""
    from polars_cv import Pipeline

    df = _contour_df()
    for build in (
        lambda: pl.col("a").contour.on_error("null").union(pl.col(operand)),
        lambda: pl.col(operand).contour.on_error("null").union(pl.col("a")),
        lambda: (
            pl.col(operand)
            .cv.pipe(Pipeline().source("contour").on_error("null").offset(1.0))
            .sink()
        ),
    ):
        with pytest.raises(pl.exceptions.PolarsError, match="exterior"):
            df.lazy().select(build()).collect()


def test_a_set_operation_names_an_operand_that_is_not_an_expression() -> None:
    """``other`` is a column expression; anything else is refused by name."""
    with pytest.raises(TypeError, match=r"union\(other=\).*pl\.Expr"):
        pl.col("a").contour.union("b")


def test_a_set_operation_documents_the_accessor_it_is() -> None:
    """The generated accessor's docstring describes its own call: a contour
    column operand and an expression result, with no pipeline ``Domain:``."""
    doc = ContourNamespace.union.__doc__
    assert "Returns:" in doc and "Domain:" not in doc


@plugin_required
@pytest.mark.parametrize("name", sorted(set(BBOX_CASES) - BBOX_SET_LEVEL))
def test_bbox_accessors_over_a_box_set(name: str) -> None:
    """Every per-box `.bbox` accessor declares, and produces, `List(elem)` for
    a box-set column, as the contour and point accessors do."""
    sets = _contour_df().with_columns(ba=pl.col("baset"))
    series = assert_plan_equals_exec(sets, BBOX_CASES[name]())
    assert isinstance(series.dtype, pl.List), (
        f"{name} over a box-set column planned {series.dtype}, not a list"
    )
