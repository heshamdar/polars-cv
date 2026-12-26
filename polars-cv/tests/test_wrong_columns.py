"""A column of a type that no row could be read from is refused as the query is
planned, naming what was expected: before a scan has read anything, and under
every ``on_error``, since a wrong column is not a column of missing rows."""

from __future__ import annotations

import polars as pl
import pytest

from polars_cv import Pipeline
from polars_cv._types import SourceFormat
from tests.conftest import plugin_required
from tests.test_schema_parity_namespaces import (
    BBOX_CASES,
    CONTOUR_CASES,
    CV_CASES,
    POINT_CASES,
    _contour_df,
    _image_df,
)

pytestmark = plugin_required

ACCESSORS = {
    f"{namespace}.{name}": (frame, case)
    for namespace, frame, cases in (
        ("cv", _image_df, CV_CASES),
        ("contour", _contour_df, CONTOUR_CASES),
        ("point", _contour_df, POINT_CASES),
        ("bbox", _contour_df, BBOX_CASES),
    )
    for name, case in cases.items()
}


def _planned(frame: pl.DataFrame, expr: pl.Expr) -> pl.Schema:
    return frame.lazy().select(expr).collect_schema()


@pytest.mark.parametrize("name", sorted(ACCESSORS))
def test_an_accessor_refuses_each_wrong_column(name: str) -> None:
    """Its own column and every operand, one at a time."""
    make, case = ACCESSORS[name]
    frame, expr = make(), case()
    _planned(frame, expr)
    for column in expr.meta.root_names():
        wrong = frame.with_columns(pl.lit(1.5).alias(column))
        with pytest.raises(pl.exceptions.PolarsError, match="got f64"):
            _planned(wrong, expr)


@pytest.mark.parametrize("name", sorted(n for n in ACCESSORS if n[:3] != "cv."))
def test_a_geometry_accessor_takes_a_column_of_nulls(name: str) -> None:
    make, case = ACCESSORS[name]
    expr = case()
    roots = expr.meta.root_names()
    nulls = make().with_columns(pl.lit(None).alias(column) for column in roots)
    out = nulls.lazy().select(o=expr).collect()["o"]
    assert out.null_count() == nulls.height or out.dtype == pl.Struct


#: Per source format, a column it cannot read.
WRONG_FOR: dict[str, pl.Series] = {
    "image_bytes": pl.Series([1.5]),
    "blob": pl.Series(["text"]),
    "raw": pl.Series(["text"]),
    "file_path": pl.Series([b"bytes"]),
    "list": pl.Series([1.5]),
    "array": pl.Series(["text"]),
    "contour": pl.Series(["text"]),
    "tensor": pl.Series([b"bytes"]),
    "auto": pl.Series([1.5]),
}


def _read(source: str) -> Pipeline:
    options = {"raw": {"dtype": "u8"}, "file_path": {"allowed_roots": ["*"]}}
    pipe = Pipeline().source(source, **options.get(source, {}))
    return pipe.rasterize(height=4, width=4) if source == "contour" else pipe


def test_every_source_has_a_wrong_column() -> None:
    assert set(WRONG_FOR) == {f.value for f in SourceFormat}


@pytest.mark.parametrize("on_error", ["raise", "null"])
@pytest.mark.parametrize("source", sorted(WRONG_FOR))
def test_a_source_refuses_a_wrong_column(source: str, on_error: str) -> None:
    frame = pl.DataFrame({"c": WRONG_FOR[source]})
    expr = pl.col("c").cv.pipe(_read(source).on_error(on_error)).sink("tensor")
    with pytest.raises(
        pl.exceptions.PolarsError, match="got (f64|str|binary)|dtype Float64"
    ):
        _planned(frame, expr)


@pytest.mark.parametrize(
    ("step", "expected"),
    [
        (lambda p: p.resize(height=pl.col("s"), width=4), "resize: height: .*numbers"),
        (
            lambda p: p.resize(height=4, width=4, filter=pl.col("n")),
            "resize: filter: .* String",
        ),
        (lambda p: p.flip(axes=[0], when=pl.col("n")), "flip: when: .* Boolean"),
        (lambda p: p.crop_box(pl.col("s")), "bbox"),
        (lambda p: p.crops(regions=pl.col("s"), height=4, width=4), "crops: regions"),
        (lambda p: p.label_reduce(pl.col("n")), "label_reduce: contours"),
    ],
)
def test_a_step_refuses_a_wrong_parameter_column(step, expected: str) -> None:
    frame = _image_df().with_columns(s=pl.lit("text"), n=pl.lit(3))
    pipe = Pipeline().source("image_bytes", dtype="u8").grayscale()
    sink = () if "label_reduce" in expected else ("tensor",)
    expr = pl.col("img").cv.pipe(step(pipe)).sink(*sink)
    with pytest.raises(pl.exceptions.PolarsError, match=expected):
        _planned(frame, expr)


def test_read_bytes_refuses_a_column_that_is_not_paths() -> None:
    frame = pl.DataFrame({"n": [1]})
    with pytest.raises(pl.exceptions.PolarsError, match="String column of paths"):
        _planned(frame, pl.col("n").cv.read_bytes(allowed_roots=["*"]))
