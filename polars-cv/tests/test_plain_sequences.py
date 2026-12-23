"""A sequence argument of plain numbers reaches the wire in one pass.

``_encode_field`` visits a sequence element by element, each of which may be
an expression. ``_plain`` skips that walk where nothing needs it, and must
change nothing: the element-by-element walk (``_plain`` answering ``None``)
is the reference for the wire a value writes and for the error it raises.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import polars as pl
import pytest

from polars_cv import OptFlags, Pipeline, pipeline

from ._plan_view import exprs_of, op_json
from .conftest import plugin_required

if TYPE_CHECKING:
    from collections.abc import Callable

pytestmark = plugin_required

_TABLE = [[v, 255 - v] for v in range(256)]

#: Values for ``apply_lut(table, out_dtype="f32")``: taken by the fast path,
#: and every shape of thing it must leave to the walk or refuse alike.
_TABLES: dict[str, object] = {
    "ints": _TABLE,
    "tuples": tuple(tuple(row) for row in _TABLE),
    "floats": [[0.5], [-0.0], [1e30]],
    "mixed int and float": [[0, 0.5]],
    "bools": [[True], [False]],
    "nan": [[float("nan")]],
    "infinite": [[float("inf")], [1.0]],
    "int past f64": [[10**400]],
    "numpy scalars": [[np.uint8(3)], [np.float32(0.25)]],
    "numpy rows": [np.array([1, 2]), np.array([3, 4])],
    "u8 array": np.array(_TABLE, dtype=np.uint8),
    "i64 array": np.array(_TABLE),
    "f16 array": np.array([[0.1], [2.5]], dtype=np.float16),
    "f32 array": np.array([[0.1], [2.5]], dtype=np.float32),
    "bool array": np.array([[True], [False]]),
    "nan array": np.array([[np.nan], [1.0]]),
    "column-major array": np.asfortranarray(np.array(_TABLE)),
    "empty rows": np.empty((3, 0)),
    "empty": [],
    "flat": [1, 2],
    "flat array": np.array([1, 2]),
    "too deep": [[[1]]],
    "too deep array": np.ones((2, 1, 1)),
    "ragged": [[1], [2, 3]],
    "strings": [["a"]],
    "none": [[None]],
    "string array": np.array([["a"]]),
    "expression": [[pl.col("v")], [2]],
    "expression beside a long row": [[1, 2], [pl.col("v"), 3]],
}


def _outcome(build: "Callable[[], Pipeline]") -> tuple[object, ...]:
    """The wire and slots *build* writes, or the error it raises."""
    try:
        built = build()
    except Exception as e:
        return (type(e), str(e))
    return (op_json(built, 0), [str(e) for e in exprs_of(built)])


@pytest.mark.parametrize("name", _TABLES)
def test_the_fast_path_writes_what_the_walk_writes(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    def build() -> Pipeline:
        source = Pipeline().source("array", dtype="u8")
        return source.apply_lut(_TABLES[name], out_dtype="f32")  # type: ignore[arg-type]

    fast = _outcome(build)
    monkeypatch.setattr(pipeline, "_plain", lambda value, depth: None)
    assert fast == _outcome(build)


@pytest.mark.parametrize(
    "table", [_TABLE, np.array(_TABLE), np.array(_TABLE, dtype=np.float32)]
)
def test_a_plain_table_is_not_walked(
    table: object, monkeypatch: pytest.MonkeyPatch
) -> None:
    walked: list[object] = []
    encode = pipeline._encode_field

    def counting(p: Pipeline, value: object, ty: dict, where: str) -> object:
        walked.append(value)
        return encode(p, value, ty, where)

    monkeypatch.setattr(pipeline, "_encode_field", counting)
    Pipeline().source("array", dtype="u8").apply_lut(table, out_dtype="f32")  # type: ignore[arg-type]
    # The source's `dtype`, the table itself and `out_dtype`: no row, no entry.
    assert len(walked) == 3


def test_a_graph_is_written_to_json_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """``check()`` and the plugin call take one JSON text; a changed graph is
    written again."""
    from polars_cv._graph import PipelineGraph

    writes: list[int] = []
    to_dict = PipelineGraph._to_dict

    def counting(self: PipelineGraph) -> dict:
        writes.append(1)
        return to_dict(self)

    monkeypatch.setattr(PipelineGraph, "_to_dict", counting)
    lazy = pl.col("v").cv.pipe(Pipeline().source("array", dtype="u8"))
    graph = lazy.graph("list")
    graph.to_expr()
    assert len(writes) == 1
    before = graph._to_json()
    graph.set_output(lazy._node_id, "blob")
    graph.optimize(OptFlags.all()).to_expr()
    assert graph._to_json() != before
