"""Graphs the logical passes once got wrong, each held to what it returns
as written (every pass off).

Found by review and by a wider random search, not by the generator of the
time (``tests/_graph_fuzz.py``), which now draws these shapes too. One case
each, so a regression names what broke.
"""

from __future__ import annotations

from typing import Any

import polars as pl
import pytest

from polars_cv import OptFlags, Pipeline, Sink, this
from tests.conftest import make_image_png, plugin_required

pytestmark = plugin_required

TENSOR = Sink("tensor", {"compact": True})


def _frame() -> pl.DataFrame:
    images: list[bytes | None] = [make_image_png(40, 36, 3, seed=s) for s in (1, 2, 3)]
    other = images[::-1]
    images[1] = None
    return pl.DataFrame({"image": images, "other": other})


def _src(column: str = "image", **settings: Any) -> Any:
    return pl.col(column).cv.pipe(Pipeline().source("image_bytes", **settings))


def _rows(expr: Any, sinks: Any, flags: OptFlags) -> list:
    out = _frame().select(o=expr.sink(sinks, opt_flags=flags))["o"]
    return out.struct.unnest().to_dicts() if out.dtype == pl.Struct else out.to_list()


def _same_optimized(expr: Any, sinks: Any) -> list:
    written = _rows(expr, sinks, OptFlags.none())
    assert _rows(expr, sinks, OptFlags.all()) == written
    return written


def test_a_window_moved_into_a_shared_prefix_is_not_grown_again() -> None:
    """Sharing put the two branches' pointwise prefix, and the window hoisted
    through it, in a node of its own; the branch then saw a filter with no
    window before it and grew one every round."""
    src = _src().pipe(Pipeline().invert())
    window = {"top": 2, "left": 2, "height": 8, "width": 8}
    a = src.pipe(Pipeline().blur(1.0).crop(**window)).alias("a")
    b = src.pipe(Pipeline().invert().blur(1.0).crop(**window)).alias("b")
    _same_optimized(a.merge_pipe(b), {"a": TENSOR, "b": TENSOR})


@pytest.mark.parametrize("filters", [16, 23])
def test_a_window_crosses_a_long_run_of_filters(filters: int) -> None:
    """One filter a round, against a fixed number of rounds, refused the
    graph."""
    pipe = Pipeline().source("image_bytes")
    for _ in range(filters):
        pipe = pipe.blur(0.5)
    expr = pl.col("image").cv.pipe(pipe.crop(top=10, left=10, height=4, width=4))
    _same_optimized(expr, TENSOR)


def test_a_window_crosses_filters_and_pointwise_ops_in_turn() -> None:
    """A round for each filter the pointwise pushdown must clear first."""
    pipe = Pipeline().source("image_bytes")
    for _ in range(20):
        pipe = pipe.blur(0.5).invert()
    expr = pl.col("image").cv.pipe(pipe.crop(top=10, left=10, height=4, width=4))
    _same_optimized(expr, TENSOR)


def test_a_later_round_does_not_reuse_a_shared_nodes_id() -> None:
    """A node sharing made in one round kept its id in the next, where a new
    one was given the same."""
    src = _src(dtype="u8")
    window = {"top": 2, "left": 2, "height": 8, "width": 8}
    p = src.pipe(Pipeline().pad(top=0, bottom=0, left=0, right=0)).alias("p")
    x2 = p.pipe(Pipeline().flip(axes=[0]).crop(**window).blur(1.0)).alias("x2")
    x4 = p.pipe(Pipeline().flip(axes=[0]).grayscale().crop(**window)).alias("x4")
    x3 = src.pipe(Pipeline().flip(axes=[0])).alias("x3")
    _same_optimized(
        p.merge_pipe(x2, x4, x3), dict.fromkeys(["p", "x2", "x4", "x3"], TENSOR)
    )


def test_a_vector_and_a_buffer_exchanged_are_two_values() -> None:
    """``hash ^ pixels`` is a vector and ``pixels ^ hash`` a buffer: one node
    for both gave one of them the other's domain, and its sink refused."""
    src = _src(dtype="u8")
    digest = src.perceptual_hash(hash_size=64)
    pixels = src.pipe(Pipeline().resize(height=1, width=8).grayscale().reshape([8]))
    x = digest.bitwise_xor(pixels).alias("x")
    y = pixels.bitwise_xor(digest).alias("y")
    rows = _same_optimized(x.merge_pipe(y), {"x": Sink.array(shape=[8]), "y": "list"})
    assert rows[0]["x"] == rows[0]["y"]


def test_parameters_that_differ_in_the_sign_of_zero_are_two_values() -> None:
    base = _src(dtype="u8").cast("f32")
    pads = {"top": 1, "bottom": 0, "left": 0, "right": 0}
    a = base.pipe(Pipeline().pad(**pads, value=0.0)).alias("a")
    b = base.pipe(Pipeline().pad(**pads, value=-0.0)).alias("b")
    rows = _same_optimized(a.merge_pipe(b), {"a": "blob", "b": "blob"})
    assert rows[0]["a"] != rows[0]["b"], "the two pads wrote the same bytes"


@pytest.mark.parametrize("null_in", ["image", "other"])
def test_a_null_operand_nulls_the_row_before_a_step_reading_this(null_in: str) -> None:
    """Fused into one node, the step after the binary op was resolved before
    the op ran, and a null operand left ``this`` no shape to read: the row
    raised where, as written, it is null."""
    first, second = ("other", "image") if null_in == "image" else ("image", "other")
    expr = (
        _src(first, dtype="u8").multiply(_src(second, dtype="u8")).blur(this.width / 30)
    )
    rows = _same_optimized(expr, TENSOR)
    assert [row is None for row in rows] == [False, True, False]


def test_a_graph_changed_after_optimizing_is_optimized_again() -> None:
    """``set_output`` on an optimized graph kept the node ids optimizing had
    answered for the outputs as they were, and returned another node."""
    x = _src().alias("x")
    y = x.blur(1.0).alias("y")
    graph = y.graph({"x": "tensor", "y": "tensor"})
    graph.set_output("y", TENSOR)
    with pytest.raises(RuntimeError, match="optimization phase"):
        graph.to_expr()
    got = _frame().select(o=graph.optimize(OptFlags.all()).to_expr())["o"].to_list()
    assert got == _rows(y, TENSOR, OptFlags.all())
    assert got != _rows(x, TENSOR, OptFlags.all())
