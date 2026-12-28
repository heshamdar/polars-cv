"""Graphs the logical passes once got wrong, each held to what it returns
as written (every pass off): the same arrays, the same null rows, and the
same rows failing. Not the failure's words: a step moved or merged fails on
the same rows but may be named, or name the shape it met, differently.

Found by review and by a wider random search, not by the generator of the
time (``tests/_graph_fuzz.py``), which now draws these shapes too. One case
each, so a regression names what broke.
"""

from __future__ import annotations

from typing import Any

import polars as pl
import pytest

from polars_cv import OptFlags, Pipeline, Sink, this
from tests._rows import tall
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


def _rows(
    expr: Any, sinks: Any, flags: OptFlags, frame: pl.DataFrame | None = None
) -> list:
    frame = _frame() if frame is None else frame
    out = frame.lazy().select(o=expr.sink(sinks, opt_flags=flags)).collect()["o"]
    return out.struct.unnest().to_dicts() if out.dtype == pl.Struct else out.to_list()


def _same_optimized(expr: Any, sinks: Any, frame: pl.DataFrame | None = None) -> list:
    written = _rows(expr, sinks, OptFlags.none(), frame)
    assert _rows(expr, sinks, OptFlags.all(), frame) == written
    return written


def _fails(expr: Any, sinks: Any, flags: OptFlags, frame: pl.DataFrame) -> str:
    with pytest.raises(pl.exceptions.ComputeError) as raised:
        frame.lazy().select(o=expr.sink(sinks, opt_flags=flags)).collect()
    return str(raised.value).splitlines()[0]


def _same_failure(expr: Any, sinks: Any, frame: pl.DataFrame, match: str) -> None:
    """The graph fails as written, for ``match``, and fails optimized."""
    assert match in _fails(expr, sinks, OptFlags.none(), frame)
    _fails(expr, sinks, OptFlags.all(), frame)


def _whole() -> pl.DataFrame:
    """Three images and their per-row parameters: a null one, a refused one."""
    return _frame().with_columns(
        image=pl.col("other"),
        none=pl.lit(None, dtype=pl.Float64),
        negative=pl.lit(-1.0),
    )


OUTSIDE = {"top": 100, "left": 0, "height": 4, "width": 4}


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
    first = "other" if null_in == "image" else "image"
    # The null is the operand's: the column read first has none.
    frame = _frame().with_columns(pl.col("other").alias(first))
    frame = frame.with_columns(
        pl.when(pl.int_range(pl.len()) == 1).then(None).otherwise(first).alias(null_in)
    )
    assert frame[first].null_count() == 0 and frame[null_in].null_count() == 1
    expr = (
        _src(first, dtype="u8")
        .multiply(_src(null_in, dtype="u8"))
        .blur(this.width / 30)
    )
    rows = _same_optimized(expr, TENSOR, tall(frame))
    assert [row is None for row in rows[:3]] == [False, True, False]


def test_a_graph_changed_after_optimizing_is_optimized_again() -> None:
    """``set_output`` on an optimized graph kept the node ids optimizing had
    answered for the outputs as they were, and returned another node."""
    x = _src().alias("x")
    y = x.blur(1.0).alias("y")
    graph = y.graph({"x": "tensor", "y": "tensor"})
    graph.set_output("y", TENSOR)
    with pytest.raises(RuntimeError, match="optimization phase"):
        graph.to_expr()
    got = (
        _frame()
        .lazy()
        .select(o=graph.optimize(OptFlags.all()).to_expr())
        .collect()["o"]
        .to_list()
    )
    assert got == _rows(y, TENSOR, OptFlags.all())
    assert got != _rows(x, TENSOR, OptFlags.all())


@pytest.mark.parametrize("change", ["node", "alias", "output", "outputs"])
def test_any_change_to_an_optimized_graph_asks_for_optimizing_again(
    change: str,
) -> None:
    graph = _src().alias("x").graph({"x": "tensor"}).optimize(OptFlags.all())
    assert graph._opt_config
    node = next(iter(graph._nodes))
    if change == "node":
        graph.add_node("extra", Pipeline().invert(), input=node)
    elif change == "alias":
        graph.add_alias("again", node)
    elif change == "output":
        graph.set_output("x", TENSOR)
    else:
        graph.set_multi_output({"x": TENSOR})
    assert not graph._opt_config, "the engine toggles of the graph as it was"
    with pytest.raises(RuntimeError, match="optimization phase"):
        graph.to_expr()


def test_a_changed_graph_has_the_nodes_optimizing_dropped() -> None:
    """Optimizing kept only the nodes the outputs of the time read, so an
    output set afterwards on another alias named a node that was gone."""
    x = _src().alias("x")
    y = _src().blur(1.0).alias("y")
    graph = x.merge_pipe(y).graph({"x": "tensor"})
    graph.set_multi_output({"x": TENSOR, "y": TENSOR})
    with pytest.raises(RuntimeError, match="optimization phase"):
        graph.to_expr()
    got = (
        _frame()
        .lazy()
        .select(o=graph.optimize(OptFlags.all()).to_expr())
        .collect()["o"]
    )
    both = x.merge_pipe(y)
    assert got.struct.unnest().to_dicts() == _rows(
        both, {"x": TENSOR, "y": TENSOR}, OptFlags.all()
    )
    graph.set_output("y", TENSOR)
    got = (
        _frame()
        .lazy()
        .select(o=graph.optimize(OptFlags.none()).to_expr())
        .collect()["o"]
        .to_list()
    )
    assert got == _rows(y, TENSOR, OptFlags.none())


def test_a_step_that_fails_is_reached_before_a_later_null_parameter() -> None:
    """Fused into one node, every step was resolved before any ran, so a null
    parameter in a later step nulled the row where, as written, the earlier
    step had already failed."""
    expr = (
        _src()
        .pipe(Pipeline().crop(**OUTSIDE))
        .pipe(Pipeline().blur(pl.col("none")).on_null_param("null"))
    )
    _same_failure(expr, TENSOR, _whole(), "crop window 100..104")


def test_a_null_parameter_after_a_step_that_runs_still_nulls_the_row() -> None:
    """The other side of the two above: nothing before the null fails."""
    expr = (
        _src()
        .pipe(Pipeline().invert())
        .pipe(Pipeline().blur(pl.col("none")).on_null_param("null"))
    )
    assert _same_optimized(expr, TENSOR, _whole()) == [None, None, None]


def test_a_window_is_not_taken_ahead_of_a_table_a_value_may_be_past() -> None:
    """``apply_lut`` refuses a buffer holding a value past its table. Declared
    pointwise, it let a crop move ahead of it, and the value outside the
    window was never seen: the row returned where, as written, it raises."""
    table = [[float(i)] for i in range(16)]
    low = Pipeline().clamp(0, 15, out_dtype="u8").pad(bottom=4, value=255)
    window = {"top": 0, "left": 0, "height": 4, "width": 4}
    for after in (Pipeline().crop(**window), Pipeline().blur(1.0).crop(**window)):
        expr = _src(dtype="u8").pipe(low).pipe(Pipeline().apply_lut(table)).pipe(after)
        _same_failure(expr, TENSOR, _whole(), "value 255 is past the table")
    # A table with a row for every value refuses nothing.
    full = [[float(i % 7)] for i in range(256)]
    expr = _src(dtype="u8").pipe(Pipeline().apply_lut(full).crop(**window))
    _same_optimized(expr, TENSOR, _whole())


def test_sources_with_the_same_cloud_options_are_one_decode() -> None:
    """Sources were compared by how they print, and a map prints its keys in
    an order of its own: two equal sources were often two decodes, and the
    graph on the wire differed from run to run."""
    options = {f"aws_{key}": "x" for key in ("region", "endpoint_url", "a", "b", "c")}

    def read() -> Any:
        return pl.col("path").cv.pipe(
            Pipeline().source("file_path", cloud_options=options)
        )

    for _ in range(4):
        both = read().invert().alias("a").merge_pipe(read().grayscale().alias("b"))
        graph = both.graph({"a": "tensor", "b": "tensor"}).optimize(OptFlags.all())
        nodes = graph._physical_nodes()
        roots = [node for node in nodes.values() if "decode" in node["input"]]
        assert len(roots) == 1, f"{len(roots)} decodes of one source"


@pytest.mark.parametrize("step", ["filter", "pointwise"])
def test_a_window_is_not_taken_ahead_of_a_step_a_null_parameter_ends(step: str) -> None:
    """A null per-row parameter ends the row where its step stands. A window
    moved ahead of that step was reached first and refused the row instead."""
    before = (
        Pipeline().sharpen(strength=pl.col("none"))
        if step == "filter"
        else Pipeline().scale(pl.col("none"))
    )
    expr = _src(dtype="u8").pipe(before.on_null_param("null").crop(**OUTSIDE))
    assert _same_optimized(expr, TENSOR, _whole()) == [None, None, None]


@pytest.mark.parametrize("policy", ["raise", "null"])
def test_a_step_with_a_null_parameter_is_not_removed_as_a_no_op(policy: str) -> None:
    """A pad of no pixels is a no-op, but its per-row fill value was null: the
    row is null, or fails, at the pad. Identity elimination removed the pad
    and the row returned its image."""
    pad = Pipeline().pad(top=0, bottom=0, left=0, right=0, value=pl.col("none"))
    expr = _src(dtype="u8").pipe(pad.on_null_param(policy))
    if policy == "null":
        assert _same_optimized(expr, TENSOR, _whole()) == [None, None, None]
    else:
        _same_failure(expr, TENSOR, _whole(), "has a null value")


def test_a_window_is_not_taken_ahead_of_a_step_that_grows_its_input(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A step whose output holds more elements than its input is refused
    once that output is over the output budget. A window moved ahead of a
    gray-to-RGB conversion gave it a smaller input, and the row ran."""
    monkeypatch.setenv("POLARS_CV_MAX_OUTPUT_BYTES", "50000")
    frame = pl.DataFrame({"image": [make_image_png(200, 200, 1, seed=1)]})
    pipe = Pipeline().convert_color(from_space="gray", to_space="rgb")
    expr = _src().pipe(pipe.crop(top=0, left=0, height=10, width=10))
    _same_failure(expr, TENSOR, frame, "over the memory limit")
