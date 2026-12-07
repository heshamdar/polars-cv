"""Arithmetic on scalars: a reduction's value is a pipeline value like any other.

A value-by-value op (pointwise, shape preserved: its own contract decides) maps
a scalar as it maps each pixel, and a binary op combines two scalars, so
``inter.divide(union.add_constant(eps))`` is computed in the graph and stays
lazy. A scalar meets only a scalar, and an op that reads neighbours, channels
or a shape refuses one where the pipeline is built.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from polars_cv import Pipeline
from polars_cv._ops_generated import OP_DOMAINS
from polars_cv.lazy import LazyPipelineExpr
from tests._op_cases import OP_CASES
from tests.conftest import plugin_required

VALUES = [[3.0, -1.5, 4.25], [0.0, 2.0, 0.5]]


def _frame() -> pl.DataFrame:
    return pl.DataFrame({"a": VALUES, "b": [[1.0, 1.0, 2.0], [0.5, 0.0, 0.25]]})


def _lazy(column: str) -> LazyPipelineExpr:
    return pl.col(column).cv.pipe(Pipeline().source("list"))


def _reads_a_scalar(op: str) -> bool:
    return any(d["input"] == "scalar" for d in OP_DOMAINS[op])


#: The one-input ops the catalogue says read a scalar, with their call.
SCALAR_OPS = sorted(
    op
    for op, case in OP_CASES.items()
    if case is not None and op in OP_DOMAINS and _reads_a_scalar(op)
)


def test_the_sweep_sees_the_scalar_ops() -> None:
    assert {"add_constant", "scale", "cast", "neg", "abs"} <= set(SCALAR_OPS), (
        SCALAR_OPS
    )


@plugin_required
@pytest.mark.parametrize("op", SCALAR_OPS)
def test_an_op_maps_a_scalar_as_a_one_value_buffer(op: str) -> None:
    """On a scalar, the op's value is its value on a one-value buffer of the
    same number, and its column the planned dtype; or it is refused where it
    is built, as on a buffer with no axes to read."""
    _, kwargs = OP_CASES[op]
    frame = _frame()
    scalar = _lazy("a").reduce("sum")
    try:
        got = getattr(scalar, op)(**kwargs)
    except ValueError as e:
        assert "Shape requirement" in str(e) or "shape" in str(e).lower(), (op, e)
        return
    assert got.current_domain() == "scalar"
    out = frame.select(v=got.sink())["v"]
    sums = [float(np.sum(v)) for v in VALUES]
    one = pl.DataFrame({"s": [[s] for s in sums]})
    want = one.select(
        v=getattr(pl.col("s").cv.pipe(Pipeline().source("list")), op)(**kwargs).sink(
            "list"
        )
    )["v"].list.first()
    np.testing.assert_array_equal(
        out.cast(pl.Float64).to_numpy(), want.cast(pl.Float64).to_numpy()
    )
    assert out.dtype == want.dtype, (op, out.dtype, want.dtype)


@plugin_required
@pytest.mark.parametrize(
    ("op", "fn"),
    [
        ("add", np.add),
        ("subtract", np.subtract),
        ("multiply", np.multiply),
        ("divide", np.divide),
        ("maximum", np.maximum),
        ("minimum", np.minimum),
    ],
)
def test_two_scalars_combine(op: str, fn) -> None:
    a, b = _lazy("a").reduce("sum"), _lazy("b").reduce("max")
    out = _frame().select(v=getattr(a, op)(b).sink())["v"]
    want = [fn(np.sum(x), np.max(y)) for x, y in zip(VALUES, _frame()["b"].to_list())]
    np.testing.assert_array_equal(out.to_numpy(), np.asarray(want, np.float64))


@plugin_required
def test_a_cast_scalar_is_a_column_of_that_dtype() -> None:
    out = _frame().select(v=_lazy("a").reduce("count").cast("u32").sink())
    assert out.schema["v"] == pl.UInt32
    assert out["v"].to_list() == [3, 3]


class TestRefusals:
    @pytest.mark.parametrize("side", ["left", "right"])
    def test_a_scalar_meets_only_a_scalar(self, side: str) -> None:
        scalar, buffer = _lazy("a").reduce("sum"), _lazy("b")
        a, b = (scalar, buffer) if side == "left" else (buffer, scalar)
        with pytest.raises(ValueError, match="a scalar combines only with a scalar"):
            a.add(b)

    def test_a_vector_is_not_a_scalar(self) -> None:
        with pytest.raises(ValueError, match="a scalar combines only with a scalar"):
            _lazy("a").reduce("sum").add(_lazy("b").extract_shape())

    def test_an_op_reading_neighbours_refuses_a_scalar(self) -> None:
        with pytest.raises(ValueError, match="in scalar domain"):
            _lazy("a").reduce("sum").blur(sigma=1.0)

    def test_an_op_reading_channels_refuses_a_scalar(self) -> None:
        with pytest.raises(ValueError, match="Shape requirement"):
            _lazy("a").reduce("sum").channel_swap(order=[0])
