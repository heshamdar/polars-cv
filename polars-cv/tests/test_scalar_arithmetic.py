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
from polars.testing import assert_series_equal

from polars_cv import OptFlags, Pipeline
from polars_cv._ops_generated import OP_DOMAINS
from polars_cv.lazy import LazyPipelineExpr
from tests._op_cases import OP_CASES
from tests._rows import tall
from tests.conftest import plugin_required

VALUES = [[3.0, -1.5, 4.25], [0.0, 2.0, 0.5]]
PL_DTYPES = {
    "u8": pl.UInt8,
    "i8": pl.Int8,
    "i32": pl.Int32,
    "u64": pl.UInt64,
    "i64": pl.Int64,
}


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
    out = frame.lazy().select(v=got.sink()).collect()["v"]
    sums = [float(np.sum(v)) for v in VALUES]
    one = pl.LazyFrame({"s": [[s] for s in sums]})
    want = (
        one.select(
            v=getattr(pl.col("s").cv.pipe(Pipeline().source("list")), op)(
                **kwargs
            ).sink("list")
        )
        .collect()["v"]
        .list.first()
    )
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
    out = tall(_frame()).lazy().select(v=getattr(a, op)(b).sink()).collect()["v"]
    want = [fn(np.sum(x), np.max(y)) for x, y in zip(VALUES, _frame()["b"].to_list())]
    np.testing.assert_array_equal(out.head(2).to_numpy(), np.asarray(want, np.float64))


#: Integers for scalars: some that wrap or saturate, and for 64 bits some whose
#: results an f64 rounds.
INTEGERS = {
    "u8": [0, 127, 200],
    "i8": [-128, 5, 127],
    "i32": [-7, 2**31 - 1],
    "u64": [5, 2**53, 2**63],
    "i64": [-(2**63), 2**53],
}


@plugin_required
@pytest.mark.parametrize("dtype", INTEGERS)
@pytest.mark.parametrize("op", SCALAR_OPS)
def test_an_op_maps_an_integer_scalar_as_a_one_value_buffer(
    op: str, dtype: str
) -> None:
    """In its own dtype, there and in the column: neither by way of an f64."""
    _, kwargs = OP_CASES[op]
    frame = pl.LazyFrame(
        {"a": [[v] for v in INTEGERS[dtype]]}, schema={"a": pl.List(PL_DTYPES[dtype])}
    )
    one = pl.col("a").cv.pipe(Pipeline().source("list", dtype=dtype))
    try:
        got = getattr(one.reduce("max").cast(dtype), op)(**kwargs)
    except ValueError:
        return  # Refused where it is built: the test above holds how.
    out = frame.select(v=got.sink(opt_flags=OptFlags.none())).collect()["v"]
    want = (
        frame.select(v=getattr(one, op)(**kwargs).sink("list"))
        .collect()["v"]
        .list.first()
    )
    assert_series_equal(out, want, check_exact=True)


#: Ops on a scalar cast to an integer dtype, each giving another value of the
#: same number in f64.
CAST_SCALARS = {
    "u8 to i8 wraps": (Pipeline().reduce("max").cast("u8"), Pipeline().cast("i8"), -56),
    "i32 invert": (Pipeline().reduce("min").cast("i32"), Pipeline().invert(), -128),
    "u8 gamma": (
        Pipeline().reduce("max").cast("u8"),
        Pipeline().adjust_gamma(1.5).cast("f32"),
        177.12,
    ),
}


@plugin_required
@pytest.mark.parametrize("name", CAST_SCALARS)
def test_a_scalar_keeps_its_dtype_from_node_to_node(name: str) -> None:
    """However the graph is cut into nodes: one fused pipeline, one with every
    pass off, and one whose cast scalar is an output of its own."""
    first, then, want = CAST_SCALARS[name]
    frame = pl.LazyFrame({"a": [[127, 200]]}, schema={"a": pl.List(pl.UInt8)})
    image = pl.col("a").cv.pipe(Pipeline().source("list", dtype="u8"))
    cast = image.pipe(first).alias("cast")
    value = cast.pipe(then).alias("value")
    got = [
        frame.select(o=value.sink()).collect()["o"][0],
        frame.select(o=value.sink(opt_flags=OptFlags.none())).collect()["o"][0],
        frame.select(o=cast.merge_pipe(value).sink()).collect()["o"][0]["value"],
    ]
    assert got == pytest.approx([want] * 3, abs=0.01)


@plugin_required
@pytest.mark.parametrize(
    ("dtype", "x", "y"), [("u8", 127, 200), ("i64", 2**53, 1), ("u64", 2**63, 1)]
)
@pytest.mark.parametrize(
    "op", ["add", "subtract", "multiply", "blend", "bitwise_and", "bitwise_or"]
)
def test_two_cast_scalars_combine_as_one_value_buffers(
    op: str, dtype: str, x: int, y: int
) -> None:
    """In their own dtype: 127 + 200 in f64 is no u8, and was null."""
    lists = pl.List(PL_DTYPES[dtype])
    frame = pl.LazyFrame({"a": [[x]], "b": [[y]]}, schema={"a": lists, "b": lists})
    a, b = (pl.col(c).cv.pipe(Pipeline().source("list", dtype=dtype)) for c in "ab")
    left, right = (one.reduce("max").cast(dtype) for one in (a, b))
    buffers = getattr(a, op)(b).sink("list")
    one = getattr(left, op)(right).sink()
    row = frame.select(buffers=buffers, one=one).collect()
    assert row["one"].to_list() == row["buffers"][0].to_list()


@plugin_required
def test_a_cast_scalar_is_a_column_of_that_dtype() -> None:
    out = (
        _frame()
        .lazy()
        .select(v=_lazy("a").reduce("count").cast("u32").sink())
        .collect()
    )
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
