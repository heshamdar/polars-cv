"""Ops on vectors: a hash, a histogram's counts and a measure are 1-D arrays.

An op that maps each value of a 1-D buffer, from that value or a statistic of
them all, maps a vector the same way and gives a vector back (its own contract
decides). Histogram buckets are structs, which no op reads.
"""

from __future__ import annotations

import io

import numpy as np
import polars as pl
import pytest
from PIL import Image

from polars_cv import Pipeline
from polars_cv._ops_generated import OP_DOMAINS, OP_FIELDS
from tests._op_cases import OP_CASES
from tests.conftest import plugin_required


def _png(seed: int) -> bytes:
    rng = np.random.default_rng(seed)
    out = io.BytesIO()
    Image.fromarray(rng.integers(0, 256, (40, 30, 3), np.uint8)).save(out, "PNG")
    return out.getvalue()


FRAME = pl.DataFrame({"i": [_png(0), _png(1)]})
SOURCE = Pipeline().source("image_bytes")

#: A vector of each kind the engine makes: a u8 buffer, a u64 one, and the
#: f64 list of a shape.
VECTORS = {
    "hash": (SOURCE.perceptual_hash(), "u8"),
    "counts": (SOURCE.histogram(bins=6, range=(0, 256), output="counts"), "u64"),
    "shape": (SOURCE.extract_shape(), "f64"),
}

#: The one-input ops the catalogue says keep a vector a vector.
VECTOR_OPS = sorted(
    op
    for op, case in OP_CASES.items()
    if case is not None
    and {"input": "vector", "output": "vector"} in OP_DOMAINS.get(op, [])
    and op != "assert_shape"
)


def test_the_sweep_sees_the_vector_ops() -> None:
    assert {"scale", "invert", "cast", "clamp", "normalize"} <= set(VECTOR_OPS)
    assert not {"blur", "flip", "resize", "normalize_preset"} & set(VECTOR_OPS)


@plugin_required
@pytest.mark.parametrize("kind", VECTORS)
@pytest.mark.parametrize("op", VECTOR_OPS)
def test_an_op_maps_a_vector_as_a_1d_buffer(op: str, kind: str) -> None:
    vector, dtype = VECTORS[kind]
    _, kwargs = OP_CASES[op]
    mapped = getattr(vector, op)(**kwargs)
    assert mapped.current_domain() == "vector"
    got = FRAME.lazy().select(v=pl.col("i").cv.pipe(mapped).sink()).collect()["v"]

    values = FRAME.lazy().select(v=pl.col("i").cv.pipe(vector).sink()).collect()
    as_buffer = getattr(Pipeline().source("list", dtype=dtype), op)(**kwargs)
    want = (
        values.lazy()
        .select(v=pl.col("v").cv.pipe(as_buffer).sink("list"))
        .collect()["v"]
    )
    assert got.dtype == want.dtype
    np.testing.assert_array_equal(
        got.explode().to_numpy(), want.explode().to_numpy(), strict=True
    )


#: The ops that combine a vector with a vector, but those on bits: a shape is
#: f64, which has none.
BINARY_OPS = sorted(
    op
    for op, params in OP_FIELDS.items()
    if params.get("other") == {"kind": "node"}
    and {"input": "vector", "output": "vector"} in OP_DOMAINS.get(op, [])
    and not op.startswith("bitwise_")
)


def test_the_sweep_sees_the_binary_ops() -> None:
    assert {"add", "subtract", "multiply", "divide", "maximum"} <= set(BINARY_OPS)


@plugin_required
@pytest.mark.parametrize("optimize", [True, False])
@pytest.mark.parametrize("op", BINARY_OPS)
def test_a_binary_op_reads_a_vector_in_either_form(op: str, optimize: bool) -> None:
    """A shape is a list of f64 and a mapped one a buffer: neither operand's
    form, nor a cast the optimizer drops as the identity, decides the result."""
    shape = pl.col("i").cv.pipe(VECTORS["shape"][0])
    mapped, cast = shape.scale(2.0), shape.cast("f64")
    pairs = {
        "list_list": (shape, shape),
        "list_buffer": (shape, mapped),
        "buffer_list": (mapped, shape),
        "cast_list": (cast, shape),
    }
    got = (
        FRAME.lazy()
        .select(
            **{
                name: getattr(a, op)(b).sink(opt_flags=optimize)
                for name, (a, b) in pairs.items()
            }
        )
        .collect()
    )
    values = FRAME.lazy().select(shape=shape.sink(), mapped=mapped.sink()).collect()
    as_buffer = {
        name: pl.col(name).cv.pipe(Pipeline().source("list", dtype="f64"))
        for name in ("shape", "mapped")
    }
    for name, (a, b) in {
        "list_list": ("shape", "shape"),
        "list_buffer": ("shape", "mapped"),
        "buffer_list": ("mapped", "shape"),
        "cast_list": ("shape", "shape"),
    }.items():
        want = (
            values.lazy()
            .select(v=getattr(as_buffer[a], op)(as_buffer[b]).sink("list"))
            .collect()
        )
        assert got[name].to_list() == want["v"].to_list(), name


@plugin_required
def test_a_histogram_normalizes_and_reduces_in_the_pipeline() -> None:
    counts, _ = VECTORS["counts"]
    out = (
        FRAME.lazy()
        .select(
            counts=pl.col("i").cv.pipe(counts).sink(),
            unit=pl.col("i").cv.pipe(counts.normalize(method="minmax")).sink(),
            most=pl.col("i").cv.pipe(counts.scale(0.5).reduce("max")).sink(),
        )
        .collect()
    )
    for n, unit, most in out.iter_rows():
        n = np.asarray(n, np.float64)
        np.testing.assert_allclose(unit, (n - n.min()) / (n.max() - n.min()), rtol=1e-6)
        assert most == n.max() / 2


@pytest.mark.parametrize("op", sorted(OP_DOMAINS))
def test_no_op_reads_buckets(op: str) -> None:
    assert all(d["input"] != "buckets" for d in OP_DOMAINS[op])


@pytest.mark.parametrize(
    "call",
    [
        lambda p: p.reduce("sum"),
        lambda p: p.scale(2.0),
        lambda p: p.resize(height=2, width=2),
    ],
)
def test_buckets_are_refused_where_the_op_is_written(call) -> None:
    """``reduce("sum")`` used to add edges, counts and shares together."""
    with pytest.raises(ValueError, match=r'in buckets domain.*output="counts"'):
        call(SOURCE.histogram(bins=4))
