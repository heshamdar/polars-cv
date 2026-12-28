"""``numpy_batch``: a tensor column's rows as one array.

The oracle is the array it replaces, ``np.stack(numpy_from_column(column))``, over
every layout a sink writes: packed, transposed, flipped, of any dtype, streamed
in many chunks, and sliced.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from polars_cv import (
    Pipeline,
    StreamingEngine,
    numpy_batch,
    numpy_from_column,
    set_row_parallelism,
)

from .conftest import make_image_png, plugin_required

pytestmark = plugin_required


def _frame(rows: int = 40, height: int = 11, width: int = 7) -> pl.DataFrame:
    images = [make_image_png(height, width, 3, seed=i) for i in range(rows)]
    return pl.DataFrame({"img": images}, schema={"img": pl.Binary})


SOURCE = Pipeline().source("image_bytes", dtype="u8")
PIPELINES = {
    "decoded": SOURCE,
    "channels first": SOURCE.transpose(axes=[2, 0, 1]),
    "turned and flipped": SOURCE.transpose(axes=[1, 0, 2]).flip(axes=[0, 1]),
    "gray": SOURCE.grayscale(),
    "f32, channels first": SOURCE.cast("f32").scale(0.5).transpose(axes=[2, 0, 1]),
    "f64": SOURCE.cast("f64"),
    "i16": SOURCE.cast("i16"),
    "f16, channels first": SOURCE.cast("f32").scale(0.5).transpose(axes=[2, 0, 1]),
    "no pixels": SOURCE.crop(height=0),
}


def _column(
    pipe: Pipeline, frame: pl.DataFrame, morsel: int | None = None, **sink: str
) -> pl.Series:
    """The pipeline's column from the lane's engine, or in chunks of ``morsel`` rows."""
    query = frame.lazy().select(x=pl.col("img").cv.pipe(pipe).sink("tensor", **sink))
    if morsel is None:
        return query.collect()["x"]
    return query.collect(engine=StreamingEngine(rows=morsel))["x"]


@pytest.mark.parametrize("morsel", [None, 3])
@pytest.mark.parametrize("name", PIPELINES)
def test_it_is_the_stack_of_the_rows(name: str, morsel: int | None) -> None:
    sink = {"dtype": "f16"} if name.startswith("f16") else {}
    column = _column(PIPELINES[name], _frame(), morsel, **sink)
    batch, expected = numpy_batch(column), np.stack(numpy_from_column(column))
    assert (batch.dtype, batch.shape) == (expected.dtype, expected.shape)
    np.testing.assert_array_equal(batch, expected)
    assert batch.flags.c_contiguous and batch.flags.writeable and batch.flags.owndata


def test_a_slice_and_a_single_row_are_their_own_rows() -> None:
    column = _column(PIPELINES["channels first"], _frame(), 3)
    for part in (column[5:23], column[38:], column.gather([30, 2, 2])):
        expected = np.stack(numpy_from_column(part))
        np.testing.assert_array_equal(numpy_batch(part), expected)


def test_it_does_not_need_the_pool() -> None:
    column = _column(PIPELINES["f32, channels first"], _frame())
    before = set_row_parallelism(False)
    try:
        batch = numpy_batch(column)
    finally:
        set_row_parallelism(before)
    np.testing.assert_array_equal(batch, np.stack(numpy_from_column(column)))


def test_rows_that_do_not_stack_are_refused() -> None:
    frame = pl.concat([_frame(2), _frame(1, height=12)])
    with pytest.raises(
        ValueError, match=r"one shape and dtype, got \[11, 7, 3\] uint8"
    ):
        numpy_batch(_column(SOURCE, frame))
    # Nor if the first has no pixels, and so nothing to copy.
    crop = SOURCE.crop(height=pl.col("img").cum_count().cast(pl.Int64) - 1)
    with pytest.raises(
        ValueError, match=r"got \[0, 7, 3\] uint8 and \[1, 7, 3\] uint8"
    ):
        numpy_batch(_column(crop, _frame(2)))
    null = pl.concat([_frame(2), pl.DataFrame({"img": [None]}, schema=frame.schema)])
    with pytest.raises(ValueError, match="null row"):
        numpy_batch(_column(SOURCE, null))
    with pytest.raises(ValueError, match="a row or more"):
        numpy_batch(_column(SOURCE, _frame(1)).clear())
    with pytest.raises(TypeError, match="numpy_batch reads"):
        numpy_batch(pl.Series("x", [b"abc"]))


def test_a_struct_that_describes_other_memory_is_refused() -> None:
    storage = _column(SOURCE, _frame(3)).ext.storage()
    fields = storage.struct.unnest()
    beyond = fields.with_columns(offset=pl.lit(1 << 20, pl.UInt64))
    with pytest.raises(ValueError, match="row 0 of 3"):
        numpy_batch(beyond.to_struct("x"))
