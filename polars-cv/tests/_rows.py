"""The rows of one plugin call: how an error names one, and frames that give a
call several.

A plugin sees the rows polars passes in one call: a chunk of the frame in
memory, a morsel under the streaming engine. It cannot know a batch's offset in
the frame, so an error names the row within its batch and says how many rows
that batch has: ``(row 11 of 12 in this batch)``. When the batch is the whole
frame the number is the frame's row.
"""

from __future__ import annotations

import re
from typing import TypeVar

import polars as pl

#: A row reference, as ``polars-cv/src/row_ref.rs`` renders it.
ROW = re.compile(r"\(row (\d+) of (\d+) in this batch\)")


def assert_names_row(message: str, row: int, frame_rows: int) -> None:
    """*message* names one row, consistently with the frame's *row* failing.

    On every engine the row is within its batch and the batch within the
    frame; a batch of the whole frame names the frame's own row.
    """
    hits = [(int(i), int(n)) for i, n in ROW.findall(message)]
    assert len(hits) == 1, f"expected one row reference in {message!r}"
    ((index, batch),) = hits
    assert 0 <= index < batch <= frame_rows, message
    if batch == frame_rows:
        assert index == row, message


Frame = TypeVar("Frame", pl.DataFrame, pl.LazyFrame)


def tall(frame: Frame) -> Frame:
    """*frame*, repeated until a streaming query gives each call two rows or more.

    Streaming cuts a frame into as many calls as there are threads, so one of a
    few rows reaches the plugin row by row, and what goes wrong between the rows
    of a call cannot show. The first rows are the frame's own.
    """
    rows = frame.lazy().collect()
    times = -(-2 * pl.thread_pool_size() // rows.height)
    repeated = pl.concat([rows] * times, rechunk=True)
    return repeated if isinstance(frame, pl.DataFrame) else repeated.lazy()
