"""``polars_cv.StreamingEngine``: its rows per morsel reach every query it
runs, and no other setting is left behind.

The size a query ran with is read from the plugin itself
(``_lib._take_max_split_rows``: the most rows one call ran).
"""

from __future__ import annotations

import gc
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import polars as pl
import pytest
from polars.testing import assert_frame_equal

import polars_cv
from polars_cv import Pipeline
from polars_cv._engine import _MORSEL_ROWS, _query_methods

from .conftest import plugin_required

ROWS = 600
PIPE = Pipeline().source("raw", dtype="u8")
VARIABLE = "POLARS_IDEAL_MORSEL_SIZE"


@pytest.fixture
def lf(tmp_path: Path) -> pl.LazyFrame:
    """A query over one row group, which is one morsel by default."""
    path = tmp_path / "rows.parquet"
    frame = pl.DataFrame({"b": [bytes([i % 256]) * 4 for i in range(ROWS)]})
    frame.write_parquet(path, row_group_size=ROWS)
    return pl.scan_parquet(path).select(pl.col("b").cv.pipe(PIPE).sink("blob"))


@pytest.fixture(autouse=True)
def _setting_is_put_back() -> Any:
    before = os.environ.get(VARIABLE)
    yield
    assert os.environ.get(VARIABLE) == before
    assert _MORSEL_ROWS._asked == []


def _largest_call(run: Callable[[], object]) -> int:
    import polars_cv._lib as lib

    lib._take_max_split_rows()
    run()
    return lib._take_max_split_rows()


def _batches(lf: pl.LazyFrame, engine: pl.Engine) -> pl.DataFrame:
    return pl.concat(list(lf.collect_batches(engine=engine)))


#: Every way Polars runs a query on an engine it is given.
RUNS: dict[str, Callable[[pl.LazyFrame, Any, Path], object]] = {
    "collect": lambda lf, e, _: lf.collect(engine=e),
    "collect_all": lambda lf, e, _: pl.collect_all([lf, lf.head(9)], engine=e),
    "collect_batches": lambda lf, e, _: _batches(lf, e),
    "execute": lambda lf, e, _: e.execute(lf, optimizations=pl.QueryOptFlags()),
    "sink_batches": lambda lf, e, _: lf.sink_batches(lambda _df: None, engine=e),
    "sink_csv": lambda lf, e, p: lf.select(pl.col("b").bin.size()).sink_csv(
        p / "o", engine=e
    ),
    "sink_ipc": lambda lf, e, p: lf.sink_ipc(p / "o", engine=e),
    "sink_ndjson": lambda lf, e, p: lf.select(pl.col("b").bin.size()).sink_ndjson(
        p / "o", engine=e
    ),
    "sink_parquet": lambda lf, e, p: lf.sink_parquet(p / "o", engine=e),
}
REFUSED = {"collect_async", "collect_all_async"}


def test_the_runs_are_every_method_polars_has() -> None:
    """A new one runs at the engine's size without being listed here; this says
    to look at whether it blocks until its query is done."""
    assert set(_query_methods()) == set(RUNS) | REFUSED


@plugin_required
@pytest.mark.parametrize("name", RUNS)
def test_every_run_has_the_engines_morsels(
    name: str, lf: pl.LazyFrame, tmp_path: Path
) -> None:
    run = RUNS[name]
    assert (
        0 < _largest_call(lambda: run(lf, polars_cv.StreamingEngine(8), tmp_path)) <= 8
    )
    # The next query has Polars' own size again.
    if pl.thread_pool_size() < 20:
        assert _largest_call(lambda: run(lf, pl.StreamingEngine(), tmp_path)) > 8


@plugin_required
def test_the_result_does_not_depend_on_the_engine(lf: pl.LazyFrame) -> None:
    want = lf.collect()
    assert_frame_equal(lf.collect(engine=polars_cv.StreamingEngine()), want)
    assert_frame_equal(_batches(lf, polars_cv.StreamingEngine(3)), want)


@plugin_required
def test_a_setting_of_the_users_is_put_back(lf: pl.LazyFrame) -> None:
    with pl.Config(streaming_chunk_size=50):
        assert (
            _largest_call(lambda: lf.collect(engine=polars_cv.StreamingEngine(2))) <= 2
        )
        assert os.environ[VARIABLE] == "50"
        assert 2 < _largest_call(lambda: lf.collect(engine=pl.StreamingEngine())) <= 50


def test_overlapping_queries_share_the_smallest_size() -> None:
    """Whatever order they end in, what was set before the first comes back:
    saving and restoring in each would leave the first one's size set."""
    seen = []
    steps = [("enter", 16), ("enter", 4), ("leave", 16), ("enter", 9), ("leave", 4)]
    for step, rows in [*steps, ("leave", 9)]:
        getattr(_MORSEL_ROWS, step)(rows)
        seen.append(os.environ.get(VARIABLE))
    assert seen == ["16", "4", "4", "4", "9", None]


@plugin_required
def test_the_size_is_held_while_batches_are_read(lf: pl.LazyFrame) -> None:
    batches = lf.collect_batches(chunk_size=50, engine=polars_cv.StreamingEngine(6))
    next(batches)
    assert os.environ[VARIABLE] == "6"
    # Left unread, it ends with the iterator.
    del batches
    gc.collect()
    assert VARIABLE not in os.environ


@plugin_required
def test_a_query_that_fails_puts_the_setting_back() -> None:
    bad = pl.LazyFrame({"b": [b"not a png"]}).select(
        pl.col("b").cv.pipe(Pipeline().source("image_bytes")).sink("blob")
    )
    engine = polars_cv.StreamingEngine()
    with pytest.raises(pl.exceptions.ComputeError):
        bad.collect(engine=engine)
    with pytest.raises(pl.exceptions.ComputeError):
        _batches(bad, engine)


def test_a_query_that_outlives_the_call_is_refused(lf: pl.LazyFrame) -> None:
    engine = polars_cv.StreamingEngine()
    for run in (
        lambda: lf.collect(engine=engine, background=True),
        lambda: lf.collect_async(engine=engine),
        lambda: pl.collect_all_async([lf], engine=engine),
    ):
        with pytest.raises(NotImplementedError, match="outlives the call"):
            run()


@pytest.mark.parametrize("rows", [0, -1, True, 2.0, "4", None])
def test_rows_is_a_positive_int(rows: Any) -> None:
    with pytest.raises(ValueError, match="at least 1"):
        polars_cv.StreamingEngine(rows)


def test_it_says_what_it_is() -> None:
    assert repr(polars_cv.StreamingEngine(8)) == "polars_cv.StreamingEngine(rows=8)"
