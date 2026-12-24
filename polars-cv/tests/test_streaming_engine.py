"""``polars_cv.StreamingEngine``: its rows per morsel reach every query it
runs, and no setting is left behind, whatever runs or ends meanwhile.

The size a query ran with is read from the plugin itself
(``_lib._take_max_split_rows``: the most rows one call ran).
"""

from __future__ import annotations

import gc
import os
import subprocess
import sys
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import polars as pl
import pytest
from polars.testing import assert_frame_equal

import polars_cv
from polars_cv import Pipeline
from polars_cv._engine import _MORSEL_ROWS, _query_methods, _wrapped

from .conftest import plugin_required

#: Many times any thread count: Polars gives each thread a part of a row group.
ROWS = 4800
PIPE = Pipeline().source("raw", dtype="u8")
VARIABLE = "POLARS_IDEAL_MORSEL_SIZE"


@pytest.fixture
def lf(tmp_path: Path) -> pl.LazyFrame:
    """A query over one row group, a morsel to each thread by default."""
    path = tmp_path / "rows.parquet"
    frame = pl.DataFrame({"b": [bytes([i % 256]) * 4 for i in range(ROWS)]})
    frame.write_parquet(path, row_group_size=ROWS)
    return pl.scan_parquet(path).select(pl.col("b").cv.pipe(PIPE).sink("blob"))


@pytest.fixture(autouse=True)
def _setting_is_put_back() -> Any:
    with pytest.MonkeyPatch.context() as environment:
        environment.delenv(VARIABLE, raising=False)
        yield
        assert _MORSEL_ROWS._asked == []
        assert VARIABLE not in os.environ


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
    """A new one that is no sink is refused; this says to look at whether it
    blocks until its query is done."""
    assert set(_query_methods()) == set(RUNS) | REFUSED


def test_a_method_not_known_to_block_is_refused() -> None:
    def collect_slices(self: pl.StreamingEngine, lf: pl.LazyFrame) -> None:
        raise AssertionError("ran, at whatever size")

    with pytest.raises(NotImplementedError, match="collect_slices: the query may"):
        _wrapped("collect_slices", collect_slices)(polars_cv.StreamingEngine(), None)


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
    assert _largest_call(lambda: run(lf, pl.StreamingEngine(), tmp_path)) > 8


@plugin_required
def test_the_result_does_not_depend_on_the_engine(lf: pl.LazyFrame) -> None:
    want = lf.collect()
    assert_frame_equal(lf.collect(engine=polars_cv.StreamingEngine()), want)
    assert_frame_equal(_batches(lf, polars_cv.StreamingEngine(3)), want)


def _rows_of_the_next_query(lf: pl.LazyFrame) -> int:
    """The size a query under Polars' own engine runs with now."""
    return _largest_call(lambda: lf.collect(engine=pl.StreamingEngine()))


@plugin_required
def test_a_setting_of_the_users_is_put_back(lf: pl.LazyFrame) -> None:
    with pl.Config(streaming_chunk_size=50):
        assert (
            _largest_call(lambda: lf.collect(engine=polars_cv.StreamingEngine(2))) <= 2
        )
        assert os.environ[VARIABLE] == "50"
        assert 2 < _rows_of_the_next_query(lf) <= 50


@pytest.fixture
def given(monkeypatch: pytest.MonkeyPatch) -> list[str | None]:
    """Every size given to Polars, in order; `None` for its own."""
    sizes: list[str | None] = []
    put, unset = os.putenv, os.unsetenv

    def putenv(name: Any, value: Any) -> None:
        if name == VARIABLE:
            sizes.append(value)
        put(name, value)

    def unsetenv(name: Any) -> None:
        if name == VARIABLE:
            sizes.append(None)
        unset(name)

    monkeypatch.setattr(os, "putenv", putenv)
    monkeypatch.setattr(os, "unsetenv", unsetenv)
    return sizes


def test_overlapping_queries_share_the_smallest_size(given: list[str | None]) -> None:
    """Whatever order they end in, Polars' own size comes back: saving and
    restoring in each would leave the first one's set."""
    steps = [("enter", 16), ("enter", 4), ("leave", 16), ("enter", 9), ("leave", 4)]
    for step, rows in [*steps, ("leave", 9)]:
        getattr(_MORSEL_ROWS, step)(rows)
    assert given == ["16", "4", "4", "4", "9", None]


def test_a_query_that_ends_while_the_size_is_given_is_not_forgotten(
    given: list[str | None], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A garbage collection inside the giving may drop another query's batches."""
    read_again = pl.Config.load

    def collect_and_read_again(state: str) -> None:
        if len(given) == 3:
            _MORSEL_ROWS.leave(16)
        read_again(state)

    monkeypatch.setattr(pl.Config, "load", collect_and_read_again)
    _MORSEL_ROWS.enter(16)
    _MORSEL_ROWS.enter(4)
    _MORSEL_ROWS.leave(4)
    assert given == ["16", "4", "16", None]


@plugin_required
def test_the_size_is_held_while_batches_are_read(lf: pl.LazyFrame) -> None:
    batches = lf.collect_batches(chunk_size=50, engine=polars_cv.StreamingEngine(6))
    next(batches)
    assert _rows_of_the_next_query(lf) <= 6
    # Left unread, it ends with the iterator.
    del batches
    gc.collect()
    assert _rows_of_the_next_query(lf) > 6


@plugin_required
def test_batches_left_unread_are_closed(lf: pl.LazyFrame) -> None:
    engine = polars_cv.StreamingEngine(6)
    with pytest.raises(KeyError) as kept:
        with lf.collect_batches(chunk_size=50, engine=engine) as batches:
            for _ in batches:
                raise KeyError("the loop's")
    assert _rows_of_the_next_query(lf) > 6, f"held after {kept}"
    assert list(batches) == []
    with pytest.raises(ValueError, match="these batches are closed"):
        pl.DataFrame(batches)


@pytest.fixture
def files(tmp_path: Path) -> pl.LazyFrame:
    """A query over many files: each starts with the size Polars has by then,
    and by default is one morsel of 40 rows, or a few on many threads."""
    frame = pl.DataFrame({"b": [bytes([i]) * 4096 for i in range(40)]})
    for i in range(80):
        frame.write_parquet(tmp_path / f"{i:02}.parquet")
    return pl.scan_parquet(tmp_path / "*.parquet").select(
        pl.col("b").cv.pipe(PIPE.scale(1.5).adjust_gamma(1.1)).sink("blob")
    )


def _print_in_a_context(what: object = "a frame") -> None:
    """Which ends by having Polars read its settings from the environment."""
    with pl.Config(tbl_rows=5):
        str(what)


@contextmanager
def _contexts_come_and_go() -> Iterator[None]:
    """In another thread, for as long as the block runs."""
    stop = threading.Event()

    def churn() -> None:
        while not stop.is_set():
            _print_in_a_context()

    thread = threading.Thread(target=churn)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join()


@plugin_required
@pytest.mark.parametrize("run", ["collect", "collect_batches", "sink_parquet"])
def test_a_config_context_does_not_take_a_running_querys_size(
    run: str, files: pl.LazyFrame, tmp_path: Path
) -> None:
    with _contexts_come_and_go():
        rows = _largest_call(
            lambda: RUNS[run](files, polars_cv.StreamingEngine(8), tmp_path)
        )
    assert 0 < rows <= 8
    assert _rows_of_the_next_query(files) > 8


@plugin_required
def test_a_loop_may_print_each_batch_in_a_context(files: pl.LazyFrame) -> None:
    def loop() -> None:
        for batch in files.collect_batches(engine=polars_cv.StreamingEngine(8)):
            _print_in_a_context(batch)

    assert _largest_call(loop) <= 8


@plugin_required
def test_each_batch_gives_the_size_again(
    lf: pl.LazyFrame, given: list[str | None]
) -> None:
    """A context that ended meanwhile has put back a size of the user's own."""
    engine = polars_cv.StreamingEngine(6)
    with pl.Config(streaming_chunk_size=50):
        with lf.collect_batches(chunk_size=50, engine=engine) as batches:
            for _ in range(2):
                given.clear()
                next(batches)
                assert given == ["6"]
        assert given == ["6", "50"]


@plugin_required
def test_a_config_context_that_overlaps_a_query_leaves_nothing_behind(
    lf: pl.LazyFrame,
) -> None:
    """It saves the settings as it is entered and puts them back as it is left."""
    batches = lf.collect_batches(chunk_size=50, engine=polars_cv.StreamingEngine(6))
    next(batches)
    with pl.Config(tbl_rows=5):
        list(batches)
    assert _rows_of_the_next_query(lf) > 6


@plugin_required
def test_a_context_that_sets_the_size_may_end_before_the_query(
    files: pl.LazyFrame,
) -> None:
    """It takes the size out of the environment, and Polars' with it."""

    def run() -> None:
        with pl.Config(streaming_chunk_size=20):
            batches = files.collect_batches(
                engine=polars_cv.StreamingEngine(8), lazy=True
            )
        list(batches)

    assert _largest_call(run) <= 8
    assert _rows_of_the_next_query(files) > 8


@plugin_required
def test_a_setting_made_while_a_query_runs_holds_after_it(lf: pl.LazyFrame) -> None:
    with pl.Config():
        batches = lf.collect_batches(chunk_size=50, engine=polars_cv.StreamingEngine(6))
        next(batches)
        pl.Config.set_streaming_chunk_size(50)
        list(batches)
        assert 6 < _rows_of_the_next_query(lf) <= 50


@plugin_required
@pytest.mark.filterwarnings("ignore:illegal value")
@pytest.mark.parametrize("value", ["1e5", "-5", "many"])
def test_a_setting_polars_cannot_read_is_polars_to_judge(
    value: str, lf: pl.LazyFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    """It warns, and runs at its own size; the engine's queries at theirs."""
    monkeypatch.setenv(VARIABLE, value)
    assert _largest_call(lambda: lf.collect(engine=polars_cv.StreamingEngine(8))) <= 8
    assert _rows_of_the_next_query(lf) > 8


@plugin_required
def test_an_arrow_reader_has_the_size_while_the_batches_live(
    files: pl.LazyFrame,
) -> None:
    """``sink_delta`` reads its batches so."""
    want = files.collect()

    def run() -> None:
        batches = files.collect_batches(engine=polars_cv.StreamingEngine(8))
        assert_frame_equal(pl.DataFrame(batches), want)

    assert _largest_call(run) <= 8
    assert _rows_of_the_next_query(files) > 8


_READS_WITH_THE_LOCK = """
import ctypes, polars as pl, polars_cv
query = pl.LazyFrame({"a": range(100)}).select(pl.col("a") + 1)
capsule = (batches := query.collect_batches(
    engine=polars_cv.StreamingEngine(8))).__arrow_c_stream__()
pointer = ctypes.PYFUNCTYPE(ctypes.c_void_p, ctypes.py_object, ctypes.c_char_p)(
    ("PyCapsule_GetPointer", ctypes.pythonapi))
stream = (ctypes.c_void_p * 5).from_address(pointer(capsule, b"arrow_array_stream"))
get_next = ctypes.PYFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p)(stream[1])
array = (ctypes.c_int64 * 10)()
assert get_next(ctypes.addressof(stream), ctypes.addressof(array)) == 0
assert array[0] > 0
"""


def test_an_arrow_reader_may_hold_the_interpreter_lock() -> None:
    """As arro3 does. ``PYFUNCTYPE`` keeps the lock in the call, so a query that
    needed Python for its batches would hang here."""
    run = [sys.executable, "-c", _READS_WITH_THE_LOCK]
    out = subprocess.run(run, capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr


@plugin_required
def test_a_query_that_fails_puts_the_setting_back() -> None:
    bad = pl.LazyFrame({"b": [b"not a png"]}).select(
        pl.col("b").cv.pipe(Pipeline().source("image_bytes")).sink("blob")
    )
    engine = polars_cv.StreamingEngine()
    with pytest.raises(pl.exceptions.ComputeError):
        bad.collect(engine=engine)
    # Its batches kept, as a loop's variable is.
    batches = bad.collect_batches(engine=engine)
    with pytest.raises(pl.exceptions.ComputeError):
        next(batches)
    assert _MORSEL_ROWS._asked == []
    # One that does not even start, its error still at hand.
    with pytest.raises(OverflowError) as kept:
        bad.collect_batches(chunk_size=-1, engine=engine)
    assert _MORSEL_ROWS._asked == [], kept


def test_a_query_that_outlives_the_call_is_refused(lf: pl.LazyFrame) -> None:
    engine = polars_cv.StreamingEngine()
    for run in (
        lambda: lf.collect(engine=engine, background=True),
        lambda: lf.collect_async(engine=engine),
        lambda: pl.collect_all_async([lf], engine=engine),
    ):
        with pytest.raises(NotImplementedError, match="outlive the call"):
            run()


@pytest.mark.parametrize("rows", [0, -1, True, 2.0, "4", None])
def test_rows_is_a_positive_int(rows: Any) -> None:
    with pytest.raises(ValueError, match="at least 1"):
        polars_cv.StreamingEngine(rows)


def test_it_says_what_it_is() -> None:
    assert repr(polars_cv.StreamingEngine(8)) == "polars_cv.StreamingEngine(rows=8)"
