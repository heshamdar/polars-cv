"""``StreamingEngine``: Polars' streaming engine, a few images to a morsel."""

from __future__ import annotations

import inspect
import os
import threading
import weakref
from collections.abc import Callable, Generator
from contextlib import contextmanager
from functools import wraps
from typing import Any

import polars as pl

_VARIABLE = "POLARS_IDEAL_MORSEL_SIZE"


class _MorselRows:
    """Polars' rows per morsel, lowered while queries that ask for it run.

    Polars has one setting for the process and reads it as each source starts.
    Queries overlap, so none saves and restores it on its own: one that ended
    late would put back another's. The smallest size asked for holds until the
    last of them has ended, and then what was set before the first.
    """

    def __init__(self) -> None:
        # Reentrant: a garbage collection inside `enter` may run a `leave`.
        self._lock = threading.RLock()
        self._asked: list[int] = []
        self._before: int | None = None

    def enter(self, rows: int) -> None:
        with self._lock:
            if not self._asked:
                before = os.environ.get(_VARIABLE)
                self._before = int(before) if before else None
            self._asked.append(rows)
            pl.Config.set_streaming_chunk_size(min(self._asked))

    def leave(self, rows: int) -> None:
        with self._lock:
            self._asked.remove(rows)
            pl.Config.set_streaming_chunk_size(min(self._asked, default=self._before))

    @contextmanager
    def held(self, rows: int) -> Generator[None]:
        self.enter(rows)
        try:
            yield
        finally:
            self.leave(rows)


_MORSEL_ROWS = _MorselRows()


class _Batches:
    """A query's batches, its rows per morsel held until the last is out, or
    until this is dropped."""

    def __init__(self, rows: int, start: Callable[[], Any]) -> None:
        _MORSEL_ROWS.enter(rows)
        self._leave = weakref.finalize(self, _MORSEL_ROWS.leave, rows)
        try:
            self._batches = start()
        except BaseException:
            self._leave()
            raise

    def __iter__(self) -> _Batches:
        return self

    def __next__(self) -> pl.DataFrame:
        try:
            return next(self._batches)
        except BaseException:
            self._leave()
            raise

    def __arrow_c_stream__(self, requested_schema: object | None = None) -> object:
        return self._batches.__arrow_c_stream__(requested_schema)


class StreamingEngine(pl.StreamingEngine):
    """
    Polars' streaming engine, with its own number of rows per morsel.

    Polars sizes a morsel by rows, 100,000 of them, which suits numbers. Of
    images that is a whole Parquet row group in one call, whose outputs are all
    held until its last row is done. A few rows to a morsel take a fraction of
    the memory and are as fast or faster, whatever the images' sizes: an image
    takes far longer than starting a morsel does. Results are the same.

    Pass it wherever Polars takes an engine: ``collect``, ``collect_all``,
    ``collect_batches`` and the ``sink_*`` methods. Background and async
    collects are refused: they outlive the call that would hold the size.

    It is for the query that runs the images. A morsel costs a few
    microseconds, nothing to an image and a lot to a number: a group-by of two
    million plain rows takes 0.4 s, not 3 ms, so join and aggregate large
    tables in a query of their own. Polars has one morsel size for the
    process, so a query that runs at the same time under another engine gets
    the smaller size too.

    A morsel is never larger than a row group, but a row group is read whole:
    write image files with a few hundred rows to each
    (``write_parquet(row_group_size=...)``).

    Args:
        rows: Rows per morsel. Fewer for outputs of many megabytes each.
        monitoring: As ``pl.StreamingEngine``'s.

    Example:
        ```python
        >>> engine = polars_cv.StreamingEngine()
        >>> thumbs = pl.scan_parquet("images.parquet").select(
        ...     pl.col("image").cv.pipe(pipe).sink("jpeg")
        ... )
        >>> thumbs.sink_parquet("thumbs.parquet", engine=engine)
        ```
    """

    def __init__(self, rows: int = 16, *, monitoring: bool | None = None) -> None:
        if isinstance(rows, bool) or not isinstance(rows, int) or rows < 1:
            msg = f"StreamingEngine: rows must be an int of at least 1, got {rows!r}"
            raise ValueError(msg)
        super().__init__(monitoring=monitoring)
        self.rows = rows

    def __repr__(self) -> str:
        return f"polars_cv.StreamingEngine(rows={self.rows})"

    def collect_batches(self, *args: Any, **kwargs: Any) -> Any:
        """As ``pl.StreamingEngine``'s."""
        start = super().collect_batches
        return _Batches(self.rows, lambda: start(*args, **kwargs))


def _outlives(name: str) -> NotImplementedError:
    return NotImplementedError(
        f"polars_cv.StreamingEngine does not run {name}: the query outlives the call, "
        "and Polars has one morsel size for the whole process. Use a blocking "
        "collect, or pl.Config.set_streaming_chunk_size for every query"
    )


def _refused(name: str, method: Callable[..., Any]) -> Callable[..., Any]:
    @wraps(method)
    def run(self: StreamingEngine, *args: Any, **kwargs: Any) -> Any:
        raise _outlives(name)

    return run


def _held(name: str, method: Callable[..., Any]) -> Callable[..., Any]:
    @wraps(method)
    def run(self: StreamingEngine, *args: Any, **kwargs: Any) -> Any:
        if kwargs.get("background"):
            raise _outlives(f"{name}(background=True)")
        with _MORSEL_ROWS.held(self.rows):
            return method(self, *args, **kwargs)

    return run


def _query_methods() -> dict[str, Callable[..., Any]]:
    """Every public method of Polars' engine: each runs a query."""
    members = inspect.getmembers(pl.StreamingEngine, inspect.isfunction)
    return {name: method for name, method in members if not name.startswith("_")}


# Whatever methods this Polars has, so that a new sink is not left at the
# default size.
for _name, _method in _query_methods().items():
    if _name.endswith("_async"):
        setattr(StreamingEngine, _name, _refused(_name, _method))
    elif _name not in vars(StreamingEngine):
        setattr(StreamingEngine, _name, _held(_name, _method))
