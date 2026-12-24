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

    Polars has one size for the process: its copy of an environment variable,
    made anew whenever any ``pl.Config`` context ends. So the size is held in
    the process's environment, where Polars finds it again, and not in
    ``os.environ``, which is what a context saves and puts back: none that
    overlaps a query leaves the size behind, and none takes it away, unless the
    user has set that size too, in the context or before it. Queries overlap as
    well, so the smallest size asked for holds until the last of them has ended,
    and then what ``os.environ`` says.
    """

    def __init__(self) -> None:
        # Reentrant: a garbage collection inside `apply` may run a `leave`.
        self._lock = threading.RLock()
        self._asked: list[int] = []
        self._changes = 0
        self._applying = False

    def enter(self, rows: int) -> None:
        with self._lock:
            self._asked.append(rows)
            self._changes += 1
            self.apply()

    def leave(self, rows: int) -> None:
        with self._lock:
            self._asked.remove(rows)
            self._changes += 1
            self.apply()

    def apply(self) -> None:
        """Give Polars the size the running queries ask for."""
        with self._lock:
            if self._applying:
                return  # The call this one interrupts goes round once more.
            self._applying = True
            try:
                seen = None
                while seen != self._changes:
                    seen = self._changes
                    rows = min(self._asked, default=None)
                    size = os.environ.get(_VARIABLE) if rows is None else str(rows)
                    if size is None:
                        os.unsetenv(_VARIABLE)
                    else:
                        os.putenv(_VARIABLE, size)
                    # Polars reads its variables again, and that is all: there
                    # is nothing in this to load.
                    pl.Config.load("{}")
            finally:
                self._applying = False

    @contextmanager
    def held(self, rows: int) -> Generator[None]:
        self.enter(rows)
        try:
            yield
        finally:
            self.leave(rows)


_MORSEL_ROWS = _MorselRows()


class _Batches:
    """A query's batches, its rows per morsel held until ``next`` has read the
    last, or until this is closed or dropped: an Arrow reader does not say when
    it is done."""

    def __init__(self, rows: int, start: Callable[[], Any]) -> None:
        _MORSEL_ROWS.enter(rows)
        self._leave = weakref.finalize(self, _MORSEL_ROWS.leave, rows)
        self._closed = False
        try:
            self._batches: Any = start()
        except BaseException:
            self._leave()
            raise

    def __iter__(self) -> _Batches:
        return self

    def __next__(self) -> pl.DataFrame:
        if self._leave.alive:
            # A context may have ended since the last batch, and put back a size
            # the user has set.
            _MORSEL_ROWS.apply()
        try:
            return next(self._batches)
        except BaseException:
            self._leave()
            raise

    def close(self) -> None:
        """Read no more batches, and give Polars its own size back. The query
        ends as it hands over its next batch: Polars has no way to stop it
        before."""
        self._batches = iter(())
        self._closed = True
        self._leave()

    def __enter__(self) -> _Batches:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def __arrow_c_stream__(self, requested_schema: object | None = None) -> object:
        if self._closed:
            msg = "StreamingEngine: these batches are closed; read them in their block"
            raise ValueError(msg)
        # Polars' own, which does not keep `self`. One made here would, and run
        # Python in the query's threads: a reader that holds the interpreter
        # lock, as arro3 does, would wait for it for ever.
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
    ``collect_batches`` holds it until a loop has read the last batch. To stop
    before that, or to give the batches to an Arrow reader, which does not say
    when it is done, use a ``with`` block, which closes them after an error too:
    ``with lf.collect_batches(engine=engine) as batches: ...``. A query closed
    early ends at its next batch; one that sorts, groups or joins does that
    first, at Polars' own size. A ``sink_delta`` that merges runs its query after
    it returns, at that size as well.

    It is for the query that runs the images. A morsel costs a few
    microseconds, nothing to an image and a lot to a number: a group-by of two
    million plain rows takes 0.4 s, not 3 ms, so join and aggregate large
    tables in a query of their own. Polars has one morsel size for the
    process, so a query that runs at the same time under another engine gets
    the smaller size too, and a process started meanwhile inherits it. Leave
    ``pl.Config.set_streaming_chunk_size`` alone beside it: a ``pl.Config``
    context that ends while the query runs would put that size back.

    A morsel is never larger than a row group, but a row group is read whole:
    write image files with a few hundred rows to each
    (``write_parquet(row_group_size=...)``).

    Args:
        rows: Rows per morsel. Fewer for outputs of over 0.7 MB each: the
            fastest size keeps a morsel's output under 8 MiB.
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

    def __init__(self, rows: int = 12, *, monitoring: bool | None = None) -> None:
        if isinstance(rows, bool) or not isinstance(rows, int) or rows < 1:
            msg = f"StreamingEngine: rows must be an int of at least 1, got {rows!r}"
            raise ValueError(msg)
        super().__init__(monitoring=monitoring)
        self.rows = rows

    def __repr__(self) -> str:
        return f"polars_cv.StreamingEngine(rows={self.rows})"

    def collect_batches(self, lf: pl.LazyFrame, **kwargs: Any) -> Any:
        """As ``pl.StreamingEngine``'s."""
        run = super().collect_batches
        return _Batches(self.rows, lambda: run(lf, **kwargs))


def _outlives(name: str) -> NotImplementedError:
    return NotImplementedError(
        f"polars_cv.StreamingEngine does not run {name}: the query may outlive the "
        "call, and Polars has one morsel size for the whole process. Use a blocking "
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


def _wrapped(name: str, method: Callable[..., Any]) -> Callable[..., Any]:
    """`method` at the engine's size, if it returns when its query is done: the
    ones known to, and any new sink. Any other this Polars has is refused, not
    left to run at the default size."""
    blocks = name in {"collect", "collect_all", "execute"} or name.startswith("sink_")
    return (_held if blocks else _refused)(name, method)


for _name, _method in _query_methods().items():
    if _name not in vars(StreamingEngine):
        setattr(StreamingEngine, _name, _wrapped(_name, _method))
