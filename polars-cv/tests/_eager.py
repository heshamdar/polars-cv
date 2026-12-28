"""No eager query of the plugin in the suite, unless a test asks for one by name.

Polars runs every eager ``DataFrame`` method on its in-memory engine, whatever
engine the user or the test lane chose (since 1.44; before that the choice
covered eager calls too). So a test that queries the plugin eagerly runs in
memory in *both* lanes, a whole chunk to a plugin call, and what only streaming
shows (a morsel boundary, a batch's own row number) never reaches it. Two thirds
of the plugin tests had left the streaming lane that way without one of them
failing.

The suite therefore queries lazily, ``lf.select(...).collect()``, and the lane
picks the engine. :func:`install`, called by ``conftest.py``, wraps the method
that eager frame methods end in, ``LazyFrame._collect_eager``, and fails the
test whose eager query runs the plugin. :func:`eager_call` lets a block through
and says what it needs that for. A block in which nothing of the kind ran fails
as well: a test must not claim to be about eager calls once its query has
become a lazy one.

Limits: a query is the plugin's when the plan polars prints names the plugin's
library. Two eager calls evaluate an expression another way and are not seen,
``DataFrame.n_unique(subset=)`` and the ``select=`` of ``pl.align_frames``. In a
thread of a test's own the refusal is only a warning. And a child process does
not load ``conftest.py``: what does not run here, ``_eager_scan.py`` reads.
"""

from __future__ import annotations

import functools
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from polars_cv._plugin import plugin_path

REFUSAL = (
    "an eager query runs the plugin: polars collects it in memory in every lane, "
    "so streaming never sees it. Query lazily, `lf.select(...).collect()`; if the "
    "test is about eager calls, say so with `tests._eager.eager_call(why)`"
)


@dataclass
class _Permit:
    why: str
    used: bool = False


#: The open :func:`eager_call` blocks. The process's, not a thread's: a test may
#: make its eager calls from threads of its own.
_open: list[_Permit] = []
#: Whether :func:`install` ran here: without it nothing sees a permit used.
_installed = False


@contextmanager
def eager_call(why: str) -> Iterator[None]:
    """Let the plugin run eagerly in this block, for the reason *why*."""
    permit = _Permit(why)
    _open.append(permit)
    try:
        yield
    finally:
        _open.remove(permit)
    if _installed and not permit.used:
        pytest.fail(f"nothing in eager_call({why!r}) runs the plugin eagerly")


@functools.lru_cache(maxsize=1)
def _library() -> str | None:
    """The plugin's library as every plan ends its path, ``None`` if not built."""
    try:
        path = Path(plugin_path())
    except ImportError:
        return None
    return str(Path(path.parent.name) / path.name)


def runs_the_plugin(query: pl.LazyFrame) -> bool:
    library = _library()
    if library is None:
        return False
    try:
        plan = query.explain(optimized=False)
    except Exception as refusal:  # it fails in planning, and says on what
        plan = str(refusal)
    return library in plan or "the plugin failed with message" in plan


def install() -> None:
    """Refuse eager plugin queries in this process from here on."""
    global _installed
    collect = getattr(pl.LazyFrame, "_collect_eager", None)
    if collect is None:
        raise RuntimeError(
            f"polars {pl.__version__} has no LazyFrame._collect_eager: find what "
            "its eager DataFrame methods collect through and guard that instead"
        )

    @functools.wraps(collect)
    def guarded(self: pl.LazyFrame, *args: Any, **kwargs: Any) -> pl.DataFrame:
        if runs_the_plugin(self):
            if not _open:
                pytest.fail(REFUSAL)
            for permit in _open:
                permit.used = True
        return collect(self, *args, **kwargs)

    pl.LazyFrame._collect_eager = guarded  # type: ignore[method-assign]
    _installed = True
