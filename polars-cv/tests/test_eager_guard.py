"""An eager query of the plugin is refused, wherever the suite can see one.

Polars runs eager frame methods in memory whatever the engine affinity says, so
an eager plugin query leaves the streaming lane without a sign of it. Where the
suite runs the query, ``tests/_eager.py`` (installed by ``conftest.py``) refuses
it; what does not run there (guides, docstrings, scripts, programs for a child
process, tests no lane runs) is read by ``tests/_eager_scan.py``. A wanted eager
call says why: ``eager_call(why)`` in a test, ``# eager: <why>`` elsewhere.
"""

from __future__ import annotations

import os
import textwrap
from collections.abc import Callable, Iterable
from pathlib import Path

import polars as pl
import pytest

from polars_cv import Pipeline, show_images

from . import _eager
from ._discovery import (
    REPO_ROOT,
    agent_docs,
    doc_pages,
    doc_scripts,
    example_files,
    package_modules,
    repo_file,
    requires_checkout,
    script_files,
    suite_files,
)
from ._doc_tables import python_fences
from ._eager import eager_call
from ._eager_scan import child_programs, docstring_blocks, eager_queries
from .conftest import make_test_png, plugin_required

pytestmark = pytest.mark.structural


# --- Where the suite runs it -------------------------------------------------


def _images() -> pl.DataFrame:
    return pl.DataFrame({"img": [make_test_png(4, 4)] * 2, "key": [1, 2]})


#: The ways an eager frame evaluates an expression, bar the two that
#: ``_eager.py`` names as its limits.
EAGER: dict[str, Callable[[pl.DataFrame, pl.Expr], object]] = {
    "select": lambda df, w: df.select(w),
    "with_columns": lambda df, w: df.with_columns(w=w),
    "filter": lambda df, w: df.filter(w > 2),
    "remove": lambda df, w: df.remove(w > 2),
    "sort": lambda df, w: df.sort(w),
    "top_k": lambda df, w: df.top_k(1, by=w),
    "bottom_k": lambda df, w: df.bottom_k(1, by=w),
    "select_seq": lambda df, w: df.select_seq(w),
    "with_columns_seq": lambda df, w: df.with_columns_seq(w=w),
    "unique": lambda df, w: df.unique(subset=w),
    "group_by": lambda df, w: df.group_by(w).len(),
    "group_by().agg": lambda df, w: df.group_by("key").agg(w.sum()),
    "rolling().agg": lambda df, w: df.rolling("key", period="2i").agg(w.sum()),
    "join": lambda df, w: df.join(df, left_on=w, right_on=w),
    "join_where": lambda df, w: df.join_where(df, w > pl.col("key_right")),
    "pl.select": lambda df, w: pl.select(pl.lit(df["img"]).cv.width()),
}


@plugin_required
@pytest.mark.parametrize("way", EAGER)
def test_an_eager_plugin_query_is_refused(way: str) -> None:
    df, width = _images(), pl.col("img").cv.width()
    with pytest.raises(pytest.fail.Exception, match="an eager query runs the plugin"):
        EAGER[way](df, width)
    with eager_call("the same call, allowed"):
        EAGER[way](df, width)


@plugin_required
def test_a_query_that_fails_in_planning_is_refused_too() -> None:
    """Its error would pass for the one the test expects."""
    unplannable = Pipeline().source("auto", dtype="u8")
    with pytest.raises(pytest.fail.Exception, match="an eager query runs the plugin"):
        _images().select(pl.col("img").cv.pipe(unplannable).sink("list"))
    with pytest.raises(pl.exceptions.ColumnNotFoundError):
        _images().select(pl.col("no_such_column"))


@plugin_required
def test_a_test_cannot_swallow_the_refusal() -> None:
    """A test expecting a plugin error must not take the refusal for it."""
    with pytest.raises(pytest.fail.Exception):
        with pytest.raises(Exception):  # noqa: B017
            _images().select(pl.col("img").cv.width())


@plugin_required
def test_a_permit_nothing_uses_is_refused() -> None:
    with pytest.raises(pytest.fail.Exception, match="nothing in eager_call"):
        with eager_call("a query that has become lazy since"):
            _images().lazy().select(pl.col("img").cv.width()).collect()


def test_a_permit_means_nothing_without_the_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The parity framework runs in a plain script too, to look at a failure."""
    monkeypatch.setattr(_eager, "_installed", False)
    with eager_call("nothing would see it used"):
        pass


@plugin_required
def test_a_permit_ends_with_its_block() -> None:
    df, width = _images(), pl.col("img").cv.width()
    with pytest.raises(ZeroDivisionError):
        with eager_call("fails after its query"):
            df.select(width)
            1 / 0
    with pytest.raises(pytest.fail.Exception):
        df.select(width)


@plugin_required
def test_a_query_uses_every_permit_it_stands_in() -> None:
    with eager_call("a helper's caller"), eager_call("the helper"):
        _images().select(pl.col("img").cv.width())


@plugin_required
def test_lazy_queries_and_polars_own_eager_calls_pass() -> None:
    df = _images()
    query = df.lazy().select(pl.col("img").cv.width())
    assert query.collect().to_series().to_list() == [4, 4]
    assert query.collect(engine="in-memory").equals(query.collect(engine="streaming"))
    assert df.with_columns(pl.col("key") + 1).filter(pl.col("key") > 2).height == 1


@plugin_required
def test_the_package_queries_lazily(capsys: pytest.CaptureFixture[str]) -> None:
    """``show_images`` evaluates the expression it is given."""
    thumb = Pipeline().source("image_bytes").resize(height=2, width=2)
    show_images(_images(), pl.col("img").cv.pipe(thumb).sink("png"))
    assert capsys.readouterr().out.count("png") == 2


def test_a_polars_that_collects_another_way_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delattr(pl.LazyFrame, "_collect_eager")
    with pytest.raises(RuntimeError, match="_collect_eager"):
        _eager.install()


# --- Where it is only written down -------------------------------------------


def found(source: str) -> list[str]:
    return eager_queries(textwrap.dedent(source))


@pytest.mark.parametrize(
    "source",
    [
        "df.with_columns(w=pl.col('a').cv.width())",
        "df.filter(pl.col('a').cv.width() > 3)",
        "df.sort(pl.col('a').cv.width())",
        "df.group_by('k').agg(pl.col('c').contour.area().sum())",
        "df.head(4).select(pl.col('p').point.x())",
        "df[:3].select(pl.col('p').point.x())",
        "self.df.select(pl.col('p').point.x())",
        "pl.DataFrame({'a': []}).select(pl.col('a').bbox.area())",
        "pl.read_parquet('f').select(pl.col('a').cv.pipe(p).sink())",
        "pl.concat([a, b]).select(pl.col('a').cv.width())",
        "tall(pl.DataFrame()).select(pl.col('a').cv.width())",
        "images = load('dir')\nimages.select(out=thumb.sink('png'))",
        "expr = _plugin.call('vb_graph', args=[])\ndf.select(expr)",
        "w, h = pl.col('a').cv.width(), pl.col('a').cv.height()\ndf.select(w, h)",
        "w: pl.Expr = pl.col('a').cv.width()\ndf.select(w)",
        "for w in (pl.col('a').cv.width(), pl.lit(1)):\n    df.select(w)",
        """
        lf = pl.DataFrame({"a": []})
        lf.select(pl.col("a").cv.width())
        """,
        """
        area = pl.col("c").contour.area()
        out = lf.collect()
        out.select(area)
        """,
        """
        def widths(df: pl.DataFrame):
            return df.select(pl.col("a").cv.width())
        """,
        """
        def widths(lf):
            return lf.select(pl.col("a").cv.width())
        """,
        """
        frame().select(pl.col("a").cv.width())
        def frame() -> pl.DataFrame: ...
        """,
        """
        with eager_call("why"):
            pass
        df.select(pl.col("a").cv.width())
        """,
        # The reason is the first query's, on its own line.
        """
        df.select(pl.col("a").cv.width())  # eager: one call holds every row
        df.select(pl.col("a").cv.height())
        """,
        # A comment that gives no reason is not one.
        "df.select(pl.col('a').cv.width())  # eager:",
    ],
)
def test_an_eager_query_is_found(source: str) -> None:
    assert len(found(source)) == 1


@pytest.mark.parametrize(
    "source",
    [
        "lf.with_columns(w=pl.col('a').cv.width())",
        "df.lazy().select(pl.col('a').cv.width()).collect()",
        "pl.LazyFrame({'a': []}).head(3).select(pl.col('a').cv.width())",
        "pl.scan_parquet('f').group_by('k').agg(pl.col('c').contour.area().sum())",
        "tall(pl.LazyFrame()).select(pl.col('a').cv.width())",
        # Polars' own expressions, and an expression's own `filter` and `sort`.
        "df.select(pl.col('a') + 1)",
        "df.lazy().select(pl.col('a').filter(pl.col('b').cv.width() > 3))",
        "widths = pl.col('a').list.sort(pl.col('b').cv.width())",
        """
        query = df.lazy().filter(pl.col("a") > 1)
        query.select(pl.col("a").cv.width())
        """,
        """
        def widths(frame: pl.LazyFrame):
            return frame.select(pl.col("a").cv.width())
        """,
        """
        class TestIt:
            def test(self):
                self._frame().select(pl.col("a").cv.width())
            def _frame(self) -> pl.LazyFrame: ...
        """,
        # A function's names are its own.
        """
        def widths(lf: pl.DataFrame): ...
        lf.select(pl.col("a").cv.width())
        """,
        # Wanted, and why: in a test, where the frame is queried, or made.
        """
        with eager_call("one call holds every row"):
            df.select(pl.col("a").cv.width())
        """,
        "df.select(pl.col('a').cv.width())  # eager: one call holds every row",
        """
        # eager: one call holds every row
        df = pl.DataFrame({"a": []})
        first = df.select(pl.col("a").cv.width())
        again = df.select(pl.col("a").cv.width())
        """,
    ],
)
def test_a_lazy_or_wanted_query_is_not(source: str) -> None:
    assert found(source) == []


def test_the_blocks_of_a_page_share_their_names() -> None:
    first = "stats = pl.col('a').cv.pipe(p).sink()\nframe = pl.DataFrame()"
    assert eager_queries(first, "frame.select(stats)") == ["frame.select(stats)"]
    assert eager_queries("frame = pl.LazyFrame()", "frame.select(x.sink())") == []


def test_a_docstrings_examples_are_read() -> None:
    source = '''
    """Widths.

    Example:
        >>> width = pl.col("a").cv.width()
        >>> df.select(
        ...     width
        ... )

    ```python
    df.filter(pl.col("a").cv.width() > 3)
    ```
    """
    '''
    (blocks,) = docstring_blocks(textwrap.dedent(source))
    assert sorted(eager_queries(*blocks)) == [
        'df.filter(pl.col("a").cv.width() > 3)',
        "df.select(",
    ]


def test_a_child_program_may_be_an_f_string() -> None:
    source = '''program = f"""
    import polars as pl
    df = pl.DataFrame({{"a": [{value}]}})
    df.select(pl.col("a").cv.width())
    """'''
    (program,) = child_programs(source)
    assert found(program) == ['df.select(pl.col("a").cv.width())']


def _offenders(sources: Iterable[tuple[Path, Iterable[str]]]) -> list[str]:
    """``file: query`` for each eager query; a block that is not Python is one
    too, as it cannot be read."""
    offenders = []
    for path, blocks in sources:
        name = os.path.relpath(path, REPO_ROOT)
        try:
            offenders += [f"{name}: {query}" for query in eager_queries(*blocks)]
        except SyntaxError as e:
            offenders.append(f"{name}: not Python: {(e.text or '').strip()}")
    return offenders


def test_a_block_that_is_not_python_is_an_offender() -> None:
    page = REPO_ROOT / "page.md"
    assert _offenders([(page, ["lf.select("])]) == ["page.md: not Python: lf.select("]


#: Pages that show the code of their time.
def _is_history(page: Path) -> bool:
    return page.name.startswith("migration") or page.name == "changelog.md"


@requires_checkout
def test_guides_docstrings_and_scripts_query_lazily() -> None:
    pages = [p for p in doc_pages() if not _is_history(p)]
    pages += [repo_file("polars-cv/README.md"), *agent_docs()]
    scripts = [*example_files(), *doc_scripts()]
    scripts += [p for p in script_files() if p.suffix == ".py"]
    sources = [(p, python_fences(p.read_text())) for p in pages]
    sources += [(p, [p.read_text()]) for p in scripts]
    sources += [
        (p, blocks)
        for p in package_modules()
        for blocks in docstring_blocks(p.read_text())
    ]
    offenders = _offenders(sources)
    assert not offenders, "query lazily (`lf`, `.collect()`):\n" + "\n".join(offenders)


def test_the_tests_and_the_programs_they_start_query_lazily() -> None:
    """All but this file, which tries the guard on the calls it refuses."""
    tests = [(p, p.read_text()) for p in suite_files() if p.name != Path(__file__).name]
    programs = [(p, program) for p, s in tests for program in child_programs(s)]
    assert len(programs) > 10, "the scan no longer finds the child programs"
    offenders = _offenders((p, [source]) for p, source in [*tests, *programs])
    assert not offenders, "query lazily, or say why not:\n" + "\n".join(offenders)
