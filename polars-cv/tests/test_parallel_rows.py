"""One plugin call runs its rows in parallel and returns them as if in order.

A call splits its rows into ranges that run on the plugin's thread pool.
These pin what that must not change, on a frame large enough to be
split: row order, which error ``on_error="raise"`` reports, and which rows the
null policies null. They are about one call, so they query eagerly
(:func:`_one_call`): the streaming engine makes a call of every morsel, and of
two failing morsels it reports whichever fails first.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from polars_cv import Pipeline, numpy_from_struct

from ._damaged_files import exr
from ._eager import eager_call
from .conftest import make_test_png, plugin_required

N = 300
BAD_EARLY, BAD_LATE = 120, 250


def _blobs() -> list[bytes]:
    """N distinct f32 blobs, via the plugin's own blob sink."""
    arrays = [np.full((3, 2), i, dtype=np.float32) for i in range(N)]
    lf = pl.LazyFrame({"a": pl.Series("a", np.stack(arrays))})
    return (
        lf.select(b=pl.col("a").cv.pipe(Pipeline().source("array")).sink("blob"))
        .collect()["b"]
        .to_list()
    )


def _frame(*, corrupt: bool) -> pl.DataFrame:
    blobs = _blobs()
    if corrupt:
        # Two different failures, so the reported one identifies the row.
        blobs[BAD_EARLY] = b"XXXX" + blobs[BAD_EARLY][4:]  # bad magic
        blobs[BAD_LATE] = b"VIEW"  # too short for a header
    df = pl.DataFrame({"b": blobs}, schema={"b": pl.Binary}).rechunk()
    assert df["b"].n_chunks() == 1
    return df


def _one_call(frame: pl.DataFrame, expr: pl.Expr) -> pl.DataFrame:
    """*expr* over *frame* in one plugin call."""
    with eager_call("the in-memory engine gives the plugin a whole chunk at once"):
        return frame.select(expr)


def _sums(series: pl.Series) -> list[float | None]:
    return [
        None if row is None else float(np.sum(numpy_from_struct(row)))
        for row in series.to_list()
    ]


@plugin_required
class TestParallelRows:
    def test_rows_come_back_in_order(self) -> None:
        pipe = Pipeline().source("blob", dtype="f32").scale(2.0)
        out = _one_call(
            _frame(corrupt=False), pl.col("b").cv.pipe(pipe).sink("tensor").alias("o")
        )
        assert _sums(out["o"]) == [12.0 * i for i in range(N)]

    def test_raise_reports_the_earliest_failing_row(self) -> None:
        pipe = Pipeline().source("blob", dtype="f32").scale(2.0)
        with pytest.raises(pl.exceptions.ComputeError) as excinfo:
            _one_call(_frame(corrupt=True), pl.col("b").cv.pipe(pipe).sink("tensor"))
        message = str(excinfo.value)
        assert "magic" in message
        assert "too short" not in message

    def test_null_policies_null_exactly_the_failing_rows(self) -> None:
        pipe = (
            Pipeline()
            .source("blob", dtype="f32")
            .scale(2.0)
            .on_error("null_with_message")
        )
        out = _one_call(
            _frame(corrupt=True), pl.col("b").cv.pipe(pipe).sink("tensor").alias("o")
        )
        rows = out.unnest("o")
        expected = [None if i in (BAD_EARLY, BAD_LATE) else 12.0 * i for i in range(N)]
        assert _sums(rows["_output"]) == expected
        errors = rows["_error"].to_list()
        assert [i for i, e in enumerate(errors) if e is not None] == [
            BAD_EARLY,
            BAD_LATE,
        ]
        assert "magic" in errors[BAD_EARLY]
        assert "too short" in errors[BAD_LATE]

    def test_an_eager_call_after_a_streaming_run_uses_the_pool(self) -> None:
        """How many threads a call gets depends on what runs now, not on what
        ran before. A streaming run's morsels overlap; the eager call after it
        runs alone and must spread. It used to inherit the overlap and run on
        one thread (3.9x slower on four cores)."""
        import polars_cv._lib as lib

        if pl.thread_pool_size() < 2:
            pytest.skip("the pool has a single thread")
        # 256 rows, as in the switch test below: 64 finished on the calling
        # thread before a helper joined on a loaded arm64 macOS runner, so the
        # first assertion failed though the eager call did invite the pool.
        images = [
            make_test_png(96, 96, (i % 256, (3 * i) % 256, (7 * i) % 256))
            for i in range(256)
        ]
        df = pl.DataFrame({"image": images})
        pipe = Pipeline().source("image_bytes").resize(height=64, width=64).blur(1.5)
        expr = pl.col("image").cv.pipe(pipe).sink("tensor").alias("o")
        streamed = df.lazy().select(expr).collect(engine="streaming")
        eager = _one_call(df, expr)
        assert lib._last_split_workers() > 1
        assert eager.equals(streamed)


@plugin_required
class TestRowParallelismSwitch:
    """``set_row_parallelism(False)`` keeps every call's rows on the thread
    polars called it on, so the streaming engine's morsels are the only
    parallelism; the rows come back the same."""

    def test_disabled_runs_each_call_on_its_own_thread(self) -> None:
        import polars_cv
        import polars_cv._lib as lib

        if pl.thread_pool_size() < 2:
            pytest.skip("the pool has a single thread")
        # Enough work per row that an optimised build still invites a helper:
        # 64 rows of a 32x32 decode finished on the calling thread before one
        # joined (2 runs in 6 against a release wheel), and the test's first
        # assertion failed though the switch was never in doubt.
        images = [
            make_test_png(96, 96, (i % 256, (3 * i) % 256, (7 * i) % 256))
            for i in range(256)
        ]
        df = pl.DataFrame({"image": images})
        pipe = Pipeline().source("image_bytes").resize(height=64, width=64).blur(1.5)
        expr = pl.col("image").cv.pipe(pipe).sink("tensor").alias("o")
        split = _one_call(df, expr)
        assert lib._last_split_workers() > 1
        previous = polars_cv.set_row_parallelism(False)
        try:
            assert previous is True
            assert polars_cv.row_parallelism() is False
            alone = _one_call(df, expr)
            assert lib._last_split_workers() == 1
        finally:
            assert polars_cv.set_row_parallelism(previous) is False
        assert polars_cv.row_parallelism() is True
        assert alone.equals(split)

    def test_a_non_bool_is_refused(self) -> None:
        import polars_cv

        with pytest.raises(TypeError):
            polars_cv.set_row_parallelism(0)  # type: ignore[arg-type]
        assert polars_cv.row_parallelism() is True


_FORK = """
import os, sys, warnings
warnings.filterwarnings("ignore")
import numpy as np, polars as pl
from polars_cv import Pipeline, numpy_batch
noise = np.random.default_rng(0).integers(0, 256, (20, 600, 600), np.uint8)
# eager: polars' own streaming engine hangs in a forked child, plugin or not
df = pl.DataFrame({"a": pl.Series("a", noise)})
means = pl.col("a").cv.pipe(Pipeline().source("array").blur(sigma=3.0).reduce("mean")).sink()
want = df.select(means)
# eager: as above
file = pl.DataFrame({"a": [open(sys.argv[1], "rb").read()]})
image = pl.col("a").cv.pipe(Pipeline().source("image_bytes")).sink("tensor")
child = os.fork()
if child == 0:
    shape = numpy_batch(file.select(image)["a"]).shape
    os._exit(0 if df.select(means).equals(want) and shape == (1, 512, 512, 3) else 3)
os._exit(os.waitstatus_to_exitcode(os.waitpid(child, 0)[1]))
"""


@plugin_required
@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
def test_a_forked_child_runs_its_rows_alone(tmp_path: Path) -> None:
    """It has the plugin's pool, but none of its threads: a call of slow rows, or a row
    whose decode is shared, waited for them for ever, and `numpy_batch` for polars'."""
    path = tmp_path / "image.exr"
    path.write_bytes(exr((512, 512), most=512 * 16 * 12))
    done = subprocess.run([sys.executable, "-c", _FORK, path], timeout=60, check=False)
    assert done.returncode == 0
