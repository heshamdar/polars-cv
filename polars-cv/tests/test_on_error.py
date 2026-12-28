"""Tests for on_error source decoding parameter."""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable

import polars as pl
import pytest

import polars_cv  # noqa: F401 — registers .cv namespace
from polars_cv import Pipeline
from polars_cv._types import SlotTable
from tests._plan_view import source_of
from tests._rows import tall
from tests.conftest import plugin_required

if TYPE_CHECKING:
    pass


# ============================================================================
# Python-layer validation (no plugin needed)
# ============================================================================


class TestOnErrorValidation:
    """Tests for on_error parameter validation at pipeline construction time."""

    def test_default_is_raise(self) -> None:
        """Default on_error is 'raise'."""
        pipe = Pipeline().source("image_bytes")
        assert source_of(pipe) is not None
        assert source_of(pipe).on_error == "raise"

    def test_on_error_null(self) -> None:
        """on_error='null' is accepted."""
        pipe = Pipeline().source("image_bytes", on_error="null")
        assert source_of(pipe) is not None
        assert source_of(pipe).on_error == "null"

    def test_invalid_on_error(self) -> None:
        """Invalid on_error value raises ValueError."""
        with pytest.raises(ValueError, match="'on_error'.*expected one of"):
            Pipeline().source("image_bytes", on_error="skip")

    def test_on_error_serialized(self) -> None:
        """on_error='null' is included in serialized dict."""
        pipe = Pipeline().source("image_bytes", on_error="null")
        assert source_of(pipe) is not None
        d = source_of(pipe).to_dict(SlotTable().index)
        assert d["on_error"] == "null"

    def test_on_error_raise_is_the_default(self) -> None:
        """Omitting on_error and passing its default give the same source.

        The wire's default is declared once (`#[param(default = "raise")]`),
        so the canonical source carries it either way; an explicit default can
        never make two otherwise-equal pipelines differ.
        """
        implicit = Pipeline().source("image_bytes")
        explicit = Pipeline().source("image_bytes", on_error="raise")
        index = SlotTable().index
        assert source_of(implicit).to_dict(index) == source_of(explicit).to_dict(index)
        assert source_of(implicit).on_error == "raise"


# ============================================================================
# Plugin integration tests
# ============================================================================


@plugin_required
class TestOnErrorRaise:
    """Tests for default on_error='raise' behaviour (existing behaviour)."""

    def test_corrupt_bytes_raises(self) -> None:
        """Corrupt bytes with default on_error='raise' raises an error."""
        lf = pl.LazyFrame({"img": [b"not a valid image"]})
        pipe = Pipeline().source("image_bytes").grayscale()
        expr = pl.col("img").cv.pipe(pipe).sink("png")
        with pytest.raises(pl.exceptions.ComputeError):
            lf.with_columns(out=expr).collect()


@plugin_required
class TestOnErrorNull:
    """Tests for on_error='null' behaviour."""

    def test_corrupt_bytes_null(self) -> None:
        """Corrupt bytes with on_error='null' produces null output."""
        lf = pl.LazyFrame({"img": [b"not a valid image"]})
        pipe = Pipeline().source("image_bytes", on_error="null").grayscale()
        expr = pl.col("img").cv.pipe(pipe).sink("png")
        result = lf.with_columns(out=expr).collect()
        assert result["out"][0] is None

    def test_mixed_valid_corrupt(self, create_test_png: Callable) -> None:
        """Mix of valid and corrupt rows: valid rows processed, corrupt rows null."""
        good = create_test_png(width=10, height=10)
        bad = b"garbage data"
        lf = pl.LazyFrame({"img": [good, bad, good]})
        pipe = Pipeline().source("image_bytes", on_error="null").grayscale()
        expr = pl.col("img").cv.pipe(pipe).sink("png")
        result = lf.with_columns(out=expr).collect()

        assert result["out"][0] is not None
        assert result["out"][1] is None
        assert result["out"][2] is not None

    def test_all_corrupt_null(self) -> None:
        """All corrupt rows produces all null outputs."""
        lf = pl.LazyFrame({"img": [b"bad1", b"bad2"]})
        pipe = Pipeline().source("image_bytes", on_error="null")
        expr = pl.col("img").cv.pipe(pipe).sink("png")
        result = lf.with_columns(out=expr).collect()
        assert result["out"].null_count() == 2

    def test_null_input_still_null(self) -> None:
        """Explicit null input remains null (unchanged behaviour)."""
        lf = pl.LazyFrame({"img": [None]}, schema={"img": pl.Binary})
        pipe = Pipeline().source("image_bytes", on_error="null")
        expr = pl.col("img").cv.pipe(pipe).sink("png")
        result = lf.with_columns(out=expr).collect()
        assert result["out"][0] is None

    def test_file_path_bad_path(self) -> None:
        """Bad file path with on_error='null' produces null."""
        lf = pl.LazyFrame({"path": ["/no/such/file.png"]})
        pipe = Pipeline().source("file_path", on_error="null", allowed_roots=["*"])
        expr = pl.col("path").cv.pipe(pipe).sink("png")
        result = lf.with_columns(out=expr).collect()
        assert result["out"][0] is None

    def test_numpy_sink_with_on_error(self, create_test_png: Callable) -> None:
        """on_error='null' works correctly with numpy sink (struct output)."""
        good = create_test_png(width=10, height=10)
        bad = b"corrupt"
        lf = pl.LazyFrame({"img": [good, bad]})
        pipe = Pipeline().source("image_bytes", on_error="null")
        expr = pl.col("img").cv.pipe(pipe).sink("tensor")
        result = lf.with_columns(out=expr).collect()

        row0 = result["out"][0]
        assert row0 is not None
        assert row0["data"] is not None

        # Corrupt row is a null row (it used to be a struct of null fields,
        # which is_null()/drop_nulls() could not see).
        assert result["out"][1] is None
        assert result["out"].is_null().to_list() == [False, True]

    def test_backwards_compatible(self, create_test_png: Callable) -> None:
        """Omitting on_error keeps existing behaviour (raise on error)."""
        good = create_test_png(width=10, height=10)
        lf = pl.LazyFrame({"img": [good]})
        pipe = Pipeline().source("image_bytes")
        expr = pl.col("img").cv.pipe(pipe).sink("png")
        result = lf.with_columns(out=expr).collect()
        assert result["out"][0] is not None


def _mismatched_shapes_frame() -> pl.DataFrame:
    """Row 0 adds two 4x4 images; row 1 adds a 4x4 to a 3x5, which the engine
    cannot broadcast — a data-dependent failure the plan could not see."""
    from tests.conftest import make_test_png

    return pl.DataFrame(
        {
            "a": [make_test_png(4, 4), make_test_png(4, 4)],
            "b": [make_test_png(4, 4), make_test_png(5, 3)],
        }
    )


@plugin_required
class TestEnginePanicsFollowTheRowPolicy:
    """A panic inside the engine is one row's failure, not the batch's.

    view-buffer reports some data-dependent errors by panicking. They were
    caught once per *call*, which ignored ``on_error``: under
    ``on_error("null")`` one bad row failed the whole query, taking the good
    rows with it, and under streaming the damage scaled with the morsel.
    """

    @staticmethod
    def _expr(policy: str) -> pl.Expr:
        p = Pipeline().source("image_bytes", dtype="u8").on_error(policy)
        return pl.col("a").cv.pipe(p).add(pl.col("b").cv.pipe(p)).sink("blob")

    @pytest.mark.parametrize("engine", ["in-memory", "streaming"])
    def test_null_policy_nulls_only_the_panicking_row(self, engine: str) -> None:
        out = (
            _mismatched_shapes_frame()
            .lazy()
            .select(o=self._expr("null"))
            .collect(engine=engine)  # ty: ignore[invalid-argument-type]
        )
        assert out["o"].is_null().to_list() == [False, True]

    def test_null_with_message_records_the_panic(self) -> None:
        out = (
            tall(_mismatched_shapes_frame())
            .lazy()
            .select(o=self._expr("null_with_message"))
            .collect()
        )
        errors = out["o"].struct.field("_error").to_list()
        assert errors[0] is None
        assert errors[1] is not None and "broadcast" in errors[1]

    def test_raise_policy_still_raises(self) -> None:
        with pytest.raises(pl.exceptions.ComputeError, match="broadcast"):
            _mismatched_shapes_frame().lazy().select(o=self._expr("raise")).collect()
