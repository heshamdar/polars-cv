"""An op's output size is held to a memory limit before the op allocates it.

An op sized by a parameter (a literal or a per-row expression) allocates what
it is told, and a failed allocation aborts the Python process: nothing can
catch it. So an output over the limit an image decode is held to is the row's
error, under the pipeline's ``on_error`` policy. (An op over data that already
exists, with no more elements out than in, is never refused for its size: the
plugin's unit tests hold that, since showing it here takes a 0.5 GB array.)
"""

from __future__ import annotations

import io

import numpy as np
import polars as pl
import pytest
from PIL import Image

from polars_cv import CONTOUR_SCHEMA, Pipeline
from tests._rows import tall

from .conftest import plugin_required

pytestmark = plugin_required

BIG = 100_000
"""A side whose square is 10 GB of u8 per channel: a size that can be asked
for (no arithmetic overflows) and that the process would not survive."""
HUGE = 2**31 - 1
"""A side whose square is 2^62 pixels."""
SIZES = [BIG, HUGE]


def _png(array: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(array).save(buf, format="PNG")
    return buf.getvalue()


IMAGE = _png(np.full((16, 16, 3), 200, np.uint8))
MASK = np.zeros((16, 16), np.uint8)
MASK[4:12, 4:12] = 255
BOX = {"x": 2.0, "y": 2.0, "width": 8.0, "height": 8.0}


def _source() -> Pipeline:
    return Pipeline().source("image_bytes", dtype="u8")


def _contour() -> Pipeline:
    return _source().extract_contours()


N = pl.col("n")

# name -> (the pipeline, sized by the per-row column `n`; the image column)
SIZED_BY_A_ROW: dict[str, tuple[Pipeline, bytes]] = {
    "resize": (_source().resize(height=N, width=N), IMAGE),
    "resize_scale": (
        _source().resize_scale(scale_x=N.cast(pl.Float32), scale_y=N.cast(pl.Float32)),
        IMAGE,
    ),
    "pad": (_source().pad(bottom=N, right=N), IMAGE),
    "pad_to_size": (_source().pad_to_size(height=N, width=N), IMAGE),
    "crop_pad": (_source().crop_pad(height=N, width=N), IMAGE),
    "letterbox": (_source().letterbox(height=N, width=N), IMAGE),
    "warp_affine": (
        _source().warp_affine(
            matrix=[1.0, 0.0, 0.0, 0.0, 1.0, 0.0], output_size=(N, N)
        ),
        IMAGE,
    ),
    "rasterize": (_contour().rasterize(width=N, height=N), _png(MASK)),
    "crops": (_source().crops(regions=pl.col("box"), height=N, width=N), IMAGE),
}


def _frame(image: bytes, sizes: list[int]) -> pl.DataFrame:
    return pl.DataFrame(
        {"img": [image] * len(sizes), "n": sizes, "box": [BOX] * len(sizes)},
        schema_overrides={"n": pl.UInt32},
    )


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("name", SIZED_BY_A_ROW)
def test_an_absurd_per_row_size_is_the_rows_error(name: str, size: int) -> None:
    """Under ``on_error("null")`` the absurd row is null and its neighbours
    run; the process is still here to say so."""
    pipe, image = SIZED_BY_A_ROW[name]
    out = (
        tall(_frame(image, [24, size, 24]))
        .lazy()
        .select(o=pl.col("img").cv.pipe(pipe.on_error("null")).sink("tensor"))
        .collect()
    )
    assert out["o"].head(3).is_null().to_list() == [False, True, False]


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("name", SIZED_BY_A_ROW)
def test_the_error_names_the_op_and_the_size(name: str, size: int) -> None:
    """A refusal made before the op runs, not an allocation's panic caught
    after it (which only a size that overflows raises)."""
    pipe, image = SIZED_BY_A_ROW[name]
    out = (
        _frame(image, [size])
        .lazy()
        .select(
            o=pl.col("img").cv.pipe(pipe.on_error("null_with_message")).sink("tensor")
        )
        .collect()
    )
    [message] = out["o"].struct.field("_error").to_list()
    assert message is not None
    # The op as the engine names it in its errors (`PadToSize`).
    assert message.lower().startswith(name.replace("_", "") + ": the output"), message
    assert "over the memory limit" in message, message
    assert "panicked" not in message, message


def test_it_raises_under_the_default_policy() -> None:
    pipe, image = SIZED_BY_A_ROW["resize"]
    with pytest.raises(pl.exceptions.ComputeError, match="Resize: the output, shape"):
        _frame(image, [BIG]).lazy().select(
            o=pl.col("img").cv.pipe(pipe).sink("tensor")
        ).collect()


def test_a_literal_size_is_held_to_the_same_limit() -> None:
    pipe = _source().resize(height=60_000, width=60_000)
    with pytest.raises(pl.exceptions.ComputeError, match="over the memory limit"):
        _frame(IMAGE, [1]).lazy().select(
            o=pl.col("img").cv.pipe(pipe).sink("tensor")
        ).collect()


def test_a_size_whose_bytes_overflow_is_refused() -> None:
    """2^31 x 2^31 x 3 f64s is past what a ``usize`` counts."""
    pipe = _source().cast("f64").pad(bottom=N, right=N)
    huge = 2**32 - 1
    out = (
        _frame(IMAGE, [huge])
        .lazy()
        .select(
            o=pl.col("img").cv.pipe(pipe.on_error("null_with_message")).sink("tensor")
        )
        .collect()
    )
    [message] = out["o"].struct.field("_error").to_list()
    assert message is not None and "over the memory limit" in message, message


class TestTheLimitIsConfigurable:
    """``POLARS_CV_MAX_OUTPUT_BYTES`` replaces the default limit with a byte
    count, or removes it with ``none``; anything else is an error naming the
    variable, never the default."""

    def _resize(self, size: int) -> pl.DataFrame:
        pipe, image = SIZED_BY_A_ROW["resize"]
        return (
            _frame(image, [size])
            .lazy()
            .select(o=pl.col("img").cv.pipe(pipe).sink("tensor"))
            .collect()
        )

    def test_a_smaller_limit_refuses_what_the_default_allows(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        assert self._resize(64).height == 1
        monkeypatch.setenv("POLARS_CV_MAX_OUTPUT_BYTES", "1000")
        with pytest.raises(pl.exceptions.ComputeError, match="1000 bytes") as excinfo:
            self._resize(64)
        assert "POLARS_CV_MAX_OUTPUT_BYTES" in str(excinfo.value)

    def test_none_removes_the_limit(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("POLARS_CV_MAX_OUTPUT_BYTES", "1000")
        with pytest.raises(pl.exceptions.ComputeError):
            self._resize(64)
        monkeypatch.setenv("POLARS_CV_MAX_OUTPUT_BYTES", "none")
        assert self._resize(64).height == 1

    def test_a_value_that_is_no_byte_count_is_an_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("POLARS_CV_MAX_OUTPUT_BYTES", "512MiB")
        with pytest.raises(
            pl.exceptions.ComputeError, match="POLARS_CV_MAX_OUTPUT_BYTES"
        ):
            self._resize(64)

    @pytest.mark.parametrize(
        "step",
        ["translate", "scale", "simplify", "convex_hull", "smooth", "densify"],
    )
    def test_a_contour_step_does_not_read_it(
        self, monkeypatch: pytest.MonkeyPatch, step: str
    ) -> None:
        """A contour in, a contour out is no buffer to hold to a limit. Each
        row used to read the variable all the same, behind the process's
        environment lock, so these ran slower the more threads ran them. A
        value that any read refuses shows that none is made."""
        args = {
            "translate": {"dx": 1.0, "dy": 2.0},
            "scale": {"sx": 2.0, "sy": 2.0},
            "simplify": {"tolerance": 0.5},
            "smooth": {"iterations": 1},
            "densify": {"max_segment_length": 1.0},
        }.get(step, {})
        ring = [{"x": 0.0, "y": 0.0}, {"x": 4.0, "y": 0.0}, {"x": 4.0, "y": 4.0}]
        contours = pl.LazyFrame(
            {"c": [{"exterior": ring, "holes": [], "is_closed": True}]},
            schema={"c": CONTOUR_SCHEMA},
        )
        monkeypatch.setenv("POLARS_CV_MAX_OUTPUT_BYTES", "not a number")
        out = contours.select(o=getattr(pl.col("c").contour, step)(**args)).collect()
        assert out["o"].null_count() == 0
