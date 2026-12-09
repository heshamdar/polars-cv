"""Executable specifications for defects that are verified but not yet fixed.

Every test in this module is ``xfail(strict=True)``. Each one:

* describes a defect that has been **confirmed against running code or source**,
  not a suspicion;
* asserts the behaviour the codebase *should* have, so it fails today; and
* names, in its docstring, what "fixed" looks like.

``strict=True`` is the point. When someone lands the fix, the test XPASSes and
the suite goes **red** — which is the signal to delete the marker and let the
test join the suite proper. A backlog that lives in prose is a backlog that
rots; this one cannot silently become stale in either direction. It is the same
reasoning as `AGENTS.md`'s "The Single-Authority Refactor: What Was Done, What
Is Left" section, made executable.

These are the items recorded as deferred in that review: the ones where a fix is
a design change rather than a correction, and so wants its own commit. Adding a
test here is not a way to avoid fixing something — it is a way to stop the
knowledge evaporating between sessions.

Do **not** put a flaky or environment-dependent test here. `xfail` marks "known
broken", never "sometimes fails".
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from tests.conftest import plugin_required

# Each gap carries its own lane: a source scan is `structural` (pre-commit runs
# it with no compiled extension), a runtime one `plugin_required`. Each names
# the GitHub issue that describes it and its fix.


def _gap(reason: str) -> pytest.MarkDecorator:
    """Mark a verified, unfixed defect. Strict, so a fix fails the suite.

    Only an ``AssertionError`` is the expected failure: every gap states the
    defect as an ``assert``, so a gap that breaks for any other reason (a
    renamed helper, a fixture that no longer builds) fails the suite rather
    than reading as the defect.
    """
    return pytest.mark.xfail(strict=True, raises=AssertionError, reason=reason)


@plugin_required
@_gap("issue #211: the vector domain is a planner gate: buffer ops refuse a hash")
def test_a_buffer_op_applies_to_a_hash_vector() -> None:
    """A perceptual hash is a 1-D array of u8 bytes, so a rank-1 buffer op
    such as ``invert`` should apply to it and give each byte's bitwise NOT
    (``255 - x`` on u8). Today the planner refuses it: ``invert`` declares
    ``buffer`` input and the hash plans as ``vector``, though it already
    executes as a u8 buffer. Fixed when ``vector`` is a rank-1 buffer."""
    import io

    from PIL import Image

    from polars_cv import Pipeline

    yy, xx = np.mgrid[0:64, 0:64]
    buf = io.BytesIO()
    Image.fromarray(((xx * 3 + yy) % 256).astype(np.uint8)).save(buf, "PNG")
    df = pl.DataFrame({"i": [buf.getvalue()]})
    hashed = Pipeline().source("image_bytes").perceptual_hash()
    try:
        inverted = hashed.invert()
    except ValueError as e:
        raise AssertionError(f"invert() refused a hash vector: {e}") from e
    h = df.select(pl.col("i").cv.pipe(hashed).sink("list")).to_series()
    out = df.select(pl.col("i").cv.pipe(inverted).sink("list")).to_series()
    assert out.dtype == pl.List(pl.UInt8), out.dtype
    assert out.to_list() == [[255 - b for b in h.to_list()[0]]]


def _brightened(values: np.ndarray, pl_dtype: pl.DataType, **source: str) -> np.ndarray:
    """``adjust_brightness(factor=1.5)`` of one row of *values*, read back."""
    from polars_cv import Pipeline, numpy_from_struct

    df = pl.DataFrame(
        {"a": pl.Series([values.tolist()], dtype=pl.Array(pl_dtype, values.shape))}
    )
    pipe = Pipeline().source("array", **source).adjust_brightness(factor=1.5)
    out = df.select(o=pl.col("a").cv.pipe(pipe).sink("tensor"))
    return numpy_from_struct(out.row(0)[0])


_BRIGHTNESS_GAP = (
    "no issue yet: adjust_brightness clamps to [0, 255] whatever the pixel dtype"
)


@plugin_required
@pytest.mark.parametrize("source", [{}, {"dtype": "u16"}], ids=["auto", "declared"])
@_gap(_BRIGHTNESS_GAP)
def test_brightness_saturates_at_a_u16_images_own_range(source: dict) -> None:
    """A 16-bit image brightened by 1.5 should saturate at 65535, its dtype's
    largest value (Rust's ``DType::value_range_max``, the range gamma, invert
    and the colour conversions already read). Today the sugar appends
    ``clamp(0, 255)``, so every pixel above 170 comes back as 255 and the
    image is destroyed.

    The bound cannot be a number Python writes: an image source plans as
    ``auto``, a sourceless ``Pipeline()`` continuation has no dtype at all, and
    a value that depended on whether the dtype was declared would break the
    parity suite's execution-axis invariance. Fixed when the range is read
    where the dtype is always known, at execution: an ``adjust_brightness`` op
    of its own lowered as gamma is, or a clamp bound that names the input's
    range. u8 results must not change."""
    values = np.array([[0, 100, 200, 1000, 40000, 65535]], np.uint16)
    out = _brightened(values, pl.UInt16(), **source)
    expected = np.clip(values.astype(np.float32) * 1.5, 0, 65535)
    assert np.array_equal(out, expected), out.ravel().tolist()


@plugin_required
@_gap(_BRIGHTNESS_GAP)
def test_brightness_saturates_a_float_image_at_one() -> None:
    """A float image is in [0, 1] (``DType::value_range_max`` is 1.0 for the
    floats), so brightening it should saturate at 1.0. Today the bound is 255
    and nothing is clamped: 0.8 * 1.5 comes back as 1.2.

    Fixed with the u16 gap above. That fix has to settle one more thing: the
    f32 a float-promoting op leaves from an integer image (``adjust_contrast``,
    ``scale``, ``adjust_brightness`` itself) keeps the integer's 0..255 scale,
    so under this rule ``adjust_contrast(...).adjust_brightness(...)`` on u8
    would saturate everything at 1.0, as ``adjust_gamma`` and ``invert``
    after a promoting op already do."""
    values = np.array([[0.0, 0.25, 0.5, 0.8, 1.0]], np.float32)
    out = _brightened(values, pl.Float32(), dtype="f32")
    expected = np.clip(values * np.float32(1.5), 0, 1)
    assert np.array_equal(out, expected), out.ravel().tolist()
