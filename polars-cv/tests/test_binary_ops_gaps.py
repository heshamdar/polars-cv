"""
Tests filling gaps in binary operation coverage.

Covers: blend via LazyPipelineExpr execution, bitwise_xor execution,
maximum/minimum with NumPy reference comparison, and apply_mask with
invert=True.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import polars as pl
import pytest

from polars_cv import Pipeline, numpy_from_struct
from tests.conftest import plugin_required


@pytest.fixture
def sample_pair(encode_png: Callable) -> tuple[np.ndarray, np.ndarray, bytes, bytes]:
    """Two 50×50 RGB images with known seed, plus their PNG encodings."""
    rng = np.random.default_rng(123)
    img1 = rng.integers(0, 256, (50, 50, 3), dtype=np.uint8)
    img2 = rng.integers(0, 256, (50, 50, 3), dtype=np.uint8)
    return img1, img2, encode_png(img1), encode_png(img2)


# ---------------------------------------------------------------------------
# blend execution + reference
# ---------------------------------------------------------------------------


@plugin_required
class TestBlendExecution:
    """Test blend operation end-to-end against NumPy reference."""

    def test_blend_matches_reference(
        self,
        sample_pair: tuple[np.ndarray, np.ndarray, bytes, bytes],
    ) -> None:
        """Blend should match (a*b+127)//255 semantics."""
        img1, img2, png1, png2 = sample_pair

        # NumPy reference: rounding blend
        expected = (
            (img1.astype(np.uint32) * img2.astype(np.uint32) + 127) // 255
        ).astype(np.uint8)

        lf = pl.LazyFrame({"img1": [png1], "img2": [png2]})
        pipe1 = Pipeline().source("image_bytes")
        pipe2 = Pipeline().source("image_bytes")
        expr1 = pl.col("img1").cv.pipe(pipe1)
        expr2 = pl.col("img2").cv.pipe(pipe2)

        result = lf.select(out=expr1.blend(expr2).sink("tensor")).collect()
        actual = numpy_from_struct(result.row(0)[0])

        np.testing.assert_allclose(actual, expected, atol=1)


# ---------------------------------------------------------------------------
# bitwise_xor execution
# ---------------------------------------------------------------------------


@plugin_required
class TestBitwiseXorExecution:
    """Test bitwise_xor end-to-end."""

    def test_xor_matches_numpy(
        self,
        sample_pair: tuple[np.ndarray, np.ndarray, bytes, bytes],
    ) -> None:
        """XOR should match np.bitwise_xor."""
        img1, img2, png1, png2 = sample_pair
        expected = np.bitwise_xor(img1, img2)

        lf = pl.LazyFrame({"img1": [png1], "img2": [png2]})
        pipe1 = Pipeline().source("image_bytes")
        pipe2 = Pipeline().source("image_bytes")
        expr1 = pl.col("img1").cv.pipe(pipe1)
        expr2 = pl.col("img2").cv.pipe(pipe2)

        result = lf.select(out=expr1.bitwise_xor(expr2).sink("tensor")).collect()
        actual = numpy_from_struct(result.row(0)[0])

        np.testing.assert_array_equal(actual, expected)


# ---------------------------------------------------------------------------
# maximum / minimum reference
# ---------------------------------------------------------------------------


@plugin_required
class TestMaximumMinimumReference:
    """Test maximum/minimum against NumPy reference."""

    def test_maximum_matches_numpy(
        self,
        sample_pair: tuple[np.ndarray, np.ndarray, bytes, bytes],
    ) -> None:
        """Element-wise maximum should match np.maximum."""
        img1, img2, png1, png2 = sample_pair
        expected = np.maximum(img1, img2)

        lf = pl.LazyFrame({"img1": [png1], "img2": [png2]})
        pipe1 = Pipeline().source("image_bytes")
        pipe2 = Pipeline().source("image_bytes")
        expr1 = pl.col("img1").cv.pipe(pipe1)
        expr2 = pl.col("img2").cv.pipe(pipe2)

        result = lf.select(out=expr1.maximum(expr2).sink("tensor")).collect()
        actual = numpy_from_struct(result.row(0)[0])

        np.testing.assert_array_equal(actual, expected)

    def test_minimum_matches_numpy(
        self,
        sample_pair: tuple[np.ndarray, np.ndarray, bytes, bytes],
    ) -> None:
        """Element-wise minimum should match np.minimum."""
        img1, img2, png1, png2 = sample_pair
        expected = np.minimum(img1, img2)

        lf = pl.LazyFrame({"img1": [png1], "img2": [png2]})
        pipe1 = Pipeline().source("image_bytes")
        pipe2 = Pipeline().source("image_bytes")
        expr1 = pl.col("img1").cv.pipe(pipe1)
        expr2 = pl.col("img2").cv.pipe(pipe2)

        result = lf.select(out=expr1.minimum(expr2).sink("tensor")).collect()
        actual = numpy_from_struct(result.row(0)[0])

        np.testing.assert_array_equal(actual, expected)


# ---------------------------------------------------------------------------
# apply_mask with invert=True
# ---------------------------------------------------------------------------


@plugin_required
class TestApplyMaskInvert:
    """Test apply_mask with invert parameter."""

    def test_apply_mask_inverted(self, encode_png: Callable) -> None:
        """Inverted mask should zero out inside the mask, keep outside."""
        img = np.full((50, 50, 3), 200, dtype=np.uint8)
        # Mask: center 20×20 is white (255)
        mask = np.zeros((50, 50, 3), dtype=np.uint8)
        mask[15:35, 15:35] = 255

        lf = pl.LazyFrame(
            {
                "image": [encode_png(img)],
                "mask": [encode_png(mask)],
            }
        )

        img_pipe = Pipeline().source("image_bytes")
        mask_pipe = Pipeline().source("image_bytes").grayscale()

        img_expr = pl.col("image").cv.pipe(img_pipe)
        mask_expr = pl.col("mask").cv.pipe(mask_pipe)

        result = lf.select(
            out=img_expr.apply_mask(mask_expr, invert=True).sink("tensor")
        ).collect()
        actual = numpy_from_struct(result.row(0)[0])

        # Inverted: center should be zeroed, edges should be preserved
        assert actual.shape == (50, 50, 3)
        # Center pixel (inside mask) should be zero or near-zero
        assert actual[25, 25, 0] < 10
        # Corner pixel (outside mask) should be near-original
        assert actual[0, 0, 0] > 190

    def test_apply_mask_normal_vs_inverted_are_different(
        self, encode_png: Callable
    ) -> None:
        """Normal and inverted mask should produce different results."""
        rng = np.random.default_rng(42)
        img = rng.integers(0, 256, (30, 30, 3), dtype=np.uint8)
        mask = np.zeros((30, 30, 3), dtype=np.uint8)
        mask[10:20, 10:20] = 255

        lf = pl.LazyFrame(
            {
                "image": [encode_png(img)],
                "mask": [encode_png(mask)],
            }
        )

        img_pipe = Pipeline().source("image_bytes")
        mask_pipe = Pipeline().source("image_bytes").grayscale()

        img_expr = pl.col("image").cv.pipe(img_pipe)
        mask_expr = pl.col("mask").cv.pipe(mask_pipe)

        r_normal = lf.select(
            out=img_expr.apply_mask(mask_expr).sink("tensor")
        ).collect()
        r_invert = lf.select(
            out=img_expr.apply_mask(mask_expr, invert=True).sink("tensor")
        ).collect()

        arr_normal = numpy_from_struct(r_normal.row(0)[0])
        arr_invert = numpy_from_struct(r_invert.row(0)[0])

        assert not np.array_equal(arr_normal, arr_invert)


@plugin_required
class TestMixedDtypePromotion:
    """Operands of different dtypes combine in NumPy's promoted dtype, at plan
    time and at execution alike: u8 with i8 is i16, so 200 + (-100) is 100.
    The larger-integer rule promoted to i8 and lost the 200."""

    @staticmethod
    def _frame() -> pl.DataFrame:
        a = np.array([[[200], [0]]], dtype=np.uint8)
        b = np.array([[[-100], [-128]]], dtype=np.int8)
        return pl.DataFrame(
            {
                "a": pl.Series([a], dtype=pl.Array(pl.UInt8, (1, 2, 1))),
                "b": pl.Series([b], dtype=pl.Array(pl.Int8, (1, 2, 1))),
            }
        )

    def test_u8_with_i8_is_i16(self) -> None:
        expr = (
            pl.col("a")
            .cv.pipe(Pipeline().source("array"))
            .add(pl.col("b").cv.pipe(Pipeline().source("array")))
            .sink("array")
        )
        lf = self._frame().lazy().select(out=expr)
        assert lf.collect_schema()["out"] == pl.Array(pl.Int16, (1, 2, 1))
        out = np.asarray(lf.collect()["out"][0].to_list())
        np.testing.assert_array_equal(out.ravel(), [100, -128])
        ref = np.array([200, 0], np.uint8) + np.array([-100, -128], np.int8)
        assert ref.dtype == np.int16

    def test_bitwise_without_a_common_integer_is_refused(self) -> None:
        lf = pl.LazyFrame(
            {
                "a": pl.Series(
                    [np.ones((1, 1, 1), np.uint64)],
                    dtype=pl.Array(pl.UInt64, (1, 1, 1)),
                ),
                "b": pl.Series(
                    [np.ones((1, 1, 1), np.int64)], dtype=pl.Array(pl.Int64, (1, 1, 1))
                ),
            }
        )
        expr = (
            pl.col("a")
            .cv.pipe(Pipeline().source("array"))
            .bitwise_and(pl.col("b").cv.pipe(Pipeline().source("array")))
            .sink("tensor")
        )
        with pytest.raises(
            (ValueError, pl.exceptions.ComputeError), match="no common integer"
        ):
            lf.select(expr).collect()


# ---------------------------------------------------------------------------
# apply_mask: the mask's own dtype says its scale
# ---------------------------------------------------------------------------


def _round_half_away(x: np.ndarray) -> np.ndarray:
    return np.sign(x) * np.floor(np.abs(x) + 0.5)


@plugin_required
class TestApplyMaskScale:
    """A u8 mask weighs ``m / 255``, a float mask ``m``, whatever the image's
    dtype; the result keeps the image's dtype (an integer one rounded half
    away from zero). The mask used to be read on the *image's* scale: a u8
    255-mask multiplied a float image by 255 and darkened a u16 one 257-fold,
    and a float mask truncated to 0 or 1 on a u8 image."""

    @pytest.fixture
    def arrays(self) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(7)
        img = rng.integers(0, 256, (12, 10, 3), dtype=np.uint8)
        mask = rng.integers(0, 256, (12, 10), dtype=np.uint8)
        mask[0, 0], mask[0, 1] = 0, 255
        return img, mask

    @pytest.fixture
    def df(self, arrays, encode_png: Callable) -> pl.DataFrame:
        img, mask = arrays
        return pl.DataFrame({"image": [encode_png(img)], "mask": [encode_png(mask)]})

    @staticmethod
    def _run(df, image: Pipeline, mask: Pipeline, invert: bool = False) -> np.ndarray:
        src = Pipeline().source("image_bytes", dtype="u8")
        img = pl.col("image").cv.pipe(src).pipe(image)
        m = pl.col("mask").cv.pipe(src).pipe(mask.channel_select(0))
        out = (
            df.lazy()
            .select(o=img.apply_mask(m, invert=invert).sink("tensor"))
            .collect()
            .item()
        )
        return numpy_from_struct(out)

    def test_u8_image_u8_mask_is_unchanged(self, df, arrays) -> None:
        img, mask = arrays
        out = self._run(df, Pipeline(), Pipeline())
        expected = _round_half_away(img * (mask[..., None] / 255.0)).astype(np.uint8)
        np.testing.assert_array_equal(out, expected)

    def test_u8_mask_on_a_float_image(self, df, arrays) -> None:
        img, mask = arrays
        out = self._run(df, Pipeline().cast("f32"), Pipeline())
        assert out.dtype == np.float32
        expected = (img * (mask[..., None].astype(np.float64) / 255.0)).astype(
            np.float32
        )
        np.testing.assert_allclose(out, expected, rtol=1e-6)

    def test_inverted_u8_mask_on_a_float_image(self, df, arrays) -> None:
        img, mask = arrays
        out = self._run(df, Pipeline().cast("f32"), Pipeline(), invert=True)
        weight = (255 - mask[..., None]).astype(np.float64) / 255.0
        np.testing.assert_allclose(out, (img * weight).astype(np.float32), rtol=1e-6)

    def test_u8_mask_on_a_u16_image(self, df, arrays) -> None:
        img, mask = arrays
        out = self._run(df, Pipeline().cast("u16"), Pipeline())
        assert out.dtype == np.uint16
        expected = _round_half_away(img * (mask[..., None] / 255.0)).astype(np.uint16)
        np.testing.assert_array_equal(out, expected)

    def test_float_mask_on_a_u8_image(self, df, arrays) -> None:
        img, mask = arrays
        out = self._run(df, Pipeline(), Pipeline().cast("f32").scale(1 / 255))
        assert out.dtype == np.uint8
        weight = (mask[..., None].astype(np.float32) * np.float32(1 / 255)).astype(
            np.float64
        )
        expected = _round_half_away(img * weight).astype(np.uint8)
        np.testing.assert_array_equal(out, expected)

    def test_a_mask_of_another_dtype_is_refused(self) -> None:
        src = Pipeline().source("image_bytes", dtype="u8")
        img = pl.col("image").cv.pipe(src)
        mask = pl.col("mask").cv.pipe(src.channel_select(0).cast("u16"))
        with pytest.raises(ValueError, match=r"apply_mask.*u8.*float.*u16"):
            img.apply_mask(mask)

    def test_a_single_channel_mask_over_a_2d_image(self, df, arrays) -> None:
        """A ``[H, W, 1]`` mask (a ``rasterize``, ``grayscale`` or
        ``channel_select`` result) weighs a ``[H, W]`` image pixel for pixel."""
        img, mask = arrays
        src = Pipeline().source("image_bytes", dtype="u8")
        flat = pl.col("image").cv.pipe(src.channel_select(0, keepdims=False))
        m = pl.col("mask").cv.pipe(src.channel_select(0))  # [H, W, 1]
        out = numpy_from_struct(
            df.lazy().select(o=flat.apply_mask(m).sink("tensor")).collect().item()
        )
        expected = _round_half_away(img[..., 0] * (mask / 255.0)).astype(np.uint8)
        np.testing.assert_array_equal(out, expected)
