"""Reference tests for Phase 1 operations: channel ops, padding fixes, intensity adjustments.

Compares polars-cv plugin output against NumPy/PIL ground truth to verify correctness.
"""

from __future__ import annotations

import io
from typing import TYPE_CHECKING

import numpy as np
import polars as pl
import pytest

from polars_cv import Pipeline, numpy_from_struct
from tests._plan_view import op_names, planned
from tests.conftest import plugin_required

if TYPE_CHECKING:
    pass


def _encode_png(arr: np.ndarray) -> bytes:
    """Encode a numpy array as PNG bytes."""
    from PIL import Image

    img = Image.fromarray(arr)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture(scope="module")
def rgb_image() -> np.ndarray:
    """256x256x3 RGB test image with known pixel values."""
    rng = np.random.default_rng(42)
    return rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)


@pytest.fixture(scope="module")
def rgb_png(rgb_image: np.ndarray) -> bytes:
    """PNG-encoded version of the RGB test image."""
    return _encode_png(rgb_image)


# ===========================================================================
# 1A. Channel Operations
# ===========================================================================


@plugin_required
@pytest.mark.parity(
    ops=["channel_select"],
    against="NumPy indexing `img[:, :, i:i+1]`",
    tolerance="exact",
)
class TestChannelSelect:
    """Reference tests for channel_select vs NumPy indexing."""

    def test_select_red_channel(self, rgb_image: np.ndarray, rgb_png: bytes) -> None:
        """Verify channel_select(0) matches NumPy img[:, :, 0:1]."""
        expected = rgb_image[:, :, 0:1]

        pipe = Pipeline().source("image_bytes").channel_select(index=0)
        lf = pl.LazyFrame({"img": [rgb_png]})
        result = lf.select(out=pl.col("img").cv.pipe(pipe).sink("tensor")).collect()
        actual = numpy_from_struct(result.row(0)[0])
        np.testing.assert_array_equal(actual, expected)

    def test_select_green_channel(self, rgb_image: np.ndarray, rgb_png: bytes) -> None:
        """Verify channel_select(1) matches NumPy img[:, :, 1:2]."""
        expected = rgb_image[:, :, 1:2]

        pipe = Pipeline().source("image_bytes").channel_select(index=1)
        lf = pl.LazyFrame({"img": [rgb_png]})
        result = lf.select(out=pl.col("img").cv.pipe(pipe).sink("tensor")).collect()
        actual = numpy_from_struct(result.row(0)[0])
        np.testing.assert_array_equal(actual, expected)

    def test_select_blue_channel(self, rgb_image: np.ndarray, rgb_png: bytes) -> None:
        """Verify channel_select(2) matches NumPy img[:, :, 2:3]."""
        expected = rgb_image[:, :, 2:3]

        pipe = Pipeline().source("image_bytes").channel_select(index=2)
        lf = pl.LazyFrame({"img": [rgb_png]})
        result = lf.select(out=pl.col("img").cv.pipe(pipe).sink("tensor")).collect()
        actual = numpy_from_struct(result.row(0)[0])
        np.testing.assert_array_equal(actual, expected)


@plugin_required
@pytest.mark.parity(
    ops=["channel_swap"],
    against="NumPy channel reversal `img[:, :, ::-1]`",
    tolerance="exact",
)
class TestChannelSwap:
    """Reference tests for channel_swap vs NumPy indexing."""

    def test_rgb_to_bgr(self, rgb_image: np.ndarray, rgb_png: bytes) -> None:
        """Verify channel_swap([2,1,0]) matches img[:, :, ::-1]."""
        expected = rgb_image[:, :, ::-1]

        pipe = Pipeline().source("image_bytes").channel_swap(order=[2, 1, 0])
        lf = pl.LazyFrame({"img": [rgb_png]})
        result = lf.select(out=pl.col("img").cv.pipe(pipe).sink("tensor")).collect()
        actual = numpy_from_struct(result.row(0)[0])
        np.testing.assert_array_equal(actual, expected)

    @pytest.mark.parity(
        ops=["channel_swap"],
        against="Definition: swap order [0, 1, 2] is the identity",
        tolerance="exact",
    )
    def test_identity_swap(self, rgb_image: np.ndarray, rgb_png: bytes) -> None:
        """Verify channel_swap([0,1,2]) is a no-op."""
        pipe = Pipeline().source("image_bytes").channel_swap(order=[0, 1, 2])
        lf = pl.LazyFrame({"img": [rgb_png]})
        result = lf.select(out=pl.col("img").cv.pipe(pipe).sink("tensor")).collect()
        actual = numpy_from_struct(result.row(0)[0])
        np.testing.assert_array_equal(actual, rgb_image)


# ===========================================================================
# 1B. Reflect / Symmetric Padding
# ===========================================================================


@plugin_required
class TestReflectPadding:
    """Reference tests for reflect and symmetric padding vs NumPy."""

    @pytest.mark.parity(
        ops=["pad", "grayscale"],
        against='NumPy `np.pad(mode="reflect")`',
        tolerance="exact",
    )
    def test_reflect_pad_small(self) -> None:
        """Verify reflect padding matches np.pad(mode='reflect')."""
        arr = np.arange(12, dtype=np.uint8).reshape(3, 4)
        # Grayscale PNG decodes as [H, W, 3] (all channels equal), then
        # .grayscale() produces [H, W, 1]. Expected must match this layout.
        expected_2d = np.pad(arr, ((1, 1), (2, 2)), mode="reflect")
        expected = expected_2d[:, :, np.newaxis]

        png = _encode_png(arr)
        pipe = (
            Pipeline()
            .source("image_bytes")
            .grayscale()
            .pad(top=1, bottom=1, left=2, right=2, mode="reflect")
        )
        lf = pl.LazyFrame({"img": [png]})
        result = lf.select(out=pl.col("img").cv.pipe(pipe).sink("tensor")).collect()
        actual = numpy_from_struct(result.row(0)[0])
        np.testing.assert_array_equal(actual, expected)

    @pytest.mark.parity(
        ops=["pad", "grayscale"],
        against='NumPy `np.pad(mode="symmetric")`',
        tolerance="exact",
    )
    def test_symmetric_pad_small(self) -> None:
        """Verify symmetric padding matches np.pad(mode='symmetric')."""
        arr = np.arange(12, dtype=np.uint8).reshape(3, 4)
        expected_2d = np.pad(arr, ((1, 1), (2, 2)), mode="symmetric")
        expected = expected_2d[:, :, np.newaxis]

        png = _encode_png(arr)
        pipe = (
            Pipeline()
            .source("image_bytes")
            .grayscale()
            .pad(top=1, bottom=1, left=2, right=2, mode="symmetric")
        )
        lf = pl.LazyFrame({"img": [png]})
        result = lf.select(out=pl.col("img").cv.pipe(pipe).sink("tensor")).collect()
        actual = numpy_from_struct(result.row(0)[0])
        np.testing.assert_array_equal(actual, expected)

    @pytest.mark.parity(
        ops=["pad"],
        against='NumPy `np.pad(mode="reflect")`, three channels',
        tolerance="exact",
    )
    def test_reflect_pad_rgb(self, rgb_image: np.ndarray, rgb_png: bytes) -> None:
        """Verify reflect padding works for multi-channel images."""
        pad_width = ((2, 3), (4, 5), (0, 0))
        expected = np.pad(rgb_image, pad_width, mode="reflect")

        pipe = (
            Pipeline()
            .source("image_bytes")
            .pad(top=2, bottom=3, left=4, right=5, mode="reflect")
        )
        lf = pl.LazyFrame({"img": [rgb_png]})
        result = lf.select(out=pl.col("img").cv.pipe(pipe).sink("tensor")).collect()
        actual = numpy_from_struct(result.row(0)[0])
        np.testing.assert_array_equal(actual, expected)


# ===========================================================================
# 1C. Intensity Adjustments
# ===========================================================================


@plugin_required
class TestAdjustContrast:
    """Reference tests for adjust_contrast."""

    @pytest.mark.parity(
        ops=["adjust_contrast"],
        against="Definition: contrast factor 1.0 is the identity (u8 -> f32)",
        tolerance="atol 1e-4",
    )
    def test_contrast_factor_1_is_noop(
        self, rgb_image: np.ndarray, rgb_png: bytes
    ) -> None:
        """Factor=1.0 should produce the same image (within float precision)."""
        pipe = Pipeline().source("image_bytes").adjust_contrast(factor=1.0)
        lf = pl.LazyFrame({"img": [rgb_png]})
        result = lf.select(out=pl.col("img").cv.pipe(pipe).sink("tensor")).collect()
        actual = numpy_from_struct(result.row(0)[0])
        np.testing.assert_allclose(actual, rgb_image.astype(np.float32), atol=1e-4)

    @pytest.mark.parity(
        ops=["adjust_contrast"],
        against="NumPy `(img - mean) * factor + mean` in f32",
        tolerance="atol 1e-2",
    )
    def test_contrast_vs_numpy(self, rgb_image: np.ndarray, rgb_png: bytes) -> None:
        """Verify contrast adjustment matches (pixel - mean) * factor + mean."""
        factor = 1.5
        img_f32 = rgb_image.astype(np.float32)
        mean = img_f32.mean()
        expected = (img_f32 - mean) * factor + mean

        pipe = Pipeline().source("image_bytes").adjust_contrast(factor=factor)
        lf = pl.LazyFrame({"img": [rgb_png]})
        result = lf.select(out=pl.col("img").cv.pipe(pipe).sink("tensor")).collect()
        actual = numpy_from_struct(result.row(0)[0])
        np.testing.assert_allclose(actual, expected, atol=1e-2)


@plugin_required
class TestAdjustGamma:
    """Reference tests for adjust_gamma (power-law)."""

    @pytest.mark.parity(
        ops=["adjust_gamma"],
        against="Definition: gamma 1.0 is the identity (u8 -> f32)",
        tolerance="atol 1.0 level",
    )
    def test_gamma_1_is_noop(self, rgb_image: np.ndarray, rgb_png: bytes) -> None:
        """Gamma=1.0 should preserve pixel values."""
        pipe = Pipeline().source("image_bytes").adjust_gamma(gamma=1.0)
        lf = pl.LazyFrame({"img": [rgb_png]})
        result = lf.select(out=pl.col("img").cv.pipe(pipe).sink("tensor")).collect()
        actual = numpy_from_struct(result.row(0)[0])
        np.testing.assert_allclose(actual, rgb_image.astype(np.float32), atol=1.0)

    @pytest.mark.parity(
        ops=["adjust_gamma"],
        against="NumPy `np.power(img / 255, gamma) * 255` in f32",
        tolerance="atol 1.0 level",
    )
    def test_gamma_vs_numpy(self, rgb_image: np.ndarray, rgb_png: bytes) -> None:
        """Verify gamma correction matches (pixel/255)^gamma * 255."""
        gamma = 0.5
        img_f32 = rgb_image.astype(np.float32)
        expected = np.power(img_f32 / 255.0, gamma) * 255.0

        pipe = Pipeline().source("image_bytes").adjust_gamma(gamma=gamma)
        lf = pl.LazyFrame({"img": [rgb_png]})
        result = lf.select(out=pl.col("img").cv.pipe(pipe).sink("tensor")).collect()
        actual = numpy_from_struct(result.row(0)[0])
        np.testing.assert_allclose(actual, expected, atol=1.0)


@plugin_required
@pytest.mark.parity(
    ops=["invert"],
    against="NumPy `255 - img` on u8",
    tolerance="exact",
)
class TestInvert:
    """Reference tests for invert vs NumPy."""

    def test_invert_u8(self, rgb_image: np.ndarray, rgb_png: bytes) -> None:
        """Verify invert matches 255 - pixel for u8 images."""
        expected = 255 - rgb_image

        pipe = Pipeline().source("image_bytes").invert()
        lf = pl.LazyFrame({"img": [rgb_png]})
        result = lf.select(out=pl.col("img").cv.pipe(pipe).sink("tensor")).collect()
        actual = numpy_from_struct(result.row(0)[0])
        np.testing.assert_array_equal(actual, expected)

    @pytest.mark.parity(
        ops=["invert"],
        against="Definition: inverting twice recovers the input",
        tolerance="exact",
    )
    def test_invert_roundtrip(self, rgb_image: np.ndarray, rgb_png: bytes) -> None:
        """Double invert should recover the original image."""
        pipe = Pipeline().source("image_bytes").invert().invert()
        lf = pl.LazyFrame({"img": [rgb_png]})
        result = lf.select(out=pl.col("img").cv.pipe(pipe).sink("tensor")).collect()
        actual = numpy_from_struct(result.row(0)[0])
        np.testing.assert_array_equal(actual, rgb_image)

    @pytest.mark.parametrize(
        "dtype", ["u8", "i8", "u16", "i16", "u32", "i32", "u64", "i64"]
    )
    @pytest.mark.parity(
        ops=["invert"],
        against="NumPy bitwise not `~x` for every integer dtype (u8-i64)",
        tolerance="exact",
    )
    def test_invert_integer_keeps_dtype(self, dtype: str) -> None:
        """Integer invert is ``MAX + MIN - x`` (NumPy's ``~x``) in the input dtype."""
        np_dtype = np.dtype({"u": "uint", "i": "int"}[dtype[0]] + dtype[1:])
        info = np.iinfo(np_dtype)
        rng = np.random.default_rng(7)
        data = rng.integers(info.min, info.max, (4, 5), dtype=np_dtype, endpoint=True)
        data[0, :2] = [info.min, info.max]

        lf = pl.LazyFrame({"buf": [data.tolist()]})
        pipe = Pipeline().source("list", dtype=dtype).invert()
        result = lf.select(out=pl.col("buf").cv.pipe(pipe).sink("tensor")).collect()
        actual = numpy_from_struct(result.row(0)[0])
        assert actual.dtype == np_dtype
        np.testing.assert_array_equal(actual, ~data)


@plugin_required
class TestAdjustBrightness:
    """Reference tests for adjust_brightness (convenience method)."""

    @pytest.mark.parity(
        ops=["adjust_brightness"],
        against="Definition: brightness factor 1.0 preserves values (u8 -> f32)",
        tolerance="atol 1e-4",
    )
    def test_brightness_factor_1_preserves(
        self, rgb_image: np.ndarray, rgb_png: bytes
    ) -> None:
        """Factor=1.0 should produce equivalent values (after f32 promotion + clamp)."""
        pipe = Pipeline().source("image_bytes").adjust_brightness(factor=1.0)
        lf = pl.LazyFrame({"img": [rgb_png]})
        result = lf.select(out=pl.col("img").cv.pipe(pipe).sink("tensor")).collect()
        actual = numpy_from_struct(result.row(0)[0])
        np.testing.assert_allclose(actual, rgb_image.astype(np.float32), atol=1e-4)

    @pytest.mark.parity(
        ops=["adjust_brightness"],
        against="Hand-computed expected values: 200 * 2.0 saturates at 255",
        tolerance="atol 1e-4",
    )
    def test_brightness_saturates(self) -> None:
        """High brightness factor should saturate at 255."""
        arr = np.full((8, 8, 3), 200, dtype=np.uint8)
        png = _encode_png(arr)

        pipe = Pipeline().source("image_bytes").adjust_brightness(factor=2.0)
        lf = pl.LazyFrame({"img": [png]})
        result = lf.select(out=pl.col("img").cv.pipe(pipe).sink("tensor")).collect()
        actual = numpy_from_struct(result.row(0)[0])
        np.testing.assert_allclose(actual, np.full((8, 8, 3), 255.0), atol=1e-4)

    @staticmethod
    def _brightened(
        values: np.ndarray, pl_dtype: pl.DataType, **source: str
    ) -> np.ndarray:
        """``adjust_brightness(factor=1.5)`` of one row of *values*, read back."""
        lf = pl.LazyFrame(
            {"a": pl.Series([values.tolist()], dtype=pl.Array(pl_dtype, values.shape))}
        )
        pipe = Pipeline().source("array", **source).adjust_brightness(factor=1.5)
        out = lf.select(o=pl.col("a").cv.pipe(pipe).sink("tensor")).collect()
        return numpy_from_struct(out.row(0)[0])

    @pytest.mark.parity(
        ops=["adjust_brightness"],
        against="NumPy `clip(x * factor, 0, 65535)` on u16: the dtype's own range",
        tolerance="exact",
    )
    @pytest.mark.parametrize("source", [{}, {"dtype": "u16"}], ids=["auto", "declared"])
    def test_brightness_saturates_at_a_u16_images_own_range(self, source: dict) -> None:
        """A 16-bit image saturates at 65535, its dtype's largest value (Rust's
        ``DType::value_range_max``, which gamma, invert and the colour
        conversions read), not at 255. The bound is read where the row runs,
        so it is the same whether or not the source declares its dtype."""
        values = np.array([[0, 100, 200, 1000, 40000, 65535]], np.uint16)
        out = self._brightened(values, pl.UInt16(), **source)
        expected = np.clip(values.astype(np.float32) * 1.5, 0, 65535)
        assert np.array_equal(out, expected), out.ravel().tolist()

    @pytest.mark.parity(
        ops=["adjust_brightness"],
        against="NumPy `clip(x * factor, 0, 32767)` on i16: the dtype's own range",
        tolerance="exact",
    )
    def test_brightness_saturates_at_an_i16_images_own_range(self) -> None:
        values = np.array([[-200, 0, 100, 200, 20000, 32767]], np.int16)
        out = self._brightened(values, pl.Int16(), dtype="i16")
        expected = np.clip(values.astype(np.float32) * 1.5, 0, 32767)
        assert np.array_equal(out, expected), out.ravel().tolist()

    @pytest.mark.parity(
        ops=["adjust_brightness"],
        against="NumPy `clip(x * factor, 0, 1)` on f32: a float image is in [0, 1]",
        tolerance="exact",
    )
    def test_brightness_saturates_a_float_image_at_one(self) -> None:
        """A float image is in [0, 1] (``DType::value_range_max`` is 1.0 for
        the floats), as ``adjust_gamma`` and ``invert`` read one."""
        values = np.array([[0.0, 0.25, 0.5, 0.8, 1.0]], np.float32)
        out = self._brightened(values, pl.Float32(), dtype="f32")
        expected = np.clip(values * np.float32(1.5), 0, 1)
        assert np.array_equal(out, expected), out.ravel().tolist()

    @pytest.mark.parity(
        ops=["adjust_brightness"],
        against="Definition: an f32 left by a promoting op is a float image, "
        "saturating at 1.0",
        tolerance="exact",
    )
    def test_a_float_left_by_a_promoting_op_is_read_as_a_float(self) -> None:
        """The rule has no exception for an f32 that came from an integer
        image: ``adjust_contrast`` leaves u8 pixels as f32 in 0..255, which
        brightness then reads as a float image and saturates at 1.0, as
        ``adjust_gamma`` and ``invert`` after a promoting op do. Pinned so a
        change to it is a decision."""
        png = _encode_png(np.full((4, 4, 3), 100, dtype=np.uint8))
        pipe = (
            Pipeline()
            .source("image_bytes")
            .adjust_contrast(factor=1.0)
            .adjust_brightness(factor=1.5)
        )
        out = (
            pl.LazyFrame({"img": [png]})
            .select(o=pl.col("img").cv.pipe(pipe).sink("tensor"))
            .collect()
        )
        actual = numpy_from_struct(out.row(0)[0])
        assert np.array_equal(actual, np.ones((4, 4, 3), np.float32))

    @pytest.mark.parity(
        ops=["adjust_brightness"],
        against="Cross-check: `scale(f).clamp(0, 255)`, the pair it was before it "
        "was an op, on every u8 value",
        tolerance="exact",
    )
    @pytest.mark.parametrize(
        ("declared", "preserve_dtype"),
        [(False, False), (True, False), (True, True)],
        ids=["auto", "declared", "declared-preserve_dtype"],
    )
    def test_u8_is_bit_identical_to_scale_then_clamp(
        self, declared: bool, preserve_dtype: bool
    ) -> None:
        """All 256 u8 values at several factors, from an image source with
        and without a declared dtype, promoted to f32 and cast back to u8
        (``preserve_dtype`` needs the declared dtype)."""
        ramp = np.arange(256, dtype=np.uint8).reshape(16, 16, 1).repeat(3, axis=2)
        lf = pl.LazyFrame({"img": [_encode_png(ramp)]})
        src = Pipeline().source("image_bytes", **({"dtype": "u8"} if declared else {}))
        for factor in (0.0, 0.3, 0.5, 1.0, 1.2, 1.3, 1.5, 2.0, 3.7, -1.0):
            new = src.adjust_brightness(factor=factor, preserve_dtype=preserve_dtype)
            old = src.scale(factor).clamp(0.0, 255.0)
            if preserve_dtype:
                old = old.cast("u8")
            out = lf.select(
                new=pl.col("img").cv.pipe(new).sink("tensor"),
                old=pl.col("img").cv.pipe(old).sink("tensor"),
            ).collect()
            got = numpy_from_struct(out["new"][0])
            want = numpy_from_struct(out["old"][0])
            assert (
                got.dtype == want.dtype == (np.uint8 if preserve_dtype else np.float32)
            )
            assert got.tobytes() == want.tobytes(), factor


# ===========================================================================
# Pipeline builder contract tests (no plugin required)
# ===========================================================================


class TestPhase1Contracts:
    """Test that pipeline builder correctly tracks dtype/ndim for Phase 1 ops."""

    @pytest.mark.parity(
        ops=["channel_select"],
        against="Hand-computed expected values: the domain stays `buffer`",
        tolerance="exact",
    )
    def test_channel_select_stays_a_buffer(self) -> None:
        """channel_select stays in the buffer domain."""
        pipe = Pipeline().source("image_bytes").channel_select(index=0)
        assert pipe.current_domain() == "buffer"

    @pytest.mark.parity(
        ops=["channel_swap"],
        against="Hand-computed expected values: the domain stays `buffer`",
        tolerance="exact",
    )
    def test_channel_swap_preserves_ndim(self) -> None:
        """channel_swap should preserve ndim."""
        pipe = Pipeline().source("image_bytes").channel_swap(order=[2, 1, 0])
        assert pipe.current_domain() == "buffer"

    @pytest.mark.parity(
        ops=["invert"],
        against="Hand-computed expected values: planned dtype is not promoted",
        tolerance="exact",
    )
    def test_invert_preserves_dtype(self) -> None:
        """invert should preserve the input dtype (not promote to float)."""
        pipe = Pipeline().source("image_bytes").invert()
        assert planned(pipe).dtype == "auto"

    @pytest.mark.parity(
        ops=["adjust_contrast"],
        against="Hand-computed expected values: planned dtype u8 -> f32",
        tolerance="exact",
    )
    def test_adjust_contrast_promotes_dtype(self) -> None:
        """adjust_contrast should promote integer dtypes to float."""
        pipe = Pipeline().source("image_bytes", dtype="u8").adjust_contrast(factor=1.5)
        assert planned(pipe).dtype == "f32"

    @pytest.mark.parity(
        ops=["adjust_gamma"],
        against="Hand-computed expected values: planned dtype u8 -> f32",
        tolerance="exact",
    )
    def test_adjust_gamma_promotes_dtype(self) -> None:
        """adjust_gamma should promote integer dtypes to float."""
        pipe = Pipeline().source("image_bytes", dtype="u8").adjust_gamma(gamma=0.5)
        assert planned(pipe).dtype == "f32"

    @pytest.mark.parity(
        ops=["adjust_brightness"],
        against="Hand-computed expected values: one `adjust_brightness` op",
        tolerance="exact",
    )
    def test_brightness_is_one_op(self) -> None:
        """adjust_brightness is an op of its own (its clamp bound is the
        dtype's range, which only execution knows), not a scale + clamp pair."""
        pipe = Pipeline().source("image_bytes").adjust_brightness(factor=1.5)
        assert op_names(pipe) == ["adjust_brightness"]
