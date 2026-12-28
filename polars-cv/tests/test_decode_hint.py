"""
Tests for the explicit decode-scale assertion (`source(decode_max_size=...)`).

JPEG sources honor the assertion via IDCT scaling (1/8, 1/4, 1/2): the
decoder skips work and memory while guaranteeing the long side never drops
below min(decode_max_size, original). Other formats ignore the assertion and
decode at full size. The assertion is explicit opt-in because a scaled
decode followed by a resize is not bit-identical to a full decode followed
by the same resize.
"""

from __future__ import annotations

import io

import numpy as np
import polars as pl
import pytest

from polars_cv import Pipeline, numpy_from_struct
from tests._plan_view import source_of
from tests.conftest import plugin_required


def _jpeg(width: int, height: int, quality: int = 92) -> bytes:
    from PIL import Image

    rng = np.random.default_rng(7)
    # Smooth gradient + mild noise: realistic JPEG content, stable under
    # compression.
    yy, xx = np.mgrid[0:height, 0:width]
    base = (xx * 255 / max(width - 1, 1) + yy * 64 / max(height - 1, 1)) % 255
    arr = np.stack([base, base * 0.7, base * 0.4], axis=-1)
    arr = (arr + rng.normal(0, 2, arr.shape)).clip(0, 255).astype(np.uint8)
    img = Image.fromarray(arr, "RGB")
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def _gray_jpeg(width: int, height: int) -> bytes:
    from PIL import Image

    arr = np.linspace(0, 255, width * height).reshape(height, width).astype(np.uint8)
    img = Image.fromarray(arr, "L")
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def _png(width: int, height: int) -> bytes:
    from PIL import Image

    arr = np.full((height, width, 3), 100, dtype=np.uint8)
    img = Image.fromarray(arr, "RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class TestDecodeMaxSizeValidation:
    def test_rejected_for_non_image_sources(self) -> None:
        # Applicability is decided by the typed source formats for every
        # keyword alike, so the message is the shared one; this parameter's own
        # bespoke check (the only one of the seven that raised) is gone.
        with pytest.raises(ValueError, match="'decode_max_size' does not apply"):
            Pipeline().source("blob", decode_max_size=100)

    def test_rejected_for_non_positive(self) -> None:
        with pytest.raises(ValueError, match="positive int"):
            Pipeline().source("image_bytes", decode_max_size=0)

    def test_serialized_into_spec(self) -> None:
        import json

        pipe = Pipeline().source("image_bytes", decode_max_size=256)
        spec = json.loads(pipe._to_json())
        assert spec["source"]["decode_max_size"] == 256

    def test_accepted_by_an_auto_source(self) -> None:
        """`auto` may resolve to an image source, so the field applies there."""
        pipe = Pipeline().source("auto", decode_max_size=64)
        assert source_of(pipe).decode_max_size == 64


@plugin_required
class TestJpegScaledDecode:
    def test_decodes_at_reduced_scale(self) -> None:
        # 800x600 with a 100px assertion: 1/8 scale -> 100x75 (long side
        # stays >= 100).
        lf = pl.LazyFrame({"img": [_jpeg(800, 600)]})
        pipe = Pipeline().source("image_bytes", decode_max_size=100)
        out = lf.with_columns(out=pl.col("img").cv.pipe(pipe).sink("tensor")).collect()
        arr = numpy_from_struct(out["out"][0])
        assert arr.shape == (75, 100, 3)
        assert arr.dtype == np.uint8

    def test_long_side_never_below_assertion(self) -> None:
        # 1/8 would give 62x50 (< 100 on the long side); the decoder must
        # pick 1/4 -> 125x100.
        lf = pl.LazyFrame({"img": [_jpeg(500, 400)]})
        pipe = Pipeline().source("image_bytes", decode_max_size=100)
        out = lf.with_columns(out=pl.col("img").cv.pipe(pipe).sink("tensor")).collect()
        arr = numpy_from_struct(out["out"][0])
        assert max(arr.shape[0], arr.shape[1]) >= 100
        assert arr.shape == (100, 125, 3)

    def test_assertion_larger_than_image_is_full_decode(self) -> None:
        lf = pl.LazyFrame({"img": [_jpeg(80, 60)]})
        pipe = Pipeline().source("image_bytes", decode_max_size=1024)
        out = lf.with_columns(out=pl.col("img").cv.pipe(pipe).sink("tensor")).collect()
        assert numpy_from_struct(out["out"][0]).shape == (60, 80, 3)

    @pytest.mark.parametrize("decode_max_size", [80, 81, 160, 4096])
    @pytest.mark.parametrize("gray", [False, True])
    def test_no_reduction_is_the_full_decoders_pixels(
        self, decode_max_size: int, gray: bool
    ) -> None:
        """An assertion the image already meets changes nothing.

        With no reduction to make, the row is byte-identical to leaving the
        option out.
        """
        jpg = _gray_jpeg(80, 60) if gray else _jpeg(80, 60)
        lf = pl.LazyFrame({"img": [jpg]})

        def decode(**source_kwargs: int) -> np.ndarray:
            pipe = Pipeline().source("image_bytes", **source_kwargs)
            out = lf.select(out=pl.col("img").cv.pipe(pipe).sink("tensor")).collect()
            return numpy_from_struct(out["out"][0])

        full = decode()
        hinted = decode(decode_max_size=decode_max_size)
        assert hinted.shape == full.shape
        assert np.array_equal(hinted, full), (
            f"max difference {np.abs(hinted.astype(int) - full.astype(int)).max()}"
        )

    @pytest.mark.parametrize("factor", [2, 4, 8])
    @pytest.mark.parametrize("mode", ["RGB", "L", "CMYK"])
    def test_a_reduced_decode_is_libjpeg_turbos(self, mode: str, factor: int) -> None:
        """Pixel for pixel, at sizes that are not a multiple of the factor.

        A CMYK file reduces like any other, to RGB as its full decode does;
        libjpeg leaves the conversion to its caller, so there only the size
        is libjpeg-turbo's to give.
        """
        from PIL import Image

        buf = io.BytesIO()
        Image.open(io.BytesIO(_jpeg(405, 299))).convert(mode).save(buf, "JPEG")
        jpg = buf.getvalue()
        width, height = (-(-side // factor) for side in (405, 299))
        reference = Image.open(io.BytesIO(jpg))
        reference.draft(mode, (405 // factor, 299 // factor))
        assert reference.size == (width, height)

        pipe = Pipeline().source("image_bytes", decode_max_size=width)
        lf = pl.LazyFrame({"img": [jpg]})
        out = lf.select(out=pl.col("img").cv.pipe(pipe).sink("tensor")).collect()
        arr = numpy_from_struct(out["out"][0])
        assert arr.shape == (height, width, 1 if mode == "L" else 3)
        if mode != "CMYK":
            assert np.array_equal(arr.squeeze(), np.asarray(reference))

    def test_grayscale_jpeg_shape_matches_full_decode(self) -> None:
        jpg = _gray_jpeg(400, 320)
        lf = pl.LazyFrame({"img": [jpg]})
        full = lf.with_columns(
            out=pl.col("img").cv.pipe(Pipeline().source("image_bytes")).sink("tensor")
        ).collect()
        scaled = lf.with_columns(
            out=pl.col("img")
            .cv.pipe(Pipeline().source("image_bytes", decode_max_size=50))
            .sink("tensor")
        ).collect()
        assert numpy_from_struct(full["out"][0]).shape == (320, 400, 1)
        assert numpy_from_struct(scaled["out"][0]).shape == (40, 50, 1)

    def test_png_ignores_assertion(self) -> None:
        lf = pl.LazyFrame({"img": [_png(200, 150)]})
        pipe = Pipeline().source("image_bytes", decode_max_size=50)
        out = lf.with_columns(out=pl.col("img").cv.pipe(pipe).sink("tensor")).collect()
        assert numpy_from_struct(out["out"][0]).shape == (150, 200, 3)

    def test_thumbnail_pipeline_close_to_full_decode(self) -> None:
        # The canonical use: scaled decode + resize must be visually
        # equivalent (not bit-identical) to full decode + resize.
        jpg = _jpeg(800, 600)
        lf = pl.LazyFrame({"img": [jpg]})

        def thumb(**source_kwargs):
            pipe = (
                Pipeline()
                .source("image_bytes", **source_kwargs)
                .resize(height=48, width=64)
            )
            out = lf.with_columns(
                out=pl.col("img").cv.pipe(pipe).sink("tensor")
            ).collect()
            return numpy_from_struct(out["out"][0]).astype(np.float64)

        full = thumb()
        fast = thumb(decode_max_size=64)
        assert fast.shape == full.shape
        mean_abs_diff = np.abs(full - fast).mean()
        assert mean_abs_diff < 4.0, f"thumbnails diverged: {mean_abs_diff=}"

    def test_dtype_assertion_still_applies(self) -> None:
        # source(dtype=...) casting composes with the scaled decode.
        lf = pl.LazyFrame({"img": [_jpeg(800, 600)]})
        pipe = Pipeline().source("image_bytes", dtype="f32", decode_max_size=100)
        out = lf.with_columns(out=pl.col("img").cv.pipe(pipe).sink("tensor")).collect()
        arr = numpy_from_struct(out["out"][0])
        assert arr.dtype == np.float32
        assert arr.shape == (75, 100, 3)

    def test_file_path_source_honors_assertion(self, tmp_path) -> None:
        p = tmp_path / "big.jpg"
        p.write_bytes(_jpeg(800, 600))
        lf = pl.LazyFrame({"paths": [str(p)]})
        pipe = Pipeline().source(
            "file_path", decode_max_size=100, allowed_roots=[str(tmp_path)]
        )
        out = lf.with_columns(
            out=pl.col("paths").cv.pipe(pipe).sink("tensor")
        ).collect()
        assert numpy_from_struct(out["out"][0]).shape == (75, 100, 3)


@plugin_required
class TestDecodeBudget:
    """`decode_max_size` holds its scaled decode to the decode memory limit."""

    @staticmethod
    def _claiming(data: bytes, marker: bytes, side: int) -> bytes:
        """`data` with its frame header claiming `side` x `side`."""
        import struct

        patched = bytearray(data)
        sof = patched.index(marker)
        patched[sof + 5 : sof + 9] = struct.pack(">HH", side, side)
        return bytes(patched)

    @staticmethod
    def _decode(data: bytes, max_size: int) -> pl.DataFrame:
        pipe = Pipeline().source("image_bytes", decode_max_size=max_size)
        lf = pl.LazyFrame({"img": [data]}, schema={"img": pl.Binary})
        return lf.select(out=pl.col("img").cv.pipe(pipe).sink("tensor")).collect()

    def test_a_scaled_decode_over_the_budget_is_refused(self) -> None:
        """A 2 KB file claiming 30000 x 30000: at 1/2 scale that is
        15000 x 15000 x 3 (675 MB), over the limit a decode is held to."""
        data = self._claiming(_jpeg(64, 64), b"\xff\xc0", 30000)
        with pytest.raises(pl.exceptions.ComputeError, match="Memory limit"):
            self._decode(data, 15000)
