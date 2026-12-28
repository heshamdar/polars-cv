"""``sink("jpeg", chroma=...)``: the resolution colour is stored at.

``"full"``, the default, is held to the ``image`` crate's encoder in Rust
(``kernels/jpeg_encode.rs``), and ``"half"`` to a plain encoder there. Both
share the header, so what the files are is read here by libjpeg-turbo.
"""

from __future__ import annotations

import io

import numpy as np
import polars as pl
import pytest
from PIL import Image

from polars_cv import Pipeline

from .conftest import plugin_required

#: On, beside and below the 16x16 pixels that share a block of half chroma.
SIZES = [(1, 1), (3, 2), (16, 16), (24, 24), (17, 31), (90, 67), (200, 131), (400, 8)]


def _photo(width: int, height: int, channels: int = 3) -> np.ndarray:
    """Smooth shading, a hard edge between two colours, and a little noise."""
    y, x = np.mgrid[:height, :width]
    waves = [
        128 + 80 * np.sin(x / a + y / b) for a, b in ((19, 24), (15, 31), (23, 17))
    ]
    image = np.stack(waves[:channels], axis=-1)
    image[y > x + 9] = [200, 40, 60][:channels]
    noise = np.random.default_rng(width).normal(0, 3, image.shape)
    return (image + noise).clip(0, 255).astype(np.uint8)


def _encode(image: np.ndarray, **params: object) -> bytes:
    lf = pl.LazyFrame({"x": pl.Series([image.tolist()])})
    pipe = Pipeline().source("list", dtype="u8")
    return lf.select(out=pl.col("x").cv.pipe(pipe).sink("jpeg", **params)).collect()[
        "out"
    ][0]  # ty: ignore[invalid-argument-type]


def _libjpegs(image: np.ndarray, quality: int) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(image).save(buf, "JPEG", quality=quality, subsampling="4:2:0")
    return buf.getvalue()


def _decoded(data: bytes) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(data))).astype(int)


@plugin_required
@pytest.mark.parametrize(("chroma", "luma"), [("full", 1), ("half", 2)])
def test_the_file_states_its_chroma_resolution(chroma: str, luma: int) -> None:
    file = Image.open(io.BytesIO(_encode(_photo(33, 20), chroma=chroma)))
    # Per component: its id, its samples across and down an MCU, its table.
    assert file.layer == [(1, luma, luma, 0), (2, 1, 1, 1), (3, 1, 1, 1)]  # ty: ignore[unresolved-attribute]


@plugin_required
@pytest.mark.parametrize("quality", [20, 85, 100])
@pytest.mark.parametrize("size", SIZES)
def test_half_chroma_is_as_good_as_libjpeg_turbos(
    size: tuple[int, int], quality: int
) -> None:
    """The two round differently, so pixels differ by a level or so: neither the
    error against the image nor the size of the file is worse."""
    image = _photo(*size)
    ours, theirs = (
        _encode(image, chroma="half", quality=quality),
        _libjpegs(image, quality),
    )
    apart = np.abs(_decoded(ours) - _decoded(theirs)).mean()
    errors = [np.abs(_decoded(data) - image).mean() for data in (ours, theirs)]
    assert apart < 2
    assert errors[0] < errors[1] * 1.02 + 0.1
    assert len(ours) < len(theirs) * 1.02 + 40


@plugin_required
def test_the_brightness_is_the_same_at_either_resolution() -> None:
    full, half = (_encode(_photo(90, 67), chroma=c) for c in ("full", "half"))
    luma = []
    for data in (full, half):
        file = Image.open(io.BytesIO(data))
        file.draft("L", file.size)
        luma.append(np.asarray(file))
    np.testing.assert_array_equal(*luma)
    assert len(half) < len(full)


@plugin_required
def test_full_is_the_default_and_gray_has_no_colour() -> None:
    colour, gray = _photo(33, 20), _photo(33, 20, channels=1)
    assert _encode(colour) == _encode(colour, chroma="full")
    assert _encode(gray, chroma="half") == _encode(gray)
