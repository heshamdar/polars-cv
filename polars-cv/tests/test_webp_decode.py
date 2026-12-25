"""Lossy WebP decodes to libwebp's pixels, bit for bit.

The decoder is vendored with rewritten hot loops
(``vendor/image-webp/VENDORED.md``): the loop filter, the coefficient reader,
the inverse DCT and the colour conversion. Pillow decodes with libwebp, whose
output VP8 fixes up to the colour conversion, and image-webp takes that from
libwebp too, so any difference is a bug.
"""

from __future__ import annotations

import io
import struct
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from PIL import Image

from polars_cv import Pipeline, numpy_from_struct

from .conftest import plugin_required

_FIXTURES = Path(__file__).parent / "fixtures" / "webp"


def _content(kind: str, width: int, height: int) -> np.ndarray:
    """Noise fills every coefficient and overflows the filters' limits; a
    smooth image has edges the filters act on, and blocks of a DC alone."""
    rng = np.random.default_rng(width * 1000 + height)
    if kind == "noise":
        return rng.integers(0, 256, (height, width, 3), np.uint8)
    y, x = np.mgrid[:height, :width]
    waves = [128 + 90 * np.sin(x / a + y / b) for a, b in ((9, 14), (5, 31), (23, 7))]
    disc = (x - width / 2) ** 2 + (y - height / 2) ** 2 < (min(width, height) / 3) ** 2
    image = np.stack(waves, axis=-1)
    image[disc] = 255 - image[disc]
    return (image + rng.normal(0, 3, image.shape)).clip(0, 255).astype(np.uint8)


def _assert_decodes_like_libwebp(data: bytes) -> None:
    df = pl.DataFrame({"img": [data]}, schema={"img": pl.Binary})
    pipe = Pipeline().source("image_bytes")
    out = df.select(out=pl.col("img").cv.pipe(pipe).sink("tensor"))
    got = numpy_from_struct(out["out"][0])
    np.testing.assert_array_equal(got, np.asarray(Image.open(io.BytesIO(data))))


@plugin_required
@pytest.mark.parametrize("quality", [0, 10, 40, 75, 100])
@pytest.mark.parametrize("kind", ["noise", "smooth"])
@pytest.mark.parametrize(
    "size", [(1, 1), (2, 3), (16, 16), (17, 31), (40, 33), (67, 90)]
)
def test_lossy_webp_is_libwebps(size: tuple[int, int], kind: str, quality: int) -> None:
    """Sizes on, beside and below a 16x16 macroblock; qualities from the
    strongest filter to none."""
    buf = io.BytesIO()
    Image.fromarray(_content(kind, *size)).save(buf, "WEBP", quality=quality)
    _assert_decodes_like_libwebp(buf.getvalue())


@plugin_required
def test_lossy_webp_with_alpha_is_libwebps() -> None:
    color, alpha = _content("smooth", 53, 38), _content("noise", 53, 38)[..., :1]
    buf = io.BytesIO()
    Image.fromarray(np.concatenate([color, alpha], axis=-1)).save(
        buf, "WEBP", quality=60
    )
    _assert_decodes_like_libwebp(buf.getvalue())


def _chunk(name: bytes, data: bytes) -> bytes:
    return name + struct.pack("<I", len(data)) + data + b"\0" * (len(data) % 2)


@plugin_required
@pytest.mark.parametrize("filtering", [0, 1, 2, 3])
@pytest.mark.parametrize("size", [(1, 1), (1, 9), (9, 1), (53, 38)])
def test_every_alpha_filter_is_undone_as_by_libwebp(
    size: tuple[int, int], filtering: int
) -> None:
    """None, horizontal, vertical and gradient, over any bytes: the plane is stored
    as it is, which encoders do not, so that none of it hangs on what they choose."""
    (width, height), buf = size, io.BytesIO()
    Image.fromarray(_content("smooth", *size)).save(buf, "WEBP", quality=60)
    residues = np.random.default_rng(filtering).integers(0, 256, width * height)
    flags = struct.pack("<I", 0x10) + (width - 1).to_bytes(3, "little")
    chunks = (
        _chunk(b"VP8X", flags + (height - 1).to_bytes(3, "little"))
        + _chunk(b"ALPH", bytes([filtering << 2]) + residues.astype(np.uint8).tobytes())
        + buf.getvalue()[12:]
    )
    data = _chunk(b"RIFF", b"WEBP" + chunks)
    assert Image.open(io.BytesIO(data)).mode == "RGBA"
    _assert_decodes_like_libwebp(data)


@plugin_required
def test_a_lossy_webp_cut_short_is_refused() -> None:
    """Its last coefficients are not there: an error, as from libwebp, not pixels."""
    buf = io.BytesIO()
    Image.fromarray(_content("noise", 67, 90)).save(buf, "WEBP", quality=40)
    frame = buf.getvalue()[buf.getvalue().index(b"VP8 ") + 8 :]
    for cut in range(4, 100, 2):
        chunk = b"WEBPVP8 " + struct.pack("<I", len(frame) - cut) + frame[:-cut]
        data = b"RIFF" + struct.pack("<I", len(chunk)) + chunk
        with pytest.raises(OSError, match="failed to read next frame|could not create"):
            Image.open(io.BytesIO(data)).load()
        with pytest.raises(pl.exceptions.ComputeError):
            _assert_decodes_like_libwebp(data)


@plugin_required
def test_the_simple_loop_filter_is_libwebps() -> None:
    """The other of VP8's two loop filters, which Pillow cannot ask for:
    ``cwebp -nostrong -f 60 -sharpness 3 -segments 4 -q 55`` on a photo."""
    _assert_decodes_like_libwebp((_FIXTURES / "simple_filter.webp").read_bytes())
