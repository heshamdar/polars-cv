"""WebP decodes to libwebp's pixels, bit for bit.

The decoder is vendored with rewritten hot loops for lossy files
(``vendor/image-webp/VENDORED.md``): the loop filter, the coefficient reader,
the inverse DCT and the colour conversion. Pillow decodes with libwebp, whose
output VP8 fixes up to the colour conversion, and image-webp takes that from
libwebp too, so any difference in the pixels is a bug. (But for the colour under
an alpha of 0 in a frame that is blended: here the canvas's, there the frame's.)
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
    query = df.lazy().select(out=pl.col("img").cv.pipe(pipe).sink("tensor"))
    got = numpy_from_struct(query.collect()["out"][0])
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


def _animated(width: int, height: int) -> bytes:
    """Two 64x48 frames with alpha. The first is clear but for 40x33 at (10, 8), so the
    file holds no more of it, and gives this size in its own header. Up to 48x48 that
    is no more macroblocks than it has data for."""
    color = _content("smooth", 40, 33)
    frame = np.concatenate([color, color[::-1, :, :1]], axis=-1)
    frame = np.pad(frame, ((8, 7), (10, 14), (0, 0)))
    first, second = Image.fromarray(frame), Image.fromarray(255 - frame)
    buf = io.BytesIO()
    first.save(buf, "WEBP", save_all=True, append_images=[second], quality=60)
    data = bytearray(buf.getvalue())
    size = data.index(b"\x9d\x01\x2a", data.index(b"VP8 ")) + 3
    assert data.index(b"ANMF") < data.index(b"ALPH") < size
    data[size : size + 4] = struct.pack("<HH", width, height)
    return bytes(data)


_NOT_40X33 = [
    *[(48, 33), (40, 48)],  # wider, taller than the frame's place in the animation
    *[(48, 16), (16, 48), (33, 40)],  # the same with fewer pixels, with as many
    *[(39, 33), (40, 32), (24, 24)],  # smaller
    *[(0, 33), (40, 0)],  # without any pixels
]


@plugin_required
@pytest.mark.parametrize("size", _NOT_40X33)
def test_an_animated_frame_that_is_not_its_places_size_is_refused(
    size: tuple[int, int],
) -> None:
    """With a decode error: not with the decoder's panic, and not with skewed pixels.
    libwebp goes by the frame's own size instead. The difference is meant: without
    alpha such a frame is refused too."""
    with pytest.raises(pl.exceptions.ComputeError, match="Inconsistent image sizes"):
        _assert_decodes_like_libwebp(_animated(*size))


@plugin_required
@pytest.mark.parametrize("size", _NOT_40X33)
def test_an_animated_frame_that_is_not_its_places_size_nulls_its_row_alone(
    size: tuple[int, int],
) -> None:
    """The source's ``on_error`` covers what a decode returns; a panic passes it by
    and fails the query, the good rows with it."""
    good = _animated(40, 33)
    df = pl.DataFrame({"img": [good, _animated(*size), good]})
    pipe = Pipeline().source("image_bytes", on_error="null")
    query = df.lazy().select(out=pl.col("img").cv.pipe(pipe).sink("tensor"))
    out = query.collect()["out"]
    assert out.is_null().to_list() == [False, True, False]
    np.testing.assert_array_equal(
        numpy_from_struct(out[2]), np.asarray(Image.open(io.BytesIO(good)))
    )


@plugin_required
def test_the_simple_loop_filter_is_libwebps() -> None:
    """The other of VP8's two loop filters, which Pillow cannot ask for:
    ``cwebp -nostrong -f 60 -sharpness 3 -segments 4 -q 55`` on a photo."""
    _assert_decodes_like_libwebp((_FIXTURES / "simple_filter.webp").read_bytes())


@plugin_required
def test_a_lossless_webp_with_back_references_of_58_bits_decodes() -> None:
    """The decoder has at least 56 bits at hand when a symbol begins, and refused such
    a file as corrupt. libwebp writes them for large pictures; ``generate.py`` beside
    this one wrote it by hand."""
    _assert_decodes_like_libwebp((_FIXTURES / "far_copies.webp").read_bytes())


@plugin_required
def test_a_blended_first_frame_is_as_stored() -> None:
    """Every colour at every alpha but 0, blended over the empty canvas. A debug build,
    which has the decoder's assertions, stopped at 255 with an alpha of 1."""
    alpha, colour = np.mgrid[1:256, :256]
    frame = np.stack([colour, colour, colour, alpha], axis=-1).astype(np.uint8)
    first, second = Image.fromarray(frame), Image.fromarray(255 - frame)
    buf = io.BytesIO()
    first.save(buf, "WEBP", save_all=True, append_images=[second], lossless=True)
    data = bytearray(buf.getvalue())
    flags = data.index(b"ANMF") + 23
    assert data[flags] == 2, "libwebp writes a first frame that replaces the canvas"
    data[flags] = 0
    _assert_decodes_like_libwebp(bytes(data))
