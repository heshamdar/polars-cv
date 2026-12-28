"""EXIF orientation: ``source(orientation="exif")`` and ``image_info()``.

A camera stores the sensor's pixels and tags how to turn them for display.
The default, ``orientation="stored"``, decodes the pixels as stored (what PIL's
``Image.open`` gives, and what polars-cv always did). ``orientation="exif"``
applies the tag, as ``PIL.ImageOps.exif_transpose`` does. ``image_info()``
reports the tag without decoding, so the displayed size is computable.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
from PIL import Image, ImageOps

from polars_cv import Pipeline, numpy_from_struct

from .conftest import make_webp_tagged_at, plugin_required

pytestmark = plugin_required

ORIENTATION = 0x0112
TAGS = list(range(1, 9))
H, W = 16, 24


def _pixels() -> np.ndarray:
    """An image no flip or transpose maps to itself: every quadrant differs."""
    yy, xx = np.mgrid[0:H, 0:W]
    return np.stack([xx * 10, yy * 15, (xx + 2 * yy) * 5], axis=-1).astype(np.uint8)


def _encode(fmt: str, tag: int | None, exif: bytes | None = None) -> bytes:
    img = Image.fromarray(_pixels(), "RGB")
    kwargs: dict[str, Any] = {}
    if fmt == "TIFF":
        if tag is not None:
            kwargs["tiffinfo"] = {ORIENTATION: tag}
    elif exif is not None:
        kwargs["exif"] = exif
    elif tag is not None:
        data = Image.Exif()
        data[ORIENTATION] = tag
        kwargs["exif"] = data
    if fmt == "WEBP":
        kwargs["lossless"] = True
    if fmt == "JPEG":
        kwargs["quality"] = 95
    buf = io.BytesIO()
    img.save(buf, format=fmt, **kwargs)
    return buf.getvalue()


def _decode(data: bytes, **source: Any) -> np.ndarray:
    lf = pl.LazyFrame({"img": [data]}, schema={"img": pl.Binary})
    pipe = Pipeline().source("image_bytes", **source)
    return numpy_from_struct(
        lf.select(o=pl.col("img").cv.pipe(pipe).sink("tensor")).collect()["o"][0]
    )


def _displayed(stored: np.ndarray, tag: int | None) -> np.ndarray:
    """PIL's ``exif_transpose`` of exactly these pixels under *tag*."""
    img = Image.fromarray(stored)
    if tag is not None:
        img.getexif()[ORIENTATION] = tag
    return np.asarray(ImageOps.exif_transpose(img))


FORMATS = ["JPEG", "PNG", "WEBP", "TIFF"]


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("tag", TAGS)
def test_exif_applies_the_tag_as_pil_does(fmt: str, tag: int) -> None:
    data = _encode(fmt, tag)
    stored = _decode(data)
    assert stored.shape == (H, W, 3), "the default decodes the stored layout"
    got = _decode(data, orientation="exif")
    want = _displayed(stored, tag)
    assert got.shape == want.shape
    assert np.array_equal(got, want)
    # And the whole of PIL's own read agrees on the displayed size.
    pil = ImageOps.exif_transpose(Image.open(io.BytesIO(data)))
    assert got.shape[:2] == (pil.height, pil.width)
    if tag != 1:
        assert not np.array_equal(got, stored) or got.shape != stored.shape


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("tag", [None, *TAGS])
def test_stored_is_the_default_and_ignores_the_tag(fmt: str, tag: int | None) -> None:
    data = _encode(fmt, tag)
    untagged = _decode(_encode(fmt, None))
    assert np.array_equal(_decode(data), untagged)
    assert np.array_equal(_decode(data, orientation="stored"), untagged)


@pytest.mark.parametrize("fmt", FORMATS)
def test_exif_without_a_tag_changes_nothing(fmt: str) -> None:
    data = _encode(fmt, None)
    assert np.array_equal(_decode(data, orientation="exif"), _decode(data))


@pytest.mark.parametrize(
    "exif",
    [b"Exif\x00\x00garbage", b"Exif\x00\x00II*\x00\xff\xff\xff\xff", b"Exif\x00\x00"],
    ids=["garbage", "bad-offset", "empty"],
)
def test_a_malformed_exif_block_reads_as_no_tag(exif: bytes) -> None:
    """A decode that succeeds today must not fail because EXIF was asked for."""
    data = _encode("JPEG", None, exif=exif)
    assert np.array_equal(_decode(data, orientation="exif"), _decode(data))
    assert _info(data)["orientation"] is None


@pytest.mark.parametrize("tag", TAGS)
def test_a_webp_block_that_begins_as_in_a_jpeg_is_read(tag: int) -> None:
    """libvips and sharp write it with the name of a JPEG's segment in front."""
    data = _encode("WEBP", tag)
    at = data.index(b"EXIF") + 4
    block = b"Exif\x00\x00" + data[at + 4 :]
    body = data[8:at] + len(block).to_bytes(4, "little") + block
    named = b"RIFF" + len(body).to_bytes(4, "little") + body
    pil = ImageOps.exif_transpose(Image.open(io.BytesIO(named)))
    assert np.array_equal(_decode(named, orientation="exif"), np.asarray(pil))
    assert _info(named)["orientation"] == tag


@pytest.mark.parametrize("tag", [0, 9, 300])
def test_a_tag_outside_one_to_eight_reads_as_no_tag(tag: int) -> None:
    data = _encode("JPEG", tag)
    assert np.array_equal(_decode(data, orientation="exif"), _decode(data))
    assert _info(data)["orientation"] is None


@pytest.mark.parametrize("tag", [3, 6, 8])
def test_orientation_follows_a_scaled_decode(tag: int) -> None:
    """``decode_max_size`` picks the scale from the stored size; the tag then
    turns what was decoded."""
    img = Image.fromarray(np.resize(_pixels(), (400, 800, 3)), "RGB")
    exif = Image.Exif()
    exif[ORIENTATION] = tag
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif)
    data = buf.getvalue()
    scaled = _decode(data, decode_max_size=100)
    assert scaled.shape == (50, 100, 3)
    got = _decode(data, decode_max_size=100, orientation="exif")
    assert np.array_equal(got, _displayed(scaled, tag))


def test_auto_and_file_path_take_it(tmp_path: Path) -> None:
    data = _encode("JPEG", 6)
    want = _decode(data, orientation="exif")
    assert want.shape == (W, H, 3)

    lf = pl.LazyFrame({"img": [data]}, schema={"img": pl.Binary})
    auto = Pipeline().source(orientation="exif")
    got = lf.select(o=pl.col("img").cv.pipe(auto).sink("tensor")).collect()["o"][0]
    assert np.array_equal(numpy_from_struct(got), want)

    path = tmp_path / "a.jpg"
    path.write_bytes(data)
    paths = pl.LazyFrame({"p": [str(path)]})
    fp = Pipeline().source(
        "file_path", orientation="exif", allowed_roots=[str(tmp_path)]
    )
    got = paths.select(o=pl.col("p").cv.pipe(fp).sink("tensor")).collect()["o"][0]
    assert np.array_equal(numpy_from_struct(got), want)


def test_it_applies_to_image_sources_only() -> None:
    with pytest.raises(ValueError, match="'orientation' does not apply"):
        Pipeline().source("blob", orientation="exif")
    with pytest.raises(ValueError, match="orientation"):
        Pipeline().source("image_bytes", orientation="display")
    with pytest.raises((ValueError, TypeError)):
        Pipeline().source("image_bytes", orientation=pl.col("o"))


def test_ops_run_on_the_oriented_view() -> None:
    """The oriented buffer is a view; ops read it where it lies."""
    data = _encode("PNG", 5)
    oriented = _decode(data, orientation="exif")
    lf = pl.LazyFrame({"img": [data]}, schema={"img": pl.Binary})
    pipe = (
        Pipeline()
        .source("image_bytes", orientation="exif")
        .crop(top=2, left=3, height=8, width=6)
        .blur(sigma=1.0)
    )
    direct = (
        Pipeline()
        .source("array")
        .crop(top=2, left=3, height=8, width=6)
        .blur(sigma=1.0)
    )
    got = lf.select(o=pl.col("img").cv.pipe(pipe).sink("tensor")).collect()["o"][0]
    ref = (
        pl.LazyFrame(
            {"a": [oriented]}, schema={"a": pl.Array(pl.UInt8, oriented.shape)}
        )
        .select(o=pl.col("a").cv.pipe(direct).sink("tensor"))
        .collect()["o"][0]
    )
    assert np.array_equal(numpy_from_struct(got), numpy_from_struct(ref))


# image_info(): the tag without a decode.


def _info(data: bytes) -> dict[str, Any]:
    lf = pl.LazyFrame({"img": [data]}, schema={"img": pl.Binary})
    return lf.select(i=pl.col("img").cv.image_info()).collect()["i"][0]


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("tag", TAGS)
def test_image_info_reports_the_tag(fmt: str, tag: int) -> None:
    info = _info(_encode(fmt, tag))
    assert info["orientation"] == tag
    # The size stays the stored one, whatever the tag.
    assert (info["width"], info["height"]) == (W, H)


@pytest.mark.parametrize("fmt", ["JPEG", "PNG", "WEBP"])
def test_image_info_orientation_is_null_without_a_tag(fmt: str) -> None:
    assert _info(_encode(fmt, None))["orientation"] is None


def test_image_info_schema_names_the_field() -> None:
    lf = pl.LazyFrame({"img": [b""]}, schema={"img": pl.Binary})
    planned = lf.select(i=pl.col("img").cv.image_info()).collect_schema()["i"]
    assert planned == pl.Struct(
        {
            "width": pl.Int64,
            "height": pl.Int64,
            "channels": pl.Int64,
            "dtype": pl.String,
            "orientation": pl.Int64,
        }
    )
    executed = (
        pl.LazyFrame({"img": [_encode("JPEG", 6)]})
        .select(i=pl.col("img").cv.image_info())
        .collect()
    )
    assert executed.schema["i"] == planned


@pytest.mark.parametrize("tag", [None, 3, 6])
def test_image_info_reads_the_tag_from_a_path(tag: int | None, tmp_path: Path) -> None:
    path = tmp_path / "a.jpg"
    path.write_bytes(_encode("JPEG", tag))
    lf = pl.LazyFrame({"p": [str(path)]})
    info = lf.select(
        i=pl.col("p").cv.image_info(allowed_roots=[str(tmp_path)])
    ).collect()["i"][0]
    assert info["orientation"] == tag
    assert (info["width"], info["height"]) == (W, H)


def _infos(files: list[bytes], tmp_path: Path) -> tuple[list[dict], list[dict]]:
    """`image_info()` of these files as bytes, and as paths."""
    paths = [tmp_path / str(i) for i in range(len(files))]
    for path, data in zip(paths, files):
        path.write_bytes(data)
    lf = pl.LazyFrame({"b": files, "p": [str(p) for p in paths]})
    out = lf.select(
        b=pl.col("b").cv.image_info(),
        p=pl.col("p").cv.image_info(allowed_roots=[str(tmp_path)]),
    ).collect()
    return out["b"].to_list(), out["p"].to_list()


@pytest.mark.parametrize("read", [65_536, 4 * 65_536])
def test_a_tag_that_the_end_of_a_read_cuts_is_read(read: int, tmp_path: Path) -> None:
    """A path is read 64 KiB far at first, then four times as far. Where that
    end lay within a WebP's EXIF chunk, the file was said to have no tag."""
    length = len(make_webp_tagged_at(read)) - read
    starts = range(read - length - 2, read + 4, 2)
    from_bytes, from_paths = _infos([make_webp_tagged_at(s) for s in starts], tmp_path)
    assert [info["orientation"] for info in from_bytes] == [6] * len(starts)
    assert from_paths == from_bytes


def test_a_webp_block_that_the_header_does_not_name_is_no_tag(tmp_path: Path) -> None:
    """As for Pillow. A path was not read as far as the block, so the tag was missing
    there and not for the same file as bytes."""
    data = bytearray(make_webp_tagged_at(2 * 65_536))
    flags = data.index(b"VP8X") + 8
    assert data[flags] & 8, "the header names the block"
    data[flags] &= ~8
    assert 0x0112 not in Image.open(io.BytesIO(data)).getexif()
    (from_bytes,), (from_path,) = _infos([bytes(data)], tmp_path)
    assert from_bytes["orientation"] is None
    assert from_path == from_bytes


def test_a_file_that_ends_within_its_exif_block_has_no_tag(tmp_path: Path) -> None:
    """There is no more to read, and its size is as readable as ever."""
    data = _encode("WEBP", 6)
    cut = data[: data.index(b"EXIF") + 20]
    (from_bytes,), (from_path,) = _infos([cut], tmp_path)
    assert (from_bytes["width"], from_bytes["height"]) == (W, H)
    assert from_bytes["orientation"] is None
    assert from_path == from_bytes
    assert np.array_equal(_decode(cut, orientation="exif"), _decode(data))


def test_the_displayed_size_is_computable_from_image_info() -> None:
    data = _encode("JPEG", 6)
    lf = pl.LazyFrame({"img": [data]}, schema={"img": pl.Binary})
    info = pl.col("img").cv.image_info()
    turned = info.struct.field("orientation").is_between(5, 8).fill_null(False)
    out = lf.select(
        w=pl.when(turned)
        .then(info.struct.field("height"))
        .otherwise(info.struct.field("width")),
        h=pl.when(turned)
        .then(info.struct.field("width"))
        .otherwise(info.struct.field("height")),
    ).collect()
    shown = _decode(data, orientation="exif")
    assert (out["h"][0], out["w"][0]) == shown.shape[:2]
