"""A pipeline that starts with a crop decodes no more of a JPEG than the crop
reads, on Apple silicon and x86-64: the rows of blocks down to its last, and of
those only the blocks it shows are made into pixels (that nothing else is held is
counted in Rust, ``a_leading_crop_of_a_jpeg_is_decoded_alone``).

Whatever is left out, a row gives what it gives with the image decoded in full:
the same pixels, the same null or the same refusal. The reference is the same
crop in a second pipeline, over the full decode as a blob, so that every crop
op and every parameter it may have is its own oracle. The files are random:
every chroma subsampling Pillow writes, progressive ones, restart markers,
and damaged ones, which decode as far as they go.
"""

from __future__ import annotations

import io
from typing import Any

import numpy as np
import polars as pl
import pytest
from PIL import Image

from polars_cv import Pipeline, numpy_from_struct
from polars_cv import this as t
from tests._rows import tall

from .conftest import plugin_required

pytestmark = plugin_required

CROPS = ("crop", "crop_clip", "crop_pad")


def _jpeg(rng: np.random.Generator, h: int, w: int, **options: Any) -> bytes:
    """A photo-like image: smooth colour, hard edges and some noise."""
    yy, xx = np.mgrid[0:h, 0:w]
    waves = [np.sin(xx / a + yy / b) for a, b in rng.uniform(5, 40, (3, 2))]
    image = 128 + 90 * np.stack(waves, axis=-1) + rng.normal(0, 12, (h, w, 3))
    image[h // 3 : h // 2, w // 4 : w // 2] = rng.integers(0, 256, 3)
    pixels = Image.fromarray(image.clip(0, 255).astype(np.uint8))
    if options.pop("gray", False):
        pixels = pixels.convert("L")
    buf = io.BytesIO()
    pixels.save(buf, "JPEG", **{"quality": int(rng.integers(40, 98)), **options})
    return buf.getvalue()


def _kind(rng: np.random.Generator) -> dict[str, Any]:
    """How a random file is written."""
    kinds: list[dict[str, Any]] = [
        {"subsampling": 0},
        {"subsampling": 1},
        {"subsampling": 2},
        {"gray": True},
        {"subsampling": 2, "restart_marker_rows": 1},
        {"subsampling": 0, "restart_marker_blocks": 7},
        {"subsampling": 2, "progressive": True},
        {"subsampling": 0, "progressive": True},
    ]
    return dict(kinds[rng.integers(len(kinds))])


def _damaged(rng: np.random.Generator, data: bytes) -> bytes:
    """The file with a few bytes of its (first) scan changed, or cut off there."""
    scan = data.index(b"\xff\xda") + 14
    out = bytearray(data)
    at = int(rng.integers(scan, len(data) - 2))
    if rng.integers(4) == 0:
        return bytes(out[:at])
    for place in range(at, min(at + int(rng.integers(1, 5)), len(data) - 2)):
        out[place] = int(rng.integers(0, 255))
    return bytes(out)


def _window(rng: np.random.Generator, op: str, h: int, w: int) -> dict[str, int]:
    """A random window, now and then past an edge."""
    beyond = 0 if op == "crop" else 20
    size = {
        "height": int(rng.integers(1, h + 2)),
        "width": int(rng.integers(1, w + 2)),
    }
    if rng.integers(8):  # Inside.
        top = int(rng.integers(-beyond, max(h - size["height"] + beyond, 1)))
        left = int(rng.integers(-beyond, max(w - size["width"] + beyond, 1)))
    else:
        top, left = int(rng.integers(0, h + 3)), int(rng.integers(0, w + 3))
    return {"top": top, "left": left, **size}


def _outcomes(frame: pl.DataFrame, expr: pl.Expr) -> list[np.ndarray | str]:
    """Each row's array, or why it has none."""
    out = frame.lazy().select(o=expr).collect()["o"].to_list()
    return [
        row["_error"].split("(row")[0]
        if row["_error"] is not None
        else numpy_from_struct(row["_output"])
        for row in out
    ]


def _run(
    frame: pl.DataFrame, source: dict[str, Any], op: str, window: dict[str, Any]
) -> tuple[list[np.ndarray | str], list[np.ndarray | str]]:
    """The crop as the first step after the decode, and over the full decode."""
    image = Pipeline().source("image_bytes", **source)
    direct = getattr(image, op)(**window).on_error("null_with_message")
    # The full decode, a null where it fails.
    whole = (
        frame.lazy()
        .with_columns(img=pl.col("img").cv.pipe(image.on_error("null")).sink("blob"))
        .collect()
    )
    after = getattr(Pipeline().source("blob"), op)(**window)
    after = after.on_error("null_with_message")
    crop = pl.col("img").cv
    failed = whole["img"].is_null().to_list()
    got = _outcomes(frame, crop.pipe(direct).sink("tensor"))
    want = [
        "Decode error" if fails else row
        for fails, row in zip(failed, _outcomes(whole, crop.pipe(after).sink("tensor")))
    ]
    return got, want


def _same(got: list[np.ndarray | str], want: list[np.ndarray | str], what: str) -> int:
    """Row by row the same array or refusal; how many are arrays."""
    assert len(got) == len(want)
    for row, (g, w) in enumerate(zip(got, want)):
        if isinstance(w, str) or isinstance(g, str):
            assert isinstance(g, str) and isinstance(w, str), f"{what}, row {row}"
            assert g.startswith("Decode error") == w.startswith("Decode error")
            assert w.startswith("Decode error") or g == w, f"{what}, row {row}"
            continue
        assert g.dtype == w.dtype and g.shape == w.shape, f"{what}, row {row}"
        assert np.array_equal(g, w), f"{what}, row {row}"
    return sum(not isinstance(w, str) for w in want)


SOURCES: list[dict[str, Any]] = [
    {},
    {"dtype": "f32"},
    {"channels": "rgb"},
    {"decode_max_size": 90},
    {"decode_max_size": 40, "channels": "rgb"},
    {"decode_from_plan": "approximate"},
]


@pytest.mark.parametrize("damaged", [False, True])
@pytest.mark.parametrize("op", CROPS)
@pytest.mark.parametrize("source", SOURCES, ids=lambda s: "-".join(s) or "plain")
def test_a_per_row_crop_is_the_full_decodes(
    source: dict[str, Any], op: str, damaged: bool
) -> None:
    rng = np.random.default_rng([len(str(source)), CROPS.index(op), damaged])
    rows = []
    for _ in range(40):
        h, w = (int(n) for n in rng.integers(30, 330, 2))
        data = _jpeg(rng, h, w, **_kind(rng))
        scale = 4 if source.get("decode_max_size") else 1
        window = _window(rng, op, h // scale, w // scale)
        rows.append({"img": _damaged(rng, data) if damaged else data, **window})
    window = {name: pl.col(name) for name in ("top", "left", "height", "width")}
    got, want = _run(tall(pl.DataFrame(rows)), source, op, window)
    arrays = _same(got, want, f"{op} {source}")
    # Most windows are inside, and damage seldom fails a row.
    assert arrays >= 25


@pytest.mark.parametrize("op", CROPS)
@pytest.mark.parametrize("seed", range(6))
def test_a_literal_crop_is_the_full_decodes(op: str, seed: int) -> None:
    rng = np.random.default_rng([seed, 1])
    images = [_jpeg(rng, *rng.integers(90, 200, 2), **_kind(rng)) for _ in range(12)]
    window = _window(rng, op, 90, 90)
    for size in ({}, {"height": None}, {"width": None}):
        if op == "crop_pad" and size:
            continue
        got, want = _run(pl.DataFrame({"img": images}), {}, op, {**window, **size})
        _same(got, want, f"{op} {window} {size}")


def test_a_crop_placed_by_the_images_own_shape() -> None:
    """``this`` is the image's shape, of which the decode makes a part."""
    rng = np.random.default_rng(3)
    images = [_jpeg(rng, *rng.integers(60, 260, 2), **_kind(rng)) for _ in range(20)]
    centre = {
        "top": t.height // 4,
        "left": t.width // 4,
        "height": t.height // 2,
        "width": t.width // 2,
    }
    for source in ({}, {"decode_max_size": 60}):
        got, want = _run(pl.DataFrame({"img": images}), source, "crop", centre)
        assert _same(got, want, "the centre") == 20


@pytest.mark.parametrize("tag", range(1, 9))
def test_a_crop_of_a_turned_image(tag: int) -> None:
    """The window is of the displayed image, the decode of the stored one."""
    rng = np.random.default_rng(tag)
    exif = Image.Exif()
    exif[0x0112] = tag
    rows = []
    for _ in range(12):
        h, w = (int(n) for n in rng.integers(40, 200, 2))
        data = _jpeg(rng, h, w, exif=exif, **_kind(rng))
        rows.append(
            {"img": data, **_window(rng, "crop", *((w, h) if tag > 4 else (h, w)))}
        )
    window = {name: pl.col(name) for name in ("top", "left", "height", "width")}
    source = {"orientation": "exif"}
    got, want = _run(tall(pl.DataFrame(rows)), source, "crop", window)
    assert _same(got, want, f"tag {tag}") >= 5


def test_a_null_parameter_ends_the_row_after_its_decode() -> None:
    """With a null parameter the image is decoded in full: a file that is no
    image is a decode error, and any other row the parameter's."""
    rng = np.random.default_rng(5)
    data = _jpeg(rng, 100, 100)
    frame = tall(pl.DataFrame({"img": [data, data, data[:30]], "top": [5, None, None]}))
    pipe = Pipeline().source("image_bytes").crop(top=pl.col("top"), height=20)
    nulls = pipe.on_null_param("null").on_error("null_with_message")
    out = (
        frame.lazy()
        .select(o=pl.col("img").cv.pipe(nulls).sink("tensor"))
        .collect()["o"]
        .to_list()
    )
    assert out[0]["_output"]["shape"] == [20, 100, 3]
    assert out[1] == {"_output": None, "_error": None}
    assert "Decode error" in out[2]["_error"]
    raises = pl.col("img").cv.pipe(pipe).sink("tensor")
    with pytest.raises(pl.exceptions.ComputeError, match="'top'.*null"):
        frame[1:2].lazy().select(raises).collect()


def test_crops_that_share_a_decode() -> None:
    """One decode makes what every branch reads: windows far apart, one of them
    per row, and each is placed in the part that holds them all."""
    rng = np.random.default_rng(8)
    images = [_jpeg(rng, 180, 240, **_kind(rng)) for _ in range(10)]
    frame = pl.LazyFrame({"img": images, "top": rng.integers(0, 100, 10)})
    windows: list[tuple[str, dict[str, Any]]] = [
        ("crop", {"top": 40, "left": 150, "height": 30, "width": 60}),
        ("crop_clip", {"top": pl.col("top"), "left": 20, "height": 70, "width": 41}),
        ("crop_pad", {"top": 90, "left": 200, "height": 20, "width": 90}),
    ]

    def branches(source: Pipeline) -> pl.Expr:
        parts = [
            pl.col("img").cv.pipe(getattr(source, op)(**window)).alias(f"w{i}")
            for i, (op, window) in enumerate(windows)
        ]
        names = dict.fromkeys((f"w{i}" for i in range(len(parts))), "tensor")
        return parts[0].merge_pipe(*parts[1:]).sink(names)

    whole = frame.with_columns(
        img=pl.col("img").cv.pipe(Pipeline().source("image_bytes")).sink("blob")
    ).collect()
    got = (
        frame.select(o=branches(Pipeline().source("image_bytes")))
        .collect()["o"]
        .to_list()
    )
    want = (
        whole.lazy()
        .select(o=branches(Pipeline().source("blob")))
        .collect()["o"]
        .to_list()
    )
    for g, w in zip(got, want):
        for name in w:
            assert np.array_equal(
                numpy_from_struct(g[name]), numpy_from_struct(w[name])
            )
