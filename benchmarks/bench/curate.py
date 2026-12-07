"""Workload ``curate``: clean an image collection before training on it.

Per image: header width and height, file size, mean brightness, a blur score,
and a 64-bit perceptual hash. Then, over the whole collection:

1. **near-duplicates**: pairs whose hashes differ in at most ``MAX_BITS`` bits
   (found by splitting the hash into ``BANDS`` bands: two hashes within
   ``MAX_BITS`` bits agree exactly on at least one band); of each pair the
   higher id is dropped;
2. **quality filters**: the shorter side at least ``MIN_SIDE``, the blur score
   at least ``MIN_BLUR``, the mean brightness inside ``BRIGHTNESS``;
3. the surviving rows, with their features, written to a Parquet manifest.

Definitions every library computes identically:

- gray is ITU-R BT.601 luma rounded to 8 bits (PIL ``convert("L")``, OpenCV
  ``COLOR_BGR2GRAY``, polars-cv ``grayscale()``);
- brightness is the mean of the gray image;
- the blur score is the variance of the 4-neighbour 3x3 Laplacian of the gray
  image over its interior pixels (the 1-pixel border is left out, so no
  library's border rule enters);
- the hash is each library's pHash (imagehash's algorithm for PIL and
  polars-cv, OpenCV's own ``img_hash.pHash``, whose bits differ).

Steps 1-3 are the same Polars code for every library (``select``), so the
comparison is the per-image work and how each library gets its features into
a frame. The dataset is COCO val2017 with near-duplicates injected
(``bench.data.curate_set``); the parity tests score each library's duplicate
recall and precision against that ground truth.
"""

from __future__ import annotations

import io
import itertools
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

MAX_BITS = 6
BANDS = 7  # > MAX_BITS, so a pair within MAX_BITS bits agrees on some band
MIN_SIDE = 256
MIN_BLUR = 50.0
BRIGHTNESS = (16.0, 240.0)
SOURCES = ("bytes", "path")

FEATURES = ("id", "width", "height", "file_size", "brightness", "blur", "hash")
SCHEMA = {
    "id": pl.Int64,
    "width": pl.Int64,
    "height": pl.Int64,
    "file_size": pl.Int64,
    "brightness": pl.Float64,
    "blur": pl.Float64,
    "hash": pl.UInt64,
}

#: A job returns the per-image features (every row) and the curated manifest.
Job = Callable[[], tuple[pl.DataFrame, pl.DataFrame]]


# --- The shared collection step ---------------------------------------------------


def _band_bounds() -> list[tuple[int, int]]:
    """``BANDS`` contiguous bit ranges covering the 64 bits."""
    edges = [round(64 * k / BANDS) for k in range(BANDS + 1)]
    return list(itertools.pairwise(edges))


def near_duplicates(features: pl.LazyFrame) -> pl.LazyFrame:
    """``(id, dup_of)``: every id with a lower-id hash within ``MAX_BITS`` bits."""
    bands = [
        (pl.col("hash") // (1 << lo) % (1 << (hi - lo))).alias(f"b{k}")
        for k, (lo, hi) in enumerate(_band_bounds())
    ]
    keys = features.select("id", "hash", *bands).unpivot(
        index=["id", "hash"], variable_name="band", value_name="key"
    )
    pairs = (
        keys.join(keys, on=["band", "key"], suffix="_b")
        .filter(pl.col("id") < pl.col("id_b"))
        .filter((pl.col("hash") ^ pl.col("hash_b")).bitwise_count_ones() <= MAX_BITS)
        .select(id=pl.col("id_b"), dup_of=pl.col("id"))
    )
    return pairs.group_by("id").agg(pl.col("dup_of").min())


def select(features: pl.LazyFrame | pl.DataFrame, out: Path) -> pl.DataFrame:
    """Steps 1-3: drop near-duplicates and low-quality images, write the rest."""
    lf = features.lazy()
    dupes = near_duplicates(lf)
    lo, hi = BRIGHTNESS
    kept = (
        lf.join(dupes, on="id", how="anti")
        .filter(
            pl.min_horizontal("width", "height") >= MIN_SIDE,
            pl.col("blur") >= MIN_BLUR,
            pl.col("brightness").is_between(lo, hi),
        )
        .sort("id")
        .collect()
    )
    kept.write_parquet(out)
    return kept


def score(features: pl.DataFrame, dup_of: dict[int, int]) -> dict:
    """Duplicate detection against the injected ground truth.

    ``dup_of`` maps each injected copy's id to its original's. A copy counts
    as found when it is paired with its own original.
    """
    found = set(near_duplicates(features.lazy()).collect().rows())
    truth = set(dup_of.items())
    hits = len(found & truth)
    return {
        "injected": len(truth),
        "flagged": len(found),
        "recall": hits / len(truth) if truth else 1.0,
        "precision": hits / len(found) if found else 1.0,
    }


def frame(rows: list[tuple], ids: list[int]) -> pl.DataFrame:
    """Per-image feature tuples ``(width, height, file_size, brightness, blur,
    hash)`` into the features frame."""
    w, h, size, bright, blur, hsh = zip(*rows, strict=True)
    return pl.DataFrame(
        {
            "id": ids,
            "width": w,
            "height": h,
            "file_size": size,
            "brightness": bright,
            "blur": blur,
            "hash": hsh,
        },
        schema=SCHEMA,
    )


def _interior_laplacian_var(gray: np.ndarray) -> float:
    g = gray.astype(np.float64)
    lap = g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:] - 4.0 * g[1:-1, 1:-1]
    return float(lap.var())


def _read(item: Any) -> bytes:
    if isinstance(item, bytes):
        return item
    with open(item, "rb") as f:
        return f.read()


# --- polars-cv --------------------------------------------------------------------


def polars_cv_job(
    source: str, items: list, ids: list[int], engine: str, out: Path
) -> Job:
    """One lazy query: read the bytes once, then header facts and one decode
    shared by the three pixel features (a multi-output sink)."""
    from polars_cv import Pipeline, this

    df = pl.DataFrame({"id": ids, "src": items})
    interior = Pipeline().crop(
        top=1, left=1, height=this.height - 2, width=this.width - 2
    )
    img = pl.col("src").cv.pipe(Pipeline().source("image_bytes")).alias("img")
    gray = img.pipe(Pipeline().grayscale()).alias("gray")
    blur = gray.pipe(Pipeline().laplacian()).pipe(interior.reduce("std")).alias("blur")
    brightness = gray.pipe(Pipeline().reduce("mean")).alias("brightness")
    phash = img.pipe(Pipeline().perceptual_hash()).alias("phash")
    pixels = blur.merge_pipe(brightness, phash).sink(
        {"blur": "native", "brightness": "native", "phash": "list"}
    )
    info = pl.col("src").cv.image_info()
    # The hash's 8 bytes, most significant first, as one integer.
    hash_bytes = pl.col("px").struct["phash"]
    packed = pl.sum_horizontal(
        hash_bytes.list.get(i).cast(pl.UInt64) * (1 << (8 * (7 - i))) for i in range(8)
    )

    def job() -> tuple[pl.DataFrame, pl.DataFrame]:
        lf = df.lazy()
        if source == "path":
            lf = lf.with_columns(pl.col("src").cv.read_bytes(allowed_roots=["*"]))
        features = lf.select(
            "id",
            width=info.struct["width"],
            height=info.struct["height"],
            file_size=pl.col("src").bin.size().cast(pl.Int64),
            px=pixels,
        ).select(
            "id",
            "width",
            "height",
            "file_size",
            brightness=pl.col("px").struct["brightness"].cast(pl.Float64),
            blur=pl.col("px").struct["blur"].cast(pl.Float64) ** 2,
            hash=packed.cast(pl.UInt64),
        )
        feats = features.collect(engine=engine)
        return feats, select(feats, out)

    return job


# --- PIL + imagehash --------------------------------------------------------------


def pil_one(item: Any) -> tuple:
    import imagehash
    from PIL import Image

    data = _read(item)
    with Image.open(io.BytesIO(data)) as im:
        gray = np.asarray(im.convert("L"))
        phash = int(str(imagehash.phash(im, hash_size=8)), 16)
        return (
            im.width,
            im.height,
            len(data),
            float(gray.mean()),
            _interior_laplacian_var(gray),
            phash,
        )


# --- OpenCV -----------------------------------------------------------------------


def cv_one(item: Any) -> tuple:
    import cv2

    data = _read(item)
    flags = cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
    img = cv2.imdecode(np.frombuffer(data, np.uint8), flags)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    lap = cv2.Laplacian(gray, cv2.CV_64F, ksize=1)  # ksize=1: the 4-neighbour kernel
    digest = cv2.img_hash.pHash(gray)  # (1, 8) uint8, opencv-contrib
    return (
        img.shape[1],
        img.shape[0],
        len(data),
        float(gray.mean()),
        float(lap[1:-1, 1:-1].var()),
        int.from_bytes(digest.tobytes(), "big"),
    )


# --- Daft -------------------------------------------------------------------------


def _bt601_gray(img: np.ndarray) -> np.ndarray:
    """PIL ``convert("L")``'s fixed-point BT.601 luma, from RGB (or gray as is)."""
    if img.ndim == 2 or img.shape[2] == 1:
        return img.reshape(img.shape[:2])
    r, g, b = (img[..., i].astype(np.uint32) for i in range(3))
    return ((r * 19595 + g * 38470 + b * 7471 + 0x8000) >> 16).astype(np.uint8)


def daft_job(source: str, items: list, ids: list[int], threads: int, out: Path) -> Job:
    """Daft's native download, decode, size and pHash (imagehash's algorithm),
    and a ``@daft.func`` around NumPy for brightness and the blur score: Daft
    has no convolution or image mean. The gray is BT.601, as for every other
    library (Daft's own ``convert_image("L")`` weights the channels otherwise)."""
    import daft
    from daft import DataType, col
    from daft import functions as F

    from bench import workloads

    workloads._daft_threads(threads)

    @daft.func(
        return_dtype=DataType.struct(
            {"brightness": DataType.float64(), "blur": DataType.float64()}
        ),
        unnest=True,
    )
    def pixel_stats(img: np.ndarray) -> dict:
        gray = _bt601_gray(img)
        return {
            "brightness": float(gray.mean()),
            "blur": _interior_laplacian_var(gray),
        }

    df = daft.from_pydict({"id": ids, "src": items}).into_batches(workloads.DAFT_BATCH)
    raw = col("src") if source == "bytes" else F.download(col("src"))
    img = F.decode_image(raw, mode=None)

    def job() -> tuple[pl.DataFrame, pl.DataFrame]:
        t = df.select(
            "id",
            F.image_width(img).alias("width"),
            F.image_height(img).alias("height"),
            F.length(raw).alias("file_size"),
            pixel_stats(img),
            F.image_hash(img, method="phash", hash_size=8).alias("hash"),
        ).to_arrow()
        feats = (
            pl.from_arrow(t)
            .with_columns(
                pl.col("hash").bin.reinterpret(dtype=pl.UInt64, endianness="big")
            )
            .select(FEATURES)
            .cast(SCHEMA)
            .sort("id")
        )
        return feats, select(feats, out)

    return job


# --- Hugging Face datasets --------------------------------------------------------


def _hf_batch(batch: dict) -> dict:
    rows = [pil_one(x["bytes"] or x["path"]) for x in batch["image"]]
    names = ("width", "height", "file_size", "brightness", "blur", "hash")
    cols = {n: list(v) for n, v in zip(names, zip(*rows, strict=True), strict=True)}
    cols["hash"] = [f"{h:016x}" for h in cols["hash"]]  # a uint64 overflows int64
    return cols


def hf_job(items: list, ids: list[int], threads: int, tmp_dir: str, out: Path) -> Job:
    """``datasets.map`` (``bench.hf.hf_map``) over a memory-mapped dataset of
    undecoded images (the file size needs the encoded bytes), PIL and
    imagehash inside."""
    import datasets
    from datasets import Dataset, Features, Image, Value, load_from_disk

    from bench.hf import hf_map

    datasets.disable_progress_bars()
    datasets.disable_caching()
    images = [
        {"bytes": x, "path": None}
        if isinstance(x, bytes)
        else {"bytes": None, "path": x}
        for x in items
    ]
    Dataset.from_dict(
        {"id": ids, "image": images},
        features=Features({"id": Value("int64"), "image": Image(decode=False)}),
    ).save_to_disk(tmp_dir)
    ds = load_from_disk(tmp_dir)
    features = Features(
        {
            "id": Value("int64"),
            "width": Value("int64"),
            "height": Value("int64"),
            "file_size": Value("int64"),
            "brightness": Value("float64"),
            "blur": Value("float64"),
            "hash": Value("string"),
        }
    )

    def job() -> tuple[pl.DataFrame, pl.DataFrame]:
        mapped = hf_map(
            ds,
            _hf_batch,
            tmp_dir=tmp_dir,
            threads=threads,
            features=features,
            remove_columns=["image"],
        )
        feats = mapped.to_polars().with_columns(
            pl.col("hash").str.to_integer(base=16, dtype=pl.UInt64)
        )
        return feats, select(feats, out)

    return job
