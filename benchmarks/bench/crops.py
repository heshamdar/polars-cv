"""Workload ``crops``: object crops from detection annotations.

Building a classifier dataset from detection labels: every COCO val2017
object (not a crowd region, box at least 32x32) is cropped with 10% context
on each side, resized to 128x128 (antialiased bilinear) and stacked with its
category, in annotation order:

- ``x``: ``(M, 128, 128, 3)`` uint8 RGB crops (a grayscale image gives three
  equal channels);
- ``y``: ``(M,)`` category ids.

The crop boxes are integer pixel boxes, already expanded and clamped to the
image (``bench.data.crops_set``), so every library crops the same pixels.

The per-image libraries decode each image once and crop all of its boxes.
polars-cv does the same with ``crops()`` (after 0.42.0): one row per image,
its boxes as a bbox list. polars-cv 0.42 has no such operation, so there its
query runs one pipeline per annotation and decodes the image once per object
(on average four times per image).
"""

from __future__ import annotations

import io
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

SIZE = 128
SOURCES = ("bytes", "path")
BOX = ("x0", "y0", "x1", "y1")

Job = Callable[[], tuple[np.ndarray, np.ndarray]]


def by_image(m: pl.DataFrame) -> pl.DataFrame:
    """One row per image: its path and its annotations' boxes, in order."""
    return (
        m.with_row_index("row")
        .group_by("image_id", maintain_order=True)
        .agg("path", "row", *BOX)
        .with_columns(pl.col("path").list.first())
    )


def _gather(rows: list[int], crops: list[np.ndarray], n: int) -> np.ndarray:
    """Crops made image by image back into annotation order, stacked."""
    out = np.empty((n, SIZE, SIZE, 3), np.uint8)
    out[rows] = np.stack(crops)
    return out


# --- polars-cv --------------------------------------------------------------------


def polars_cv_job(source: str, m: pl.DataFrame, engine: str) -> Job:
    """``crops()`` where the installed polars-cv has it, else one pipeline per
    annotation (0.42)."""
    from polars_cv import Pipeline

    if hasattr(Pipeline, "crops"):
        return _polars_cv_crops(source, m, engine)
    return _polars_cv_per_object(source, m, engine)


def _image_sources(source: str, paths: list[str]) -> tuple[list, str, dict]:
    """Each image's input, its source format and its path policy."""
    if source == "bytes":
        return [Path(p).read_bytes() for p in paths], "image_bytes", {}
    return paths, "file_path", {"allowed_roots": ["*"]}


def _polars_cv_crops(source: str, m: pl.DataFrame, engine: str) -> Job:
    """One row per image with its boxes as a bbox list: ``crops()`` decodes it
    once and returns its ``[K, 128, 128, 3]`` stack (``tensor`` sink), placed
    in annotation order. RGB comes from ``source(channels="rgb")`` where the
    installed polars-cv has it; otherwise grayscale images take a second
    pipeline that converts gray to RGB first."""
    from polars_cv import Pipeline, numpy_from_column

    from bench.prep import has_rgb_decode

    rgb_decode = has_rgb_decode()
    x0, y0, x1, y1 = (pl.col(c) for c in BOX)
    images = (
        m.with_row_index("row")
        .with_columns(
            box=pl.struct(
                x=x0.cast(pl.Float64),
                y=y0.cast(pl.Float64),
                width=(x1 - x0).cast(pl.Float64),
                height=(y1 - y0).cast(pl.Float64),
            )
        )
        .group_by("image_id", maintain_order=True)
        .agg(pl.col("path").first(), "row", "box")
    )
    items, fmt, roots = _image_sources(source, images["path"].to_list())
    frame = images.select("row", "box").with_columns(
        src=pl.Series(items, dtype=pl.Binary if source == "bytes" else pl.String)
    )
    labels = m["category_id"].to_numpy()

    def stack(gray: bool) -> pl.Expr:
        p = Pipeline().source(
            fmt, dtype="u8", **({"channels": "rgb"} if rgb_decode else {}), **roots
        )
        if gray:
            p = p.convert_color(from_space="gray", to_space="rgb")
        p = p.crops(regions=pl.col("box"), height=SIZE, width=SIZE, filter="bilinear")
        return pl.col("src").cv.pipe(p).sink("tensor")

    def job() -> tuple[np.ndarray, np.ndarray]:
        lf = frame.lazy()
        if rgb_decode:
            parts = [lf.select("row", c=stack(gray=False))]
        else:
            lf = lf.with_columns(c=pl.col("src").cv.channels(**roots))
            parts = [
                lf.filter(pl.col("c") != 1).select("row", c=stack(gray=False)),
                lf.filter(pl.col("c") == 1).select("row", c=stack(gray=True)),
            ]
        out = np.empty((m.height, SIZE, SIZE, 3), np.uint8)
        for part in pl.collect_all(parts, engine=engine):
            stacks = numpy_from_column(part["c"])
            for rows, crops in zip(part["row"].to_list(), stacks, strict=True):
                out[rows] = crops
        return out, labels.copy()

    return job


def _polars_cv_per_object(source: str, m: pl.DataFrame, engine: str) -> Job:
    """A lazy query over the annotation rows: one crop-and-resize pipeline
    each, reading the image named in the row. Grayscale images take a second
    pipeline that converts gray to RGB first (no "decode as RGB" in 0.42)."""
    from polars_cv import Pipeline

    if source == "bytes":
        ids = by_image(m).select("image_id", "path")
        images = pl.DataFrame(
            {
                "image_id": ids["image_id"],
                "src": [Path(p).read_bytes() for p in ids["path"]],
            },
            schema_overrides={"src": pl.Binary},
        )
        fmt, roots = "image_bytes", {}
    else:
        fmt, roots = "file_path", {"allowed_roots": ["*"]}
    anns = m.select("category_id", "image_id", "path", *BOX).with_row_index("row")
    x0, y0, x1, y1 = (pl.col(c) for c in BOX)

    def pipeline(gray: bool) -> Pipeline:
        p = Pipeline().source(fmt, dtype="u8", **roots)
        if gray:
            p = p.convert_color(from_space="gray", to_space="rgb")
        return p.crop(top=y0, left=x0, height=y1 - y0, width=x1 - x0).resize(
            height=SIZE, width=SIZE, filter="bilinear"
        )

    def crops(lf: pl.LazyFrame, gray: bool) -> pl.LazyFrame:
        expr = (
            pl.col("src").cv.pipe(pipeline(gray)).sink("array", shape=[SIZE, SIZE, 3])
        )
        return lf.select("row", "category_id", x=expr)

    def job() -> tuple[np.ndarray, np.ndarray]:
        lf = anns.lazy()
        if source == "bytes":
            lf = lf.join(images.lazy(), on="image_id")
        else:
            lf = lf.with_columns(src=pl.col("path"))
        lf = lf.with_columns(c=pl.col("src").cv.channels(**roots))
        out = (
            pl.concat(
                [
                    crops(lf.filter(pl.col("c") != 1), gray=False),
                    crops(lf.filter(pl.col("c") == 1), gray=True),
                ]
            )
            .sort("row")
            .collect(engine=engine)
        )
        return out["x"].to_numpy(), out["category_id"].to_numpy()

    return job


# --- PIL --------------------------------------------------------------------------


def pil_image(item: Any, boxes: list[tuple]) -> list[np.ndarray]:
    """Decode once, then every box: crop, resize, as RGB arrays."""
    from PIL import Image

    with Image.open(io.BytesIO(item) if isinstance(item, bytes) else item) as im:
        return pil_image_open(im, boxes)


# --- OpenCV -----------------------------------------------------------------------


def cv_image(item: Any, boxes: list[tuple]) -> list[np.ndarray]:
    import cv2

    flags = cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
    if isinstance(item, bytes):
        img = cv2.imdecode(np.frombuffer(item, np.uint8), flags)
    else:
        img = cv2.imread(item, flags)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    out = []
    for x0, y0, x1, y1 in boxes:
        crop = img[y0:y1, x0:x1]
        # INTER_AREA shrinks antialiased; a box smaller than 128 is enlarged,
        # where OpenCV's guidance is INTER_LINEAR.
        small = crop.shape[0] >= SIZE and crop.shape[1] >= SIZE
        interp = cv2.INTER_AREA if small else cv2.INTER_LINEAR
        out.append(cv2.resize(crop, (SIZE, SIZE), interpolation=interp))
    return out


def per_image_job(fn: Callable, source: str, m: pl.DataFrame, pool_map) -> Job:
    """Decode each image once and crop all its boxes: ``fn(item, boxes)``,
    mapped over the images by ``pool_map`` (a loop, processes or threads)."""
    images = by_image(m)
    boxes = [list(zip(*b, strict=True)) for b in images.select(BOX).rows()]
    rows = [r for rs in images["row"] for r in rs]
    paths = images["path"].to_list()
    items = [Path(p).read_bytes() for p in paths] if source == "bytes" else paths
    labels = m["category_id"].to_numpy()

    def job() -> tuple[np.ndarray, np.ndarray]:
        per_image = pool_map(fn, items, boxes)
        crops = [c for cs in per_image for c in cs]
        return _gather(rows, crops, m.height), labels.copy()

    return job


# --- torchvision ------------------------------------------------------------------


def torchvision_job(source: str, m: pl.DataFrame, threads: int) -> Job:
    """A Dataset of images, each item that image's crops
    (``resized_crop``), loaded by a DataLoader with one worker per thread."""
    import multiprocessing as mp

    import torch
    import torchvision.io as tio
    from torch.utils.data import DataLoader, Dataset
    from torchvision.transforms import v2

    torch.set_num_threads(threads)
    images = by_image(m)
    boxes = [list(zip(*b, strict=True)) for b in images.select(BOX).rows()]
    rows = [r for rs in images["row"] for r in rs]
    paths = images["path"].to_list()
    items = [Path(p).read_bytes() for p in paths] if source == "bytes" else paths
    labels = m["category_id"].to_numpy()

    class Images(Dataset):
        def __len__(self) -> int:
            return len(items)

        def __getitem__(self, i: int) -> torch.Tensor:
            item = items[i]
            data = (
                torch.frombuffer(bytearray(item), dtype=torch.uint8)
                if isinstance(item, bytes)
                else tio.read_file(item)
            )
            img = tio.decode_image(data, mode=tio.ImageReadMode.RGB)
            return torch.stack(
                [
                    v2.functional.resized_crop(
                        img, y0, x0, y1 - y0, x1 - x0, [SIZE, SIZE], antialias=True
                    )
                    for x0, y0, x1, y1 in boxes[i]
                ]
            )

    workers = 0 if threads == 1 else threads
    ctx = mp.get_context("fork") if workers else None

    def job() -> tuple[np.ndarray, np.ndarray]:
        loader = DataLoader(
            Images(),
            batch_size=16,
            num_workers=workers,
            collate_fn=list,
            multiprocessing_context=ctx,
        )
        crops = [c.permute(0, 2, 3, 1).numpy() for b in loader for c in b]
        flat = [c for cs in crops for c in cs]
        return _gather(rows, flat, m.height), labels.copy()

    return job


# --- Daft -------------------------------------------------------------------------


def daft_job(source: str, m: pl.DataFrame, threads: int) -> Job:
    """A Daft frame of annotation rows: decode, per-row ``crop``, ``resize``.
    It decodes the image once per object, in partitions of ``DAFT_BATCH`` rows."""
    import daft
    from daft import col
    from daft import functions as F

    from bench import workloads

    workloads._daft_threads(threads)
    anns = m.select("category_id", "path", *BOX).with_row_index("row")
    if source == "bytes":
        data = {p: Path(p).read_bytes() for p in anns["path"].unique()}
        src = [data[p] for p in anns["path"]]
    else:
        src = anns["path"].to_list()
    df = daft.from_pydict(
        {
            "row": anns["row"].to_list(),
            "category_id": anns["category_id"].to_list(),
            "src": src,
            "bbox": [
                [x0, y0, x1 - x0, y1 - y0] for x0, y0, x1, y1 in anns.select(BOX).rows()
            ],
        }
    )
    df = df.into_batches(workloads.DAFT_BATCH)
    raw = col("src") if source == "bytes" else F.download(col("src"))
    img = F.decode_image(raw, mode="RGB")
    crop = F.resize(F.crop(img, col("bbox")), SIZE, SIZE)
    q = df.select("row", "category_id", F.image_to_tensor(crop).alias("x")).sort("row")

    def job() -> tuple[np.ndarray, np.ndarray]:
        t = q.to_arrow()
        # A fixed-shape tensor column: pyarrow hands it over as one array.
        return t["x"].combine_chunks().to_numpy_ndarray(), t["category_id"].to_numpy()

    return job


# --- Hugging Face datasets --------------------------------------------------------


def _hf_batch(batch: dict) -> dict:
    """One output row per object: a batched map may return more rows than
    it was given."""
    out: dict[str, list] = {"row": [], "x": []}
    for im, rows, *box in zip(
        batch["image"], batch["row"], *(batch[k] for k in BOX), strict=True
    ):
        boxes = list(zip(*box, strict=True))
        out["x"].extend(pil_image_open(im, boxes))
        out["row"].extend(rows)
    return out


def pil_image_open(im: Any, boxes: list[tuple]) -> list[np.ndarray]:
    """``pil_image`` on an image ``datasets`` has already opened."""
    from PIL import Image

    im = im.convert("RGB")
    return [
        np.asarray(im.crop(box).resize((SIZE, SIZE), Image.Resampling.BILINEAR))
        for box in boxes
    ]


def hf_job(source: str, m: pl.DataFrame, threads: int, tmp_dir: str) -> Job:
    """A dataset of images with their boxes (as ``datasets`` stores detection
    data: one row per image, the objects in lists), memory-mapped, and a
    batched ``map`` (``bench.hf.hf_map``) that emits one row per crop."""
    import datasets
    from datasets import (
        Array3D,
        Dataset,
        Features,
        Image,
        Sequence,
        Value,
        load_from_disk,
    )

    from bench.hf import hf_map

    datasets.disable_progress_bars()
    datasets.disable_caching()
    images = by_image(m)
    paths = images["path"].to_list()
    column = [
        {"bytes": Path(p).read_bytes(), "path": None}
        if source == "bytes"
        else {"bytes": None, "path": p}
        for p in paths
    ]
    Dataset.from_dict(
        {"image": column, **{k: images[k].to_list() for k in ("row", *BOX)}},
        features=Features(
            {
                "image": Image(),
                **{k: Sequence(Value("int64")) for k in ("row", *BOX)},
            }
        ),
    ).save_to_disk(tmp_dir)
    ds = load_from_disk(tmp_dir)
    labels = m["category_id"].to_numpy()
    features = Features({"row": Value("int64"), "x": Array3D((SIZE, SIZE, 3), "uint8")})

    def job() -> tuple[np.ndarray, np.ndarray]:
        out = hf_map(
            ds,
            _hf_batch,
            tmp_dir=tmp_dir,
            threads=threads,
            features=features,
            remove_columns=ds.column_names,
            batch_size=16,
        )
        # A slice reads whole columns as arrays; ``out["x"]`` alone is a lazy
        # ``Column``, read row by row.
        cols = out.with_format("numpy")[:]
        x = np.empty((m.height, SIZE, SIZE, 3), np.uint8)
        x[cols["row"]] = cols["x"]
        return x, labels.copy()

    return job
