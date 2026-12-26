"""Workload ``prep``: ML preprocessing to a training-ready tensor batch.

The work a vision model's input pipeline does to every image, as torchvision's
ImageNet recipe defines it:

1. decode as RGB (a grayscale image becomes three equal channels);
2. resize the shorter side to 256 (antialiased bilinear), the longer side to
   ``floor(long * 256 / short)``;
3. centre-crop 224x224 at ``round((side - 224) / 2)``, rounding half to even
   (torchvision's ``CenterCrop``);
4. scale to [0, 1] in float32 and normalise by the ImageNet mean and std;
5. lay out channels first and stack: one ``(N, 3, 224, 224)`` float32 array.

Sizes and offsets are stated exactly so every library does the same work: a
1-pixel difference in either moves the crop window and makes outputs
incomparable.

Each library's implementation is one self-contained function below, written
the way that library is meant to be used. Sources: ``path`` (a directory of
JPEGs), ``bytes`` (encoded images already in memory) and ``parquet`` (one
Parquet file of encoded images, read inside the timed job, as datasets are
usually shipped). For ``parquet``, ``items`` is that file's path.
"""

from __future__ import annotations

import io
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

RESIZE = 256
CROP = 224
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
SOURCES = ("bytes", "path", "parquet")

Job = Callable[[], np.ndarray]


def target_size(w: int, h: int) -> tuple[int, int]:
    """``(width, height)`` with the shorter side ``RESIZE`` (torchvision's rule)."""
    short = min(w, h)
    tw = RESIZE if w <= h else w * RESIZE // short
    th = RESIZE if h <= w else h * RESIZE // short
    return tw, th


def crop_offset(side: int) -> int:
    """torchvision ``CenterCrop``'s offset: Python ``round``, half to even."""
    return round((side - CROP) / 2.0)


def read_parquet_images(path: Path, part: slice | None = None) -> list[bytes]:
    """The encoded images of the Parquet source, as a Python list; of a ``part`` of
    its rows, only the row groups they are in are read."""
    import pyarrow.parquet as pq

    if part is not None:
        rows = pl.scan_parquet(path).slice(part.start, part.stop - part.start)
        return rows.select("image").collect()["image"].to_list()
    return pq.read_table(path, columns=["image"])["image"].to_pylist()


_MEAN = np.array(MEAN, np.float32)[:, None, None]
_STD = np.array(STD, np.float32)[:, None, None]


def _normalise_hwc_u8(a: np.ndarray) -> np.ndarray:
    """``(224, 224, 3)`` uint8 RGB to normalised ``(3, 224, 224)`` float32."""
    chw = a.transpose(2, 0, 1).astype(np.float32) / 255.0
    return (chw - _MEAN) / _STD


# --- polars-cv --------------------------------------------------------------------


def has_rgb_decode() -> bool:
    """Whether the installed polars-cv decodes to RGB itself
    (``source(channels="rgb")``, after 0.42.0)."""
    import inspect

    from polars_cv import Pipeline

    return "channels" in inspect.signature(Pipeline.source).parameters


def one_array(column: pl.Series) -> np.ndarray:
    """A tensor column as one array: copied by every thread where the installed
    polars-cv does that (``numpy_batch``), else stacked by NumPy, on one."""
    import polars_cv

    if hasattr(polars_cv, "numpy_batch"):
        return polars_cv.numpy_batch(column)
    return np.stack(polars_cv.numpy_from_column(column))


def polars_cv_job(source: str, items: list | Path, engine: Any) -> Job:
    """A lazy query: header sizes, then one pipeline per row, stacked.

    With ``source(channels="rgb")`` every row decodes to RGB in the one
    pipeline. polars-cv 0.42 has no such decode, so there grayscale rows take
    a second pipeline that converts gray to RGB first, picked by the channel
    count read from the header, and the two results are concatenated and
    re-sorted.
    """
    from polars_cv import Pipeline

    rgb_decode = has_rgb_decode()

    if source == "parquet":
        fmt, roots = "image_bytes", {}

        def frame() -> pl.LazyFrame:
            return pl.scan_parquet(items).rename({"image": "src"})
    else:
        fmt = "image_bytes" if source == "bytes" else "file_path"
        roots = {} if source == "bytes" else {"allowed_roots": ["*"]}
        df = pl.DataFrame({"id": range(len(items)), "src": items})

        def frame() -> pl.LazyFrame:
            return df.lazy()

    src, w, h = pl.col("src"), pl.col("w"), pl.col("h")
    short = pl.min_horizontal(w, h)
    th = pl.when(h <= w).then(RESIZE).otherwise(h * RESIZE // short)
    tw = pl.when(w <= h).then(RESIZE).otherwise(w * RESIZE // short)

    def offset(side: pl.Expr) -> pl.Expr:
        return ((side - CROP) / 2).round(mode="half_to_even").cast(pl.Int64)

    def pipeline(gray: bool) -> Pipeline:
        if rgb_decode:
            p = Pipeline().source(fmt, channels="rgb", **roots)
        else:
            p = Pipeline().source(fmt, **roots)
        if gray:
            p = p.convert_color(from_space="gray", to_space="rgb")
        return (
            p.resize(height=th, width=tw, filter="bilinear")
            .crop(top=offset(th), left=offset(tw), height=CROP, width=CROP)
            .cast("f32")
            .scale(1 / 255)
            .normalize_preset(mean=list(MEAN), std=list(STD))
            .transpose([2, 0, 1])
        )

    def tensors(lf: pl.LazyFrame, gray: bool) -> pl.LazyFrame:
        return lf.select("id", x=src.cv.pipe(pipeline(gray)).sink("tensor"))

    def job() -> np.ndarray:
        info = src.cv.image_info(**roots)
        lf = frame().with_columns(
            w=info.struct["width"], h=info.struct["height"], c=info.struct["channels"]
        )
        if rgb_decode:
            out = tensors(lf, gray=False).collect(engine=engine)
            return one_array(out["x"])
        query = pl.concat(
            [
                tensors(lf.filter(pl.col("c") != 1), gray=False),
                tensors(lf.filter(pl.col("c") == 1), gray=True),
            ]
        ).sort("id")
        return one_array(query.collect(engine=engine)["x"])

    return job


# --- PIL --------------------------------------------------------------------------


def pil_transform(im: Any) -> np.ndarray:
    """The recipe on an opened PIL image."""
    from PIL import Image

    im = im.convert("RGB")
    tw, th = target_size(*im.size)
    im = im.resize((tw, th), Image.Resampling.BILINEAR)
    top, left = crop_offset(th), crop_offset(tw)
    im = im.crop((left, top, left + CROP, top + CROP))
    return _normalise_hwc_u8(np.asarray(im))


def pil_one(item: Any) -> np.ndarray:
    from PIL import Image

    with Image.open(io.BytesIO(item) if isinstance(item, bytes) else item) as im:
        return pil_transform(im)


# --- OpenCV -----------------------------------------------------------------------


def cv_one(item: Any) -> np.ndarray:
    import cv2

    flags = cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
    if isinstance(item, bytes):
        img = cv2.imdecode(np.frombuffer(item, np.uint8), flags)
    else:
        img = cv2.imread(item, flags)
    h, w = img.shape[:2]
    tw, th = target_size(w, h)
    # INTER_AREA: OpenCV's antialiased choice for a downscale.
    img = cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA)
    top, left = crop_offset(th), crop_offset(tw)
    img = cv2.cvtColor(img[top : top + CROP, left : left + CROP], cv2.COLOR_BGR2RGB)
    return _normalise_hwc_u8(img)


# --- torchvision ------------------------------------------------------------------


def torchvision_job(source: str, items: list | Path, threads: int) -> Job:
    """The recipe as torchvision writes it: a Dataset, v2 transforms, and a
    DataLoader with one worker per thread."""
    import multiprocessing as mp

    import torch
    import torchvision.io as tio
    from torch.utils.data import DataLoader, Dataset
    from torchvision.transforms import v2

    torch.set_num_threads(threads)
    transform = v2.Compose(
        [
            v2.Resize(RESIZE, antialias=True),
            v2.CenterCrop(CROP),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(MEAN, STD),
        ]
    )

    class Images(Dataset):
        def __init__(self, items: list) -> None:
            self.items = items

        def __len__(self) -> int:
            return len(self.items)

        def __getitem__(self, i: int) -> torch.Tensor:
            item = self.items[i]
            data = (
                torch.frombuffer(bytearray(item), dtype=torch.uint8)
                if isinstance(item, bytes)
                else tio.read_file(item)
            )
            return transform(tio.decode_image(data, mode=tio.ImageReadMode.RGB))

    workers = 0 if threads == 1 else threads
    ctx = mp.get_context("fork") if workers else None

    def job() -> np.ndarray:
        data = read_parquet_images(items) if source == "parquet" else items
        loader = DataLoader(
            Images(data),
            batch_size=64,
            num_workers=workers,
            multiprocessing_context=ctx,
        )
        return torch.cat(list(loader)).numpy()

    return job


# --- Daft -------------------------------------------------------------------------


def daft_job(source: str, items: list | Path, threads: int) -> Job:
    """Daft's native decode to RGB, then the recipe in a ``@daft.func`` around
    PIL: Daft's ``resize()`` takes one literal size, so it cannot resize the
    shorter side and keep the aspect ratio, and a Daft user writes that step
    as a Python function. The Parquet source is read with
    ``daft.read_parquet`` inside the job."""
    import daft
    from daft import DataType, col
    from daft import functions as F
    from PIL import Image

    from bench import workloads

    workloads._daft_threads(threads)

    @daft.func(return_dtype=DataType.tensor(DataType.float32(), (3, CROP, CROP)))
    def recipe(rgb: np.ndarray) -> np.ndarray:
        return pil_transform(Image.fromarray(rgb))

    if source != "parquet":
        df = daft.from_pydict({"id": list(range(len(items))), "src": items})
        df = df.into_batches(workloads.DAFT_BATCH)
        raw = col("src") if source == "bytes" else F.download(col("src"))

    def job() -> np.ndarray:
        if source == "parquet":
            frame = daft.read_parquet(str(items)).into_batches(workloads.DAFT_BATCH)
            data = col("image")
        else:
            frame, data = df, raw
        q = frame.select("id", recipe(F.decode_image(data, mode="RGB")).alias("x"))
        t = q.sort("id").to_arrow()
        # A fixed-shape tensor column: pyarrow hands it over as one array.
        return t["x"].combine_chunks().to_numpy_ndarray()

    return job


# --- Hugging Face datasets --------------------------------------------------------


def _hf_batch(batch: dict) -> dict:
    return {"x": [pil_transform(im) for im in batch["image"]]}


def hf_job(source: str, items: list | Path, threads: int, tmp_dir: str) -> Job:
    """``datasets.map`` (``bench.hf.hf_map``) with a PIL transform over a
    memory-mapped dataset, its output written to memory-mapped cache files.

    The Parquet source is read with ``Dataset.from_parquet`` inside the job,
    which is how a Parquet dataset is opened in ``datasets``.
    """
    import datasets
    from datasets import Array3D, Dataset, Features, Image, Value, load_from_disk

    from bench.hf import hf_map

    datasets.disable_progress_bars()
    datasets.disable_caching()
    features = Features(
        {"id": Value("int64"), "x": Array3D((3, CROP, CROP), "float32")}
    )

    if source != "parquet":
        images = [
            {"bytes": x, "path": None}
            if isinstance(x, bytes)
            else {"bytes": None, "path": x}
            for x in items
        ]
        Dataset.from_dict(
            {"id": list(range(len(items))), "image": images},
            features=Features({"id": Value("int64"), "image": Image()}),
        ).save_to_disk(tmp_dir)
        on_disk = load_from_disk(tmp_dir)

    def job() -> np.ndarray:
        if source == "parquet":
            ds = Dataset.from_parquet(str(items), cache_dir=tmp_dir)
            ds = ds.cast_column("image", Image())
        else:
            ds = on_disk
        out = hf_map(
            ds,
            _hf_batch,
            tmp_dir=tmp_dir,
            threads=threads,
            features=features,
            remove_columns=["image"],
        )
        # A slice reads the whole column as one array; ``out["x"]`` alone is
        # a lazy ``Column``.
        return out.with_format("numpy")[:]["x"]

    return job
