"""The four workloads, implemented once per library.

``prepare(library, workload, source, manifest, threads)`` does the untimed
setup: it loads the inputs into the library's own container (a Polars frame,
a Python list, a ``datasets.Dataset``, a Daft frame) and returns a zero-argument
callable. That callable is the timed job. It runs from those inputs to a
fully materialised result, including any worker pool it starts. ``source`` is
``"bytes"`` (encoded images already in memory) or ``"path"`` (each job reads
the files).

Workloads (fixed parameters; see benchmarks/README.md):

- ``w1``: decode, bilinear resize to 224x224, grayscale, one uint8 array.
- ``w2``: decode, thumbnail (long side 256, never upscaled, bilinear), encode
  JPEG at quality 85.
- ``w3``: width, height, channels and a 64-bit perceptual hash per image, then
  group images with the same hash (near-duplicates).
- ``w4``: crop a per-row box, then resize to a per-row size (bilinear), the
  parameters read from the manifest's columns.
- ``prep``: ML preprocessing to a ``(N, 3, 224, 224)`` float32 batch
  (decode RGB, shorter side 256, centre crop 224, ImageNet normalisation);
  see ``bench/prep.py``, which also reads the ``parquet`` source.
- ``curate``: per-image size, brightness, blur and pHash, then drop
  near-duplicates and low-quality images and write the manifest; see
  ``bench/curate.py``. It runs on its own set (``coco-curate``).
- ``crops``: every COCO object box (with context) cropped and resized to
  128x128, stacked with its category; see ``bench/crops.py``. It runs on the
  annotation rows (``coco-crops``).

Each workload uses the library's idiomatic way to do it. Where a library has no
way to do the operation, it raises ``NotApplicable`` and gives the reason; a
different operation is never put in its place.
"""

from __future__ import annotations

import io
import multiprocessing as mp
import os
import sys
import tempfile
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from bench import crops, cuda, curate, mps, prep
from bench.data import images_parquet

WORKLOADS = ("w1", "w2", "w3", "w4", "prep", "curate", "crops")
#: A workload that runs on its own image set, whatever ``--dataset`` says.
DATASETS = {"curate": "coco-curate", "crops": "coco-crops"}
#: Where each workload's inputs may come from. ``parquet`` is one Parquet
#: file of encoded images, read inside the timed job.
SOURCES: dict[str, tuple[str, ...]] = {
    **{w: ("bytes", "path") for w in ("w1", "w2", "w3", "w4")},
    "prep": ("bytes", "path", "parquet"),
    "curate": ("bytes", "path"),
    "crops": ("bytes", "path"),
}
LIBRARIES = (
    "polars-cv-eager",
    "polars-cv-streaming",
    "polars-cv-streaming-nopool",
    "polars-cv-streaming-linear-resize",
    "pil",
    "pil-mp",
    "opencv",
    "opencv-mp",
    "opencv-threads",
    "torchvision",
    "torchvision-mps",
    "torchvision-cuda",
    "torchvision-cuda-resident",
    "daft",
    "hf-datasets",
)
#: A plain loop is one process by construction.
SINGLE_THREAD_ONLY = frozenset({"pil", "opencv"})
#: A process or thread pool of one is the loop plus overhead.
MULTI_THREAD_ONLY = frozenset({"pil-mp", "opencv-mp", "opencv-threads"})

#: Each polars-cv library's engine, and whether the plugin splits a call's
#: rows over its own pool. ``nopool`` turns that off
#: (``polars_cv.set_row_parallelism(False)``), so the streaming engine's
#: morsels are the only parallelism.
POLARS_CV_MODES: dict[str, tuple[str, bool]] = {
    "polars-cv-eager": ("in-memory", True),
    "polars-cv-streaming": ("streaming", True),
    "polars-cv-streaming-nopool": ("streaming", False),
    "polars-cv-streaming-linear-resize": ("streaming", True),
}
#: polars-cv libraries that resize with ``filter="linear"``: bilinear without
#: antialiasing, the interpolation OpenCV's ``INTER_LINEAR`` does. The others
#: resize with ``"bilinear"``, antialiased as PIL does, which is what the
#: parity tests hold them to. OpenCV has no antialiased bilinear (its
#: ``INTER_AREA`` is a box average), so this is the like-for-like run against
#: OpenCV, and the default one the like-for-like run against PIL.
LINEAR_RESIZE = frozenset({"polars-cv-streaming-linear-resize"})


#: The installed polars-cv's (major, minor): what it can do decides which
#: variants run and which tolerances hold.
PCV_VERSION = tuple(int(x) for x in metadata.version("polars-cv").split(".")[:2])
#: ``set_row_parallelism`` arrived in polars-cv 0.38.0.
PCV_HAS_ROW_PARALLELISM_SWITCH = PCV_VERSION >= (0, 38)

SIZE = 224
THUMB = 256
QUALITY = 85

NOT_APPLICABLE: dict[tuple[str, str], str] = {
    ("torchvision", "w3"): (
        "torchvision has no perceptual hash; a torchvision user would call "
        "imagehash on PIL images, which is the PIL benchmark"
    ),
    ("daft", "w2"): (
        "daft resize() takes literal width and height, so it cannot keep each "
        "image's aspect ratio, and encode_image() has no JPEG quality setting"
    ),
    ("daft", "w4"): (
        "daft resize() takes literal width and height; a per-row target size "
        "needs a Python UDF around PIL, which is the PIL benchmark"
    ),
    ("torchvision", "curate"): (
        "torchvision has no perceptual hash; a torchvision user would call "
        "imagehash on PIL images, which is the PIL benchmark"
    ),
}


def _pcv_has_linear_resize() -> bool:
    """Whether the installed polars-cv takes ``filter="linear"`` (after
    0.42.0, which refuses it when the pipeline is built)."""
    from polars_cv import Pipeline

    try:
        Pipeline().source("image_bytes").resize(height=1, width=1, filter="linear")
    except ValueError:
        return False
    return True


def _pcv_jpeg_params() -> dict:
    """The JPEG sink's parameters: quality, and colour at half the resolution, as
    every other library here writes by default. polars-cv 0.44.0 and earlier
    always store it in full."""
    import inspect

    from polars_cv import Sink

    has_chroma = "chroma" in inspect.signature(Sink.jpeg).parameters
    # "full" is the like-for-like run against 0.44.0 and earlier.
    chroma = os.environ.get("BENCH_JPEG_CHROMA", "half")
    return {"quality": QUALITY, **({"chroma": chroma} if has_chroma else {})}


PCV_HAS_LINEAR_RESIZE = _pcv_has_linear_resize()
for _w in WORKLOADS:
    if not PCV_HAS_LINEAR_RESIZE:
        NOT_APPLICABLE[("polars-cv-streaming-linear-resize", _w)] = (
            "polars-cv 0.42.0 and earlier have no filter='linear'"
        )
    elif _w not in ("w1", "w2", "w4"):
        NOT_APPLICABLE[("polars-cv-streaming-linear-resize", _w)] = (
            "the linear-resize run covers the single operations that resize (w1, "
            "w2, w4); this job is polars-cv-streaming's"
        )


if not PCV_HAS_ROW_PARALLELISM_SWITCH:
    for _w in WORKLOADS:
        NOT_APPLICABLE[("polars-cv-streaming-nopool", _w)] = (
            "polars-cv < 0.38 has no set_row_parallelism, so its row "
            "parallelism cannot be turned off"
        )


#: torchvision on Apple's GPU (``bench/mps.py``).
HAS_MPS = sys.platform == "darwin"
for _w in WORKLOADS:
    if not HAS_MPS:
        NOT_APPLICABLE[("torchvision-mps", _w)] = "Apple's GPU is in a Mac"
    elif ("torchvision", _w) in NOT_APPLICABLE:
        NOT_APPLICABLE[("torchvision-mps", _w)] = NOT_APPLICABLE[("torchvision", _w)]

#: torchvision on an NVIDIA GPU (``bench/cuda.py``). ``resident`` leaves the
#: results on the GPU: what a training job there would do, and not comparable with
#: the other libraries, whose results are in main memory.
CUDA = {"torchvision-cuda": False, "torchvision-cuda-resident": True}
for _w in WORKLOADS:
    for _lib in CUDA:
        if not cuda.HAS_CUDA:
            NOT_APPLICABLE[(_lib, _w)] = "no NVIDIA GPU here"
        elif ("torchvision", _w) in NOT_APPLICABLE:
            NOT_APPLICABLE[(_lib, _w)] = NOT_APPLICABLE[("torchvision", _w)]
if cuda.HAS_CUDA:
    NOT_APPLICABLE[("torchvision-cuda-resident", "w2")] = (
        "w2's results are JPEG files, which are written in main memory"
    )


def gpu_job(
    workload: str,
    source: str,
    m: pl.DataFrame,
    threads: int,
    gpu: mps.Gpu,
    part: slice | None = None,
) -> Job:
    """torchvision's job on a GPU; ``part``: only for these of the images."""
    if workload == "crops":
        return mps.crops_job(source, m, threads, gpu, part or slice(None))
    if workload == "prep" and source == "parquet":
        return mps.prep_job(source, images_parquet(m), threads, gpu, part)
    m = m if part is None else m[part]
    items = load_items(m, source)
    if workload == "prep":
        return mps.prep_job(source, items, threads, gpu)
    return mps.job(workload, items, _params(m), threads, gpu)


def _on_gpu(
    library: str, workload: str, source: str, m: pl.DataFrame, threads: int
) -> Job | None:
    """The job of a torchvision library that runs on a GPU."""
    if library in CUDA:
        return cuda.job(workload, source, m, threads, resident=CUDA[library])
    if library == "torchvision-mps":
        return gpu_job(workload, source, m, threads, mps.MPS)
    return None


class NotApplicable(Exception):
    """This library has no way to run this workload as specified."""


Job = Callable[[], Any]
PARAMS = ("crop_top", "crop_left", "crop_h", "crop_w", "target_h", "target_w")


def load_items(manifest: pl.DataFrame, source: str) -> list:
    paths = manifest["path"].to_list()
    if source == "path":
        return paths
    if source == "bytes":
        out = []
        for p in paths:
            with open(p, "rb") as f:
                out.append(f.read())
        return out
    raise ValueError(f"unknown source {source!r}")


def thumb_size(w: int, h: int, limit: int = THUMB) -> tuple[int, int]:
    """PIL's ``Image.thumbnail`` target size: fit in ``limit``, never upscale.

    The same rounding as Pillow's ``preserve_aspect_ratio``: of floor and
    ceil, the one whose aspect ratio is closer to the original's.
    """
    x, y = min(w, limit), min(h, limit)
    aspect = w / h
    if x / y >= aspect:
        lo, hi = int(y * aspect), int(y * aspect) + 1
        x = max(1, min((lo, hi), key=lambda n: abs(aspect - n / y)))
    else:
        lo, hi = int(x / aspect), int(x / aspect) + 1
        y = max(1, min((lo, hi), key=lambda n: abs(aspect - x / n) if n else 1e9))
    return x, y


# --- polars-cv ----------------------------------------------------------------


def _polars_cv_engine(library: str) -> Any:
    """The engine of a polars-cv library, with the plugin's row pool set for it
    (process-wide, and each cell is its own process). Streaming runs with the
    small morsels polars-cv's guide advises for images
    (``polars_cv.StreamingEngine``), where the installed version has them: not
    0.44.0 and earlier."""
    import polars_cv

    engine, row_parallelism = POLARS_CV_MODES[library]
    if not row_parallelism:
        polars_cv.set_row_parallelism(False)
    if engine == "streaming" and hasattr(polars_cv, "StreamingEngine"):
        # Another size of morsel, to hold the default against.
        rows = os.environ.get("BENCH_STREAMING_ROWS")
        return polars_cv.StreamingEngine(**({"rows": int(rows)} if rows else {}))
    return engine


def _polars_cv(workload: str, source: str, m: pl.DataFrame, library: str) -> Job:
    from polars_cv import Pipeline, numpy_from_column

    engine = _polars_cv_engine(library)
    resize_filter = "linear" if library in LINEAR_RESIZE else "bilinear"

    items = load_items(m, source)
    df = pl.DataFrame({"id": m["id"], "src": items}).hstack(m.select(PARAMS))
    fmt = "image_bytes" if source == "bytes" else "file_path"
    # A path column reads nothing without `allowed_roots`; these are the
    # harness's own files, so they take the spelled-out opt-in.
    paths = {} if source == "bytes" else {"allowed_roots": ["*"]}
    src = pl.col("src")

    def run(build: Callable[[pl.LazyFrame], pl.LazyFrame]) -> pl.DataFrame:
        return build(df.lazy()).collect(engine=engine)

    if workload == "w1":
        pipe = (
            Pipeline()
            .source(fmt, dtype="u8", **paths)
            .resize(height=SIZE, width=SIZE, filter=resize_filter)
            .grayscale()
        )
        expr = src.cv.pipe(pipe).sink("tensor")
        return lambda: prep.one_array(run(lambda lf: lf.select(x=expr))["x"])

    if workload == "w2":
        # One header read for both sides.
        info = src.cv.image_info(**paths)
        long_side = pl.max_horizontal(
            info.struct.field("width"), info.struct.field("height")
        )
        pipe = (
            Pipeline()
            # No .thumbnail(): PIL's thumbnail() calls draft() with
            # reducing_gap=2, which at COCO's sizes (<= 640 px) keeps the full
            # decode, so a scaled decode here would do less work than PIL.
            .source(fmt, **paths)
            .resize_max(pl.min_horizontal(THUMB, long_side), filter=resize_filter)
        )
        expr = src.cv.pipe(pipe).sink("jpeg", **_pcv_jpeg_params())
        return lambda: run(lambda lf: lf.select(thumb=expr))["thumb"]

    if workload == "w3":
        phash = src.cv.pipe(Pipeline().source(fmt, **paths).perceptual_hash()).sink()

        def job() -> tuple[pl.DataFrame, pl.DataFrame]:
            # One header read for the three sizes.
            meta = (
                df.lazy()
                .select("id", info=src.cv.image_info(**paths), hash=phash)
                .unnest("info")
                .select("id", "width", "height", "channels", "hash")
            )
            dupes = (
                meta.group_by("hash")
                .agg(ids=pl.col("id").sort(), n=pl.len())
                .filter(pl.col("n") > 1)
            )
            return tuple(pl.collect_all([meta, dupes], engine=engine))

        return job

    if workload == "w4":
        pipe = (
            Pipeline()
            .source(fmt, **paths)
            .crop(
                top=pl.col("crop_top"),
                left=pl.col("crop_left"),
                height=pl.col("crop_h"),
                width=pl.col("crop_w"),
            )
            .resize(
                height=pl.col("target_h"),
                width=pl.col("target_w"),
                filter=resize_filter,
            )
        )
        expr = src.cv.pipe(pipe).sink("tensor")
        return lambda: numpy_from_column(run(lambda lf: lf.select(x=expr))["x"])

    raise ValueError(workload)


# --- PIL ------------------------------------------------------------------------

_STATE: dict[str, Any] = {}


def _pil_open(item):
    from PIL import Image

    return Image.open(io.BytesIO(item) if isinstance(item, bytes) else item)


def pil_w1(item) -> np.ndarray:
    from PIL import Image

    with _pil_open(item) as im:
        return np.asarray(
            im.resize((SIZE, SIZE), Image.Resampling.BILINEAR).convert("L")
        )


def pil_w2(item) -> bytes:
    from PIL import Image

    with _pil_open(item) as im:
        im.thumbnail((THUMB, THUMB), Image.Resampling.BILINEAR)  # calls draft()
        if im.mode not in ("RGB", "L"):
            im = im.convert("RGB")
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=QUALITY)
        return buf.getvalue()


def pil_w3(item) -> tuple[int, int, int, int]:
    import imagehash

    with _pil_open(item) as im:
        h = imagehash.phash(im, hash_size=8)
        return im.width, im.height, len(im.getbands()), int(str(h), 16)


def pil_w4(item, p) -> np.ndarray:
    from PIL import Image

    top, left, ch, cw, th, tw = p
    with _pil_open(item) as im:
        crop = im.crop((left, top, left + cw, top + ch))
        return np.asarray(crop.resize((tw, th), Image.Resampling.BILINEAR))


def _w3_frames(m: pl.DataFrame, rows: list) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Per-image rows into the same frames polars-cv produces, then group."""
    w, h, c, hsh = zip(*rows, strict=True)
    meta = pl.DataFrame(
        {"id": m["id"], "width": w, "height": h, "channels": c, "hash": hsh},
        schema_overrides={"hash": pl.UInt64},
    )
    dupes = (
        meta.group_by("hash")
        .agg(ids=pl.col("id").sort(), n=pl.len())
        .filter(pl.col("n") > 1)
    )
    return meta, dupes


def _state_call(i: int):
    fn, items, params = _STATE["fn"], _STATE["items"], _STATE["params"]
    return fn(items[i], params[i]) if params is not None else fn(items[i])


def _loop_or_pool(
    fn, items, params, processes: int | None, threads: int | None = None
) -> list:
    """Map ``fn`` over the items in this process, a forked pool, or a thread pool.

    The process pool inherits the inputs through ``fork`` and is sent indices,
    so only results are pickled, which is what an expert would write. The
    thread pool is for libraries that release the GIL in their own code
    (OpenCV), where it avoids pickling results back at all.
    """
    if threads is not None:
        with ThreadPoolExecutor(threads) as pool:
            if params is None:
                return list(pool.map(fn, items))
            return list(pool.map(fn, items, params))
    if processes is None:
        if params is None:
            return [fn(x) for x in items]
        return [fn(x, p) for x, p in zip(items, params, strict=True)]
    _STATE.update(fn=fn, items=items, params=params)
    n = len(items)
    chunk = max(1, n // (processes * 8))
    with mp.get_context("fork").Pool(processes, initializer=_pin_worker) as pool:
        return pool.map(_state_call, range(n), chunksize=chunk)


def _pin_worker() -> None:
    try:
        import cv2

        cv2.setNumThreads(1)
    except ImportError:
        pass


def _params(m: pl.DataFrame) -> list[tuple[int, ...]]:
    return list(m.select(PARAMS).iter_rows())


def _per_image(library: str, fns: dict, workload: str, source: str, m, threads) -> Job:
    processes = threads if library.endswith("-mp") else None
    pool_threads = threads if library.endswith("-threads") else None
    fn = fns[workload]
    if workload == "prep":
        if source == "parquet":
            path = images_parquet(m)

            def job():
                items = prep.read_parquet_images(path)
                return np.stack(_loop_or_pool(fn, items, None, processes, pool_threads))

            return job
        items = load_items(m, source)
        return lambda: np.stack(_loop_or_pool(fn, items, None, processes, pool_threads))
    items = load_items(m, source)
    if workload == "curate":
        ids, out = m["id"].to_list(), DATA_TMP / f"curate-{library}.parquet"
        DATA_TMP.mkdir(parents=True, exist_ok=True)

        def job():
            rows = _loop_or_pool(fn, items, None, processes, pool_threads)
            feats = curate.frame(rows, ids)
            return feats, curate.select(feats, out)

        return job
    params = _params(m) if workload == "w4" else None
    if pool_threads is not None:
        return _per_image_threads(fn, workload, m, items, params, pool_threads)
    if workload == "w1":
        return lambda: np.stack(_loop_or_pool(fn, items, params, processes))
    if workload == "w3":
        return lambda: _w3_frames(m, _loop_or_pool(fn, items, params, processes))
    return lambda: _loop_or_pool(fn, items, params, processes)


def _per_image_threads(fn, workload: str, m, items, params, threads: int) -> Job:
    def run() -> list:
        return _loop_or_pool(fn, items, params, None, threads)

    if workload == "w1":
        return lambda: np.stack(run())
    if workload == "w3":
        return lambda: _w3_frames(m, run())
    return run


# --- OpenCV -----------------------------------------------------------------------


def _cv_read(item, flags: int):
    import cv2

    if isinstance(item, bytes):
        return cv2.imdecode(np.frombuffer(item, np.uint8), flags)
    return cv2.imread(item, flags)


def _cv_color() -> int:
    import cv2

    # PIL and polars-cv do not apply EXIF orientation; neither does this.
    return cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION


def cv_w1(item) -> np.ndarray:
    import cv2

    img = _cv_read(item, _cv_color())
    small = cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_LINEAR)
    return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)


def cv_w2(item) -> bytes:
    import cv2

    img = _cv_read(item, _cv_color())
    h, w = img.shape[:2]
    tw, th = thumb_size(w, h)
    if (tw, th) != (w, h):
        img = cv2.resize(img, (tw, th), interpolation=cv2.INTER_LINEAR)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, QUALITY])
    assert ok
    return buf.tobytes()


def cv_w3(item) -> tuple[int, int, int, int]:
    import cv2

    img = _cv_read(item, cv2.IMREAD_UNCHANGED | cv2.IMREAD_IGNORE_ORIENTATION)
    h, w = img.shape[:2]
    c = 1 if img.ndim == 2 else img.shape[2]
    digest = cv2.img_hash.pHash(img)  # (1, 8) uint8, opencv-contrib
    return w, h, c, int.from_bytes(digest.tobytes(), "big")


def cv_w4(item, p) -> np.ndarray:
    import cv2

    top, left, ch, cw, th, tw = p
    img = _cv_read(item, _cv_color())
    crop = img[top : top + ch, left : left + cw]
    out = cv2.resize(crop, (tw, th), interpolation=cv2.INTER_LINEAR)
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)


# --- torchvision ------------------------------------------------------------------


def _torchvision(workload: str, source: str, m: pl.DataFrame, threads: int) -> Job:
    import torch
    import torchvision.io as tio
    from torch.utils.data import DataLoader, Dataset
    from torchvision.transforms import v2

    torch.set_num_threads(1 if threads == 1 else threads)
    items = load_items(m, source)
    params = _params(m)

    def read(item, mode):
        data = (
            torch.frombuffer(bytearray(item), dtype=torch.uint8)
            if isinstance(item, bytes)
            else tio.read_file(item)
        )
        return tio.decode_image(data, mode=mode)

    w1 = v2.Compose([v2.Resize((SIZE, SIZE), antialias=True), v2.Grayscale()])

    class Images(Dataset):
        def __len__(self) -> int:
            return len(items)

        def __getitem__(self, i: int):
            if workload == "w1":
                return w1(read(items[i], tio.ImageReadMode.RGB))
            if workload == "w2":
                img = read(items[i], tio.ImageReadMode.UNCHANGED)
                h, w = img.shape[-2:]
                tw, th = thumb_size(w, h)
                if (tw, th) != (w, h):
                    img = v2.functional.resize(img, [th, tw], antialias=True)
                return tio.encode_jpeg(img, quality=QUALITY).numpy().tobytes()
            top, left, ch, cw, th, tw = params[i]
            img = read(items[i], tio.ImageReadMode.RGB)
            img = v2.functional.crop(img, top, left, ch, cw)
            img = v2.functional.resize(img, [th, tw], antialias=True)
            return img.permute(1, 2, 0).numpy()

    workers = 0 if threads == 1 else threads
    # Forked workers, as the PIL and OpenCV pools: Linux's default, and on
    # macOS (spawn by default) the local dataset class could not be pickled.
    ctx = mp.get_context("fork") if workers else None
    if workload == "w1":

        def job():
            loader = DataLoader(
                Images(),
                batch_size=64,
                num_workers=workers,
                multiprocessing_context=ctx,
            )
            return torch.cat(list(loader)).numpy()

        return job

    def job():
        loader = DataLoader(
            Images(),
            batch_size=64,
            num_workers=workers,
            collate_fn=list,
            multiprocessing_context=ctx,
        )
        return [x for batch in loader for x in batch]

    return job


# --- Daft -------------------------------------------------------------------------

_DAFT_THREADS: int | None = None

#: Rows per partition of every Daft frame (``DataFrame.into_batches``, Daft's
#: way to split a frame on the native runner, where ``into_partitions`` is a
#: no-op). Left as one partition, an in-memory frame ran prep 4x slower here,
#: and decoded every image before resizing any: w1 from bytes passed 33 GiB.
DAFT_BATCH = 64


def _daft_threads(threads: int) -> None:
    """Start Daft's native runner once per process, with ``threads`` threads."""
    global _DAFT_THREADS
    import daft

    if _DAFT_THREADS is None:
        daft.set_runner_native(num_threads=threads)
        _DAFT_THREADS = threads


def _daft(workload: str, source: str, m: pl.DataFrame, threads: int) -> Job:
    import daft
    from daft import col
    from daft import functions as F

    _daft_threads(threads)
    items = load_items(m, source)
    df = daft.from_pydict({"id": m["id"].to_list(), "src": items})
    df = df.into_batches(DAFT_BATCH)
    raw = col("src") if source == "bytes" else F.download(col("src"))

    if workload == "w1":
        img = F.convert_image(F.resize(F.decode_image(raw), SIZE, SIZE), "L")
        q = df.select(F.image_to_tensor(img).alias("x"))

        def job():
            # A fixed-shape tensor column: pyarrow hands it over as one array.
            return q.to_arrow()["x"].combine_chunks().to_numpy_ndarray()

        return job

    if workload == "w3":
        img = F.decode_image(raw, mode=None)

        def job():
            meta = df.select(
                col("id"),
                F.image_width(img).alias("width"),
                F.image_height(img).alias("height"),
                F.image_attribute(img, "channel").alias("channels"),
                F.image_hash(img, method="phash", hash_size=8).alias("hash"),
            ).collect()
            dupes = (
                meta.groupby("hash")
                .agg(col("id").list_agg().alias("ids"), col("id").count().alias("n"))
                .where(col("n") > 1)
                .collect()
            )
            return meta, dupes

        return job

    raise ValueError(workload)


# --- Hugging Face datasets ------------------------------------------------------


def _hf_map_w1(batch):
    from PIL import Image

    return {
        "x": [
            np.asarray(im.resize((SIZE, SIZE), Image.Resampling.BILINEAR).convert("L"))
            for im in batch["image"]
        ]
    }


def _hf_map_w2(batch):
    out = []
    for im in batch["image"]:
        from PIL import Image

        im.thumbnail((THUMB, THUMB), Image.Resampling.BILINEAR)
        if im.mode not in ("RGB", "L"):
            im = im.convert("RGB")
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=QUALITY)
        out.append(buf.getvalue())
    return {"thumb": out}


def _hf_map_w3(batch):
    import imagehash

    cols: dict[str, list] = {"width": [], "height": [], "channels": [], "hash": []}
    for im in batch["image"]:
        cols["width"].append(im.width)
        cols["height"].append(im.height)
        cols["channels"].append(len(im.getbands()))
        # imagehash's own hex form: a uint64 overflows datasets' int path.
        cols["hash"].append(str(imagehash.phash(im, hash_size=8)))
    return cols


def _hf_map_w4(batch):
    from PIL import Image

    # Raw bytes plus a shape: datasets' numpy formatter walks variable-shape
    # nested lists element by element in Python (~0.3 s per image here), so
    # variable-size arrays are stored flat and rebuilt with np.frombuffer.
    data, shapes = [], []
    for im, *p in zip(batch["image"], *(batch[k] for k in PARAMS), strict=True):
        top, left, ch, cw, th, tw = p
        crop = im.crop((left, top, left + cw, top + ch))
        a = np.asarray(crop.resize((tw, th), Image.Resampling.BILINEAR))
        data.append(a.tobytes())
        shapes.append(list(a.shape))
    return {"x": data, "shape": shapes}


_KEEP_ALIVE: list = []
DATA_TMP = Path(__file__).resolve().parents[1] / "data" / "tmp"


def _hf(workload: str, source: str, m: pl.DataFrame, threads: int) -> Job:
    import datasets
    from datasets import (
        Array2D,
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
    DATA_TMP.mkdir(parents=True, exist_ok=True)
    items = load_items(m, source)
    images = [
        {"bytes": x, "path": None} if source == "bytes" else {"bytes": None, "path": x}
        for x in items
    ]
    cols = {
        "image": images,
        "id": m["id"].to_list(),
        **{k: m[k].to_list() for k in PARAMS},
    }
    feats = {
        "image": Image(),
        "id": Value("uint32"),
        **{k: Value("int64") for k in PARAMS},
    }
    # A dataset as it is normally used: Arrow on disk, memory-mapped. An
    # in-memory table from from_dict() is pickled to every num_proc worker
    # (measured: 135 img/s at num_proc=4 against 514 memory-mapped on w1).
    tmp = tempfile.TemporaryDirectory(dir=DATA_TMP)
    Dataset.from_dict(cols, features=Features(feats)).save_to_disk(tmp.name)
    ds = load_from_disk(tmp.name)
    _KEEP_ALIVE.append(tmp)
    keep = ["id"]
    fn, out_feats = {
        "w1": (_hf_map_w1, {"x": Array2D((SIZE, SIZE), "uint8")}),
        "w2": (_hf_map_w2, {"thumb": Value("binary")}),
        "w3": (
            _hf_map_w3,
            {
                "width": Value("int64"),
                "height": Value("int64"),
                "channels": Value("int64"),
                "hash": Value("string"),
            },
        ),
        "w4": (_hf_map_w4, {"x": Value("binary"), "shape": Sequence(Value("int64"))}),
    }[workload]
    features = Features({"id": Value("uint32"), **out_feats})

    def mapped():
        return hf_map(
            ds,
            fn,
            tmp_dir=tmp.name,
            threads=threads,
            features=features,
            remove_columns=[c for c in ds.column_names if c not in keep],
        )

    # A slice reads whole columns; ``ds["x"]`` alone is a lazy ``Column``.
    if workload == "w1":
        return lambda: mapped().with_format("numpy")[:]["x"]
    if workload == "w2":
        return lambda: mapped()[:]["thumb"]
    if workload == "w3":

        def job():
            meta = mapped().to_polars()
            dupes = (
                meta.group_by("hash")
                .agg(ids=pl.col("id").sort(), n=pl.len())
                .filter(pl.col("n") > 1)
            )
            return meta, dupes

        return job

    def job():
        out = mapped()[:]
        return [
            np.frombuffer(x, np.uint8).reshape(shape)
            for x, shape in zip(out["x"], out["shape"], strict=True)
        ]

    return job


# --- Dispatch ---------------------------------------------------------------------

PIL_FNS = {
    "w1": pil_w1,
    "w2": pil_w2,
    "w3": pil_w3,
    "w4": pil_w4,
    "prep": prep.pil_one,
    "curate": curate.pil_one,
}
CV_FNS = {
    "w1": cv_w1,
    "w2": cv_w2,
    "w3": cv_w3,
    "w4": cv_w4,
    "prep": prep.cv_one,
    "curate": curate.cv_one,
}


def prepare(
    library: str, workload: str, source: str, manifest: pl.DataFrame, threads: int
) -> Job:
    if (library, workload) in NOT_APPLICABLE:
        raise NotApplicable(NOT_APPLICABLE[(library, workload)])
    if source not in SOURCES[workload]:
        raise NotApplicable(f"{workload} reads {', '.join(SOURCES[workload])}")
    if library in SINGLE_THREAD_ONLY and threads != 1:
        raise NotApplicable(f"{library} is a single-process loop; see {library}-mp")
    if library in MULTI_THREAD_ONLY and threads == 1:
        raise NotApplicable(f"{library} with one process is the {library[:-3]} loop")
    if gpu := _on_gpu(library, workload, source, manifest, threads):
        return gpu
    if workload == "prep" and not library.startswith(("pil", "opencv")):
        return _prep(library, source, manifest, threads)
    if workload == "curate" and not library.startswith(("pil", "opencv")):
        return _curate(library, source, manifest, threads)
    if workload == "crops":
        return _crops(library, source, manifest, threads)
    if library.startswith("polars-cv"):
        return _polars_cv(workload, source, manifest, library)
    if library in ("pil", "pil-mp"):
        return _per_image(library, PIL_FNS, workload, source, manifest, threads)
    if library in ("opencv", "opencv-mp", "opencv-threads"):
        import cv2

        cv2.setNumThreads(1)
        return _per_image(library, CV_FNS, workload, source, manifest, threads)
    if library == "torchvision":
        return _torchvision(workload, source, manifest, threads)
    if library == "daft":
        return _daft(workload, source, manifest, threads)
    if library == "hf-datasets":
        return _hf(workload, source, manifest, threads)
    raise ValueError(f"unknown library {library!r}")


def _prep(library: str, source: str, m: pl.DataFrame, threads: int) -> Job:
    items = images_parquet(m) if source == "parquet" else load_items(m, source)
    if library.startswith("polars-cv"):
        engine = _polars_cv_engine(library)
        return prep.polars_cv_job(source, items, engine)
    if library == "torchvision":
        return prep.torchvision_job(source, items, threads)
    if library == "daft":
        return prep.daft_job(source, items, threads)
    if library == "hf-datasets":
        DATA_TMP.mkdir(parents=True, exist_ok=True)
        tmp = tempfile.TemporaryDirectory(dir=DATA_TMP)
        _KEEP_ALIVE.append(tmp)
        return prep.hf_job(source, items, threads, tmp.name)
    raise ValueError(f"no prep implementation for {library!r}")


def _crops(library: str, source: str, m: pl.DataFrame, threads: int) -> Job:
    if library.startswith("polars-cv"):
        engine = _polars_cv_engine(library)
        return crops.polars_cv_job(source, m, engine)
    if library in ("pil", "pil-mp", "opencv", "opencv-mp", "opencv-threads"):
        if library.startswith("opencv"):
            import cv2

            cv2.setNumThreads(1)
        fn = crops.pil_image if library.startswith("pil") else crops.cv_image
        processes = threads if library.endswith("-mp") else None
        pool_threads = threads if library.endswith("-threads") else None

        def pool_map(f, items, boxes):
            return _loop_or_pool(f, items, boxes, processes, pool_threads)

        return crops.per_image_job(fn, source, m, pool_map)
    if library == "torchvision":
        return crops.torchvision_job(source, m, threads)
    if library == "daft":
        return crops.daft_job(source, m, threads)
    if library == "hf-datasets":
        DATA_TMP.mkdir(parents=True, exist_ok=True)
        tmp = tempfile.TemporaryDirectory(dir=DATA_TMP)
        _KEEP_ALIVE.append(tmp)
        return crops.hf_job(source, m, threads, tmp.name)
    raise ValueError(f"no crops implementation for {library!r}")


def _curate(library: str, source: str, m: pl.DataFrame, threads: int) -> Job:
    items, ids = load_items(m, source), m["id"].to_list()
    DATA_TMP.mkdir(parents=True, exist_ok=True)
    out = DATA_TMP / f"curate-{library}.parquet"
    if library.startswith("polars-cv"):
        engine = _polars_cv_engine(library)
        return curate.polars_cv_job(source, items, ids, engine, out)
    if library == "daft":
        return curate.daft_job(source, items, ids, threads, out)
    if library == "hf-datasets":
        tmp = tempfile.TemporaryDirectory(dir=DATA_TMP)
        _KEEP_ALIVE.append(tmp)
        return curate.hf_job(items, ids, threads, tmp.name, out)
    raise ValueError(f"no curate implementation for {library!r}")


# --- Normalised outputs, for the parity tests ----------------------------------


def _as_hwc(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a)
    return a[..., None] if a.ndim == 2 else a


def _hash_int(v) -> int:
    if isinstance(v, int):
        return v
    if isinstance(v, str):
        return int(v, 16)
    if isinstance(v, (bytes, bytearray)):
        return int.from_bytes(v, "big")
    return int.from_bytes(bytes(list(v)), "big")


def _from_gpu(out: Any) -> Any:
    """What a ``resident`` library left on the GPU, in main memory."""
    if isinstance(out, (list, tuple)):
        return type(out)(_from_gpu(x) for x in out)
    return out.cpu().numpy() if getattr(out, "is_cuda", False) else out


def to_common(workload: str, out) -> Any:
    """One representation per workload, whatever library produced it.

    w1: ``(N, 224, 224)`` uint8. w2: a list of JPEG bytes. w3: a frame of
    ``id, width, height, channels, hash`` (hash as an int) sorted by id, and
    the set of duplicate id groups. w4: a list of ``(H, W, C)`` uint8 arrays.
    """
    out = _from_gpu(out)
    if workload == "w1":
        a = np.asarray(out)
        return a.reshape(a.shape[0], SIZE, SIZE)
    if workload == "w2":
        return [bytes(x) for x in (out.to_list() if hasattr(out, "to_list") else out)]
    if workload == "w3":
        meta, dupes = out
        if not isinstance(meta, pl.DataFrame):  # daft
            meta, dupes = (
                pl.from_arrow(meta.to_arrow()),
                pl.from_arrow(dupes.to_arrow()),
            )
        rows = (
            meta.select("id", "width", "height", "channels", "hash").sort("id").rows()
        )
        frame = pl.DataFrame(
            [(int(i), int(w), int(h), int(c), _hash_int(x)) for i, w, h, c, x in rows],
            schema={
                "id": pl.Int64,
                "width": pl.Int64,
                "height": pl.Int64,
                "channels": pl.Int64,
                "hash": pl.UInt64,
            },
            orient="row",
        )
        groups = {tuple(sorted(int(i) for i in ids)) for ids in dupes["ids"].to_list()}
        return frame, groups
    if workload == "w4":
        return [_as_hwc(a) for a in out]
    if workload == "prep":
        return np.asarray(out, dtype=np.float32)
    if workload == "curate":
        feats, kept = out
        return feats.select(curate.FEATURES).sort("id"), kept["id"].sort().to_list()
    if workload == "crops":
        x, y = out
        return np.asarray(x, np.uint8), np.asarray(y, np.int64)
    raise ValueError(workload)


def cpu_count() -> int:
    return (
        len(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else os.cpu_count() or 1
    )
