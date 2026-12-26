<p align="center">
  <img alt="polars-cv" src="https://raw.githubusercontent.com/heshamdar/polars-cv/main/polars-cv/docs/assets/logo/polars-cv-halftone.png" width="600">
</p>

<p align="center">
  <strong>Image processing as Polars expressions: decode, transform and analyse
  images in a DataFrame column, in Rust, on every core, streamed through the
  same lazy query as the rest of your data.</strong>
</p>

<p align="center">
  <a href="https://pypi.org/project/polars-cv/"><img alt="PyPI" src="https://img.shields.io/pypi/v/polars-cv"></a>
  <a href="https://pypistats.org/packages/polars-cv"><img alt="Downloads" src="https://img.shields.io/pypi/dm/polars-cv"></a>
  <a href="https://github.com/heshamdar/polars-cv/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/heshamdar/polars-cv/actions/workflows/ci.yml/badge.svg?branch=main"></a>
  <a href="https://heshamdar.github.io/polars-cv/"><img alt="Docs" src="https://img.shields.io/badge/docs-heshamdar.github.io%2Fpolars--cv-blue"></a>
  <a href="https://pypi.org/project/polars-cv/"><img alt="License" src="https://img.shields.io/pypi/l/polars-cv"></a>
  <a href="https://pypi.org/project/polars-cv/"><img alt="Python" src="https://img.shields.io/pypi/pyversions/polars-cv"></a>
</p>

> **Status:** every op is checked in CI against OpenCV, SciPy, NumPy or a
> written definition (the [parity report](https://heshamdar.github.io/polars-cv/user-guide/parity/)).
> polars-cv is pre-1.0, so a minor release may still change the API: each
> breaking change is in the
> [changelog](https://github.com/heshamdar/polars-cv/blob/main/CHANGELOG.md),
> with a [migration guide](https://heshamdar.github.io/polars-cv/user-guide/migration/)
> where code has to change, so pin a minor version (`polars-cv~=0.44.0`, say)
> if you depend on it. It is developed largely with AI coding agents.

## Install

```bash
pip install polars-cv      # or: uv add polars-cv
```

Wheels for Linux and Windows (x86_64, aarch64) and macOS (Apple silicon),
CPython 3.11+, Polars 2.0+. Other platforms build from source with Rust
1.96+. Decodes PNG, JPEG, WebP, TIFF (8/16-bit and float), BMP, GIF and PNM,
detected from the bytes.

## Quickstart

A `Pipeline` describes the work, `.cv.pipe()` applies it to a column, and
`.sink()` picks the output format. Here the images come with a labels table:
keep the training split, drop images too small to use (from the header, before
any decode), centre-crop each to a square sized from its own dimensions, and
return a batch with its labels. The query is lazy, and `.collect()` runs it on
Polars' streaming engine.

```python
from pathlib import Path

import numpy as np
import polars as pl
from polars_cv import Pipeline, numpy_from_column

# Your labels table; here, a stand-in with one row per photo.
paths = sorted(str(p) for p in Path("photos").glob("*.jpg"))
labels = pl.LazyFrame({
    "path": paths,
    "label": [i % 2 for i in range(len(paths))],
    "split": ["train"] * len(paths),
})

# A centre square, sized from each image's own header, resized to 224 x 224.
side = pl.min_horizontal("width", "height")
pipe = (
    Pipeline()
    .source("file_path", dtype="u8", channels="rgb", allowed_roots=["photos"])
    .crop(top=(pl.col("height") - side) // 2, left=(pl.col("width") - side) // 2,
          height=side, width=side)
    .resize(height=224, width=224, filter="bilinear")
)
train = (
    labels.filter(pl.col("split") == "train")
    .with_columns(pl.col("path").cv.image_info(allowed_roots=["photos"]).struct.unnest())
    .filter(side >= 128)  # read from the header: small images are never decoded
    .with_columns(x=pl.col("path").cv.pipe(pipe).sink("tensor"))
    .collect()
)
X = np.stack(numpy_from_column(train["x"]))  # (n, 224, 224, 3) uint8
y = train["label"].to_numpy()  # in step with X: one table holds both
```

Without polars-cv, the pixel work leaves the table: a function per image in a
process pool, and the labels are matched back to the arrays by hand.

```python
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import polars as pl
from PIL import Image


def load(path: str) -> np.ndarray | None:
    with Image.open(path) as im:  # reads the header only
        w, h = im.size
        side = min(w, h)
        if side < 128:
            return None
        left, top = (w - side) // 2, (h - side) // 2
        im = im.convert("RGB").crop((left, top, left + side, top + side))
        return np.asarray(im.resize((224, 224), Image.Resampling.BILINEAR))


if __name__ == "__main__":
    labels = pl.read_parquet("labels.parquet").filter(pl.col("split") == "train")
    with ProcessPoolExecutor() as pool:
        arrays = list(pool.map(load, labels["path"], chunksize=64))
    kept = [a is not None for a in arrays]
    X = np.stack([a for a in arrays if a is not None])
    y = labels.filter(pl.Series(kept))["label"].to_numpy()
```

Sources include `image_bytes`, local paths and `s3://`/`gs://`/`az://`/`http(s)://`
URLs. A path column is data, so reading it is **default-deny**: `allowed_roots`
names where it may read (`allowed_roots=["*"]` opts in to anywhere). Sinks
include `tensor`, `array`, `list`, `png` and `jpeg`. See
[Sources](https://heshamdar.github.io/polars-cv/user-guide/concepts/sources/)
and [Pipelines](https://heshamdar.github.io/polars-cv/user-guide/concepts/pipelines/).

## Why polars-cv

Image work rarely stops at pixels. A training set is images joined to labels,
boxes and splits; a curation pass is per-image features feeding a
de-duplication and a filter; an export is crops written next to their
metadata. The usual stack splits each of these in two: a DataFrame for the
table, and a Python loop over PIL or OpenCV in a process pool for the pixels.

polars-cv makes the pixel work part of the query.

- **Lazy and streaming.** A pipeline is an expression, so it runs in Polars'
  streaming engine next to the scans, joins, filters and `group_by`s on the
  rest of the data, from `scan_parquet` to `sink_parquet`, in batches that
  fit in memory however large the dataset is.
- **Declared, then planned.** Before an image is read, the planner checks
  every step's dtype and shape, computes work that several outputs share once
  (one decode for many outputs), and fuses chains of steps.
- **In Rust, on every core.** There are no worker processes, no pickling and
  no Python per image, and results land in Arrow columns.
- **Parameters per row.** Any parameter that doesn't change the output's type
  can be an expression: crop boxes from annotations, sizes from the image
  header, thresholds from a lookup table.
- **Checked.** Filters, morphology, colour spaces, histograms, perceptual
  hashes, contours, rasterising and region statistics are each held to
  OpenCV, SciPy, NumPy or a written definition by
  [reference tests](#checked-against-opencv-scipy-numpy-pil-and-imagehash).

### Where it fits

| If you use | It is built for | What polars-cv changes |
|---|---|---|
| PIL or OpenCV in a loop or a pool | Any operation on one image that you hold as an array, where OpenCV is often the fastest | The pool and the bookkeeping between arrays and rows go: the pipeline is an expression over a column. A job over many files, decode included, is faster here ([benchmarks](#benchmarks)). |
| torchvision `Dataset` + `DataLoader` | Feeding a training loop, sample by sample | Dataset-level jobs (curation, feature tables, crops from annotations, precomputed tensors) are one query, not a loop over a `Dataset`. |
| Daft or Ray Data | Multimodal data across a cluster | Beyond a few native image functions, a step there is a Python function in a worker; every polars-cv op is native and takes per-row parameters, on one machine. |
| Hugging Face `datasets` | Publishing and loading datasets | `map` runs Python per image in worker processes; polars-cv reads the same Parquet and does the pixel work in Rust. |

What it is not: a GPU library. polars-cv runs on the **CPU only**; for GPU
decoding and augmentation inside a training loop, use NVIDIA DALI or
torchvision on the GPU.

## Crops from annotations

Annotations come one row per object. A `group_by` gathers each image's boxes,
`crops()` cuts all of them from a single decode, and `explode` returns to one
row per object, with its label, streamed to Parquet.

```python
from pathlib import Path

import polars as pl
from polars_cv import Pipeline

# Annotations, one row per object, as a labelling tool exports them.
a, b = sorted(str(p) for p in Path("photos").glob("*.jpg"))[:2]
objects = pl.LazyFrame({
    "path": [a, a, b],
    "label": ["cat", "dog", "cat"],
    "box": [
        {"x": 10.0, "y": 20.0, "width": 120.0, "height": 100.0},
        {"x": 200.0, "y": 60.0, "width": 150.0, "height": 180.0},
        {"x": 40.0, "y": 30.0, "width": 200.0, "height": 160.0},
    ],
})

crop = (
    Pipeline()
    .source("file_path", dtype="u8", allowed_roots=["photos"])
    .crops(regions=pl.col("box"), height=128, width=128, filter="bilinear")
)
(
    objects.group_by("path", maintain_order=True).agg("label", "box")
    .with_columns(crop=pl.col("path").cv.pipe(crop).sink("list"))
    .explode("label", "box", "crop")  # back to one row per object
    .sink_parquet("crops.parquet")
)
```

On COCO this is 2.5× torchvision and 1.4× OpenCV's thread pool
([benchmarks](#benchmarks)).

## Curating a dataset

One decode per image feeds a perceptual hash, a brightness and a sharpness
score; the features are written to Parquet, and a second lazy query drops
dark, blurry and near-duplicate images.

```python
from pathlib import Path

import polars as pl
from polars_cv import Pipeline, hamming_distance

img = pl.col("path").cv.pipe(Pipeline().source("file_path", allowed_roots=["photos"]))
gray = img.pipe(Pipeline().grayscale())
hash_ = img.pipe(Pipeline().perceptual_hash()).alias("hash")
brightness = gray.pipe(Pipeline().reduce("mean")).alias("brightness")
sharpness = gray.pipe(Pipeline().laplacian().reduce("std")).alias("sharpness")
features = hash_.merge_pipe(brightness, sharpness).sink()  # a struct of all three

paths = sorted(str(p) for p in Path("photos").glob("*.jpg"))
(
    pl.LazyFrame({"path": paths})
    .with_columns(f=features)
    .unnest("f")
    .sink_parquet("features.parquet")
)

# Keep well-exposed, sharp images, and one of each pair of near-duplicates.
good = pl.scan_parquet("features.parquet").filter(
    pl.col("brightness").is_between(20, 235), pl.col("sharpness") > 1
)
dupes = (
    good.join(good, how="cross", suffix="_b")
    .filter(pl.col("path") < pl.col("path_b"))
    .filter(hamming_distance("hash", "hash_b").sink() <= 6)
    .select(path="path_b")
)
good.join(dupes, on="path", how="anti").sink_parquet("manifest.parquet")
```

The cross join compares every pair, which suits thousands of images; for more,
join on a prefix of the hash first. See
[Hashing](https://heshamdar.github.io/polars-cv/user-guide/operations/hashing/)
and [Multi-output pipelines](https://heshamdar.github.io/polars-cv/user-guide/composition/multi-output/).

## Streaming into training

`.collect_batches()` hands a lazy query's result over one batch at a time, so
a dataset larger than memory feeds a training loop as it is read. The
`tensor` sink hands each row's array over without copying, and
`numpy_from_column` reads them as NumPy views:

```python
from pathlib import Path

import numpy as np
import polars as pl
from polars_cv import Pipeline, numpy_from_column

pipe = (
    Pipeline()
    .source("file_path", dtype="u8", allowed_roots=["photos"])
    .resize(height=64, width=64)
)
lf = pl.LazyFrame({"path": sorted(str(p) for p in Path("photos").glob("*.jpg"))})
for batch in lf.select(x=pl.col("path").cv.pipe(pipe).sink("tensor")).collect_batches(
    chunk_size=256
):
    x = np.stack(numpy_from_column(batch["x"]))  # (rows, 64, 64, 3) uint8
```

On 3,000 COCO images this is 1.2× the throughput of `sink("array")` and
`.to_numpy()` for `u8` output, and 1.7× for `f32`. The same expressions run
eagerly on a `DataFrame`, which suits a notebook;
for anything larger, start from a `LazyFrame` or a `scan_*`. Thread counts,
morsel sizing and memory budgets are covered in
[Streaming & Scaling](https://heshamdar.github.io/polars-cv/user-guide/concepts/streaming/).

## Pipelines are graphs

Pipelines branch and rejoin, and binary ops (`maximum`, `add`,
`channel_merge`, ...) bring branches back together. Each branch is written as
if it stood alone, and the optimiser finds the work they share: what you
would arrange by hand with OpenCV (decode once, pass the array to each step)
happens however the code is organised. The
[cutout example](https://heshamdar.github.io/polars-cv/user-guide/composition/cutout/)
finds a cup and saucer from two cues, traces their outline and rasterizes it
back into an alpha channel; three pipelines start from the same `base`, and
the graph that runs decodes once. `explain()` prints that graph.

![A photo of an espresso cup on a saucer on a wooden table, and the same photo with the table made transparent.](https://raw.githubusercontent.com/heshamdar/polars-cv/main/polars-cv/docs/assets/readme-cutout.png)

## Benchmarks

Two kinds of job on COCO val2017, against the tools people would otherwise
use: dataset jobs that join pixels to a table, and single operations. Each
library is written the way its own documentation writes it, uses every core,
and has to match PIL's output in the parity tests before anything is timed.
torchvision also runs on the Mac's GPU; polars-cv has no GPU support.

**These numbers are from `main` after 0.44.0, not from a release.** 0.44.0 runs
these jobs at about half the speed.

**Dataset jobs.** One query does the decode, the pixels and the table.

![Throughput of four workflow runs at 14 threads. polars-cv leads all four: preprocessing from files and from Parquet, curation, and crops.](https://raw.githubusercontent.com/heshamdar/polars-cv/main/benchmarks/results/workflows.svg)

| Job (14 threads, Apple M4 Max) | polars-cv | torchvision, CPU | torchvision, GPU | OpenCV, threads | OpenCV, processes | PIL, processes | Daft | HF `datasets` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **prep** from JPEG files, images/s | **8,179** | 3,683 | 2,130 | 2,860 | 1,831 | 1,920 | 1,154 | 2,752 |
| **prep** from a Parquet file, images/s | **10,559** | 3,400 | 1,951 | 2,987 | 1,796 | 1,870 | 1,213 | 2,689 |
| **curate**, images/s | **8,963** | n/a | n/a | 4,039 | 5,509 | 3,139 | 1,853 | 3,109 |
| **crops**, objects/s | **48,191** | 9,910 | 6,453 | 18,112 | 15,054 | 15,457 | 3,288 | 9,717 |

- **prep:** torchvision's ImageNet recipe (shorter side to 256, centre crop
  224, normalise) into one float32 array, for 5,000 images.
- **curate:** size, brightness, a blur score and a pHash per image, then
  de-duplication and a filter, for 5,250 images.
- **crops:** all 21,221 annotated objects, each with 10% context, at 128×128.

prep is 2.2× torchvision from JPEG files and 3.1× from Parquet. curate is
1.6× OpenCV's process pool, whose cheaper pHash finds fewer of the duplicates
(69% against 73%). crops is 2.7× OpenCV's thread pool, because one decode
serves every object in the image.

**Single operations** (from file paths, images/s):

| Workload (5,000 images) | polars-cv | polars-cv, linear resize | torchvision, CPU | torchvision, GPU | OpenCV, threads | OpenCV, processes | PIL, processes | Daft | HF `datasets` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| decode → 224² → gray | 12,529 | **14,439** | 5,477 | 2,411 | 6,454 | 6,580 | 4,587 | 2,511 | 3,965 |
| thumbnail → JPEG | 11,789 | **12,978** | 5,539 | 1,855 | 6,168 | 6,521 | 4,390 | n/a | 4,193 |
| size + pHash → duplicate groups | **13,919** |  | n/a | n/a | 6,619 | 7,001 | 4,112 | 3,062 | 4,099 |
| per-row crop + resize | 14,464 | **16,065** | 4,458 | 2,360 | 6,577 | 6,246 | 4,984 | n/a | 4,677 |

polars-cv's default resize antialiases when it shrinks, as PIL's does. OpenCV
has no antialiased bilinear; `filter="linear"` resizes as its `INTER_LINEAR`
does. OpenCV's pHash is a cheaper algorithm than the imagehash one polars-cv
matches.

**The GPU** does not help torchvision here. torchvision cannot decode JPEGs on a
Mac's GPU, which is most of the work in these jobs, and the images go to it one by
one, as their sizes differ. With the decode left out, the GPU beats torchvision on
the CPU at all but normalising. It is level with polars-cv, on the CPU, at a
rotation, ahead of it at normalising, and behind it at resizes and a blur ([table](https://github.com/heshamdar/polars-cv/tree/main/benchmarks#on-the-gpu)).
An NVIDIA GPU can decode JPEGs too, and is likely to do much better. That is not
measured here.

The polars-cv column is the faster of its in-memory and streaming engines;
the linear resize runs on streaming. The numbers are from one machine (Apple M4
Max, on AC power); [`benchmarks/`](https://github.com/heshamdar/polars-cv/tree/main/benchmarks)
has the method, every table and the commands to reproduce them.

## What's included

![Top row: one graph that decodes the image once and produces five outputs (source, grayscale, blur, canny edges, histogram equalisation). Bottom row: one pipeline whose rotation angle and blur sigma come from per-row columns.](https://raw.githubusercontent.com/heshamdar/polars-cv/main/polars-cv/docs/assets/readme-figure.png)

| Area | Examples |
|---|---|
| Resize & geometry | `resize` (incl. `filter="area"`), `resize_max`, `resize_like`, `crop`/`crops`/`crop_clip`/`crop_pad`, `pad`, `letterbox`, `rotate`, `flip`, `warp_affine` |
| Colour & intensity | `grayscale`, `to_hsv`, `to_lab`, `adjust_contrast`, `adjust_gamma`, `equalize_histogram` |
| Filters & morphology | `blur`, `sharpen`, `sobel`, `canny`, `convolve2d`, `median_filter`/`rank_filter`, `background_divide`, `erode`/`dilate` (square or disk), `distance_transform` |
| Arithmetic | `normalize`/`normalize_preset`/`normalize_percentile`, `cast`, `clamp`, element-wise math, and `add`/`blend`/`apply_mask` between pipelines |
| Analysis | `reduce` (any statistic or percentile, over the image, an axis or a mask: `"mean"`, `"p90"`, …), `block_reduce`, `region_stats` (per contour), `statistics` (several at once), `histogram`, `perceptual_hash` |
| Contours, points, boxes | `extract_contours`, `area`, `iou`, `hausdorff_distance`, `pairwise_iou` via `.contour`/`.point`/`.bbox` |
| Drawing | `rasterize` (anti-aliased), `stroke`, `offset`, `smooth`, `union`/`intersection`/`difference`, `coordinate_grid`, `apply_lut` palettes |
| Metadata & display | `.cv.image_info()`, `.cv.width()`, `.cv.height()` without decoding; `show_images()` renders an image column in a notebook |

The full list is in the
[operations guide](https://heshamdar.github.io/polars-cv/user-guide/operations/image-ops/)
and the [API reference](https://heshamdar.github.io/polars-cv/api/pipeline/);
the [drawing guide](https://heshamdar.github.io/polars-cv/user-guide/drawing/)
builds the logo above from these ops.

## Checked against OpenCV, SciPy, NumPy, PIL and imagehash

<!-- parity:start -->
<!-- Generated by scripts/parity_report.py from the test suite; do not edit. -->
1,222 reference tests hold 115 ops to an independent implementation
(NumPy, OpenCV, SciPy, imagehash, matplotlib) or to a written definition, and all of them pass.
Each test states what it compares and how close the outputs must be, and
the [parity report](https://heshamdar.github.io/polars-cv/user-guide/parity/) lists every comparison with its tolerance.

End to end, the [benchmark](https://github.com/heshamdar/polars-cv/tree/main/benchmarks)
holds every library to PIL's output before timing it. Mean / worst difference
from PIL (0–255 levels, or hash bits):

| Workload (40 COCO images) | Unit | polars-cv | polars-cv, linear resize | OpenCV | torchvision | Daft |
|---|---|---:|---:|---:|---:|---:|
| decode → bilinear 224² → gray | levels | 0.15 / 2 | 4.17 / 127 | 4.19 / 126 | 0.66 / 2 | 1.19 / 23 |
| thumbnail → JPEG, re-decoded | levels | 1.13 / 1.60 | 5.60 / 12.15 | 5.71 / 12.27 | 0.03 / 0.44 | n/a |
| 64-bit pHash | bits | 0.15 / 2 |  | 33.62 / 44 | n/a | 0.50 / 2 |
| per-row crop + bilinear resize | levels | 0.15 / 1 | 4.78 / 136 | 4.79 / 136 | 0.02 / 1 | n/a |

OpenCV's larger gap is its `INTER_LINEAR` resize, which doesn't antialias when
downscaling, not a bug; polars-cv's linear resize does the same, on purpose,
and lands as far from PIL. The figures are from the development version after
0.44.0, which decodes a JPEG to libjpeg-turbo's own pixels, as PIL, OpenCV and
torchvision do. Daft's decoder is a level or two off at chroma edges, as was
polars-cv's up to 0.44.0.
<!-- parity:end -->

## Examples

[`polars-cv/examples/`](https://github.com/heshamdar/polars-cv/tree/main/polars-cv/examples)
has fourteen runnable scripts, from
[getting started](https://github.com/heshamdar/polars-cv/blob/main/polars-cv/examples/01_getting_started.py)
through transforms, pipeline composition, geometry, reductions, perceptual
hashing, ML integration, colour, filters, metadata, morphology, affine
transforms and [augmentation](https://github.com/heshamdar/polars-cv/blob/main/polars-cv/examples/13_augmentation.py)
to [choosing a sink](https://github.com/heshamdar/polars-cv/blob/main/polars-cv/examples/14_choosing_a_sink.py).
Each one makes its own test images, so it runs from a checkout as it is:

```bash
uv run python polars-cv/examples/01_getting_started.py
```

## Contributing

Bug reports, feature requests and pull requests are welcome; open work is
tracked in [GitHub issues](https://github.com/heshamdar/polars-cv/issues).
[`CONTRIBUTING.md`](https://github.com/heshamdar/polars-cv/blob/main/CONTRIBUTING.md)
covers the development setup and workflow, and `scripts/verify.sh` runs every
check CI runs. Please report security issues privately, as described in
[`SECURITY.md`](https://github.com/heshamdar/polars-cv/blob/main/SECURITY.md).

## Citation

If you use polars-cv in research, please cite the version you used:

```bibtex
@software{dar_polars_cv,
  author = {Dar, Hesham},
  title  = {polars-cv: Image processing as Polars expressions},
  url    = {https://github.com/heshamdar/polars-cv},
  year   = {2026}
}
```

Licensed under either of [MIT](https://github.com/heshamdar/polars-cv/blob/main/LICENSE-MIT) or [Apache-2.0](https://github.com/heshamdar/polars-cv/blob/main/LICENSE-APACHE), at your option.
