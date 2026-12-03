<p align="center">
  <img alt="polars-cv" src="https://raw.githubusercontent.com/heshamdar/polars-cv/main/polars-cv/docs/assets/logo/polars-cv-halftone.png" width="600">
</p>

<p align="center">
  <strong>Image processing as Polars expressions: decode, transform and analyse
  images in a DataFrame column, in Rust, on every core, without a Python loop.</strong>
</p>

<p align="center">
  <a href="https://pypi.org/project/polars-cv/"><img alt="PyPI" src="https://img.shields.io/pypi/v/polars-cv"></a>
  <a href="https://pypistats.org/packages/polars-cv"><img alt="Downloads" src="https://img.shields.io/pypi/dm/polars-cv"></a>
  <a href="https://github.com/heshamdar/polars-cv/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/heshamdar/polars-cv/actions/workflows/ci.yml/badge.svg?branch=main"></a>
  <a href="https://heshamdar.github.io/polars-cv/"><img alt="Docs" src="https://img.shields.io/badge/docs-heshamdar.github.io%2Fpolars--cv-blue"></a>
  <a href="https://pypi.org/project/polars-cv/"><img alt="License" src="https://img.shields.io/pypi/l/polars-cv"></a>
  <a href="https://pypi.org/project/polars-cv/"><img alt="Python" src="https://img.shields.io/pypi/pyversions/polars-cv"></a>
</p>

![Top row: one graph that decodes the image once and produces five outputs (source, grayscale, blur, canny edges, histogram equalisation). Bottom row: one pipeline whose rotation angle and blur sigma come from per-row columns.](https://raw.githubusercontent.com/heshamdar/polars-cv/main/polars-cv/docs/assets/readme-figure.png)

<sub>Every panel is computed by polars-cv from a CC0 photo
([`scripts/make_readme_figure.py`](https://github.com/heshamdar/polars-cv/blob/main/polars-cv/scripts/make_readme_figure.py)).
`equalize_histogram()` is a contrast stretch: it remaps intensities so they
spread evenly over 0–255.</sub>

## Install

```bash
pip install polars-cv      # or: uv add polars-cv
```

Wheels for Linux (x86_64, aarch64), macOS (Apple silicon) and Windows
(arm64), CPython 3.11+, Polars 2.0+. Other platforms build from source with
Rust 1.96+.

## Quickstart

A `Pipeline` describes the work, `.cv.pipe()` applies it to a column, and
`.sink()` picks the output format.

```python
from pathlib import Path

import polars as pl
from polars_cv import Pipeline

df = pl.DataFrame({"path": sorted(str(p) for p in Path("photos").glob("*.jpg"))})

pipe = (
    Pipeline()
    .source("file_path", allowed_roots=["photos"])
    .resize(height=224, width=224)
    .grayscale()
)
out = df.with_columns(gray=pl.col("path").cv.pipe(pipe).sink("tensor"))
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
table, and a Python loop over PIL or OpenCV in a process pool for the pixels,
with a list of arrays kept in step with the rows by hand.

polars-cv makes the pixel work part of the query.

- **Declared, then planned.** A pipeline is a value, not a loop. Before an
  image is read, the planner checks every step's dtype and shape, computes
  work that several outputs share once (one decode for many outputs), and
  fuses chains of steps.
- **Run by Polars, in Rust, on every core.** Pipelines are expressions, so
  they run in the in-memory or streaming engine next to the joins, filters
  and `group_by`s on the rest of the data. There are no worker processes, no
  pickling and no Python per image, and results land in Arrow columns.
- **Parameters per row.** Any parameter that doesn't change the output's type
  can be an expression: crop boxes from annotations, sizes from the image
  header, thresholds from a lookup table.
- **Well beyond resize and crop.** Filters, morphology, colour spaces,
  histograms, perceptual hashes, contours and their measures, rasterising,
  masked and region statistics, each held to OpenCV, SciPy, NumPy or a
  written definition by [reference tests](#checked-against-opencv-scipy-numpy-pil-and-imagehash).

### Where it fits

| If you use | It is built for | What polars-cv changes |
|---|---|---|
| PIL or OpenCV in a loop or a process pool | Any operation on one image, with libjpeg-turbo's speed | The pool, the pickling and the bookkeeping between arrays and rows go: the pipeline is an expression over a column. |
| torchvision `Dataset` + `DataLoader` | Feeding a training loop, sample by sample | Dataset-level jobs (curation, feature tables, crops from annotations, precomputed tensors) are one query, not a loop over a `Dataset`. |
| Daft or Ray Data | Multimodal data across a cluster | Daft has a few native image functions (decode, encode, colour mode, fixed-size resize, crop, hash); any other step, in Daft or Ray, is a Python function in a worker. polars-cv's ops are all native and take per-row parameters, on one machine. |
| Hugging Face `datasets` | Publishing and loading datasets | `map` runs Python per image in worker processes; polars-cv reads the same Parquet and does the pixel work in Rust. |

What it is not: it runs on the **CPU only** (for GPU decoding and
augmentation inside a training loop, use NVIDIA DALI or torchvision on the
GPU), on **one machine**, and its **JPEG encoder** is slower than
libjpeg-turbo's, so writing JPEGs is where OpenCV still leads.

## Benchmarks

Three jobs people pick an image tool for, on COCO val2017, against the tools
they would otherwise use. Each library is written the way its own documentation
writes it, uses every core, and has to match PIL's output in the parity tests
before anything is timed.

![Throughput of four workflow runs at 14 threads. polars-cv leads crops and preprocessing from Parquet, is close behind torchvision on preprocessing from files, and trails OpenCV's process pool on curation.](https://raw.githubusercontent.com/heshamdar/polars-cv/main/benchmarks/results/workflows.svg)

| Job (14 threads, Apple M4 Max) | polars-cv | torchvision | OpenCV, threads | OpenCV, processes | PIL, processes | Daft | HF `datasets` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **prep** from JPEG files, images/s | 3,404 | **3,548** | 2,654 | 1,846 | 2,000 | 531 | memory cap |
| **prep** from a Parquet file, images/s | **4,638** | 3,150 | 2,890 | 1,387 | 1,657 | 492 | memory cap |
| **curate**, images/s | 4,421 | n/a | 4,152 | **4,815** | 2,679 | 1,711 | 3,013 |
| **crops**, objects/s | **22,455** | 9,593 | 17,863 | 14,040 | 14,092 | 3,190 | memory cap |

<sub>polars-cv: the faster of its in-memory and streaming engines. Median of
three runs after a warm-up; n/a means the library has no such operation (no
pHash in torchvision).</sub>

- **prep** is torchvision's ImageNet recipe stated exactly (decode as RGB,
  shorter side to 256, centre crop 224, normalise) into one `(N, 3, 224, 224)`
  float32 array, for 5,000 images.
- **curate** computes size, file size, brightness, a blur score and a pHash
  per image, drops near-duplicates and low-quality images, and writes a
  Parquet manifest: 5,250 images, 250 of them injected near-duplicates.
- **crops** cuts every annotated COCO object (21,221 boxes on 4,847 images)
  with 10% context, resizes it to 128×128 and keeps its label.

Where polars-cv leads, it is the query doing the work:

- **crops (1.26× OpenCV's thread pool, 2.3× torchvision).** A `group_by`
  turns the annotation rows into one list of boxes per image, and `crops()`
  cuts every box from a single decode, in the same query.
- **prep from Parquet (1.47× torchvision).** Reading the file and
  preprocessing are one query: no worker processes to start or feed.

Where it doesn't:

- **prep from JPEG files:** torchvision's `DataLoader` is 4% faster.
- **curate:** OpenCV's process pool is 9% faster. Its pHash is a cheaper
  variant, and it finds fewer of the injected duplicates (69% against 73%).
- **Daft** is the slowest throughout. Decode, crop, a fixed-size resize and
  pHash are native; the steps it has no function for (prep's aspect-keeping
  resize and normalisation, curate's brightness and blur score) are Python
  functions, and in crops, native end to end, it decodes the image once per
  object.
- **HF `datasets`** passed the 24 GiB memory cap on prep and crops (macOS
  counts each worker's shared pages, so this overstates it).

The numbers come from one machine and from a build of the development branch
(polars-cv 0.42.0 plus unreleased changes); macOS reports no shared-memory
accounting, so memory is not compared here.
[`benchmarks/`](https://github.com/heshamdar/polars-cv/tree/main/benchmarks)
has the method, every table, the parity tolerances and the commands to
reproduce them. (`polars-cv/benchmarks/` is a separate suite that measures
the checkout for regressions.)

## One decode, several outputs, per-row parameters

A folder of photos to centre-cropped 224×224 training tensors plus JPEG
thumbnails. Each file is decoded once and feeds both outputs, and the crop box
is computed per row from each image's header.

```python
from pathlib import Path

import polars as pl
from polars_cv import Pipeline, Sink

df = pl.DataFrame({"path": sorted(str(p) for p in Path("photos").glob("*.jpg"))})
df = df.with_columns(pl.col("path").cv.image_info(allowed_roots=["photos"]).struct.unnest())  # header only

side = pl.min_horizontal("width", "height")  # a per-row value
img = pl.col("path").cv.pipe(
    Pipeline().source("file_path", dtype="u8", allowed_roots=["photos"])
)
x = img.pipe(
    Pipeline()
    .crop(top=(pl.col("height") - side) // 2, left=(pl.col("width") - side) // 2,
          height=side, width=side)
    .resize(height=224, width=224, filter="bilinear")
).alias("x")
thumb = img.pipe(Pipeline().resize_max(128)).alias("thumb")

out = df.with_columns(
    o=x.merge_pipe(thumb).sink({
        "x": Sink.array(shape=[224, 224, 3]),
        "thumb": Sink.jpeg(quality=85),
    })
).unnest("o")
batch = out["x"].to_numpy()  # (n_images, 224, 224, 3) uint8
```

Any parameter that does not change the output's rank, dtype or domain accepts
a Polars expression. See
[Multi-output pipelines](https://heshamdar.github.io/polars-cv/user-guide/composition/multi-output/).

## Branch, rejoin, optimise: cutting out the foreground

Pipelines compose into a graph. This one cuts a cup and saucer out of a photo
with a transparent background: two cues find the china (bright pixels, and the
saturated red that the brown table lacks), their union is traced to an outline,
and the outline is rasterized back into an alpha channel for the photo.

![A photo of an espresso cup on a saucer on a wooden table, and the same photo with the table made transparent.](https://raw.githubusercontent.com/heshamdar/polars-cv/main/polars-cv/docs/assets/readme-cutout.png)

```python
from pathlib import Path

import polars as pl
from polars_cv import Pipeline

base = Pipeline().source("file_path", allowed_roots=["photos"]).resize_max(512)
img = pl.col("path").cv

# Two cues, each written as if it stood alone. The threshold is a column.
bright = img.pipe(base.grayscale().threshold(190))
saturated = img.pipe(
    base.to_hsv().channel_select(1).threshold(pl.col("min_saturation"))
)

# Rejoin: either cue, cleaned up and traced; keep the largest outline's hull.
outline = bright.maximum(saturated).pipe(
    Pipeline().morphology_open(ksize=5).extract_contours().largest().convex_hull()
)

# The outline as an anti-aliased alpha channel joined to the photo's colours.
photo = img.pipe(base)
alpha = outline.rasterize(shape=photo, supersample=4)
cutout = photo.channel_merge(alpha).alias("cutout")

expr = cutout.merge_pipe(outline.area().alias("area"))
paths = sorted(str(p) for p in Path("photos").glob("*.jpg"))
out = (
    pl.LazyFrame({"path": paths, "min_saturation": 210})
    .with_columns(o=expr.sink({"cutout": "png", "area": None}))
    .unnest("o")
    .collect()
)
```

`expr.explain({"cutout": "png", "area": None})` prints the graph that
runs, with each op's planned dtype and shape; `expr.show_graph(...)` draws it
(that needs `polars-cv[viz]` and Graphviz's `dot`):

![The optimised graph: one source node reads and resizes the image; one branch converts it to HSV and thresholds the saturation; a second node thresholds the brightness, takes the maximum with the saturation branch, cleans it up and traces the outline's hull; the hull feeds an area node and a rasterize node, whose alpha the photo's channels are merged with into the cutout.](https://raw.githubusercontent.com/heshamdar/polars-cv/main/polars-cv/docs/assets/readme-cutout-graph.svg)

Written out, this is eight nodes with three decodes; it runs as six with one.
The optimiser computes each distinct value once: the three pipelines built from `base` share one read
and resize (node `n0`), and each linear run of steps that nothing else
reads becomes a single node, so the brightness threshold runs straight through
`maximum` to the hull in one (`|` marks the ops that run fused).
`explain(..., optimized=False)` shows the graph as written; the outputs are
byte for byte the same. The whole graph is
one Polars expression: it runs in the lazy and streaming engines, per row,
with `min_saturation` read from each row's column, and returns the PNG and the
outline's area together.

## Checked against OpenCV, SciPy, NumPy, PIL and imagehash

<!-- parity:start -->
<!-- Generated by scripts/parity_report.py from the test suite; do not edit. -->
1,211 reference tests hold 119 ops to an independent implementation
(NumPy, OpenCV, SciPy, imagehash, matplotlib) or to a written definition, and all of them pass.
Each test states what it compares and how close the outputs must be, and
the [parity report](https://heshamdar.github.io/polars-cv/user-guide/parity/) lists every comparison with its tolerance.

| Checked against | Tests passing | Ops |
|---|---:|---|
| NumPy | 688 | 66 |
| Definition | 202 | 51 |
| OpenCV | 160 | 38 |
| Hand-computed | 48 | 21 |
| SciPy | 47 | 3 |
| imagehash | 23 | 1 |
| Python | 22 | 2 |
| matplotlib | 20 | 1 |
| Cross-check | 1 | 3 |

End to end, the [benchmark](https://github.com/heshamdar/polars-cv/tree/main/benchmarks)
holds every library to PIL's output before timing it. Mean / worst difference
from PIL (0–255 levels, or hash bits):

| Workload (40 COCO images) | Unit | polars-cv | OpenCV | torchvision | Daft |
|---|---|---:|---:|---:|---:|
| decode → bilinear 224² → gray | levels | 0.15 / 2 | 4.19 / 126 | 0.66 / 2 | 1.19 / 23 |
| thumbnail → JPEG, re-decoded | levels | 2.00 / 4.32 | 5.71 / 12.27 | 0.03 / 0.44 | n/a |
| 64-bit pHash | bits | 0.15 / 2 | 33.62 / 44 | n/a | 0.50 / 2 |
| per-row crop + bilinear resize | levels | 0.15 / 2 | 4.79 / 136 | 0.02 / 1 | n/a |

OpenCV's larger gap is its `INTER_LINEAR` resize, which doesn't antialias when
downscaling, not a bug. polars-cv and Daft decode JPEGs with pure-Rust
decoders, so they differ from libjpeg-turbo by a level or two at chroma edges.
<!-- parity:end -->

## What's included

| Area | Examples |
|---|---|
| Resize & geometry | `resize` (incl. `filter="area"`), `resize_max`, `resize_like`, `crop`/`crop_clip`/`crop_pad`, `pad`, `letterbox`, `rotate`, `flip`, `warp_affine` |
| Colour & intensity | `grayscale`, `to_hsv`, `to_lab`, `adjust_contrast`, `adjust_gamma`, `equalize_histogram` |
| Filters & morphology | `blur`, `sharpen`, `sobel`, `canny`, `convolve2d`, `median_filter`/`rank_filter`, `background_divide`, `erode`/`dilate` (square or disk), `distance_transform` |
| Arithmetic | `normalize`/`normalize_preset`/`normalize_percentile`, `cast`, `clamp`, element-wise math, and `add`/`blend`/`apply_mask` between pipelines |
| Analysis | `histogram`, `perceptual_hash`, `reduce`/`reduce_mean`/`max`/`percentile`/…, `reduce_masked`, `block_reduce`, `statistics(mask=)`, `region_stats` |
| Contours, points, boxes | `extract_contours`, `area`, `iou`, `hausdorff_distance`, `pairwise_iou` via `.contour`/`.point`/`.bbox` |
| Drawing | `rasterize` (anti-aliased), `stroke`, `offset`, `smooth`, `union`/`intersection`/`difference`, `coordinate_grid`, `apply_lut` palettes |
| Header metadata | `.cv.image_info()`, `.cv.width()`, `.cv.height()` without decoding |

The full list is in the
[operations guide](https://heshamdar.github.io/polars-cv/user-guide/operations/image-ops/)
and the [API reference](https://heshamdar.github.io/polars-cv/api/pipeline/);
the [drawing guide](https://heshamdar.github.io/polars-cv/user-guide/drawing/)
builds the logo above from these ops.

## Larger-than-memory data

Eager calls already use every core. For data that does not fit in memory, use
a `LazyFrame`: `.collect()` streams by default, and `.collect_batches()` hands
you one batch at a time.

```python
from pathlib import Path

import polars as pl
from polars_cv import Pipeline

pipe = (
    Pipeline()
    .source("file_path", dtype="u8", allowed_roots=["photos"])
    .resize(height=64, width=64)
)
lf = pl.LazyFrame({"path": sorted(str(p) for p in Path("photos").glob("*.jpg"))})
for batch in (
    lf.select(x=pl.col("path").cv.pipe(pipe).sink("array", shape=[64, 64, 3]))
    .collect_batches(chunk_size=2)
):
    x = batch["x"].to_numpy()  # (rows, 64, 64, 3) uint8
```

Thread counts, morsel sizing and memory budgets are covered in
[Streaming & Scaling](https://heshamdar.github.io/polars-cv/user-guide/concepts/streaming/).

## Project status

> **ℹ️ Note:** This is a largely AI-developed project and still in its early
> stages. Use at your own discretion. What keeps it honest is the
> [parity report](https://heshamdar.github.io/polars-cv/user-guide/parity/):
> every op is checked in CI against an independent implementation.

polars-cv is 0.x, and there is no stable API until 1.0: a minor release may
break any of it. Breaking changes are
listed in the [changelog](https://github.com/heshamdar/polars-cv/blob/main/CHANGELOG.md),
each with a [migration guide](https://heshamdar.github.io/polars-cv/user-guide/migration/).
Pin a minor version (`polars-cv~=0.42.0`) if you depend on it.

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
