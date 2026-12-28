"""Codec throughput of the installed polars-cv on real photos, beside PIL and OpenCV.

    uv run python -m bench.codecs --out results/codecs-x86-<build>-t<threads>.json

The regression suite's ``codec_`` cases decode synthetic 256x256 images. This
times the formats a release changes on COCO photos instead, one engine call
over all of them (``collect(engine="in-memory")``), with whatever pool the
process is given (``POLARS_MAX_THREADS``; pin the process to set the cores):

- decode: baseline JPEG (COCO's own files), progressive JPEG (Pillow,
  quality 90), PNG written by Pillow (level 6) and by OpenCV (level 1, its
  default), lossy WebP (Pillow, quality 80), TIFF with LZW and with Deflate
  (Pillow);
- encode: JPEG (quality 85, colour in full and at half resolution), PNG and
  TIFF, from 448x448 crops of the photos held as one ``Array`` column.

PIL and OpenCV run the same decodes and encodes, one image at a time on one
thread, for scale (OpenCV writes TIFF with LZW, the others with Deflate); they are not
the subject. Inputs are built once
(``data/codecs/``) and are the same for every build.
"""

from __future__ import annotations

import argparse
import inspect
import io
import os
import statistics
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import polars as pl

from bench import harness
from bench.data import DATA

COUNT, SIDE = 300, 448
ROOT = DATA / "codecs"
DECODES = (
    "jpeg-baseline",
    "jpeg-progressive",
    "png-pillow",
    "png-opencv",
    "webp",
    "tiff-lzw",
    "tiff-deflate",
)


def _photos() -> list[str]:
    m = pl.read_parquet(DATA / "coco-5k.parquet")
    m = m.filter(pl.min_horizontal("width", "height") >= SIDE)
    return m["path"].head(COUNT).to_list()


def _encode_pil(rgb: np.ndarray, kind: str) -> bytes:
    from PIL import Image

    im, b = Image.fromarray(rgb), io.BytesIO()
    if kind == "jpeg-progressive":
        im.save(b, "JPEG", quality=90, progressive=True)
    elif kind == "png-pillow":
        im.save(b, "PNG")
    elif kind == "webp":
        im.save(b, "WEBP", quality=80)
    elif kind == "tiff-lzw":
        im.save(b, "TIFF", compression="tiff_lzw")
    elif kind == "tiff-deflate":
        im.save(b, "TIFF", compression="tiff_adobe_deflate")
    else:
        raise ValueError(kind)
    return b.getvalue()


def inputs() -> tuple[dict[str, list[bytes]], np.ndarray]:
    """Encoded files of each kind, and ``(COUNT, SIDE, SIDE, 3)`` uint8 crops."""
    ROOT.mkdir(parents=True, exist_ok=True)
    files = ROOT / "files.parquet"
    crops = ROOT / "crops.npy"
    if not files.exists() or not crops.exists():
        import cv2
        from PIL import Image

        paths = _photos()
        out: dict[str, list[bytes]] = {k: [] for k in DECODES}
        cut = []
        for p in paths:
            raw = Path(p).read_bytes()
            rgb = np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"))
            out["jpeg-baseline"].append(raw)
            ok, png = cv2.imencode(".png", rgb[..., ::-1])
            assert ok
            out["png-opencv"].append(png.tobytes())
            for k in DECODES:
                if k not in ("jpeg-baseline", "png-opencv"):
                    out[k].append(_encode_pil(rgb, k))
            h, w = rgb.shape[:2]
            t, l = (h - SIDE) // 2, (w - SIDE) // 2
            cut.append(rgb[t : t + SIDE, l : l + SIDE])
        pl.DataFrame(out).write_parquet(files.with_suffix(".tmp"))
        files.with_suffix(".tmp").rename(files)
        np.save(crops, np.stack(cut))
    df = pl.read_parquet(files)
    return {k: df[k].to_list() for k in DECODES}, np.load(crops)


def _time(job: Callable[[], object], runs: int) -> list[float]:
    job()  # warm-up
    times = []
    for _ in range(runs):
        t = time.perf_counter()
        job()
        times.append(time.perf_counter() - t)
    return times


def polars_cv_jobs(
    files: dict[str, list[bytes]], crops: np.ndarray
) -> dict[str, Callable[[], object]]:
    from polars_cv import Pipeline, Sink

    jobs: dict[str, Callable[[], object]] = {}
    src = Pipeline().source("image_bytes", dtype="u8")
    for kind in DECODES:
        lf = pl.DataFrame({"b": files[kind]}).lazy()
        q = lf.select(o=pl.col("b").cv.pipe(src).sink("tensor"))
        jobs[f"decode {kind}"] = lambda q=q: q.collect(engine="in-memory")

    arr = pl.DataFrame({"x": crops}).lazy()
    pipe = Pipeline().source("array", dtype="u8")
    has_chroma = "chroma" in inspect.signature(Sink.jpeg).parameters
    sinks: dict[str, tuple[str, dict]] = {
        "encode jpeg q85 full chroma": ("jpeg", {"quality": 85}),
        "encode png": ("png", {}),
        "encode tiff": ("tiff", {}),
    }
    if has_chroma:
        sinks["encode jpeg q85 half chroma"] = (
            "jpeg",
            {"quality": 85, "chroma": "half"},
        )
    for name, (fmt, kw) in sinks.items():
        q = arr.select(o=pl.col("x").cv.pipe(pipe).sink(fmt, **kw))
        jobs[name] = lambda q=q: q.collect(engine="in-memory")
    return jobs


def reference_jobs(
    files: dict[str, list[bytes]], crops: np.ndarray
) -> dict[str, dict[str, Callable[[], object]]]:
    """PIL and OpenCV, one image at a time on this thread."""
    import cv2
    from PIL import Image

    cv2.setNumThreads(1)

    def pil_decode(items: list[bytes]) -> Callable[[], object]:
        return lambda: [
            np.asarray(Image.open(io.BytesIO(b)).convert("RGB")) for b in items
        ]

    def cv_decode(items: list[bytes]) -> Callable[[], object]:
        bufs = [np.frombuffer(b, np.uint8) for b in items]
        return lambda: [cv2.imdecode(b, cv2.IMREAD_COLOR_RGB) for b in bufs]

    def pil_encode(fmt: str, **kw) -> Callable[[], object]:
        ims = [Image.fromarray(c) for c in crops]

        def run() -> list[bytes]:
            out = []
            for im in ims:
                b = io.BytesIO()
                im.save(b, fmt, **kw)
                out.append(b.getvalue())
            return out

        return run

    def cv_encode(ext: str, params: list[int]) -> Callable[[], object]:
        bgr = [np.ascontiguousarray(c[..., ::-1]) for c in crops]
        return lambda: [cv2.imencode(ext, c, params)[1] for c in bgr]

    pil = {f"decode {k}": pil_decode(files[k]) for k in DECODES}
    cv = {f"decode {k}": cv_decode(files[k]) for k in DECODES}
    pil |= {
        "encode jpeg q85 full chroma": pil_encode("JPEG", quality=85, subsampling=0),
        "encode jpeg q85 half chroma": pil_encode("JPEG", quality=85, subsampling=2),
        "encode png": pil_encode("PNG"),
        "encode tiff": pil_encode("TIFF", compression="tiff_adobe_deflate"),
    }
    cv |= {
        "encode jpeg q85 full chroma": cv_encode(
            ".jpg",
            [cv2.IMWRITE_JPEG_QUALITY, 85, cv2.IMWRITE_JPEG_SAMPLING_FACTOR, 0x111111],
        ),
        "encode jpeg q85 half chroma": cv_encode(
            ".jpg", [cv2.IMWRITE_JPEG_QUALITY, 85]
        ),
        "encode png": cv_encode(".png", []),
        "encode tiff": cv_encode(".tiff", []),
    }
    return {"pil": pil, "opencv": cv}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--runs", type=int, default=5)
    p.add_argument("--references", action="store_true", help="also time PIL and OpenCV")
    p.add_argument("--only", default="", help="comma list of case-name substrings")
    args = p.parse_args()

    files, crops = inputs()
    libs = {"polars-cv": polars_cv_jobs(files, crops)}
    if args.references:
        libs |= reference_jobs(files, crops)
    only = [s for s in args.only.split(",") if s]
    data = {
        "environment": harness.environment(),
        "threads": int(os.environ.get("POLARS_MAX_THREADS", "0")),
        "affinity": sorted(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else None,
        "images": COUNT,
        "cells": [],
    }
    for lib, jobs in libs.items():
        for name, job in jobs.items():
            if only and not any(s in name for s in only):
                continue
            times = _time(job, args.runs)
            med = statistics.median(times)
            cell = {
                "library": lib,
                "case": name,
                "times_s": times,
                "median_s": med,
                "images_per_s": COUNT / med,
            }
            if name.startswith("encode"):
                cell["megapixels_per_s"] = COUNT * SIDE * SIDE / med / 1e6
            data["cells"].append(cell)
            print(f"{lib:10} {name:32} {COUNT / med:9,.0f} img/s", flush=True)
            harness.dump(args.out, data)


if __name__ == "__main__":
    main()
