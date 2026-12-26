"""Pixels that are decoded already: polars-cv against torchvision on the CPU and on
the GPU, Apple's or NVIDIA's.

    uv run python -m bench.decoded [--out results/decoded.json]

A Mac's GPU does not decode JPEGs for torchvision, so the jobs in
``bench.workloads`` are bound by the CPU's decode whatever does the rest. This
leaves the decode out: 1,000 COCO photos cut to 448x448, as one uint8 array in
main memory, to one array there again. ``gpu-resident`` leaves the copies out as
well: the photos are on the GPU, and the results stay there, as for a model on
the same GPU.

Every operation is the same one in each: ``check`` holds the outputs to at most
a level's difference, but for the outermost pixels, where a blur mirrors the
image in one and repeats its edge in the other.
"""

from __future__ import annotations

import argparse
import statistics
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from bench import cuda, harness, mps
from bench.data import DATA
from bench.prep import MEAN, STD, one_array
from bench.workloads import cpu_count

COUNT, SIDE, SMALL, RUNS = 1000, 448, 224, 5
#: Outermost pixels that ``check`` leaves out.
EDGE = 8
#: Images that go to the GPU, or to torch's own threads, together.
BATCH = 64
GPU = "cuda" if cuda.HAS_CUDA else "mps"


def photos(threads: int) -> Any:
    """``(COUNT, 3, SIDE, SIDE)`` uint8, the centres of the first photos that are
    large enough."""
    import torch
    import torchvision.io as tio
    from torchvision.transforms.v2 import functional as F

    m = pl.read_parquet(DATA / "coco-5k.parquet")
    paths = m.filter(pl.min_horizontal("width", "height") >= SIDE)["path"].head(COUNT)

    def one(path: str) -> torch.Tensor:
        x = tio.decode_image(tio.read_file(path), mode=tio.ImageReadMode.RGB)
        return F.center_crop(x, [SIDE, SIDE])

    with ThreadPoolExecutor(threads) as pool:
        return torch.stack(list(pool.map(one, paths)))


def operations() -> dict[str, tuple[Callable, Callable]]:
    """Name to the operation as polars-cv and as torchvision has it."""
    import torch
    from torchvision.transforms.v2 import InterpolationMode
    from torchvision.transforms.v2 import functional as F

    small = [SMALL, SMALL]
    # polars-cv turns about the corner between the middle pixels, as OpenCV does
    # with a centre of half the size: half a pixel from torchvision's default.
    middle = [(SIDE + 1) / 2] * 2

    def pcv_normalise(p: Any) -> Any:
        p = p.cast("f32").scale(1 / 255)
        return p.normalize_preset(mean=list(MEAN), std=list(STD)).transpose([2, 0, 1])

    def normalise(x: torch.Tensor) -> torch.Tensor:
        return F.normalize(F.to_dtype(x, torch.float32, scale=True), MEAN, STD)

    def blur(x: torch.Tensor) -> torch.Tensor:
        return F.gaussian_blur(x, [13, 13], [2.0, 2.0])

    def resize(x: torch.Tensor) -> torch.Tensor:
        return F.resize(x, small, antialias=True)

    def pcv_resize(p: Any, kernel: str = "bilinear") -> Any:
        return p.resize(height=SMALL, width=SMALL, filter=kernel)

    return {
        "normalise": (pcv_normalise, normalise),
        "resize": (pcv_resize, resize),
        "resize, not antialiased": (
            lambda p: pcv_resize(p, "linear"),
            lambda x: F.resize(x, small, antialias=False),
        ),
        "rotate by 30 degrees": (
            lambda p: p.rotate(angle=30.0),
            lambda x: F.rotate(
                x, -30, interpolation=InterpolationMode.BILINEAR, center=middle
            ),
        ),
        "blur": (lambda p: p.blur(2.0), blur),
        "blur, resize, normalise": (
            lambda p: pcv_normalise(pcv_resize(p.blur(2.0))),
            lambda x: normalise(resize(blur(x))),
        ),
    }


def implementations(x: Any, pcv: Callable, tv: Callable, threads: int) -> dict:
    """Library to its job on ``x``, each to one array."""
    import polars_cv
    import torch

    df = pl.DataFrame({"x": x.permute(0, 2, 3, 1).contiguous().numpy()})
    pipe = pcv(polars_cv.Pipeline().source("array", dtype="u8"))
    query = df.lazy().select(o=pl.col("x").cv.pipe(pipe).sink("tensor"))
    on_gpu = x.to(GPU)

    # 0.44.0 and earlier have no StreamingEngine.
    streaming = getattr(polars_cv, "StreamingEngine", lambda: "streaming")()

    def polars() -> np.ndarray:
        out = query.collect(engine=streaming)["o"]
        return one_array(out)

    def cpu_threads() -> np.ndarray:
        torch.set_num_threads(1)
        with ThreadPoolExecutor(threads) as pool:
            return torch.cat(list(pool.map(tv, x.split(1)))).numpy()

    def cpu_batches() -> np.ndarray:
        torch.set_num_threads(threads)
        return torch.cat([tv(b) for b in x.split(BATCH)]).numpy()

    where = cuda.gpu() if GPU == "cuda" else mps.MPS

    def gpu() -> np.ndarray:
        if GPU == "mps":  # its memory is the CPU's: one copy of all is best
            return torch.cat([tv(b.to(GPU)) for b in x.split(BATCH)]).cpu().numpy()
        where.expect(len(x))
        parts = [where.out(tv(b.to(GPU))) for b in x.split(BATCH)]
        where.land()
        return where.done(where.cat(parts))

    def gpu_resident() -> None:
        for b in on_gpu.split(BATCH):
            tv(b)
        where.synchronize()

    return {
        "polars-cv": polars,
        "torchvision-threads": cpu_threads,
        "torchvision-batches": cpu_batches,
        f"torchvision-{GPU}": gpu,
        f"torchvision-{GPU}-resident": gpu_resident,
    }


def check(a: np.ndarray, b: np.ndarray) -> dict:
    """How far two outputs are apart, in levels of a uint8 image."""
    if a.shape != b.shape:
        b = b.transpose(0, 2, 3, 1)
    rows = 1 if a.shape[-1] == 3 else 2
    inside = (slice(None),) * rows + (slice(EDGE, -EDGE),) * 2
    a, b = a[inside], b[inside]
    level = 1 if a.dtype == np.uint8 else 1 / 255 / min(STD)
    apart = np.abs(a.astype(np.float32) - b.astype(np.float32)) / level
    out = {"mean": float(apart.mean()), "max": float(apart.max())}
    if out["max"] > 1.01:
        raise SystemExit(f"not the same operation: {out}")
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, default=harness.ROOT / "results/decoded.json")
    args = p.parse_args()
    threads = cpu_count()
    x = photos(threads)
    data = {"environment": harness.environment(), "images": len(x), "cells": []}
    for name, (pcv, tv) in operations().items():
        jobs = implementations(x, pcv, tv, threads)
        if "blur" in name:
            # torch's own threads take minutes here: a 13x13 convolution.
            del jobs["torchvision-batches"]
        want = jobs["torchvision-threads"]()[:100]
        for library, job in jobs.items():
            first = job()
            apart = None if first is None else check(first[:100], want)
            del first
            times = []
            for _ in range(RUNS):
                start = time.perf_counter()
                job()
                times.append(time.perf_counter() - start)
            rate = len(x) / statistics.median(times)
            cell = {"operation": name, "library": library, "images_per_s": rate}
            data["cells"].append(cell | {"times_s": times, "from_torchvision": apart})
            print(f"{name:26} {library:26} {rate:9,.0f} {apart or ''}", flush=True)
            harness.dump(args.out, data)


if __name__ == "__main__":
    main()
