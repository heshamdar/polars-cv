"""One figure beside the suite: the ``prep`` job with NVIDIA DALI, the usual GPU
image loader.

    python -m bench.dali_prep [--threads 16] [--batch 64] --out results/dali-x86.json

DALI is not in ``uv.lock``; install ``nvidia-dali-cuda130`` beside the project to
run this. The recipe is ``bench/prep.py``'s, its sizes and offsets computed in the
graph: shorter side 256 with the long side floored, centre crop 224 with the offset
rounded half to even, antialiased bilinear, ImageNet mean and std, channels first.
JPEGs are decoded by the CPU and the GPU together (``device="mixed"``). A sample is
held to the PIL reference by the suite's own comparison and tolerance.
"""

from __future__ import annotations

import argparse
import contextlib
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl

from bench import harness, parity, prep, workloads
from bench.data import DATA


def pipeline(source: str, items: list, threads: int, batch: int, resident: bool):
    from nvidia.dali import fn, math, pipeline_def, types

    def files():
        for s in range(0, len(items), batch):
            part = items[s : s + batch]
            yield [np.frombuffer(x, np.uint8) for x in part]

    @pipeline_def(batch_size=batch, num_threads=threads, device_id=0)
    def graph():
        if source == "path":
            data, _ = fn.readers.file(files=items, name="reader", pad_last_batch=False)
        else:
            data = fn.external_source(
                source=files, dtype=types.UINT8, ndim=1, cycle="raise"
            )
        hwc = fn.peek_image_shape(data, dtype=types.INT64)
        h, w = hwc[0], hwc[1]
        short = math.min(h, w)
        th, tw = h * prep.RESIZE // short, w * prep.RESIZE // short
        x = fn.decoders.image(data, device="mixed", output_type=types.RGB)
        x = fn.resize(
            x,
            size=fn.stack(
                fn.cast(th, dtype=types.FLOAT), fn.cast(tw, dtype=types.FLOAT)
            ),
            interp_type=types.INTERP_LINEAR,
            antialias=True,
            dtype=types.FLOAT,
        )

        def offset(n):  # (n - 224) / 2, a half to even
            d = n - prep.CROP
            return d // 2 + (d % 2) * ((d // 2) % 2)

        x = fn.slice(
            x,
            fn.stack(offset(th), offset(tw)),
            types.Constant([prep.CROP, prep.CROP], dtype=types.INT64, device="cpu"),
            axes=[0, 1],
        )
        x = fn.crop_mirror_normalize(
            x,
            dtype=types.FLOAT,
            output_layout="CHW",
            mean=[255 * m for m in prep.MEAN],
            std=[255 * s for s in prep.STD],
        )
        return x if resident else x.cpu()

    p = graph()
    p.build()
    return p


def job(p, source: str, n: int, batch: int, resident: bool):
    """The whole set through a built pipeline, to one array."""
    import torch

    # DALI's own batches are put into the array by other threads, as it goes on.
    whole = None if resident else np.empty((n, 3, prep.CROP, prep.CROP), np.float32)
    done: list = []

    def land(part, start: int, k: int) -> None:
        whole[start : start + k] = np.asarray(part)[:k]

    with ThreadPoolExecutor(3) as pool:
        for start in range(0, n, batch):
            (out,) = p.run()
            k = min(batch, n - start)
            part = out.as_tensor()
            if resident:
                done.append(torch.from_dlpack(part)[:k].clone())
                continue
            if len(done) >= 3:
                done[-3].result()
            done.append(pool.submit(land, part, start, k))
        if not resident:
            for f in done:
                f.result()
    with contextlib.suppress(StopIteration):  # the epoch's end, not another batch
        if source != "path":
            p.run()
    p.reset()
    if not resident:
        return whole
    x = torch.cat(done)
    torch.cuda.synchronize()
    return x


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--threads", type=int, default=workloads.cpu_count())
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--runs", type=int, default=5)
    p.add_argument("--source", default="bytes,path")
    p.add_argument("--resident", default="0,1")
    args = p.parse_args()
    from nvidia import dali

    m = pl.read_parquet(DATA / "coco-5k.parquet")
    sample = pl.concat(
        [m.filter(pl.col("channels") == 1), m.filter(pl.col("channels") == 3).head(30)]
    )
    want = workloads.prepare("pil", "prep", "path", sample, 1)()
    data = {
        "environment": harness.environment() | {"dali": dali.__version__},
        "threads": args.threads,
        "batch": args.batch,
        "cells": [],
    }
    for source in args.source.split(","):
        small = workloads.load_items(sample, source)
        got = job(pipeline(source, small, 2, 8, False), source, len(small), 8, False)
        diff = parity.compare("prep", want, got)
        print(source, "from PIL:", {k: round(float(v), 3) for k, v in diff.items()})
        items = workloads.load_items(m, source)
        for resident in (bool(int(r)) for r in args.resident.split(",")):
            pipe = pipeline(source, items, args.threads, args.batch, resident)
            times = []
            for _ in range(args.runs + 1):
                t = time.perf_counter()
                out = job(pipe, source, len(items), args.batch, resident)
                times.append(time.perf_counter() - t)
                assert tuple(out.shape) == (len(items), 3, prep.CROP, prep.CROP)
                del out
            med = statistics.median(times[1:])
            data["cells"].append(
                {
                    "library": "dali" + ("-resident" if resident else ""),
                    "workload": "prep",
                    "source": source,
                    "times_s": times[1:],
                    "images_per_s": len(items) / med,
                    "from_pil": diff,
                    "failures": parity.check(
                        diff, parity.TOLERANCES[("torchvision-cuda", "prep")]
                    ),
                }
            )
            print(
                source,
                "resident" if resident else "to host",
                f"{len(items) / med:,.0f} img/s",
                flush=True,
            )
            harness.dump(args.out, data)
            del pipe


if __name__ == "__main__":
    main()
