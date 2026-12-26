"""torchvision on Apple's GPU (PyTorch's Metal backend, ``mps``).

What a GPU can take over here is the pixel work after the decode. torchvision
decodes JPEGs on the GPU only with CUDA, so on a Mac the CPU decodes, in a
thread pool with a thread per core, and each image is copied to the GPU as it is
ready. The rest is the ``torchvision`` rows' work: the same v2 functions, with
the arrangement that was fastest here. Images are resized one at a time, in
float32, since their sizes differ and the Metal kernels are twice as fast on it
as on uint8; what follows, and the copy back, takes a batch at a time.

Every job ends with its result in main memory, as every other library's does.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl

from bench import crops, prep

if TYPE_CHECKING:
    import torch

BATCH = 64
#: Batches decoded ahead of the GPU: enough to keep it fed, and no more images
#: in memory than that if it is the slower one.
AHEAD = 4


def _read(item: Any) -> torch.Tensor:
    import torch
    import torchvision.io as tio

    data = (
        torch.frombuffer(bytearray(item), dtype=torch.uint8)
        if isinstance(item, bytes)
        else tio.read_file(item)
    )
    return tio.decode_image(data, mode=tio.ImageReadMode.RGB)


def _batches(pool: ThreadPoolExecutor, items: list) -> Iterator[list[torch.Tensor]]:
    """The decoded images on the GPU, in float32, ``BATCH`` at a time."""
    starts = iter(range(0, len(items), BATCH))
    waiting: deque = deque()
    while True:
        while len(waiting) < AHEAD and (s := next(starts, None)) is not None:
            waiting.append([pool.submit(_read, x) for x in items[s : s + BATCH]])
        if not waiting:
            return
        yield [f.result().to("mps").float() for f in waiting.popleft()]


def _run(batch: Callable[[list, int], Any], items: list, threads: int) -> list:
    """``batch(images, number of the first)`` of every batch."""
    with ThreadPoolExecutor(threads) as pool:
        return [batch(b, i * BATCH) for i, b in enumerate(_batches(pool, items))]


def _u8(x: torch.Tensor) -> torch.Tensor:
    import torch

    return x.round_().clamp_(0, 255).to(torch.uint8)


def _to_cpu(images: list[torch.Tensor]) -> list[torch.Tensor]:
    """Images of any sizes, in one copy."""
    import torch

    flat = torch.cat([x.flatten() for x in images]).cpu()
    parts = flat.split([x.numel() for x in images])
    return [p.view(x.shape) for p, x in zip(parts, images, strict=True)]


def prep_job(source: str, items: list | Path, threads: int) -> prep.Job:
    import torch
    from torchvision.transforms.v2 import functional as F

    def batch(images: list[torch.Tensor], _: int) -> torch.Tensor:
        x = [
            F.center_crop(F.resize(x, prep.RESIZE, antialias=True), prep.CROP)
            for x in images
        ]
        return F.normalize(torch.stack(x) / 255, prep.MEAN, prep.STD).cpu()

    def job() -> np.ndarray:
        data = prep.read_parquet_images(items) if source == "parquet" else items
        return torch.cat(_run(batch, data, threads)).numpy()

    return job


def crops_job(source: str, m: pl.DataFrame, threads: int) -> crops.Job:
    import torch
    from torchvision.transforms.v2 import functional as F

    images = crops.by_image(m)
    boxes = [list(zip(*b, strict=True)) for b in images.select(crops.BOX).rows()]
    rows = [r for rs in images["row"] for r in rs]
    paths = images["path"].to_list()
    items = [Path(p).read_bytes() for p in paths] if source == "bytes" else paths
    labels = m["category_id"].to_numpy()
    size = [crops.SIZE, crops.SIZE]

    def cut(batch: list[torch.Tensor], start: int) -> np.ndarray:
        out = [
            F.resized_crop(x, y0, x0, y1 - y0, x1 - x0, size, antialias=True)
            for x, own in zip(batch, boxes[start:], strict=False)
            for x0, y0, x1, y1 in own
        ]
        return _u8(torch.stack(out)).permute(0, 2, 3, 1).cpu().numpy()

    def job() -> tuple[np.ndarray, np.ndarray]:
        flat = [c for part in _run(cut, items, threads) for c in part]
        return crops._gather(rows, flat, m.height), labels.copy()

    return job


def job(workload: str, items: list, params: list, threads: int) -> Callable[[], Any]:
    """w1, w2 and w4."""
    import torch
    import torchvision.io as tio
    from torchvision.transforms.v2 import functional as F

    from bench.workloads import QUALITY, SIZE, thumb_size

    if workload == "w1":

        def small(images: list[torch.Tensor], _: int) -> torch.Tensor:
            x = [F.resize(x, [SIZE, SIZE], antialias=True) for x in images]
            return F.rgb_to_grayscale(_u8(torch.stack(x))).cpu()

        return lambda: torch.cat(_run(small, items, threads)).numpy()

    if workload == "w2":

        def thumb(x: torch.Tensor) -> torch.Tensor:
            h, w = x.shape[-2:]
            tw, th = thumb_size(w, h)
            if (tw, th) != (w, h):
                x = F.resize(x, [th, tw], antialias=True)
            return _u8(x)

        def encode(x: torch.Tensor) -> bytes:
            return tio.encode_jpeg(x, quality=QUALITY).numpy().tobytes()

        def w2() -> list[bytes]:
            # The CPU encodes too.
            with ThreadPoolExecutor(threads) as pool:

                def batch(images: list[torch.Tensor], _: int) -> list:
                    small = _to_cpu([thumb(x) for x in images])
                    return [pool.submit(encode, x) for x in small]

                done = _run(batch, items, threads)
                return [f.result() for futures in done for f in futures]

        return w2

    if workload == "w4":

        def cut(images: list[torch.Tensor], start: int) -> list[np.ndarray]:
            out = [
                F.resized_crop(x, top, left, ch, cw, [th, tw], antialias=True)
                for x, (top, left, ch, cw, th, tw) in zip(
                    images, params[start:], strict=False
                )
            ]
            return [x.numpy() for x in _to_cpu([_u8(x).permute(1, 2, 0) for x in out])]

        return lambda: [x for part in _run(cut, items, threads) for x in part]

    raise ValueError(workload)
