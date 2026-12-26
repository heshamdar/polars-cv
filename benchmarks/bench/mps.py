"""torchvision on a GPU: the jobs, and Apple's GPU (PyTorch's Metal backend, ``mps``).

What a GPU can take over here is the pixel work after the decode. torchvision
decodes JPEGs on the GPU only with CUDA, so on a Mac the CPU decodes, in a
thread pool with a thread per core, and each image is copied to the GPU as it is
ready. The rest is the ``torchvision`` rows' work: the same v2 functions, with
the arrangement that was fastest here. Images are resized one at a time, in
float32, since their sizes differ and the Metal kernels are twice as fast on it
as on uint8; what follows, and the copy back, takes a batch at a time.

Every job ends with its result in main memory, as every other library's does.

The jobs take the GPU they run on as a ``Gpu``: ``MPS`` here, and NVIDIA's in
``bench/cuda.py``, whose images arrive another way.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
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


def read_ahead(
    pool: ThreadPoolExecutor, items: list, size: int, read: Callable[[Any], Any]
) -> Iterator[list[Future]]:
    """Futures of ``read`` of every item, ``size`` at a time, ``AHEAD`` batches
    ahead."""
    starts = iter(range(0, len(items), size))
    waiting: deque = deque()
    while True:
        while len(waiting) < AHEAD and (s := next(starts, None)) is not None:
            waiting.append([pool.submit(read, x) for x in items[s : s + size]])
        if not waiting:
            return
        yield waiting.popleft()


def decoded_on_cpu(
    pool: ThreadPoolExecutor, items: list, gpu: Gpu
) -> Iterator[list[torch.Tensor]]:
    """The images, decoded by the CPU, on the GPU in float32, a batch at a time."""
    for images in read_ahead(pool, items, gpu.batch, _read):
        yield [f.result().to(gpu.device).float() for f in images]


@dataclass
class Gpu:
    """The GPU a job runs on."""

    device: str
    #: ``(pool, items, gpu)`` to the decoded images on the GPU, in float32,
    #: ``batch`` at a time.
    batches: Callable[[ThreadPoolExecutor, list, Any], Iterator[list[torch.Tensor]]]
    batch: int = BATCH
    #: w2's thumbnails, uint8 on the GPU, to JPEG files there; the CPU encodes
    #: them if this is ``None``.
    encode: Callable[[list[torch.Tensor], int], list[bytes]] | None = None
    #: Leave the results on the GPU, as for a model there. A figure of its own:
    #: every library's job ends in main memory.
    resident: bool = False

    def array(self, *shape: int, dtype: torch.dtype) -> torch.Tensor:
        """Room for a job's one array: in main memory, or on the GPU if it stays there."""
        import torch

        device = self.device if self.resident else "cpu"
        return torch.empty(shape, dtype=dtype, device=device)

    def expect(self, rows: int) -> None:
        """``out`` is about to be given the parts of one array of ``rows``."""

    def out(self, x: torch.Tensor) -> torch.Tensor:
        """``x`` in main memory, once ``land`` returns."""
        return x if self.resident else x.cpu()

    def land(self) -> None:
        """Wait for what ``out`` has on its way."""

    def cat(self, parts: list[torch.Tensor]) -> torch.Tensor:
        import torch

        return torch.cat(parts)

    def done(self, x: torch.Tensor) -> Any:
        """The job's array; on the GPU, once the GPU has made it."""
        if not self.resident:
            return x.numpy()
        self.synchronize()
        return x

    def synchronize(self) -> None:
        import torch

        getattr(torch, self.device.split(":")[0]).synchronize()


MPS = Gpu("mps", decoded_on_cpu)


def _run(
    batch: Callable[[list, int], Any], items: list, threads: int, gpu: Gpu
) -> list:
    """``batch(images, number of the first)`` of every batch."""
    with ThreadPoolExecutor(threads) as pool:
        batches = enumerate(gpu.batches(pool, items, gpu))
        done = [batch(b, i * gpu.batch) for i, b in batches]
    gpu.land()
    return done


def _u8(x: torch.Tensor) -> torch.Tensor:
    import torch

    return x.round_().clamp_(0, 255).to(torch.uint8)


def _to_cpu(images: list[torch.Tensor], gpu: Gpu) -> list[torch.Tensor]:
    """Images of any sizes, in one copy (``Gpu.out``)."""
    import torch

    flat = gpu.out(torch.cat([x.flatten() for x in images]))
    parts = flat.split([x.numel() for x in images])
    return [p.view(x.shape) for p, x in zip(parts, images, strict=True)]


def prep_job(
    source: str,
    items: list | Path,
    threads: int,
    gpu: Gpu = MPS,
    part: slice | None = None,
) -> prep.Job:
    """``part``: only these rows of the Parquet file."""
    import torch
    from torchvision.transforms.v2 import functional as F

    def batch(images: list[torch.Tensor], _: int) -> torch.Tensor:
        x = [
            F.center_crop(F.resize(x, prep.RESIZE, antialias=True), prep.CROP)
            for x in images
        ]
        return gpu.out(F.normalize(torch.stack(x) / 255, prep.MEAN, prep.STD))

    def job() -> np.ndarray:
        data = prep.read_parquet_images(items, part) if source == "parquet" else items
        gpu.expect(len(data))
        return gpu.done(gpu.cat(_run(batch, data, threads, gpu)))

    return job


def crops_job(
    source: str,
    m: pl.DataFrame,
    threads: int,
    gpu: Gpu = MPS,
    part: slice = slice(None),
) -> crops.Job:
    """``part``: only the crops of these images, at their places among all."""
    import torch
    from torchvision.transforms.v2 import functional as F

    images = crops.by_image(m)[part]
    boxes = [list(zip(*b, strict=True)) for b in images.select(crops.BOX).rows()]
    rows = [r for rs in images["row"] for r in rs]
    paths = images["path"].to_list()
    items = [Path(p).read_bytes() for p in paths] if source == "bytes" else paths
    labels = m["category_id"].to_numpy()
    size = [crops.SIZE, crops.SIZE]

    def cut(batch: list[torch.Tensor], start: int) -> torch.Tensor:
        out = [
            F.resized_crop(x, y0, x0, y1 - y0, x1 - x0, size, antialias=True)
            for x, own in zip(batch, boxes[start:], strict=False)
            for x0, y0, x1, y1 in own
        ]
        return gpu.out(_u8(torch.stack(out)).permute(0, 2, 3, 1))

    def job() -> tuple[np.ndarray, np.ndarray]:
        parts = _run(cut, items, threads, gpu)
        out = gpu.array(m.height, *size, 3, dtype=torch.uint8)
        if gpu.resident:
            out[torch.tensor(rows, device=gpu.device)] = torch.cat(parts)
        else:
            out.numpy()[rows] = np.concatenate([x.numpy() for x in parts])
        return gpu.done(out), labels.copy()

    return job


def job(
    workload: str, items: list, params: list, threads: int, gpu: Gpu = MPS
) -> Callable[[], Any]:
    """w1, w2 and w4."""
    import torch
    import torchvision.io as tio
    from torchvision.transforms.v2 import functional as F

    from bench.workloads import QUALITY, SIZE, thumb_size

    if workload == "w1":

        def small(images: list[torch.Tensor], _: int) -> torch.Tensor:
            x = [F.resize(x, [SIZE, SIZE], antialias=True) for x in images]
            return gpu.out(F.rgb_to_grayscale(_u8(torch.stack(x))))

        def w1() -> np.ndarray:
            gpu.expect(len(items))
            return gpu.done(gpu.cat(_run(small, items, threads, gpu)))

        return w1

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
            # The CPU encodes too, unless the GPU can.
            with ThreadPoolExecutor(threads) as pool:

                def batch(images: list[torch.Tensor], _: int) -> list:
                    small = [thumb(x) for x in images]
                    if gpu.encode is not None:
                        return gpu.encode(small, QUALITY)
                    small = _to_cpu(small, gpu)
                    gpu.land()
                    return [pool.submit(encode, x) for x in small]

                done = _run(batch, items, threads, gpu)
                if gpu.encode is not None:
                    return [b for part in done for b in part]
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
            return _to_cpu([_u8(x).permute(1, 2, 0) for x in out], gpu)

        def w4() -> list[np.ndarray]:
            gpu.expect(sum(3 * th * tw for *_, th, tw in params))
            out = [x for part in _run(cut, items, threads, gpu) for x in part]
            gpu.expect(0)
            if not gpu.resident:
                return [x.numpy() for x in out]
            gpu.synchronize()
            return out

        return w4

    raise ValueError(workload)
