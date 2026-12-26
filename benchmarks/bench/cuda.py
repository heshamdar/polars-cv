"""torchvision on an NVIDIA GPU: ``bench/mps.py``'s jobs, arranged for CUDA.

The work is ``mps.py``'s, unchanged: the CPU decodes in a thread pool, the GPU does
the rest. Two things are arranged another way, as the GPU has its own memory:

- The threads that decode the images copy them to the GPU as well.
- Results come back through page-locked buffers that are used over and over, and
  another thread puts them into the job's array while the GPU goes on. A plain
  ``.cpu()`` more than halves the speed of a job with large results.

With CUDA torchvision can decode the JPEGs on the GPU too (nvJPEG, ``decode_jpeg``
with a list of files). ``BENCH_CUDA_DECODE=gpu`` does that. On a GPU without the
JPEG engine of the A100 and later cards it is far slower: torchvision runs the part
of nvJPEG that is left to the CPU on one thread.

w2's thumbnails are encoded by the CPU. nvJPEG can do that too
(``BENCH_CUDA_ENCODE=gpu``), but through torchvision it stores colour in full, not at
half the resolution as every other library here, so its files are 1.4 times as large
and not the same work.
"""

from __future__ import annotations

import glob
import os
import sys
from collections import deque
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from bench import mps

if TYPE_CHECKING:
    import torch

#: Without importing torch, which every library's process would pay for.
HAS_CUDA = sys.platform == "linux" and bool(glob.glob("/dev/nvidia[0-9]*"))


def decodes_on_gpu() -> bool:
    return os.environ.get("BENCH_CUDA_DECODE", "cpu") == "gpu"


def _read(item: Any) -> torch.Tensor:
    """A file's bytes, still encoded."""
    import torch
    import torchvision.io as tio

    if isinstance(item, bytes):
        return torch.frombuffer(bytearray(item), dtype=torch.uint8)
    return tio.read_file(str(item))


def decoded_on_cpu(
    pool: ThreadPoolExecutor, items: list, gpu: mps.Gpu
) -> Iterator[list[torch.Tensor]]:
    def read(item: Any) -> torch.Tensor:
        return mps._read(item).to(gpu.device)

    for images in mps.read_ahead(pool, items, gpu.batch, read):
        yield [f.result().float() for f in images]


def decoded_on_gpu(
    pool: ThreadPoolExecutor, items: list, gpu: mps.Gpu
) -> Iterator[list[torch.Tensor]]:
    import torchvision.io as tio

    for files in mps.read_ahead(pool, items, gpu.batch, _read):
        data = [f.result() for f in files]
        images = tio.decode_jpeg(data, mode=tio.ImageReadMode.RGB, device=gpu.device)
        yield [x.float() for x in images]


def encode_on_gpu(images: list[torch.Tensor], quality: int) -> list[bytes]:
    import torchvision.io as tio

    files = tio.encode_jpeg([x.contiguous() for x in images], quality=quality)
    return [x.cpu().numpy().tobytes() for x in files]


@dataclass
class Cuda(mps.Gpu):
    """Results on their way to main memory, ``BUFFERS`` parts at a time."""

    BUFFERS = 3
    _pinned: list = field(default_factory=lambda: [None] * Cuda.BUFFERS)
    _landing: deque = field(default_factory=deque)
    _threads: ThreadPoolExecutor = field(
        default_factory=lambda: ThreadPoolExecutor(Cuda.BUFFERS)
    )
    _parts: int = 0
    #: The array that ``out``'s parts are the rows of, in order, how many there are
    #: to be, and the next.
    _array: Any = None
    _rows: int = 0
    _next: int = 0

    def expect(self, rows: int) -> None:
        self._array, self._rows, self._next = None, rows, 0

    def _room(self, x: torch.Tensor) -> torch.Tensor:
        import torch

        if not self._rows:
            return torch.empty(x.shape, dtype=x.dtype)
        if self._array is None:
            self._array = torch.empty((self._rows, *x.shape[1:]), dtype=x.dtype)
        self._next += len(x)
        return self._array[self._next - len(x) : self._next]

    def out(self, x: torch.Tensor) -> torch.Tensor:
        import torch

        if self.resident:
            return x
        if len(self._landing) == self.BUFFERS:
            self._landing.popleft().result()
        i = self._parts % self.BUFFERS
        self._parts += 1
        if self._pinned[i] is None or self._pinned[i].numel() < x.nbytes:
            size = x.nbytes * 5 // 4
            self._pinned[i] = torch.empty(size, dtype=torch.uint8, pin_memory=True)
        buffer = self._pinned[i][: x.nbytes].view(x.dtype).view(x.shape)
        buffer.copy_(x, non_blocking=True)
        copied = torch.cuda.Event()
        copied.record()
        room = self._room(x)

        def land() -> None:
            copied.synchronize()
            room.copy_(buffer)

        self._landing.append(self._threads.submit(land))
        return room

    def land(self) -> None:
        while self._landing:
            self._landing.popleft().result()

    def cat(self, parts: list[torch.Tensor]) -> torch.Tensor:
        whole, self._array, self._rows = self._array, None, 0
        return super().cat(parts) if whole is None else whole


#: Images to a batch: for each job the fastest of 32, 64, 128 and 256 on an RTX 2080 Ti
#: with 16 cores. ``BENCH_CUDA_BATCH`` sets one for all.
BATCHES = {"prep": 64, "w1": 128, "w2": 128, "w4": 128, "crops": 128}


def gpu(resident: bool = False, workload: str | None = None) -> Cuda:
    encode = os.environ.get("BENCH_CUDA_ENCODE", "cpu") == "gpu"
    batch = os.environ.get("BENCH_CUDA_BATCH") or BATCHES.get(workload, mps.BATCH)
    return Cuda(
        "cuda",
        decoded_on_gpu if decodes_on_gpu() else decoded_on_cpu,
        batch=int(batch),
        encode=encode_on_gpu if encode else None,
        resident=resident,
    )
