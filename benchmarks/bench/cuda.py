"""torchvision on an NVIDIA GPU: ``bench/mps.py``'s jobs, arranged for CUDA.

The work is ``mps.py``'s, unchanged: the CPU decodes, the GPU does the rest. Three
things are arranged another way:

- Several processes share the GPU, each with its part of the images and of the cores.
  One sends the GPU its work image by image under Python's lock, which the threads that
  decode want as well: an RTX 2080 Ti was then half idle, and so were four of 16 cores.
  All of them write to one array, in main memory or on the GPU. They are started once,
  before the clock, as setting up PyTorch and the GPU takes seconds: an exception to the
  rule that a job starts its own workers.
- The threads that decode the images copy them to the GPU as well.
- Results come back through page-locked buffers that are used over and over, and
  another thread puts them into the job's array while the GPU goes on. A plain
  ``.cpu()`` more than halves the speed of a job with large results.

With CUDA torchvision can decode the JPEGs on the GPU too (nvJPEG, ``decode_jpeg``
with a list of files). ``BENCH_CUDA_DECODE=gpu`` does that. On a GPU without the
JPEG engine of the A100 and later cards the CPU does a part of that work, through
torchvision on one thread a process.

w2's thumbnails are encoded by the CPU. nvJPEG can do that too
(``BENCH_CUDA_ENCODE=gpu``), but through torchvision it stores colour in full, not at
half the resolution as every other library here, so its files are 1.4 times as large
and not the same work.
"""

from __future__ import annotations

import glob
import itertools
import math
import mmap
import os
import sys
import traceback
import weakref
from collections import deque
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import polars as pl

from bench import crops, mps, prep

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
    #: The bytes that all processes share, and where this one's array starts in them.
    shared: torch.Tensor | None = None
    start: int = 0

    def array(self, *shape: int, dtype: torch.dtype) -> torch.Tensor:
        if self.shared is None:
            return super().array(*shape, dtype=dtype)
        end = self.start + math.prod(shape) * dtype.itemsize
        return self.shared[self.start : end].view(dtype).view(shape)

    def expect(self, rows: int) -> None:
        self._array, self._rows, self._next = None, rows, 0

    def _room(self, x: torch.Tensor) -> torch.Tensor:
        import torch

        if not self._rows:
            return x if self.resident else torch.empty(x.shape, dtype=x.dtype)
        if self._array is None:
            self._array = self.array(self._rows, *x.shape[1:], dtype=x.dtype)
        self._next += len(x)
        return self._array[self._next - len(x) : self._next]

    def out(self, x: torch.Tensor) -> torch.Tensor:
        import torch

        room = self._room(x)
        if self.resident:
            return room if room is x else room.copy_(x)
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

        def land() -> None:
            copied.synchronize()
            room.copy_(buffer)

        self._landing.append(self._threads.submit(land))
        return room

    def land(self) -> None:
        while self._landing:
            self._landing.popleft().result()

    def cat(self, parts: list[torch.Tensor]) -> torch.Tensor:
        whole = self._array
        self.expect(0)
        return super().cat(parts) if whole is None else whole


#: Images to a batch, and processes: for each job the fastest on an RTX 2080 Ti with 16
#: cores. ``BENCH_CUDA_BATCH`` and ``BENCH_CUDA_PROCESSES`` set one for all.
BATCHES = {"prep": 32, "w1": 16, "w2": 32, "w4": 32, "crops": 16}
PROCESSES = {"prep": 8, "w1": 8, "w2": 8, "w4": 8, "crops": 16}


def gpu(resident: bool = False, workload: str | None = None) -> Cuda:
    encode = os.environ.get("BENCH_CUDA_ENCODE", "cpu") == "gpu"
    return Cuda(
        "cuda",
        decoded_on_gpu if decodes_on_gpu() else decoded_on_cpu,
        batch=int(
            os.environ.get("BENCH_CUDA_BATCH") or BATCHES.get(workload, mps.BATCH)
        ),
        encode=encode_on_gpu if encode else None,
        resident=resident,
    )


def job(
    workload: str, source: str, m: pl.DataFrame, threads: int, resident: bool = False
) -> Callable[[], Any]:
    """The job in as many processes as it is fastest in, but in no more than
    ``threads``, and each with its share of them."""
    from bench import workloads

    count = int(os.environ.get("BENCH_CUDA_PROCESSES") or PROCESSES[workload])
    if (count := min(count, threads)) > 1:
        return _in_processes(workload, source, m, threads // count, resident, count)
    return workloads.gpu_job(workload, source, m, threads, gpu(resident, workload))


# --- Several processes on one GPU ------------------------------------------------


def _serve(pipe: Any, workload: str, source: str, m, part, threads, resident) -> None:
    """The life of a process: ``part`` of the job, whenever it is asked for it."""
    import torch

    from bench import workloads

    try:
        torch.set_num_threads(1)
        own = gpu(resident, workload)
        run = workloads.gpu_job(workload, source, m, threads, own, part)
        pipe.send(None)
        while (asked := pipe.recv()) is not None:
            shared, own.start = asked
            own.shared = _mapped(*shared) if isinstance(shared, tuple) else shared
            out = run()
            # w2's files; of the others the results are where they belong already. The
            # memory is let go before the answer, which allows the next run to begin.
            files = out if workload == "w2" else None
            del out, shared, asked
            own.shared = None
            pipe.send(files)
    except Exception:  # noqa: BLE001 - whatever it is, the process that asked raises it
        pipe.send(RuntimeError(traceback.format_exc()))


def _mapped(path: str, size: int) -> torch.Tensor:
    import torch

    with open(path, "r+b") as f:
        return torch.frombuffer(mmap.mmap(f.fileno(), size), dtype=torch.uint8)


def _layout(workload: str, m: pl.DataFrame, parts: list[slice]) -> tuple:
    """The one array of a job, by type and shape, and the byte at which each part of
    the images starts in it."""
    import torch

    from bench import workloads

    if workload == "crops":  # every process puts its crops at their places in all
        return torch.uint8, (m.height, crops.SIZE, crops.SIZE, 3), [0] * len(parts)
    if workload == "w4":  # images of any size, one after another
        ends = (m["target_h"] * m["target_w"] * 3).cum_sum().to_list()
        starts = [ends[p.start - 1] if p.start else 0 for p in parts]
        return torch.uint8, (ends[-1],), starts
    dtype, row = {
        "prep": (torch.float32, (3, prep.CROP, prep.CROP)),
        "w1": (torch.uint8, (1, workloads.SIZE, workloads.SIZE)),
    }[workload]
    size = math.prod(row) * dtype.itemsize
    return dtype, (m.height, *row), [p.start * size for p in parts]


def _answers(pipes: list) -> list:
    out = [pipe.recv() for pipe in pipes]
    for x in out:
        if isinstance(x, Exception):
            raise x
    return out


def _stop(pipes: list, processes: list) -> None:
    for pipe, process in zip(pipes, processes, strict=True):
        if process.is_alive():
            pipe.send(None)
        process.join()


def _in_processes(
    workload: str, source: str, m: pl.DataFrame, threads: int, resident: bool, n: int
) -> Callable[[], Any]:
    import torch
    import torch.multiprocessing as mp

    from bench import workloads

    if source == "parquet":
        workloads.images_parquet(m)  # is written once, before any process reads it
    images = crops.by_image(m).height if workload == "crops" else m.height
    n = min(n, images)
    edges = [images * i // n for i in range(n + 1)]
    parts = [slice(a, b) for a, b in itertools.pairwise(edges)]
    context, pipes, processes = mp.get_context("spawn"), [], []
    for part in parts:
        ours, theirs = context.Pipe()
        args = (theirs, workload, source, m, part, threads, resident)
        processes.append(context.Process(target=_serve, args=args, daemon=True))
        processes[-1].start()
        theirs.close()
        pipes.append(ours)
    _answers(pipes)  # they are ready

    def ask(shared: Any, starts: list[int]) -> list:
        for pipe, start in zip(pipes, starts, strict=True):
            pipe.send((shared, start))
        return _answers(pipes)

    def job() -> Any:
        if workload == "w2":
            return [x for files in ask(None, [0] * n) for x in files]
        dtype, shape, starts = _layout(workload, m, parts)
        size = math.prod(shape) * dtype.itemsize
        if resident:
            whole = torch.empty(size, dtype=torch.uint8, device="cuda")
            ask(whole, starts)
        else:
            # New memory for every run, as for every library: here a file without a name.
            file = os.memfd_create("results")
            os.ftruncate(file, size)
            whole = _mapped(path := f"/proc/{os.getpid()}/fd/{file}", size)
            ask((path, size), starts)
            os.close(file)
        whole = whole.view(dtype).view(shape)
        out = whole if resident else whole.numpy()
        if workload == "crops":
            return out, m["category_id"].to_numpy().copy()
        if workload != "w4":
            return out
        sizes = m.select("target_h", "target_w").rows()
        flat = whole.split([3 * h * w for h, w in sizes])
        out = [x.view(h, w, 3) for x, (h, w) in zip(flat, sizes, strict=True)]
        return out if resident else [x.numpy() for x in out]

    weakref.finalize(job, _stop, pipes, processes)
    return job
