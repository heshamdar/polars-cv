"""The one ``datasets.map`` call of the workflow benchmarks (prep, curate, crops).

Written as the ``datasets`` documentation recommends for an image job:

- the output goes to Arrow cache files on disk (``keep_in_memory`` left at
  its default, ``False``), memory-mapped back, one file per worker
  (``cache_file_name`` plus ``map``'s ``_{rank}_of_{num_proc}`` suffix), in
  the job's own temporary directory;
- ``batch_size`` and ``writer_batch_size`` are lowered from their default of
  1000, which the image-processing guide calls "expensive if you are storing
  images": a worker then holds one small batch of decoded images and one
  small write buffer at a time, not 1,000 rows of output.

Caching stays disabled (``datasets.disable_caching()``), so a repeated run
recomputes instead of loading the previous run's files.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable
from pathlib import Path
from typing import Any

#: Rows per call of the function and rows per cache-file write.
BATCH = 64

_calls = itertools.count()


def hf_map(
    ds: Any,
    fn: Callable,
    *,
    tmp_dir: str,
    threads: int,
    features: Any,
    remove_columns: list[str],
    batch_size: int = BATCH,
) -> Any:
    """``ds.map(fn, batched=True)`` on ``threads`` processes, written to cache
    files under ``tmp_dir``. The previous call's files are removed first: its
    output has been read by then, and five runs of prep's float32 batch would
    otherwise leave 15 GB behind."""
    out_dir = Path(tmp_dir) / "map"
    for old in out_dir.glob("*.arrow"):
        old.unlink()
    out_dir.mkdir(exist_ok=True)
    return ds.map(
        fn,
        batched=True,
        batch_size=batch_size,
        writer_batch_size=batch_size,
        num_proc=None if threads == 1 else threads,
        remove_columns=remove_columns,
        features=features,
        cache_file_name=str(out_dir / f"out-{next(_calls)}.arrow"),
    )
