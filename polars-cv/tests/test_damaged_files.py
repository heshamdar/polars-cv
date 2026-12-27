"""A damaged file costs its own row: not the query, and not the process.

A header's numbers are believed before the rest of the file is read. Where one asks
for more memory than there is, the allocation fails and ends the Python process, and
nothing can catch that. So such a file is refused for what it asks, or costs nothing,
and the sound row beside it comes out: in a child process (``_damaged_files.py``),
which is what would end.

(What the header may ask for at most, to the byte, is in the engine's own tests:
``interop/tiff.rs`` and ``interop/exr.rs`` in ``view-buffer``.)
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from polars_cv import Pipeline, numpy_from_struct

from . import _damaged_files as files
from .conftest import plugin_required

pytestmark = plugin_required


def _answers(which: str) -> dict[str, Any]:
    """What a child process makes of each case, up to the one that it ends at."""
    child = subprocess.run(
        [sys.executable, "-W", "ignore", files.__file__, which],
        capture_output=True,
        text=True,
        # Few threads, whose stacks do not count against the memory it may take.
        env={**os.environ, "POLARS_MAX_THREADS": "2"},
    )
    answers = dict(json.loads(line) for line in child.stdout.splitlines())
    if child.returncode != 0:
        answers["the process ended"] = (child.returncode, child.stderr[-500:])
    return answers


def _expected(cases: dict[str, files.Case]) -> dict[str, Any]:
    return {name: case.expected for name, case in cases.items()}


def test_what_no_machine_has_room_for_costs_one_row() -> None:
    assert _answers("impossible") == _expected(files.IMPOSSIBLE)


@pytest.mark.skipif(
    not sys.platform.startswith("linux"),
    reason="only Linux holds a process to a limit on its address space",
)
def test_what_a_process_has_no_room_for_costs_one_row(tmp_path: Path) -> None:
    assert _answers("large") == _expected(files.large(tmp_path))


def _decode(*rows: bytes, **source: Any) -> pl.Series:
    pipe = Pipeline().source("image_bytes", **source)
    frame = pl.DataFrame({"data": list(rows)})
    return frame.select(out=pl.col("data").cv.pipe(pipe).sink("tensor"))["out"]


@pytest.mark.parametrize(
    ("width", "bands", "strip", "reason"),
    [
        (16384, 3, files.jpeg(16384, 16384, 3), "limits"),
        (1000, 3, files.jpeg(1008, 8, 3), "inconsistent sizes"),
        (1000, 1, files.jpeg(1000, 8, 3), "inconsistent sizes"),
    ],
    ids=["805 MB", "wider", "RGB in a gray image"],
)
def test_a_tiffs_jpeg_strip_is_held_to_the_image(
    width: int, bands: int, strip: bytes, reason: str
) -> None:
    """A JPEG in a strip says its own size, which was believed whatever the image's;
    and one with longer rows gave a skewed image, without an error."""
    damaged = files.tiff_of_a_jpeg((width, 8), strip, bands)
    with pytest.raises(pl.exceptions.ComputeError, match=reason):
        _decode(damaged)
    out = _decode(damaged, files.png(), on_error="null")
    assert out.is_null().to_list() == [True, False]

    sound = files.tiff_of_a_jpeg((width, 8), files.jpeg(width, 8, bands), bands)
    assert numpy_from_struct(_decode(sound)[0]).shape == (8, width, bands)
