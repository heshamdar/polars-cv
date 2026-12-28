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
import struct
import subprocess
import sys
import zlib
from pathlib import Path
from typing import Any

import numpy as np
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


@pytest.mark.skipif(sys.platform == "win32", reason="the file would not be sparse")
def test_a_file_too_large_for_a_value_is_refused_unread(tmp_path: Path) -> None:
    """A value of a ``Binary`` column holds 2^32 - 1 bytes; one more was a panic, which
    ``on_error="null"`` does not catch, after all of them were read."""
    paths = [files.sparse_file(tmp_path, 1 << 32), str(tmp_path / "sound.png")]
    Path(paths[1]).write_bytes(files.png())
    lf = pl.LazyFrame({"path": paths})
    read = pl.col("path").cv.read_bytes
    with pytest.raises(
        pl.exceptions.ComputeError, match="local file .*: 4294967296 bytes, and a Bin"
    ):
        lf.select(read(allowed_roots=[str(tmp_path)])).collect()
    out = lf.select(out=read(allowed_roots=[str(tmp_path)], on_error="null")).collect()
    assert out["out"].to_list() == [None, files.png()]


def _decode(*rows: bytes, **source: Any) -> pl.Series:
    pipe = Pipeline().source("image_bytes", **source)
    lf = pl.LazyFrame({"data": list(rows)})
    query = lf.select(out=pl.col("data").cv.pipe(pipe).sink("tensor"))
    return query.collect()["out"]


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


def _indexed_png(palette: bytes) -> bytes:
    def chunk(kind: bytes, data: bytes) -> bytes:
        crc = struct.pack(">I", zlib.crc32(kind + data))
        return struct.pack(">I", len(data)) + kind + data + crc

    header = struct.pack(">IIBBBBB", 2, 2, 8, 3, 0, 0, 0)
    pixels = zlib.compress(bytes([0, 0, 1, 0, 1, 0]))
    chunks = [(b"IHDR", header), (b"PLTE", palette), (b"IDAT", pixels), (b"IEND", b"")]
    return b"\x89PNG\r\n\x1a\n" + b"".join(chunk(*c) for c in chunks)


@pytest.mark.parametrize("extra", [1, 2])
def test_a_png_palette_with_a_part_of_a_colour_costs_one_row(extra: int) -> None:
    """The decoder panicked, which ``on_error="null"`` of a source does not catch."""
    palette = bytes([10, 20, 30, 40, 50, 60, 70, 80])
    damaged = _indexed_png(palette[: 6 + extra])
    with pytest.raises(pl.exceptions.ComputeError, match="PLTE") as error:
        _decode(damaged)
    assert "panicked" not in str(error.value)
    out = _decode(damaged, _indexed_png(palette[:6]), on_error="null")
    assert out[0] is None
    colours = np.frombuffer(palette[:6], np.uint8).reshape(2, 3)
    np.testing.assert_array_equal(
        numpy_from_struct(out[1]), colours[np.array([[0, 1], [1, 0]])]
    )
    # Nor is anything said of a file that no decode takes.
    lf = pl.LazyFrame({"data": [damaged, _indexed_png(palette[:6])]})
    widths = lf.select(pl.col("data").cv.width()).collect()
    assert widths["data"].to_list() == [None, 2]
