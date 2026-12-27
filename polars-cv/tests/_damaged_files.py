"""Small files that ask for a great deal of memory, and a process to read them in.

A decoder makes room for what a file's header says before it reads the rest, so a
few hundred bytes can ask for petabytes. An allocation that fails ends the process:
no ``on_error`` policy sees it. So these are not read in the test's own process:
``test_damaged_files.py`` runs this file as a script, which reads each case it is
given in a frame beside a sound row, and prints one line for each, so that a process
that ends early shows where.
"""

from __future__ import annotations

import io
import json
import struct
from dataclasses import dataclass
from typing import Any, Callable

import polars as pl
from PIL import Image

from polars_cv import Pipeline

#: In a TIFF tag's values: where the strip or tile is in the file.
DATA = -1


def tiff(tags: dict[int, tuple[int, list[int]]], data: bytes) -> bytes:
    """A TIFF of one strip or tile, and whatever ``tags`` say of it.

    ``tags`` maps a tag's number to its type (3 for ``u16``, 4 for ``u32``) and
    values. Of one tag alone they can be more than 4 bytes.
    """
    start = 8 + 2 + 12 * len(tags) + 4
    spill = b""
    entries = b""
    for tag, (kind, values) in sorted(tags.items()):
        values = [start + 64 if value == DATA else value for value in values]
        packed = struct.pack(f"<{len(values)}{'H' if kind == 3 else 'I'}", *values)
        if len(packed) > 4:
            assert not spill
            spill = packed
            packed = struct.pack("<I", start)
        entries += struct.pack("<HHI", tag, kind, len(values)) + packed.ljust(4, b"\0")
    head = b"II*\0" + struct.pack("<IH", 8, len(tags))
    return head + entries + bytes(4) + spill.ljust(64, b"\0") + data


def tiff_with_a_wide_tile(tile_width: int, bands: int) -> bytes:
    """8x8 pixels of 64-bit floats, by the float predictor, in a tile that says it
    has ``tile_width`` columns."""
    return tiff(
        {
            256: (4, [8]),  # ImageWidth
            257: (4, [8]),  # ImageLength
            258: (3, [64]),  # BitsPerSample
            259: (3, [1]),  # Compression: none
            262: (3, [1]),  # PhotometricInterpretation: black is zero
            277: (3, [bands]),  # SamplesPerPixel
            317: (3, [3]),  # Predictor: floating point
            322: (4, [tile_width]),
            323: (4, [16]),  # TileLength
            324: (4, [DATA]),  # TileOffsets
            325: (4, [64]),  # TileByteCounts
            339: (3, [3]),  # SampleFormat: floating point
        },
        bytes(64),
    )


def tiff_of_a_jpeg(size: tuple[int, int], jpeg: bytes, bands: int) -> bytes:
    """An image of ``size`` whose one strip is ``jpeg``."""
    return tiff(
        {
            256: (4, [size[0]]),  # ImageWidth
            257: (4, [size[1]]),  # ImageLength
            258: (3, [8] * bands),  # BitsPerSample
            259: (3, [7]),  # Compression: JPEG
            262: (3, [1 if bands == 1 else 2]),  # PhotometricInterpretation
            273: (4, [DATA]),  # StripOffsets
            277: (3, [bands]),  # SamplesPerPixel
            278: (4, [size[1]]),  # RowsPerStrip
            279: (4, [len(jpeg)]),  # StripByteCounts
        },
        jpeg,
    )


def jpeg(width: int, height: int, bands: int) -> bytes:
    """A baseline JPEG of ``width`` x ``height``, with the data of its first blocks."""

    def segment(marker: int, body: bytes) -> bytes:
        return struct.pack(">BBH", 0xFF, marker, len(body) + 2) + body

    one_code = bytes([1] + [0] * 15 + [0])
    components = b"".join(bytes([i + 1, 0x11, 0]) for i in range(bands))
    scanned = b"".join(bytes([i + 1, 0]) for i in range(bands))
    return (
        b"\xff\xd8"
        + segment(0xDB, bytes([0] + [1] * 64))
        + segment(0xC4, bytes([0x00]) + one_code)
        + segment(0xC4, bytes([0x10]) + one_code)
        + segment(0xC0, struct.pack(">BHHB", 8, height, width, bands) + components)
        + segment(0xDA, bytes([bands]) + scanned + bytes([0, 63, 0]))
        + bytes(8)
        + b"\xff\xd9"
    )


def png() -> bytes:
    """A sound image of 8x8 pixels."""
    file = io.BytesIO()
    Image.new("RGB", (8, 8), (10, 20, 30)).save(file, "PNG")
    return file.getvalue()


@dataclass
class Case:
    """A damaged row, a sound one, a query of both, and what is to come of them."""

    damaged: Callable[[], bytes | str]
    sound: Callable[[], bytes | str]
    query: Callable[[], pl.Expr]
    expected: list[Any]


ROW = pl.col("data").cv


def _failed(**source: Any) -> pl.Expr:
    """Whether a row is null, its image read with ``on_error="null"``."""
    pipe = Pipeline().source("image_bytes", on_error="null", **source)
    return ROW.pipe(pipe).sink("tensor").is_null()


#: What no machine has room for: 2 PB.
IMPOSSIBLE = {
    "a TIFF's tile width": Case(
        lambda: tiff_with_a_wide_tile(2**32 - 16, 65535), png, _failed, [True, False]
    ),
}


def _run(case: Case, *rows: Callable[[], bytes | str]) -> list[Any]:
    """What the query makes of the rows: of a tensor, its shape."""
    frame = pl.DataFrame({"data": [row() for row in rows]})
    out = frame.select(out=case.query())["out"].to_list()
    return [row["shape"] if isinstance(row, dict) else row for row in out]


def main() -> None:
    for name, case in IMPOSSIBLE.items():
        print(json.dumps([name, _run(case, case.damaged, case.sound)]), flush=True)


if __name__ == "__main__":
    main()
