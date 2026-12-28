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
import sys
import tempfile
import zlib
from dataclasses import dataclass
from pathlib import Path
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


def jpeg(width: int, height: int, bands: int, turned: bool = False) -> bytes:
    """A baseline JPEG of ``width`` x ``height``, with the data of its first blocks, and
    perhaps a tag that says it is shown turned by 90 degrees."""

    def segment(marker: int, body: bytes) -> bytes:
        return struct.pack(">BBH", 0xFF, marker, len(body) + 2) + body

    exif = b"Exif\0\0II*\0" + struct.pack("<IHHHIII", 8, 1, 0x0112, 3, 1, 6, 0)
    one_code = bytes([1] + [0] * 15 + [0])
    components = b"".join(bytes([i + 1, 0x11, 0]) for i in range(bands))
    scanned = b"".join(bytes([i + 1, 0]) for i in range(bands))
    return (
        b"\xff\xd8"
        + (segment(0xE1, exif) if turned else b"")
        + segment(0xDB, bytes([0] + [1] * 64))
        + segment(0xC4, bytes([0x00]) + one_code)
        + segment(0xC4, bytes([0x10]) + one_code)
        + segment(0xC0, struct.pack(">BHHB", 8, height, width, bands) + components)
        + segment(0xDA, bytes([bands]) + scanned + bytes([0, 63, 0]))
        + bytes(8)
        + b"\xff\xd9"
    )


def exr(
    size: tuple[int, int],
    shown: tuple[int, int] | None = None,
    tile: tuple[int, int] | None = None,
    most: int = 64,
) -> bytes:
    """An OpenEXR layer of ``size``, ZIP compressed in 16 lines at a time or in tiles,
    with ``most`` bytes of zeros in each of them, or as many as there are in it, and what
    is shown of it."""

    def attribute(name: bytes, kind: bytes, value: bytes) -> bytes:
        return name + b"\0" + kind + b"\0" + struct.pack("<i", len(value)) + value

    def window(size: tuple[int, int]) -> bytes:
        return struct.pack("<4i", 0, 0, size[0] - 1, size[1] - 1)

    floats = b"".join(
        name + b"\0" + struct.pack("<iBBBBii", 2, 0, 0, 0, 0, 1, 1)
        for name in (b"B", b"G", b"R")
    )
    header = (
        struct.pack("<II", 20000630, 0x202 if tile else 2)
        + attribute(b"channels", b"chlist", floats + b"\0")
        + attribute(b"compression", b"compression", b"\3")
        + attribute(b"dataWindow", b"box2i", window(size))
        + attribute(b"displayWindow", b"box2i", window(shown or size))
        + attribute(b"lineOrder", b"lineOrder", b"\0")
        + attribute(b"pixelAspectRatio", b"float", struct.pack("<f", 1))
        + attribute(b"screenWindowCenter", b"v2f", bytes(8))
        + attribute(b"screenWindowWidth", b"float", struct.pack("<f", 1))
        + (
            attribute(b"tiles", b"tiledesc", struct.pack("<IIB", *tile, 0))
            if tile
            else b""
        )
        + b"\0"
    )
    # What it is of: the first tile, or the lines from there on.
    places = [(0, 0, 0, 0)] if tile else [(y,) for y in range(0, size[1], 16)]
    count = min(most, size[0] * min(size[1], 16) * 12)
    # As differences, 128 is none.
    data = zlib.compress(b"\0" + b"\x80" * (count - 1)).ljust(64, b"\0")
    chunks = [struct.pack(f"<{len(p)}ii", *p, len(data)) + data for p in places]
    start = len(header) + 8 * len(chunks)
    table = [start + len(chunks[0]) * index for index in range(len(chunks))]
    return header + struct.pack(f"<{len(table)}Q", *table) + b"".join(chunks)


def view(shape: tuple[int, int]) -> bytes:
    """A VIEW blob of ``u8`` zeros."""
    head = struct.pack("<HBBQQ40x", 1, 1, 2, 96, 1)
    layout = struct.pack("<2Q2q", *shape, shape[1], 1)
    return b"VIEW" + head + layout + bytes(shape[0] * shape[1])


def icon_with_a_profile(mebibytes: int) -> bytes:
    """An icon of 8x8 pixels that is a PNG, with a colour profile of that many MiB
    of zeros, which take a kilobyte each."""

    def chunk(kind: bytes, data: bytes) -> bytes:
        crc = struct.pack(">I", zlib.crc32(kind + data))
        return struct.pack(">I", len(data)) + kind + data + crc

    raw = zlib.compressobj(9, zlib.DEFLATED, -15)
    # Ends on a byte and refers to nothing before it, so it can be repeated.
    zeros = raw.compress(bytes(1 << 20)) + raw.flush(zlib.Z_FULL_FLUSH)
    profile = b"\x78\x9c" + zeros * mebibytes + b"\3\0" + bytes(4)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", 8, 8, 8, 6, 0, 0, 0))
        + chunk(b"iCCP", b"name\0\0" + profile)
        + chunk(b"IDAT", zlib.compress(bytes(8 * (1 + 8 * 4))))
        + chunk(b"IEND", b"")
    )
    entry = struct.pack("<BBBBHHII", 8, 8, 0, 0, 1, 32, len(png), 22)
    return struct.pack("<HHH", 0, 1, 1) + entry + png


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
    #: Of each row, or the error of the whole query.
    expected: list[Any] | str
    #: Bytes that the process may reserve beyond what it has once it has read the
    #: sound rows.
    room: int = 600 << 20


ROW = pl.col("data").cv


def _failed(**source: Any) -> pl.Expr:
    """Whether a row is null, its image read with ``on_error="null"``."""
    pipe = Pipeline().source("image_bytes", on_error="null", **source)
    return ROW.pipe(pipe).sink("tensor").is_null()


def _listed(dtype: str) -> pl.Expr:
    """The pixels of an image as nested lists."""
    pipe = Pipeline().source("image_bytes", dtype=dtype)
    return ROW.pipe(pipe).sink("list")


def _blob() -> Pipeline:
    return Pipeline().source("blob", dtype="u8")


#: What no machine has room for: 2 PB, 844 TB, 4 EiB and 2 EiB.
IMPOSSIBLE = {
    "a TIFF's tile width": Case(
        lambda: tiff_with_a_wide_tile(2**32 - 16, 65535), png, _failed, [True, False]
    ),
    "an OpenEXR tile": Case(
        lambda: exr((1 << 23, 1 << 23), (8, 8), (1 << 23, 1 << 23)),
        png,
        _failed,
        [True, False],
    ),
    # No error, since nothing is wrong with an image of no pixels.
    "a blur of empty rows": Case(
        lambda: view((1 << 58, 0)),
        lambda: view((4, 3)),
        lambda: ROW.pipe(_blob().blur(1.0)).sink("tensor"),
        [[1 << 58, 0], [4, 3]],
    ),
    "a list of empty rows": Case(
        lambda: view((1 << 58, 0)),
        lambda: view((4, 3)),
        lambda: (
            ROW.pipe(_blob().assert_shape(dims=[None, None]).on_error("null"))
            .sink("list")
            .is_null()
        ),
        [True, False],
    ),
}


def sparse_file(folder: Path, size: int) -> str:
    """The path of a file of ``size`` bytes that takes no room on the disk."""
    path = folder / f"sparse{size}.png"
    with path.open("wb") as file:
        file.write(b"\x89PNG\r\n\x1a\n")
        file.truncate(size)
    return str(path)


def large(folder: Path) -> dict[str, Case]:
    """What a process that may take :attr:`Case.room` more has no room for."""

    def sound_file() -> str:
        path = folder / "sound.png"
        path.write_bytes(png())
        return str(path)

    roots = {"allowed_roots": [str(folder)], "on_error": "null"}
    return {
        # Ten times 400 MB, of which there were as many in hand as there are threads.
        "OpenEXR lines": Case(
            lambda: exr((1 << 21, 160), (8, 8)), png, _failed, [True, False]
        ),
        # Nothing is wrong with 12 MB of zeros. They took 2.7 GB when made wider first.
        "a resize of a narrow OpenEXR image": Case(
            lambda: exr((1, 5), (1, 1_000_000)),
            png,
            lambda: ROW.pipe(
                Pipeline().source("image_bytes").resize(height=224, width=224)
            ).sink("tensor"),
            [[224, 224, 3], [224, 224, 3]],
        ),
        # 64 MB of gray pixels, and three times that as RGB.
        "gray as RGB": Case(
            lambda: jpeg(8000, 8000, 1),
            png,
            lambda: _failed(channels="rgb"),
            [True, False],
            room=160 << 20,
        ),
        # Turned, they are packed first.
        "turned gray as RGB": Case(
            lambda: jpeg(8000, 8000, 1, turned=True),
            png,
            lambda: _failed(channels="rgb", orientation="exif"),
            [True, False],
            room=100 << 20,
        ),
        # A list for each pixel.
        "gray as lists": Case(
            lambda: jpeg(8000, 8000, 1),
            png,
            lambda: _listed("u8"),
            "no memory for a column of 2 rows, in ",
            room=300 << 20,
        ),
        # The values themselves, 144 MB, once more than the image has them.
        "floats as lists": Case(
            lambda: exr((1, 5), (4000, 3000)),
            png,
            lambda: _listed("f32"),
            "no memory for a column of 2 rows of f32",
            room=200 << 20,
        ),
        # Nothing reads the profile, so the image is not refused for it.
        "the width of an icon": Case(
            lambda: icon_with_a_profile(4096), png, ROW.width, [8, 8]
        ),
        "an icon": Case(
            lambda: icon_with_a_profile(4096), png, _failed, [False, False]
        ),
        "the bytes of a file": Case(
            lambda: sparse_file(folder, 1 << 40),
            sound_file,
            lambda: ROW.read_bytes(**roots).is_null(),
            [True, False],
        ),
        # There is room for them once.
        "the bytes of a file of 400 MB": Case(
            lambda: sparse_file(folder, 400 << 20),
            sound_file,
            lambda: ROW.read_bytes(**roots).bin.size(),
            [400 << 20, len(png())],
        ),
        "the width of an image in a file": Case(
            lambda: sparse_file(folder, 1 << 40),
            sound_file,
            lambda: ROW.width(**roots),
            [None, 8],
            room=1536 << 20,
        ),
        "an image in a file": Case(
            lambda: sparse_file(folder, 1 << 40),
            sound_file,
            lambda: (
                ROW.pipe(Pipeline().source("file_path", **roots))
                .sink("tensor")
                .is_null()
            ),
            [True, False],
        ),
    }


def _run(case: Case, *rows: Callable[[], bytes | str]) -> list[Any] | str:
    """What the query makes of the rows: of a tensor, its shape."""
    # eager: the rows are to share a call, and streaming may make one of each
    frame = pl.DataFrame({"data": [row() for row in rows]})
    try:
        out = frame.select(out=case.query())["out"].to_list()
    except pl.exceptions.ComputeError as error:
        is_expected = isinstance(case.expected, str) and case.expected in str(error)
        return case.expected if is_expected else str(error)
    return [row["shape"] if isinstance(row, dict) else row for row in out]


def main() -> None:
    limited = sys.argv[1] == "large"
    with tempfile.TemporaryDirectory() as folder:
        cases = large(Path(folder).resolve()) if limited else IMPOSSIBLE
        if limited:
            for case in cases.values():
                _run(case, case.sound)
        for name, case in cases.items():
            if limited:
                # Linux alone holds a process to it.
                import resource

                pages = int(Path("/proc/self/statm").read_text().split()[0])
                most = pages * resource.getpagesize() + case.room
                _, hard = resource.getrlimit(resource.RLIMIT_AS)
                resource.setrlimit(resource.RLIMIT_AS, (most, hard))
            print(json.dumps([name, _run(case, case.damaged, case.sound)]), flush=True)


if __name__ == "__main__":
    main()
