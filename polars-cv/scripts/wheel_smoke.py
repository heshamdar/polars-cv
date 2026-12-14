"""Check that an *installed* polars-cv is the artifact it claims to be, and runs.

Run by the ``test-wheels`` and ``test-sdist`` jobs (``.github/workflows/``)
in an environment holding nothing but the built distribution and the
dependencies its own metadata names, from a directory outside the checkout::

    python polars-cv/scripts/wheel_smoke.py --source-root . --python 3.11

It needs only the package's runtime dependencies (no pytest, no Pillow), so it
also runs where the test dependencies cannot be installed: the glibc 2.17
container that holds the Linux wheels to their ``manylinux2014`` claim.

What it refuses:

- a ``polars_cv`` imported from a source checkout instead of site-packages
  (the checkout's ``python/`` shadowing the wheel would test the wrong files);
- a missing compiled extension, or one whose version or distribution metadata
  disagrees with the Python sources beside it (``polars_cv.build_info()``);
- with ``--source-root``, an extension built from other sources than that
  checkout's (the build's source hash, recomputed from the tree);
- with ``--python``/``--machine``, an interpreter other than the one the
  caller meant to test on;
- a pipeline that does not decode, resize and sink a known image to the
  expected pixels, on either query engine.
"""

from __future__ import annotations

import argparse
import platform
import struct
import sys
import sysconfig
import zlib
from pathlib import Path

#: Spellings of one CPU architecture, by the name the caller passes.
_MACHINES: dict[str, frozenset[str]] = {
    "x86_64": frozenset({"x86_64", "amd64"}),
    "aarch64": frozenset({"aarch64", "arm64"}),
}


def png(width: int, height: int, rgb: tuple[int, int, int]) -> bytes:
    """A solid-colour 8-bit RGB PNG, written with the standard library."""

    def chunk(kind: bytes, body: bytes) -> bytes:
        crc = zlib.crc32(kind + body)
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", crc)

    row = b"\x00" + bytes(rgb) * width
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(row * height))
        + chunk(b"IEND", b"")
    )


def location_problems(package_file: str) -> list[str]:
    """Why ``package_file`` is not an installed copy of the package."""
    package = Path(package_file).resolve().parent
    site = {Path(sysconfig.get_path(name)).resolve() for name in ("purelib", "platlib")}
    if package.parent in site:
        return []
    return [
        f"polars_cv is imported from {package}, which is not in this "
        f"interpreter's site-packages ({sorted(map(str, site))})"
    ]


def build_problems(info: dict[str, str | None], source_hash: str | None) -> list[str]:
    """Why ``build_info()``'s answer is not that of one consistent build."""
    problems = []
    versions = {key: info[key] for key in ("version", "plugin_version", "dist_version")}
    if None in versions.values() or len(set(versions.values())) != 1:
        problems.append(f"the versions disagree or are missing: {versions}")
    built = info["plugin_source_hash"]
    if built is None:
        problems.append("the extension carries no source hash")
    elif source_hash is not None and built != source_hash:
        problems.append(
            f"the extension was built from sources hashing to {built}, but the "
            f"checkout hashes to {source_hash}: not this commit's build"
        )
    return problems


def interpreter_problems(python: str | None, machine: str | None) -> list[str]:
    """Why this is not the interpreter the caller asked to test on."""
    problems = []
    running = f"{sys.version_info.major}.{sys.version_info.minor}"
    if python is not None and python != running:
        problems.append(f"running Python {running}, expected {python}")
    actual = platform.machine().lower()
    if machine is not None and actual not in _MACHINES[machine]:
        problems.append(f"running on {actual}, expected {machine}")
    return problems


def pipeline_problems() -> list[str]:
    """Why a decode -> resize -> tensor pipeline did not give the known answer."""
    import numpy as np
    import polars as pl

    from polars_cv import Pipeline, numpy_from_column

    colours = [(200, 30, 60), (0, 255, 0), (10, 20, 250)]
    frame = pl.LazyFrame({"image": [png(16, 12, rgb) for rgb in colours]})
    pipe = Pipeline().source("image_bytes").resize(height=6, width=8)
    query = frame.select(x=pl.col("image").cv.pipe(pipe).sink("tensor"))
    problems = []
    for engine in ("streaming", "in-memory"):
        arrays = numpy_from_column(query.collect(engine=engine)["x"])
        for rgb, array in zip(colours, arrays, strict=True):
            expected = np.broadcast_to(np.array(rgb, dtype=np.uint8), (6, 8, 3))
            if array is None or not np.array_equal(array, expected):
                problems.append(f"{engine}: a solid {rgb} image came out as {array!r}")
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--source-root",
        type=Path,
        help="the checkout the distribution was built from; its source hash "
        "must be the one baked into the extension",
    )
    parser.add_argument("--python", help="the X.Y interpreter this must be")
    parser.add_argument(
        "--machine", choices=sorted(_MACHINES), help="the CPU this must be"
    )
    args = parser.parse_args(argv)

    import polars_cv
    from polars_cv._build_info import source_hash

    info = polars_cv.build_info()
    print(f"polars_cv from {polars_cv.__file__}")
    print(f"Python {sys.version.split()[0]} on {platform.platform()}")
    print(f"build_info: {info}")

    expected_hash = None
    if args.source_root is not None:
        expected_hash = source_hash(args.source_root.resolve())
    problems = [
        *interpreter_problems(args.python, args.machine),
        *location_problems(polars_cv.__file__),
        *build_problems(info, expected_hash),
    ]
    if info["plugin_version"] is not None:
        problems += pipeline_problems()
    for problem in problems:
        print(f"FAIL: {problem}", file=sys.stderr)
    if not problems:
        print("OK: the installed polars-cv is this build, and it runs")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
