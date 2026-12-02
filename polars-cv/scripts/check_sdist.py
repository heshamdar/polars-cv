"""Refuse an sdist whose ``License-File`` entries are not in the archive.

PyPI rejects such an sdist at upload ("License-File ... does not exist in
distribution file"), and ``publish.yml`` uploads the wheels first, so the
release is left half-published: wheels on PyPI under a version whose sdist
can never follow. Run on the built sdist before anything is uploaded::

    python scripts/check_sdist.py dist/polars_cv-*.tar.gz

Each ``License-File`` path is relative to the archive's top directory
(``polars_cv-<version>/``), which is where PyPI looks for it. A maturin that
auto-discovers the license files of a workspace member records them by name
but packs them under the member's directory (``polars-cv/LICENSE-MIT``);
``pyproject.toml``'s ``license-files`` places them at the top.
"""

from __future__ import annotations

import sys
import tarfile
from email.parser import HeaderParser
from pathlib import Path


def missing_license_files(sdist: Path) -> list[str]:
    """The ``License-File`` entries of ``sdist``'s ``PKG-INFO`` it does not contain."""
    with tarfile.open(sdist, "r:gz") as archive:
        names = set(archive.getnames())
        tops = {name.split("/", 1)[0] for name in names}
        if len(tops) != 1:
            msg = (
                f"{sdist.name}: expected one top-level directory, found {sorted(tops)}"
            )
            raise ValueError(msg)
        (top,) = tops
        member = (
            archive.extractfile(f"{top}/PKG-INFO")
            if f"{top}/PKG-INFO" in names
            else None
        )
        if member is None:
            msg = f"{sdist.name}: no {top}/PKG-INFO"
            raise ValueError(msg)
        metadata = HeaderParser().parsestr(member.read().decode())
    declared = metadata.get_all("License-File") or []
    return [path for path in declared if f"{top}/{path}" not in names]


_DEPENDENCY_TABLES = {
    "dependencies",
    "dev-dependencies",
    "build-dependencies",
    "target",
    "workspace",
    "patch",
}


def _path_entries(table: object) -> list[str]:
    """Every ``path = ...`` of the dependency tables under ``table``, at any depth.

    Covers ``[dependencies]``, ``[dev-dependencies]``, ``[build-dependencies]``,
    their ``[target.'cfg(..)'.*]`` forms, ``[workspace.dependencies]`` and
    ``[patch.<registry>]``: wherever cargo reads a path dependency from.
    """
    if not isinstance(table, dict):
        return []
    found = []
    for key, value in table.items():
        if key == "path" and isinstance(value, str):
            found.append(value)
        else:
            found.extend(_path_entries(value))
    return found


def missing_path_dependencies(sdist: Path) -> list[str]:
    """The path dependencies (and ``[patch]`` paths) of ``sdist``'s manifests
    whose crate is not in the archive.

    Cargo resolves every one of them before it builds anything, so one missing
    crate fails a source install outright; maturin packs path dependencies but
    not a ``[patch]`` that nothing depends on by path. Each is
    ``manifest -> path``.
    """
    import posixpath
    import tomllib

    with tarfile.open(sdist, "r:gz") as archive:
        names = set(archive.getnames())
        missing = []
        for name in sorted(names):
            if posixpath.basename(name) != "Cargo.toml":
                continue
            member = archive.extractfile(name)
            assert member is not None
            manifest = tomllib.loads(member.read().decode())
            # Not `[lib]`/`[[bin]]`/`[[test]]`…, whose `path` is a source file.
            tables = {k: v for k, v in manifest.items() if k in _DEPENDENCY_TABLES}
            base = posixpath.dirname(name)
            for rel in _path_entries(tables):
                crate = posixpath.normpath(posixpath.join(base, rel, "Cargo.toml"))
                if crate not in names:
                    missing.append(f"{name} -> {rel}")
    return missing


def main(argv: list[str]) -> int:
    if not argv:
        print("usage: check_sdist.py SDIST [SDIST ...]", file=sys.stderr)
        return 2
    failed = False
    for arg in argv:
        missing = missing_license_files(Path(arg))
        for path in missing:
            print(f"{arg}: License-File {path} is not in the archive", file=sys.stderr)
        crates = missing_path_dependencies(Path(arg))
        for crate in crates:
            print(
                f"{arg}: path dependency {crate} is not in the archive", file=sys.stderr
            )
        failed |= bool(missing) or bool(crates)
        if not missing:
            print(f"{arg}: every License-File is in the archive")
        if not crates:
            print(f"{arg}: every path dependency is in the archive")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
