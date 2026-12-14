"""``scripts/_format.py`` finds the venv's ruff on every platform."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

#: A structural guard: it checks the *shape* of the codebase rather than the
#: numerical behaviour of a pipeline. `-m structural` is the lane pre-commit
#: runs; see `tests/AGENTS.md`.
pytestmark = pytest.mark.structural


def _load_format():
    """Import ``scripts/_format.py`` by path (``scripts/`` is not a package)."""
    import importlib.util

    path = Path(__file__).resolve().parent.parent / "scripts" / "_format.py"
    spec = importlib.util.spec_from_file_location("_format", path)
    assert spec is not None and spec.loader is not None, f"cannot load {path}"
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_ruff_beside_an_unactivated_interpreter_is_found(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The wheel lane runs ``.venv/<bin>/python -m pytest`` with no venv
    activated, so ruff is not on ``PATH`` and only the interpreter's own
    directory holds it: ``bin/ruff`` on Unix, ``Scripts\\ruff.exe`` on Windows.
    A bare ``<dir>/ruff`` check missed the Windows one, and the generator
    diff tests then failed there with "ruff is not available".
    """
    fmt = _load_format()
    name = "ruff.exe" if os.name == "nt" else "ruff"
    ruff = tmp_path / name
    ruff.write_text("")
    ruff.chmod(0o755)
    monkeypatch.setenv("PATH", "")
    monkeypatch.setattr(sys, "executable", str(tmp_path / "python"))

    found = fmt._ruff_executable()

    assert Path(found).resolve() == ruff.resolve()
