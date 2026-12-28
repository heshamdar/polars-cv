"""File discovery for the source-scanning guards: a set that cannot be empty.

Every structural guard in this suite works by finding a set of files and then
asserting something about their contents. That shape has one failure mode, and
this repo has shipped it: **the find returns nothing, the assertion holds
vacuously, and the guard reads as coverage forever.** Two live instances
motivated this module — ``_test_files()`` and ``_PACKAGE_MODULES`` both went
green on an empty glob, and the second is what the whole op-append
contract rested on.

So discovery happens here and nowhere else, and every accessor either returns a
non-empty set or raises.

The subtler failure is the *skip*. ``_rust_src_dir()`` used to answer "the Rust
sources are not here" by returning ``None``, and five guards skipped on it —
which is correct for an installed wheel and catastrophic for a moved package
layout, because the two are indistinguishable from the inside. The fix is to
key the skip on an *independent* fact: :func:`in_checkout` asks whether the
version manifests are present, and only then does :func:`rust_src_dir` insist
the crate sources exist. A layout change now fails; a wheel install still
skips.

Callers must not glob for themselves. ``test_scans_go_through_discovery`` in
``test_discovery_scope.py`` walks the test suite's AST and fails on a direct
``glob``/``rglob`` outside this module and the files listed in its
``_DISCOVERY_EXEMPT``, each of which is a place where finding nothing is a
meaningful answer rather than a broken scan.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, TypeVar

import pytest

import polars_cv
from polars_cv._build_info import WORKSPACE_MARKERS

T = TypeVar("T")

#: Repository root: ``polars-cv/tests/_discovery.py`` -> ``../../``.
REPO_ROOT = Path(__file__).resolve().parents[2]

#: Files whose presence *defines* "running from a source checkout". Shared with
#: ``test_version_consistency.py``, which needs the same fact and used to
#: compute it separately.
CHECKOUT_MARKERS: tuple[str, ...] = (
    "polars-cv/pyproject.toml",
    *WORKSPACE_MARKERS,
)

#: Directories that hold build output or vendored code rather than sources. A
#: scan that walks these reports offenders in code this repo does not own —
#: the dtype ratchet was reading a Rust template inside ``.venv`` before this.
_EXCLUDED_DIRS: tuple[str, ...] = ("/target/", "/.venv/", "/node_modules/")


class EmptyDiscovery(AssertionError):
    """A discovery that found nothing.

    An ``AssertionError`` rather than a bespoke exception so it reports as an
    ordinary test failure: the point is that the guard *fails*, loudly, in the
    same way it would if it had found a real offender.
    """


def discovered(items: Iterable[T], what: str) -> list[T]:
    """Return *items* as a list, refusing to hand back an empty one.

    Args:
        items: The result of a search.
        what: What was being searched for, named in the failure.

    Returns:
        The items, guaranteed non-empty.

    Raises:
        EmptyDiscovery: If the search found nothing, which means the guard
            downstream of it would have passed while checking nothing.
    """
    collected = list(items)
    if not collected:
        msg = (
            f"found no {what} — the guard reading this would have passed "
            f"vacuously. Discovery is broken, not the code under test."
        )
        raise EmptyDiscovery(msg)
    return collected


def in_checkout() -> bool:
    """True when the repository layout these guards read is actually present.

    Determined from the version manifests, deliberately *not* from anything a
    guard then goes on to scan: a fact used to excuse a missing scan must not
    be the same fact the scan is looking for.
    """
    return all((REPO_ROOT / marker).is_file() for marker in CHECKOUT_MARKERS)


#: Skip marker for guards that read repository files. The one legitimate reason
#: to skip a source scan is that there are no sources — an installed wheel.
requires_checkout = pytest.mark.skipif(
    not in_checkout(),
    reason="repository sources are not available outside a source checkout",
)


def rust_src_dir() -> Path:
    """The plugin crate's ``src/`` directory.

    Raises:
        EmptyDiscovery: In a checkout where the directory is missing. That is a
            layout change, and the five guards that read it must fail rather
            than skip — skipping is what let them all switch off at once.

    Note:
        Outside a checkout this still raises; pair it with
        :data:`requires_checkout` so the wheel case skips before calling.
    """
    src = REPO_ROOT / "polars-cv" / "src"
    if not (src / "lib.rs").exists():
        raise EmptyDiscovery(
            f"no Rust crate sources at {src} — if the layout moved, the scans "
            f"that read it are no longer scanning anything"
        )
    return src


def _in_nested_checkout(path: Path) -> bool:
    """Is ``path`` inside another checkout below :data:`REPO_ROOT`?

    A directory with its own ``.git`` (a file for a git worktree, such as the
    agent worktrees under ``.claude/worktrees/``; a directory for a clone)
    holds a second copy of the sources, which a scan would report as a second
    declaration of every authority. The root's own ``.git`` is not consulted.
    """
    relative = path.relative_to(REPO_ROOT)
    return any(
        (REPO_ROOT / parent / ".git").exists() for parent in relative.parents[:-1]
    )


def rust_sources() -> list[Path]:
    """Every ``.rs`` file this repository owns: build output and nested
    checkouts excluded."""
    return discovered(
        sorted(
            path
            for path in REPO_ROOT.glob("**/*.rs")
            if not any(marker in str(path) for marker in _EXCLUDED_DIRS)
            and not _in_nested_checkout(path)
        ),
        "Rust sources",
    )


def package_modules() -> list[Path]:
    """Every ``.py`` module in the installed ``polars_cv`` package.

    The append-contract guard scans all of them: its first version read only
    ``pipeline.py``, and both real ``_ops`` mutations outside it sailed through.
    """
    return discovered(
        sorted(Path(polars_cv.__file__).parent.rglob("*.py")), "package modules"
    )


def suite_files() -> list[Path]:
    """Every ``.py`` file under ``tests/``, this module and ``conftest`` included.

    The unfiltered set. Guards that police the suite itself — "does anything
    glob directly?" — must see every file, including the ones
    :func:`suite_modules` filters out, or the exclusion becomes a blind spot.
    """
    return discovered(
        sorted(Path(__file__).resolve().parent.rglob("*.py")), "test suite files"
    )


#: Files :func:`suite_modules` holds back, and why. These are the files the
#: conformance guards are *looking for* — the shared fixtures live in the first
#: and the guards themselves in the second — so including them would make every
#: such guard report itself.
SUITE_MODULE_EXCLUSIONS: dict[str, str] = {
    "conftest.py": "holds the shared fixtures the conformance guards look for",
    "test_suite_conformance.py": "holds the guards, so it names every pattern they ban",
}


def suite_modules() -> list[Path]:
    """Test modules that the conformance guards scan for local re-definitions."""
    return discovered(
        [p for p in suite_files() if p.name not in SUITE_MODULE_EXCLUSIONS],
        "test modules",
    )


def example_files() -> list[Path]:
    """Every example script in ``polars-cv/examples/``.

    Nothing executed these for the whole life of the directory, so an example
    could reference a renamed method and stay broken indefinitely. The runner
    that fixes that needs the set to be non-empty to mean anything, which is
    what routing it through here provides.
    """
    return discovered(
        sorted((REPO_ROOT / "polars-cv" / "examples").glob("*.py")), "example files"
    )


def doc_pages() -> list[Path]:
    """Every Markdown page under ``polars-cv/docs/``."""
    return discovered(
        sorted((REPO_ROOT / "polars-cv" / "docs").rglob("*.md")), "documentation pages"
    )


def doc_scripts() -> list[Path]:
    """Every ``.py`` under ``polars-cv/docs/``: what draws the guides' pictures."""
    return discovered(
        sorted((REPO_ROOT / "polars-cv" / "docs").rglob("*.py")),
        "documentation scripts",
    )


def doc_page(relative: str) -> Path:
    """One documentation page, by path relative to ``docs/``.

    Raises rather than returning a missing path: a guard that reads a renamed
    page should fail loudly, not silently check an empty string. Named pages do
    not come from :func:`doc_pages` because the guards below are *about* a
    specific page's content, and finding it absent is a failure rather than an
    empty result.
    """
    path = REPO_ROOT / "polars-cv" / "docs" / relative
    if not path.is_file():
        raise EmptyDiscovery(
            f"documentation page {relative!r} does not exist. If it was renamed, "
            f"update the guard that reads it; if it was deleted, delete the guard."
        )
    return path


def repo_file(relative: str) -> Path:
    """One file, by path relative to the repository root.

    Raises rather than returning a missing path, for the same reason
    :func:`doc_page` does: a guard reading a renamed file should fail loudly
    rather than quietly check an empty string.
    """
    path = REPO_ROOT / relative
    if not path.is_file():
        raise EmptyDiscovery(
            f"{relative!r} does not exist. If it was renamed, update the guard "
            f"that reads it; if it was deleted, delete the guard."
        )
    return path


def benchmark_results() -> list[Path]:
    """The cross-library benchmark results the README's table and figures are
    made from (``benchmarks/results/coco-*.json`` at the repository root)."""
    return discovered(
        sorted((REPO_ROOT / "benchmarks" / "results").glob("coco-*.json")),
        "benchmark results",
    )


def script_files() -> list[Path]:
    """Every ``.py`` under ``polars-cv/scripts/`` and the root ``scripts/``."""
    return discovered(
        sorted(
            [
                *(REPO_ROOT / "polars-cv" / "scripts").glob("*.py"),
                *(REPO_ROOT / "scripts").glob("*"),
            ]
        ),
        "scripts",
    )


def workflow_files() -> list[Path]:
    """Every GitHub Actions workflow under ``.github/workflows/``.

    The build-efficiency guards read these to assert no job triggers the
    release-LTO project build. An empty result would mean the workflow
    directory moved and the guard is checking nothing, so route it through
    :func:`discovered` to raise rather than pass vacuously.
    """
    return discovered(
        sorted((REPO_ROOT / ".github" / "workflows").glob("*.yml")),
        "GitHub Actions workflows",
    )


#: Directory names :func:`repo_files` does not descend into: build output,
#: environments and tool caches, none of which a document can mean by a path.
_PRUNED_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "target",
        "node_modules",
        "site",
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        ".hypothesis",
        ".mypy_cache",
    }
)

#: The hand-written agent documents, by file name, wherever they sit.
AGENT_DOC_NAMES: frozenset[str] = frozenset(
    {"AGENTS.md", "CLAUDE.md", "GLOSSARY.md", "CONTRIBUTING.md"}
)


def repo_files() -> list[Path]:
    """Every file in the checkout, bar build output, caches and nested checkouts.

    What a path written in a document can resolve against. Directories are
    pruned by name (:data:`_PRUNED_DIRS`) before they are entered, so the walk
    never reads ``target/``.
    """
    found: list[Path] = []
    pending = [REPO_ROOT]
    while pending:
        directory = pending.pop()
        for entry in directory.iterdir():
            if entry.is_dir():
                nested = (entry / ".git").exists()
                if entry.name not in _PRUNED_DIRS and not nested:
                    pending.append(entry)
            else:
                found.append(entry)
    return discovered(sorted(found), "repository files")


def agent_docs() -> list[Path]:
    """The hand-written agent documents: every ``AGENTS.md``, and the root
    ``CLAUDE.md``, ``GLOSSARY.md`` and ``CONTRIBUTING.md``."""
    return discovered(
        [path for path in repo_files() if path.name in AGENT_DOC_NAMES],
        "agent documents",
    )
