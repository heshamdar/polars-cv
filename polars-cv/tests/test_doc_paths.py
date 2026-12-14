"""The agent documents cite no file that does not exist.

``_doc_paths.py`` states what is read, how a path resolves and the limits; the
fixtures below pin it on known-bad and known-good snippets.
"""

from __future__ import annotations

import pytest

from tests import _doc_paths as dp
from tests._discovery import REPO_ROOT, agent_docs, repo_files, requires_checkout

pytestmark = pytest.mark.structural

#: Files the documents name on purpose although they are gone, with the reason.
#: A path that resolves again, or that no document cites, must leave this table
#: (``test_every_removed_path_is_still_cited_and_still_gone``).
REMOVED: dict[str, str] = {
    "ops/io.rs": "view-buffer's deleted pipeline-composition layer, listed under "
    "'Removed Subsystems' so it is not reinvented",
    "ops/cost.rs": "view-buffer's deleted cost-reporting subsystem, same list",
    "interop/arrow.rs": "the deleted `arrow_interop` feature, same list",
    "interop/arrow_ffi.rs": "the deleted `arrow_interop` feature, same list",
    "execution/tiling.rs": "the removed tiled execution strategy, kept as a prior "
    "for loop-structure optimisations",
    "graph/source.rs": "GLOSSARY.md's rename table: the old name of graph/decode.rs",
    "graph/sink.rs": "GLOSSARY.md's rename table: the old name of graph/encode.rs",
}


def _files() -> list[str]:
    return [path.relative_to(REPO_ROOT).as_posix() for path in repo_files()]


def _docs() -> dict[str, str]:
    return {
        path.relative_to(REPO_ROOT).as_posix(): path.read_text(encoding="utf-8")
        for path in agent_docs()
    }


@requires_checkout
def test_the_agent_docs_cite_only_files_that_exist() -> None:
    files = _files()
    stale = [
        entry
        for doc, text in _docs().items()
        for entry in dp.unresolved(doc, text, files, REMOVED)
    ]
    assert not stale, (
        "these documents name files that do not exist (renamed or deleted?). "
        "Fix the path, drop the sentence, or, for a deliberate mention of a "
        "removed file, add it to REMOVED in test_doc_paths.py with the reason:\n  "
        + "\n  ".join(stale)
    )


@requires_checkout
def test_every_removed_path_is_still_cited_and_still_gone() -> None:
    """An exemption nothing uses would excuse the next stale path of that name."""
    files = _files()
    docs = _docs()
    still_stale = {
        entry.rsplit("`", 2)[1]
        for doc, text in docs.items()
        for entry in dp.unresolved(doc, text, files)
    }
    unused = sorted(set(REMOVED) - still_stale)
    assert not unused, (
        f"REMOVED lists paths that now resolve or that no document cites: {unused}"
    )


@requires_checkout
def test_the_scan_reads_every_agent_document() -> None:
    """The documents the scan must cover are all found, each citing some path."""
    docs = _docs()
    for expected in ("AGENTS.md", "CLAUDE.md", "polars-cv/src/AGENTS.md"):
        assert expected in docs, f"{expected} was not discovered"
    silent = [doc for doc, text in docs.items() if not dp.cited_paths(text)]
    assert not silent, f"no path was read from {silent}: the reader is broken"


# --- Fixtures: the reader and the resolver -------------------------------------

_TREE = [
    "AGENTS.md",
    "scripts/verify.sh",
    "polars-cv/src/AGENTS.md",
    "polars-cv/src/plan.rs",
    "polars-cv/src/graph/row.rs",
    "polars-cv/tests/test_plan.py",
    "view-buffer/src/execution/plan.rs",
    "view-buffer/AGENTS.md",
]


class TestReader:
    """What the reader takes for a path."""

    @pytest.mark.parametrize(
        ("token", "path"),
        [
            ("graph/row.rs", "graph/row.rs"),
            ("tests/test_plan.py::test_it", "tests/test_plan.py"),
            ("AGENTS.md#canonical-paths", "AGENTS.md"),
            ("src/plan.rs:42", "src/plan.rs"),
            (".pre-commit-config.yaml", ".pre-commit-config.yaml"),
        ],
    )
    def test_a_path_is_read(self, token: str, path: str) -> None:
        assert dp.as_path(token) == path

    @pytest.mark.parametrize(
        "token",
        [
            "Plan.push",
            "plan::step",
            "tests/*.py",
            "kernels/<kind>.rs",
            "*.rs",
            ".py",
            "uv run pytest tests/test_plan.py",
            "https://example.com/a.md",
            "_lib.abi3.so",
            "graph/compiled/",
        ],
    )
    def test_what_is_not_a_path_is_ignored(self, token: str) -> None:
        assert dp.as_path(token) is None

    def test_spans_and_links_are_read_outside_fences(self) -> None:
        text = (
            "See `plan.rs` and [the plugin](polars-cv/src/AGENTS.md#build).\n"
            "```\n`gone.rs` in a fence\n```\n"
            "Then `gone.py`.\n"
        )
        assert dp.cited_paths(text) == [
            (1, "polars-cv/src/AGENTS.md", True),
            (1, "plan.rs", False),
            (5, "gone.py", False),
        ]


class TestResolver:
    """`unresolved` on citations it must report and citations it must not."""

    @pytest.mark.parametrize(
        ("doc", "text"),
        [
            ("AGENTS.md", "`_grouped_scan.py` holds the reasons."),
            ("AGENTS.md", "`polars-cv/src/graph/rows.rs` runs a step."),
            ("AGENTS.md", "`src/graph/plan.rs`: a real name under the wrong path."),
            ("AGENTS.md", "[plugin](src/AGENTS.md): a link is not suffix-matched."),
            ("polars-cv/src/AGENTS.md", "[root](../AGENTS.md) is one level short."),
            ("polars-cv/src/AGENTS.md", "`../../scripts/gone.sh` from here."),
            ("AGENTS.md", "`tests/test_gone.py::test_it` was renamed."),
        ],
    )
    def test_a_path_to_nothing_is_reported(self, doc: str, text: str) -> None:
        assert dp.unresolved(doc, text, _TREE), text

    @pytest.mark.parametrize(
        ("doc", "text"),
        [
            ("AGENTS.md", "`plan.rs`, `graph/row.rs` and `src/plan.rs`."),
            ("AGENTS.md", "[plugin](polars-cv/src/AGENTS.md#build)."),
            ("polars-cv/src/AGENTS.md", "[root](../../AGENTS.md) and `plan.rs`."),
            ("polars-cv/src/AGENTS.md", "`../../scripts/verify.sh` from here."),
            ("view-buffer/AGENTS.md", "`execution/plan.rs`, `test_plan.py`."),
            ("AGENTS.md", "`Plan.push` and `kernels/<kind>.rs` are not paths."),
        ],
    )
    def test_a_path_to_a_file_is_not(self, doc: str, text: str) -> None:
        assert dp.unresolved(doc, text, _TREE) == []

    def test_a_removed_path_is_excused_by_name_only(self) -> None:
        text = "`ops/io.rs` was deleted; `ops/cost.rs` too."
        assert dp.unresolved("AGENTS.md", text, _TREE, ["ops/io.rs"]) == [
            "AGENTS.md:1: `ops/cost.rs`"
        ]
