"""Every module documents itself, and ``MODULES.md`` is generated from that.

What a module is for has one authority: its own doc header (a Rust file's
leading ``//!`` block, a Python module's docstring). ``scripts/gen_module_index.py``
collects each header's first sentence into the repository's ``MODULES.md``, which
the agent docs point at instead of restating module tables by hand.

The guards hold the two ends: a module without a usable header fails, and so
does a committed index that is not what the generator produces. The header
checks are about form, as the generator's docstring says; the fixtures below
pin them on known-bad and known-good headers.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

import polars_cv
from tests._discovery import REPO_ROOT, package_modules, requires_checkout, rust_sources

pytestmark = pytest.mark.structural


def _generator() -> ModuleType:
    """``scripts/gen_module_index.py``, imported by path (``scripts/`` is no package)."""
    name = "gen_module_index"
    if name in sys.modules:
        return sys.modules[name]
    path = REPO_ROOT / "polars-cv" / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None, f"cannot load {path}"
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # its dataclass resolves annotations through here
    spec.loader.exec_module(module)
    return module


gen = _generator()


@requires_checkout
def test_every_module_has_a_doc_header_that_summarises_it() -> None:
    """A module's first header sentence is its line in ``MODULES.md``."""
    problems = [
        f"{module.path}: {problem}"
        for entries in gen.modules().values()
        for module in entries
        for problem in gen.summary_problems(module.path, module.paragraph)
    ]
    assert not problems, (
        "these modules do not say what they are for. Open each with a doc header "
        "(`//!` in Rust, the module docstring in Python) whose first sentence is "
        "a one-line summary, then run `python scripts/gen_module_index.py`:\n  "
        + "\n  ".join(problems)
    )


@requires_checkout
def test_the_index_lists_every_module_discovery_finds() -> None:
    """The generator's own walk is checked against the suite's discovery.

    The generator cannot import ``tests._discovery`` (it is stdlib-only and runs
    without the package), so it finds its files itself; this holds that walk to
    the independent one, both ways, so a moved tree cannot empty the index.
    """
    indexed = {m.path for entries in gen.modules().values() for m in entries}
    trees = tuple(tree + "/" for _, tree, suffix in gen.ROOTS if suffix == ".rs")
    rust = {
        rel
        for path in rust_sources()
        if (rel := path.relative_to(REPO_ROOT).as_posix()).startswith(trees)
    }
    package = Path(polars_cv.__file__).parent
    python = {
        f"polars-cv/python/polars_cv/{path.relative_to(package).as_posix()}"
        for path in package_modules()
    }
    assert indexed == rust | python, (
        f"indexed but not discovered: {sorted(indexed - rust - python)}; "
        f"discovered but not indexed: {sorted((rust | python) - indexed)}"
    )


@requires_checkout
def test_modules_md_is_current() -> None:
    """``MODULES.md`` must be what ``gen_module_index.py`` produces."""
    committed = REPO_ROOT / "MODULES.md"
    assert committed.exists(), (
        "MODULES.md is missing; run python scripts/gen_module_index.py"
    )
    assert committed.read_text(encoding="utf-8") == gen.generate(), (
        "MODULES.md is out of date (a module doc header changed, or a module was "
        "added or removed). Run: python scripts/gen_module_index.py"
    )


# --- Fixtures: the header reader and the summary check -------------------------


class TestHeaderReader:
    """What counts as a module's header, and its first sentence."""

    def test_a_rust_header_is_the_leading_inner_doc_block(self) -> None:
        source = "\n//! One thing.\n//! More of it.\n//!\n//! Detail.\n\nuse x;\n"
        assert gen.rust_header(source) == "One thing. More of it."

    @pytest.mark.parametrize(
        "source",
        [
            "use x;\n//! Too late.\n",
            "/// An item's doc, not the module's.\nfn f() {}\n",
            "// A plain comment.\nfn f() {}\n",
            "#![allow(dead_code)]\n//! After an attribute.\n",
            "",
        ],
    )
    def test_a_rust_file_that_does_not_open_with_one_has_none(
        self, source: str
    ) -> None:
        assert gen.rust_header(source) is None

    def test_a_python_header_is_the_docstrings_first_paragraph(self) -> None:
        source = '# generated\n"""\n``Thing``: what\nit does.\n\nDetail.\n"""\nx = 1\n'
        assert gen.python_header(source) == "`Thing`: what it does."

    @pytest.mark.parametrize("source", ["x = 1\n", '""""""\n', "# only a comment\n"])
    def test_a_python_module_without_a_docstring_has_none(self, source: str) -> None:
        assert gen.python_header(source) is None

    @pytest.mark.parametrize(
        ("paragraph", "sentence"),
        [
            ("One. Two.", "One."),
            ("Reads `a.b. c` whole. Then more.", "Reads `a.b. c` whole."),
            ("Ops (e.g. blur) and more. Next.", "Ops (e.g. blur) and more."),
            ("See `plan.rs` for it. Next.", "See `plan.rs` for it."),
            ("The rule: **the one way in.** Detail.", "The rule: **the one way in.**"),
            ("No terminator here", "No terminator here"),
            ("Is it one? Yes.", "Is it one?"),
        ],
    )
    def test_the_first_sentence(self, paragraph: str, sentence: str) -> None:
        assert gen.first_sentence(paragraph) == sentence

    def test_a_generated_file_names_its_generator(self) -> None:
        marked = "# Generated by scripts/gen_ops.py. Do not edit by hand.\n"
        assert gen._generated_by(marked) == "gen_ops.py"
        assert gen._generated_by("# Run scripts/gen_ops.py to refresh.\n") is None


class TestSummaryCheck:
    """`summary_problems` on headers it must reject and headers it must not."""

    @pytest.mark.parametrize(
        ("path", "paragraph", "reason"),
        [
            ("src/plan.rs", None, "no module doc header"),
            ("src/plan.rs", "TODO.", "placeholder"),
            ("src/plan.rs", "TODO: describe the planner properly.", "placeholder"),
            ("src/plan.rs", "...", "placeholder"),
            ("src/plan.rs", "plan.rs.", "restates the file's name"),
            ("src/plan.rs", "The plan module.", "restates the file's name"),
            ("pkg/_graph_viz.py", "Graph viz.", "restates the file's name"),
            ("src/plan.rs", "Planner types.", "under 3 words"),
            ("src/plan.rs", "The planner and its step", "does not end a sentence"),
            ("src/plan.rs", "# The planner and its step.", "a heading"),
            ("src/plan.rs", "The planner " + "and more " * 40 + "too.", "over 320"),
        ],
    )
    def test_a_header_that_says_nothing_is_reported(
        self, path: str, paragraph: str | None, reason: str
    ) -> None:
        problems = gen.summary_problems(path, paragraph)
        assert any(reason in problem for problem in problems), problems

    @pytest.mark.parametrize(
        ("path", "paragraph"),
        [
            ("src/plan.rs", "The planner: a pipeline's `Plan` and its step."),
            ("src/plan.rs", "The planner and its step. TODO is not in sentence one."),
            ("kernels/blur.rs", "Separable Gaussian blur."),
            ("core/map.rs", "Running a map: **the one traversal of a kernel.**"),
            ("pkg/_this.py", "`this`: op parameters derived from the buffer."),
            ("src/row.rs", "One row's node outputs, and how a step runs."),
        ],
    )
    def test_a_real_summary_passes(self, path: str, paragraph: str) -> None:
        assert gen.summary_problems(path, paragraph) == []
