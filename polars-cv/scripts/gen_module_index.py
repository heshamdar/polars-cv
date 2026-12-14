#!/usr/bin/env python
"""Generate ``MODULES.md``, the index of every module, from the modules' own doc headers.

What a module is for is stated once, in the module: the first paragraph of a
Rust file's leading ``//!`` block, or of a Python module's docstring. The
first sentence of that paragraph is the module's one-line summary. This script
collects the summaries into ``MODULES.md`` at the repository root, so the agent
docs point at one generated list instead of each restating a hand-written
module table (the tables it replaced had drifted: thirteen plugin modules
appeared in none of them).

The module set is every ``.rs`` under the three crates' ``src/`` and every
``.py`` in the ``polars_cv`` package. A file whose head carries the generators'
"Do not edit by hand" notice is marked with the script that writes it.

``tests/test_module_index.py`` holds the two halves together: every module has
a header whose first sentence passes :func:`summary_problems`, and the committed
``MODULES.md`` is what :func:`generate` produces.

Limits: the first sentence is found textually (the first ``.``, ``?`` or ``!``
outside backticks that is followed by whitespace and is not one of
:data:`_ABBREVIATIONS`), so an unlisted abbreviation cuts a summary short; and
the checks are about form (present, a sentence, not a placeholder or the file's
own name), not truth.

Usage::

    python scripts/gen_module_index.py           # (re)write MODULES.md
    python scripts/gen_module_index.py --check   # exit 1 if it is stale
"""

from __future__ import annotations

import ast
import re
import sys
from dataclasses import dataclass
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
_OUT_PATH = _REPO_ROOT / "MODULES.md"

#: The indexed trees, in the order they are listed: (heading, root, suffix).
ROOTS: tuple[tuple[str, str, str], ...] = (
    ("Python package: `polars_cv`", "polars-cv/python/polars_cv", ".py"),
    ("Rust plugin: `polars-cv`", "polars-cv/src", ".rs"),
    ("Proc macros: `polars-cv-macros`", "polars-cv-macros/src", ".rs"),
    ("Kernel library: `view-buffer`", "view-buffer/src", ".rs"),
)

#: A summary shorter than this many words says nothing a filename does not.
MIN_WORDS = 3
#: A summary longer than this is a paragraph, not a one-line summary.
MAX_CHARS = 320

#: Words whose trailing ``.`` does not end a sentence.
_ABBREVIATIONS: tuple[str, ...] = ("e.g", "i.e", "cf", "vs", "etc", "viz")

#: What may close a sentence after its terminator: `(like this.)`, `**bold.**`.
_CLOSERS = ")\"'*_"
_PLACEHOLDER = re.compile(r"\b(TODO|FIXME|XXX|TBD)\b|^\W*$")
_GENERATOR = re.compile(r"scripts/(gen_\w+\.py)")
_RST_ROLE = re.compile(r":[a-z]+:`~?([^`]+)`")
_RUST_LINK = re.compile(r"\[(`[^`]+`)\](?!\()")


@dataclass(frozen=True)
class Module:
    """One indexed module: where it is and what its header says."""

    path: str
    """Repository-relative path, ``/``-separated."""
    paragraph: str | None
    """The header's first paragraph on one line; ``None`` if there is no header."""
    generated_by: str | None
    """The generator script named by a "Do not edit by hand" head, if any."""

    @property
    def summary(self) -> str:
        """The first sentence of the header's first paragraph."""
        return first_sentence(self.paragraph or "")


def rust_header(source: str) -> str | None:
    """The first paragraph of a Rust file's leading ``//!`` block.

    The block must open the file: only blank lines may come before it.
    """
    lines: list[str] = []
    for line in source.splitlines():
        stripped = line.strip()
        if stripped.startswith("//!"):
            text = stripped[3:].strip()
            if not text and lines:
                break
            if text:
                lines.append(text)
        elif stripped or lines:
            break
    return _one_line(" ".join(lines)) if lines else None


def python_header(source: str) -> str | None:
    """The first paragraph of a Python module's docstring."""
    doc = ast.get_docstring(ast.parse(source))
    if not doc or not doc.strip():
        return None
    return _one_line(doc.strip().split("\n\n", 1)[0])


def _one_line(paragraph: str) -> str:
    """A paragraph as one line of Markdown: reST and rustdoc markup dropped."""
    text = " ".join(paragraph.split())
    text = _RST_ROLE.sub(r"`\1`", text)
    text = text.replace("``", "`")
    return _RUST_LINK.sub(r"\1", text)


def first_sentence(paragraph: str) -> str:
    """The paragraph up to its first sentence end, or all of it if it has none."""
    ticked = False
    for i, ch in enumerate(paragraph):
        if ch == "`":
            ticked = not ticked
        if ticked or ch not in ".?!":
            continue
        rest = paragraph[i + 1 :]
        closers = len(rest) - len(rest.lstrip(_CLOSERS))
        after = rest[closers:]
        if after and not after[0].isspace():
            continue
        if ch == "." and paragraph[:i].lower().endswith(_ABBREVIATIONS):
            continue
        return paragraph[: i + 1 + closers]
    return paragraph


def summary_problems(path: str, paragraph: str | None) -> list[str]:
    """Why a module's header does not give a usable summary; empty if it does.

    Args:
        path: The module's path, for the bare-filename check.
        paragraph: The header's first paragraph, or ``None`` for no header.
    """
    if paragraph is None:
        return ["has no module doc header"]
    summary = first_sentence(paragraph)
    if _PLACEHOLDER.search(summary):
        return ["its summary is empty or a placeholder"]
    problems: list[str] = []
    if summary.startswith("#"):
        problems.append("its summary is a heading, not a sentence")
    if not summary.rstrip(_CLOSERS).endswith((".", "?", "!")):
        problems.append("its first paragraph does not end a sentence")
    words = re.findall(r"[A-Za-z0-9_]+", summary)
    stem = Path(path).stem.strip("_").lower()
    named = {w.lower().strip("_") for w in words} - {"the", "a", "module", "rs", "py"}
    if named <= {stem, *stem.split("_")}:
        problems.append("its summary only restates the file's name")
    elif len(words) < MIN_WORDS:
        problems.append(f"its summary is under {MIN_WORDS} words")
    if len(summary) > MAX_CHARS:
        problems.append(f"its summary is over {MAX_CHARS} characters")
    return problems


def _generated_by(source: str) -> str | None:
    head = "\n".join(source.splitlines()[:40])
    if "Do not edit by hand" not in head:
        return None
    match = _GENERATOR.search(head)
    return match.group(1) if match else None


def modules(root: Path = _REPO_ROOT) -> dict[str, list[Module]]:
    """Every indexed module, by the heading of its tree, sorted by directory then name.

    Raises:
        AssertionError: If a tree holds no module, which means the layout moved
            and the index would silently lose a crate.
    """
    found: dict[str, list[Module]] = {}
    for heading, tree, suffix in ROOTS:
        paths = sorted(
            (
                p
                for p in (root / tree).rglob(f"*{suffix}")
                if "__pycache__" not in p.parts
            ),
            key=lambda p: (p.parent.as_posix(), p.name),
        )
        assert paths, f"no {suffix} modules under {tree}: the layout moved"
        entries = []
        for path in paths:
            source = path.read_text(encoding="utf-8")
            header = rust_header(source) if suffix == ".rs" else python_header(source)
            entries.append(
                Module(path.relative_to(root).as_posix(), header, _generated_by(source))
            )
        found[heading] = entries
    return found


def generate(root: Path = _REPO_ROOT) -> str:
    """The text of ``MODULES.md``."""
    out = [
        "# Modules",
        "",
        "<!-- Generated by polars-cv/scripts/gen_module_index.py. Do not edit by hand. -->",
        "",
        "Every module and what it is for, read from the module's own doc header: the",
        "first sentence of a Rust file's leading `//!` block or of a Python module's",
        "docstring. This file is generated. To change a line, edit the header in the",
        "module, then run (from `polars-cv/`):",
        "",
        "```bash",
        "python scripts/gen_module_index.py",
        "```",
        "",
        "`polars-cv/tests/test_module_index.py` fails if this file is stale or a module",
        "has no usable header. The rest of each header (in the file) says more.",
    ]
    for (heading, tree, _), entries in zip(ROOTS, modules(root).values()):
        out += ["", f"## {heading}"]
        directory = None
        for module in entries:
            parent = module.path.rsplit("/", 1)[0]
            if parent != directory:
                directory = parent
                out += ["", f"### `{parent}/`", ""]
            name = module.path.rsplit("/", 1)[1]
            summary = module.summary or "(no doc header)"
            if module.generated_by:
                summary += f" (Generated by `scripts/{module.generated_by}`.)"
            out.append(f"- [`{name}`]({module.path}): {summary}")
        assert tree in entries[0].path
    return "\n".join(out) + "\n"


def main(argv: list[str]) -> int:
    """Write ``MODULES.md``, or with ``--check`` report whether it is current."""
    text = generate()
    if "--check" in argv:
        if not _OUT_PATH.exists() or _OUT_PATH.read_text(encoding="utf-8") != text:
            print("MODULES.md is out of date. Run: python scripts/gen_module_index.py")
            return 1
        return 0
    _OUT_PATH.write_text(text, encoding="utf-8")
    print(f"wrote {_OUT_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
