"""File paths the agent documents cite, resolved against the tree.

A hand-written document that names a file goes stale when the file is renamed
or deleted, and nothing notices: the root ``AGENTS.md`` cited a
``_grouped_scan.py`` and ``CLAUDE.md`` a ``test_metric_fixes.py`` long after
both were gone. :func:`unresolved` reports every such path
(``test_doc_paths.py``).

What is read: inline code spans and Markdown link targets, outside fenced code
blocks. A token is a path when it is made of path characters only and ends in
one of :data:`EXTENSIONS`; a trailing ``::name``, ``#anchor`` or ``:line`` is
dropped first.

How a path resolves:

- A **link target** is relative to the document's directory, as a renderer
  reads it, and must be exactly a file.
- A **code span** resolves if it names a file relative to the document's
  directory, or is a trailing part of some file's path (``graph/row.rs``
  matches ``polars-cv/src/graph/row.rs``). A bare file name therefore resolves
  if any file in the repository has that name. The documents write paths
  relative to the crate under discussion, the repository root and
  ``polars-cv/`` interchangeably, so no single base would do.

Limits: a bare name deleted from one crate while another keeps a file of the
same name still resolves; fenced blocks (commands, directory trees) are not
read; a path with a glob, a placeholder (``<kind>``) or a space is not a path.
Deliberate mentions of a file that no longer exists go in
``test_doc_paths.REMOVED`` with the reason.
"""

from __future__ import annotations

import posixpath
import re
from collections.abc import Iterable, Mapping

#: Suffixes that make a token a repository file path.
EXTENSIONS: frozenset[str] = frozenset(
    {".rs", ".py", ".md", ".toml", ".yml", ".yaml", ".sh", ".json"}
)

_CODE = re.compile(r"`([^`\n]+)`")
_LINK = re.compile(r"\]\(([^)\s]+)\)")
_PATH = re.compile(r"^[\w.@/-]+$")
_LINE_SUFFIX = re.compile(r":\d+(?:-\d+)?$")


def as_path(token: str) -> str | None:
    """The file path a cited token names, or ``None`` if it is not one."""
    token = token.split("::", 1)[0].split("#", 1)[0]
    token = _LINE_SUFFIX.sub("", token)
    if not _PATH.match(token) or token.startswith(("http", "/")):
        return None
    if posixpath.splitext(token)[1] not in EXTENSIONS:
        return None
    return token


def cited_paths(markdown: str) -> list[tuple[int, str, bool]]:
    """Every path a document cites: ``(line number, path, is a link target)``."""
    cited: list[tuple[int, str, bool]] = []
    fenced = False
    for number, line in enumerate(markdown.splitlines(), start=1):
        if line.lstrip().startswith(("```", "~~~")):
            fenced = not fenced
            continue
        if fenced:
            continue
        for pattern, is_link in ((_LINK, True), (_CODE, False)):
            for token in pattern.findall(line):
                path = as_path(token)
                if path is not None:
                    cited.append((number, path, is_link))
    return cited


def _by_name(files: Iterable[str]) -> dict[str, list[str]]:
    index: dict[str, list[str]] = {}
    for path in files:
        index.setdefault(posixpath.basename(path), []).append(path)
    return index


def resolves(path: str, doc: str, files: Mapping[str, list[str]], link: bool) -> bool:
    """Whether a cited path names a file.

    Args:
        path: The cited path.
        doc: The citing document's repository-relative path.
        files: Every repository file's relative path, by base name.
        link: Whether the path is a link target (resolved strictly).
    """
    candidates = files.get(posixpath.basename(path), [])
    local = posixpath.normpath(posixpath.join(posixpath.dirname(doc), path))
    if local in candidates:
        return True
    if link or ".." in path.split("/"):
        return False
    path = posixpath.normpath(path)
    return any(f == path or f.endswith("/" + path) for f in candidates)


def unresolved(
    doc: str, markdown: str, files: Iterable[str], removed: Iterable[str] = ()
) -> list[str]:
    """The paths a document cites that name no file, as ``doc:line: `path```.

    Args:
        doc: The document's repository-relative path.
        markdown: Its text.
        files: Every repository file's relative path.
        removed: Paths cited deliberately although the file is gone.
    """
    index = _by_name(files)
    exempt = set(removed)
    return [
        f"{doc}:{number}: `{path}`"
        for number, path, link in cited_paths(markdown)
        if path not in exempt and not resolves(path, doc, index, link)
    ]
