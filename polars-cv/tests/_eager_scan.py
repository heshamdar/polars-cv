"""Eager queries of the plugin, read off the code.

``tests/_eager.py`` refuses an eager plugin query where it runs. This finds the
ones that do not run there: in the examples of the guides and the docstrings,
in the example and helper scripts, in the programs tests hand to a child
process, and in tests no lane runs (``network``) or that raise before the query
does.

:func:`eager_queries` reports each call of a frame method that takes a plugin
expression on something not known to be lazy. Known to be lazy is what comes
from ``pl.LazyFrame``, ``pl.scan_*`` or ``.lazy()``, followed through names and
method chains, what is annotated ``pl.LazyFrame``, and the name ``lf`` where the
code does not bind it, as the guides call every lazy frame. An eager call
somebody wants stands in a test's ``eager_call(why)`` or, outside of one, says so
where the frame is made or queried: ``# eager: <why>``.

Limits: one namespace per page or program, read top to bottom, so a name is
what it was last bound to above. A plugin expression is recognised by the
plugin's namespaces and by ``sink``, or by a name bound to one; one that only a
function builds (``contour_from_coords(...)``) is not.
"""

from __future__ import annotations

import ast
import re
import textwrap
from collections.abc import Iterable, Iterator

from ._doc_tables import python_fences

#: Frame methods that run the expressions they are given.
_QUERIES = frozenset(
    "select select_seq with_columns with_columns_seq filter remove sort top_k "
    "bottom_k unique group_by agg join join_where pivot".split()
)
#: What only a plugin expression has: its namespaces, and a pipeline's sink.
_PLUGIN = frozenset({"cv", "contour", "point", "bbox", "sink"})
#: What a name or an expression of the code is, as far as this module cares:
#: ``None`` if it cannot tell, which is no reason to trust it.
_LAZY, _EAGER, _WANTED = "a lazy frame", "an eager frame", "an eager frame, wanted"
_EXPR, _OTHER = "a plugin expression", "no frame"
_REASON = re.compile(r"# eager: \S")

Names = dict[str, "str | None"]


class _Reader(ast.NodeVisitor):
    def __init__(self, names: Names, lines: list[str]) -> None:
        self.names, self.lines = names, lines
        self.found: list[int] = []

    def _says_why(self, node: ast.expr | ast.stmt) -> bool:
        """Whether *node*, or a comment line above it, says ``# eager: <why>``."""
        lines = self.lines[node.lineno - 1 : node.end_lineno]
        above = self.lines[node.lineno - 2] if node.lineno > 1 else ""
        if above.lstrip().startswith("#"):
            lines.append(above)
        return any(map(_REASON.search, lines))

    def _kind(self, node: ast.expr) -> str | None:
        if isinstance(node, ast.Name):
            return self.names.get(node.id)
        if isinstance(node, (ast.Attribute, ast.Subscript)):
            return self._kind(node.value)
        if isinstance(node, (ast.Constant, ast.BinOp, ast.Compare, ast.JoinedStr)):
            return _OTHER
        if not isinstance(node, ast.Call):
            return None
        func = node.func
        if isinstance(func, ast.Name):
            if func.id == "tall":  # tests/_rows.py: the frame it is given, repeated
                return self._kind(node.args[0])
            return self.names.get(f"{func.id}()")
        if not isinstance(func, ast.Attribute):
            return None
        owner = func.value.id if isinstance(func.value, ast.Name) else ""
        if owner == "pl":
            if func.attr == "LazyFrame" or func.attr.startswith("scan_"):
                return _LAZY
            if func.attr == "DataFrame" or func.attr.startswith(("read_", "from_")):
                return _EAGER
            return None if func.attr == "concat" else _OTHER  # an expression
        if owner in ("self", "cls"):
            return self.names.get(f"{func.attr}()")
        if func.attr in ("lazy", "collect"):
            return _LAZY if func.attr == "lazy" else _EAGER
        return self._kind(func.value)

    def _is_plugin(self, node: ast.AST) -> bool:
        return any(
            (isinstance(n, ast.Attribute) and n.attr in _PLUGIN)
            or (isinstance(n, ast.Name) and self.names.get(n.id) == _EXPR)
            for n in ast.walk(node)
        )

    def visit_Call(self, node: ast.Call) -> None:
        func = node.func
        if (
            isinstance(func, ast.Attribute)
            and func.attr in _QUERIES
            and self._kind(func.value) in (_EAGER, None)
            and any(map(self._is_plugin, [*node.args, *node.keywords]))
            and not self._says_why(node)
        ):
            self.found.append(node.lineno)
        self.generic_visit(node)

    def _bind(self, target: ast.expr, value: ast.expr, kind: str | None) -> None:
        if kind not in (_LAZY, _EAGER, _WANTED) and self._is_plugin(value):
            kind = _EXPR
        for n in ast.walk(target):
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
                self.names[n.id] = kind

    def visit_Assign(self, node: ast.Assign | ast.AnnAssign) -> None:
        self.generic_visit(node)
        if node.value is None:
            return
        kind = self._kind(node.value)
        if kind == _EAGER and self._says_why(node):
            kind = _WANTED
        for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
            self._bind(target, node.value, kind)

    visit_AnnAssign = visit_Assign

    def visit_For(self, node: ast.For) -> None:
        self._bind(node.target, node.iter, None)
        self.generic_visit(node)

    def visit_With(self, node: ast.With) -> None:
        before = len(self.found)
        self.generic_visit(node)
        if any("eager_call(" in ast.unparse(item) for item in node.items):
            del self.found[before:]

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        outer = self.names
        self.names = dict(outer)
        for arg in ast.walk(node.args):
            if isinstance(arg, ast.arg):
                self.names[arg.arg] = _annotated(arg.annotation)
        self.generic_visit(node)
        self.names = outer


def _annotated(annotation: ast.expr | None) -> str | None:
    if annotation is None:
        return None
    text = ast.unparse(annotation)
    return _LAZY if "LazyFrame" in text else _EAGER if "DataFrame" in text else _OTHER


def eager_queries(*blocks: str) -> list[str]:
    """The first line of each unexplained eager plugin query in *blocks*.

    The blocks of one page or docstring share their names, as a reader reads
    them. A block that is not Python raises, so none drops out unread.
    """
    names: Names = {"lf": _LAZY, "_plugin": _EXPR}
    found: list[str] = []
    for block in blocks:
        source = textwrap.dedent(block)
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                names[f"{node.name}()"] = _annotated(node.returns)
        reader = _Reader(names, source.splitlines())
        reader.visit(tree)
        found += [reader.lines[line - 1].strip() for line in reader.found]
    return found


def _strings(source: str) -> Iterator[str]:
    """Every string in *source*; an f-string with ``_`` for each value."""
    pending: list[ast.AST] = [ast.parse(source)]
    while pending:
        node = pending.pop()
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            yield node.value
        elif isinstance(node, ast.JoinedStr):
            parts = (
                v.value if isinstance(v, ast.Constant) else "_" for v in node.values
            )
            yield "".join(map(str, parts))
        else:
            pending += ast.iter_child_nodes(node)


def docstring_blocks(source: str) -> Iterator[list[str]]:
    """The examples of each docstring in a module: ``>>>`` lines and fences."""
    for text in _strings(source):
        blocks = [b for b in python_fences(text) if ">>>" not in b]
        if ">>>" in text:
            lines = [line.strip() for line in text.splitlines()]
            blocks.append("\n".join(x[4:] for x in lines if x[:3] in (">>>", "...")))
        if blocks:
            yield blocks


def child_programs(source: str) -> Iterable[str]:
    """The programs a test module holds as strings, for another interpreter."""
    imports_polars = re.compile(r"^\s*import\b.*\bpolars\b", re.M)
    return [s for s in _strings(source) if "\n" in s and imports_polars.search(s)]
