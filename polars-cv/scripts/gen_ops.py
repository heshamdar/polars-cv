#!/usr/bin/env python
"""Generate ``_ops_generated.py`` from the typed op catalogue, and
``_lazy_forwarders.py`` from the ``Pipeline`` built on it.

The catalogue (``tests/golden/op_catalog.json``) is emitted by the Rust op
definitions in ``src/catalog/`` and pinned there by the Rust test
``catalog_matches_the_committed_file``; this script reads that file, never the
compiled extension, so it runs without a build. It writes:

- one ``str`` enum per registered Rust enum (``tests/golden/enum_catalog.json``,
  pinned by ``enum_catalog_matches_the_committed_file``), bar
  ``NOT_GENERATED``, docstring and spellings from the ``named_variants!``
  invocation;
- ``SourceFormat``/``SinkFormat``: the source and sink formats, from
  ``tests/golden/io_catalog.json`` (the
  Rust ``formats`` registry, pinned by ``io_catalog_matches_the_committed_file``);
- ``TYPED_OPS``: the op names that cross the wire in the typed form;
- ``SOURCE_FIELDS``: each ``source()`` keyword's field type, the union of the
  source formats' fields, which ``Pipeline._with_source`` encodes by;
- ``OP_FIELDS``: each typed op's field types, which the builder's one encoder
  (``Pipeline._append_typed``) reads;
- ``_OpsMixin``: ``source()``, from ``io_catalog.json`` (every typed source
  field as a keyword, the ``Source`` family's doc as its docstring), and one
  builder method per op (``_``-prefixed for an internal op
  that hand-written sugar wraps), with the signature, defaults
  and docstring the Rust definition declares. ``Pipeline`` inherits it. A
  ``lazy_only`` op (one combining this expression with other graph nodes) has
  no ``Pipeline`` method: its builder is ``LazyPipelineExpr``'s, which owns the
  graph wiring;
- ``_LazyOpsMixin``: that lazy method, for every ``lazy_only`` op: its node
  fields positional ``LazyPipelineExpr`` operands, every other field
  keyword-only with the type and default a ``Pipeline`` method would have,
  all built by ``LazyPipelineExpr._node_op``. A ``mask_of`` op (the masked
  form of a public op, ``reduce_masked`` of ``reduce``) has no method of its
  own: its base op's lazy method is generated here instead, with a ``mask=``
  keyword that appends the masked op, and generation fails unless the two
  ops' fields agree. ``LazyPipelineExpr`` inherits it;
- ``_ContourOpsMixin``, ``_PointOpsMixin``, ``_BBoxOpsMixin``: every
  ``.contour``/``.point``/``.bbox`` accessor method, from
  ``tests/golden/geom_catalog.json`` (the Rust ``namespaces::fns`` definitions, pinned
  by ``geom_catalog_matches_the_committed_file``), each one call of the
  namespace's ``_call``.

Then, into ``_lazy_forwarders.py``, ``_LazyForwardersMixin``: one
``LazyPipelineExpr`` method per chainable ``Pipeline`` method (generated or
hand-written sugar alike), with its signature, applying it to the
expression's continuation. That half imports the package (pure Python, so
still no build) to read the ``Pipeline`` the first half defines.

Usage::

    python scripts/gen_ops.py            # (re)write the module
    python scripts/gen_ops.py --check    # exit 1 if it is stale
"""

from __future__ import annotations

import json
import re
import sys
import textwrap
from pathlib import Path
from typing import Any

_PKG = Path(__file__).resolve().parents[1]
CATALOG = _PKG / "tests" / "golden" / "op_catalog.json"
IO_CATALOG = _PKG / "tests" / "golden" / "io_catalog.json"
ENUM_CATALOG = _PKG / "tests" / "golden" / "enum_catalog.json"
PASS_CATALOG = _PKG / "tests" / "golden" / "pass_catalog.json"
GEOM_CATALOG = _PKG / "tests" / "golden" / "geom_catalog.json"

#: The geometry namespaces, in the order their mixins are written: the Rust
#: namespace key and the generated mixin's class name.
GEOM_NAMESPACES = (
    ("contour", "_ContourOpsMixin"),
    ("point", "_PointOpsMixin"),
    ("bbox", "_BBoxOpsMixin"),
)

#: Registered enums with no generated Python class, and why. Every other enum
#: in the catalogue becomes a ``str`` enum here, so a new registered enum gets
#: its Python class by being registered.
NOT_GENERATED = {
    # Python exposes the binary ops as LazyPipelineExpr methods, not an enum.
    "BinaryOp": "the binary ops are methods",
    # `.sink(dtype=)` passes the keyword through; the typed sink validates it.
    "SinkDType": "validated by the typed sink",
    # Generated as `This`'s properties instead (`this_class`).
    "ThisAttr": "the attributes of `this`",
    # Generated as `THIS_OPERATORS`, the spellings `_this.ThisExpr` builds.
    "ThisOp": "the operators of `this` expressions",
}
OUTPUT = _PKG / "python" / "polars_cv" / "_ops_generated.py"
FORWARDERS = _PKG / "python" / "polars_cv" / "_lazy_forwarders.py"

_SCRIPTS = Path(__file__).resolve().parent
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

from _format import ruff_format  # noqa: E402


def _load_by_path(stem: str) -> Any:
    """``polars_cv/<stem>.py`` by path, without importing the package (whose
    generated modules this script writes)."""
    import importlib.util

    path = _PKG / "python" / "polars_cv" / f"{stem}.py"
    spec = importlib.util.spec_from_file_location(f"_polars_cv{stem}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


#: The one ``Domain:`` renderer, shared with the hand-written sugar.
_domains = _load_by_path("_domains")
#: The graph-scope passes Python declares, ahead of Rust's in ``PASS_CATALOG``.
_graph_passes = _load_by_path("_graph_passes")

_HEADER = '''\
# This file is generated by scripts/gen_ops.py from tests/golden/op_catalog.json,
# io_catalog.json, enum_catalog.json, pass_catalog.json and geom_catalog.json. Do not edit by hand: change the Rust
# definition (src/catalog/, src/formats/, src/namespaces/fns.rs), re-bless the catalogues
# (POLARS_CV_BLESS=1 cargo test -p polars-cv catalog_matches), then rerun the
# generator.
"""Builder methods generated from the typed op catalogue."""

from __future__ import annotations

{imports}
'''

#: Python annotation per catalogue scalar type, (per-row, literal).
_SCALAR = {
    "int": ("IntOrExpr", "int"),
    "float": ("FloatOrExpr", "float"),
    # A float that may be infinite (``naming::Bound``): a histogram edge.
    "bound": ("FloatOrExpr", "float"),
    "bool": ("BoolOrExpr", "bool"),
    "str": ("str", "str"),
}

#: A pipeline op's per-row numeric parameter whose type takes ``this``
#: (the catalogue's ``this``, Rust's ``WireScalar::TAKES_THIS``) is annotated
#: to take ``this`` arithmetic (``polars_cv.ThisExpr``) too, when the op reads
#: a buffer, which a source or a geometry function has none of.
_OP_SCALAR = {"IntOrExpr": "IntOrThisOrExpr", "FloatOrExpr": "FloatOrThisOrExpr"}

#: Docstring width, less the method body's eight-space indent.
_DOC_WIDTH = 88 - 8

#: Docstring section headers the generated ``Args:`` block goes before.
_SECTION = re.compile(r"^(Example|Examples|Returns|Raises|Note|Notes|Warning):\s*$")


def annotation(ty: dict[str, Any], *, op: bool = False) -> str:
    """The Python annotation for a catalogue field type; *op* for the field of
    a pipeline op that reads a buffer, whose numeric per-row parameters also
    take ``this``."""
    kind = ty["kind"]
    if kind == "scalar":
        if ty.get("variants"):
            return "str | pl.Expr" if ty["per_row"] else "str"
        per_row, literal = _SCALAR[ty["py"]]
        if op and ty["this"]:
            per_row = _OP_SCALAR[per_row]
        return per_row if ty["per_row"] else literal
    if kind == "optional":
        return f"{annotation(ty['inner'], op=op)} | None"
    if kind in ("array", "list"):
        return f"Sequence[{annotation(ty['inner'], op=op)}]"
    if kind == "one_of":
        return " | ".join(annotation(option, op=op) for option in ty["options"])
    if kind == "column":
        return "pl.Expr"
    if kind == "node":
        return "LazyPipelineExpr"
    if kind == "map":
        # The one map field is `source(cloud_options=)`.
        return "CloudOptions | dict[str, Any]"
    msg = f"unknown catalogue type kind {kind!r}"
    raise ValueError(msg)


def _default(field: dict[str, Any]) -> str | None:
    if "default" in field:
        return repr(field["default"])
    if field["type"]["kind"] == "optional":
        return "None"
    return None


def _indent(text: str, prefix: str) -> str:
    return "\n".join(prefix + line if line.strip() else "" for line in text.split("\n"))


def docstring(op: dict[str, Any], returns: str | None = None) -> str:
    """The op doc with its ``Domain:`` line and a Google ``Args:`` block from
    the field docs (and a ``Returns:`` block, when given)."""
    lines = op["doc"].split("\n")
    at = next((i for i, line in enumerate(lines) if _SECTION.match(line)), len(lines))
    args = []
    for field in op["fields"]:
        # Rewrapped: the Rust doc comment's line breaks sit at a different
        # indent, and the rendered line must fit the formatter's limit.
        args += textwrap.wrap(
            " ".join(field["doc"].split()),
            width=_DOC_WIDTH,
            initial_indent=f"    {field['name']}: ",
            subsequent_indent="        ",
        )
    block = ["Args:", *args] if args else []
    if returns:
        block += ["", "Returns:", f"    {returns}"]
    body = lines[:at]
    while body and not body[-1].strip():
        body.pop()
    if "domains" in op:
        body += ["", *_domains.wrap(_domains.domain_line(op["domains"]), _DOC_WIDTH)]
    tail = lines[at:]
    parts = [*body, "", *block]
    if tail:
        parts += ["", *tail]
    return "\n".join(parts).rstrip()


def method_name(op: dict[str, Any]) -> str:
    """The generated method's name.

    A ``public`` op is the Python method itself. An ``internal`` one is the
    building block a hand-written sugar method on ``Pipeline`` calls (``scale``
    adds ``out_dtype``/``preserve_dtype`` over ``_scale``), so it is private.
    """
    if op["visibility"] == "public":
        return op["python"]
    if op["visibility"] == "internal":
        return f"_{op['python']}"
    msg = f"gen_ops.py cannot yet place {op['visibility']} op {op['name']!r}"
    raise ValueError(msg)


def positional(op: dict[str, Any]) -> str | None:
    """The op's positional-or-keyword parameter, if it has one.

    The signature rule: an op with exactly one required field takes it
    positional-or-keyword (``.cast("f32")``, ``.threshold(128)``); every other
    parameter is keyword-only. Derived, never declared, so no op can opt out.
    """
    required = [
        f["name"]
        for f in op["fields"]
        if "default" not in f and f["type"]["kind"] != "optional"
    ]
    return required[0] if len(required) == 1 else None


def method(op: dict[str, Any]) -> str:
    """Render one builder method."""
    first = positional(op)
    fields = sorted(op["fields"], key=lambda f: f["name"] != first)
    params = ["self", *(["*"] if first is None and fields else [])]
    # `this` reads the buffer an op is given: only such an op's numeric
    # per-row fields take it (the planner refuses it on any other input).
    reads_buffer = any(d["input"] == "buffer" for d in op["domains"])
    for field in fields:
        text = f"{field['name']}: {annotation(field['type'], op=reads_buffer)}"
        default = _default(field)
        if default is not None:
            text += f" = {default}"
        params.append(text)
        if field["name"] == first and len(fields) > 1:
            params.append("*")
    values = ", ".join(f'"{f["name"]}": {f["name"]}' for f in op["fields"])
    doc = _indent(docstring(op), "        ").lstrip()
    return (
        f"    def {method_name(op)}({', '.join(params)}) -> Pipeline:\n"
        f'        """{doc}\n        """\n'
        f'        return self._append_typed("{op["name"]}", {{{values}}})\n'
    )


def geom_method(fn: dict[str, Any]) -> str:
    """Render one geometry accessor method.

    The accessors' signature rule: every required field is
    positional-or-keyword, in declaration order (``.translate(dx, dy)``,
    ``.iou(other)``); every field with a default, or optional, is keyword-only.
    """

    def required(f: dict[str, Any]) -> bool:
        return "default" not in f and f["type"]["kind"] != "optional"

    fields = [f for f in fn["fields"] if required(f)]
    rest = [f for f in fn["fields"] if not required(f)]
    params = ["self"]
    for field in fields:
        params.append(f"{field['name']}: {annotation(field['type'])}")
    if rest:
        params.append("*")
    for field in rest:
        params.append(
            f"{field['name']}: {annotation(field['type'])} = {_default(field)}"
        )
    values = ", ".join(f'"{f["name"]}": {f["name"]}' for f in fn["fields"])
    doc = _indent(docstring(fn), "        ").lstrip()
    return (
        f"    def {fn['python']}({', '.join(params)}) -> pl.Expr:\n"
        f'        """{doc}\n        """\n'
        f'        return self._call("{fn["name"]}", {{{values}}})\n'
    )


def is_contour_operand_op(op: dict[str, Any]) -> bool:
    """A binary op combining two contour sets (``union``, …): its
    ``.contour`` method is the op itself, run through a pipeline."""
    return is_binary(op) and [d["input"] for d in op["domains"]] == ["contour"]


def contour_operand_method(op: dict[str, Any]) -> str:
    """Render the ``.contour`` method of a contour-set op: the pipeline op's
    own docstring (one declaration), over a contour column operand."""
    (field,) = op["fields"]
    name = field["name"]
    # The op's own text and field docs; not its pipeline `Domain:` line, which
    # describes a pipeline step, not this expression.
    accessor = {key: value for key, value in op.items() if key != "domains"}
    returns = "A contour set (``List[Contour]``) per row: disjoint regions."
    doc = _indent(docstring(accessor, returns), "        ").lstrip()
    return (
        f"    def {op['python']}(self, {name}: pl.Expr) -> pl.Expr:\n"
        f'        """{doc}\n        """\n'
        f'        return self._pipeline_op("{op["name"]}", {name})\n'
    )


def geom_mixins(geom: list[dict[str, Any]], catalog: list[dict[str, Any]]) -> str:
    """The geometry accessor mixins, one per namespace."""
    out = []
    for namespace, class_name in GEOM_NAMESPACES:
        methods = [
            (fn["python"], geom_method(fn))
            for fn in geom
            if fn["namespace"] == namespace
        ]
        if namespace == "contour":
            methods += [
                (op["python"], contour_operand_method(op))
                for op in catalog
                if is_contour_operand_op(op)
            ]
        out.append(
            f"class {class_name}:\n"
            f'    """The generated ``.{namespace}`` accessor methods."""\n\n'
            "    if TYPE_CHECKING:\n\n"
            "        def _call(self, function: str, values: dict[str, Any]) -> pl.Expr: ...\n"
            "        def _pipeline_op(self, op: str, other: pl.Expr) -> pl.Expr: ...\n\n"
            + "\n".join(text for _, text in sorted(methods))
        )
    return "\n\n".join(out)


def _required(ty: dict[str, Any]) -> dict[str, Any]:
    """A field type without its ``optional`` wrapper."""
    return ty["inner"] if ty["kind"] == "optional" else ty


def format_fields(
    formats: list[dict[str, Any]], kind: str
) -> dict[str, dict[str, Any]]:
    """Each ``source()`` or ``sink()`` keyword's type (*kind* names which):
    the union of the formats' fields.

    A keyword is one field name across formats, so the formats declaring it
    must agree on its type (bar being optional in some): one flat signature
    has one annotation per keyword, and a second type is refused here.
    """
    types: dict[str, dict[str, Any]] = {}
    for fmt in formats:
        for field in fmt["fields"]:
            ty = _required(field["type"])
            if types.setdefault(field["name"], ty) != ty:
                msg = f"{kind} field {field['name']!r} has two types across formats"
                raise ValueError(msg)
    return dict(sorted(types.items()))


def source_fields(io: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Each ``source()`` keyword's type."""
    return format_fields(io["sources"], "source")


def _keyword_docs(formats: list[dict[str, Any]]) -> dict[str, str]:
    """Each keyword's ``Args:`` text: the formats that take it, with each
    format's own doc for it (formats sharing a doc are named together)."""
    by_doc: dict[str, dict[str, list[str]]] = {}
    for fmt in formats:
        for field in fmt["fields"]:
            doc = " ".join(field["doc"].split())
            by_doc.setdefault(field["name"], {}).setdefault(doc, []).append(fmt["name"])
    return {
        name: " ".join(
            f"{', '.join(f'``{n}``' for n in names)}: {doc}"
            for doc, names in docs.items()
        )
        for name, docs in by_doc.items()
    }


#: What ``sink()`` says before its generated ``Args:``.
_SINK_DOC = """\
Finalize the pipeline graph and return a Polars expression.

Every keyword after ``opt_flags`` is a sink parameter, generated from the
typed sinks: ``None`` means the chosen format's own default. One that does
not apply to the chosen format is refused, naming the formats it applies to.

:meth:`explain`, :meth:`show_graph` and :meth:`graph` show the graph this
runs.

Returns:
    A Polars expression."""

#: ``sink()``'s parameters that are not a sink's fields: (name, annotation,
#: default, doc). Keyword-only, like the fields: the second positional slot
#: was ``return_expr``, so ``sink("png", False)`` is a ``TypeError`` rather
#: than a call that now means something else.
_SINK_OWN = (
    (
        "opt_flags",
        "OptFlags | bool | None",
        "None",
        "Which plan-time optimizations to apply. ``None`` (default) reads the "
        "``POLARS_CV_OPTIMIZATIONS`` env var, falling back to all-on; "
        "``True``/``False`` are all/none shorthands; an :class:`polars_cv.OptFlags` "
        "selects passes individually. Every pass is output-preserving, so this "
        "only changes the physical graph (:mod:`polars_cv._optimize`).",
    ),
)

#: What ``sink()`` takes as its format.
_SINK_SPEC = "SinkFormat | str | Sink"
_SINK_ARG = f"{_SINK_SPEC} | Mapping[str, {_SINK_SPEC} | None] | None"


def sink_method(io: dict[str, Any]) -> str:
    """Render ``LazyPipelineExpr.sink()``: ``format``, then ``opt_flags`` and
    every typed sink field keyword-only, ``None`` meaning the format's own
    default.

    The body hands the values to the hand-written ``_sink``, which builds
    and checks the graph.
    """
    sinks = io["sinks"]
    fields = format_fields(sinks, "sink")
    docs = _keyword_docs(sinks)
    formats = " ".join(f"``{f['name']}``: {' '.join(f['doc'].split())}" for f in sinks)
    desc = {
        "doc": _SINK_DOC,
        "fields": [
            {
                "name": "format",
                "doc": "How to write the output. ``None`` (default) writes it as "
                "its own type, where it has one: ``Float64`` for a scalar, a "
                "``List`` for a vector or histogram buckets, the contour struct "
                "for contours; an image (buffer) has none, and is written in a "
                "format chosen here. Otherwise a :class:`polars_cv.Sink` (a "
                "format with its parameters, ``Sink.jpeg(quality=85)``), a "
                ":class:`polars_cv.SinkFormat` or a format name; or, for several "
                "outputs, a dict from each alias to one of those (``None`` for "
                "its own type), the result being a struct with a field per "
                "alias. On a ``merge_pipe`` expression, which has no output of "
                "its own, ``None`` or one format is every branch's, as the dict "
                "from each branch's alias to it. The keywords given here then "
                "apply to every output, and one given both here and on an "
                "output's own ``Sink`` is refused. "
                f"{formats}",
            },
            *({"name": name, "doc": doc} for name, _, _, doc in _SINK_OWN),
            *({"name": name, "doc": docs[name]} for name in fields),
        ],
    }
    keywords = [
        f"{name}: {annotation(ty)} | None = None" for name, ty in fields.items()
    ]

    values = ", ".join(f'"{name}": {name}' for name in fields)
    doc = _indent(docstring(desc), "        ").lstrip()
    own = ", ".join(f"{name}: {ty} = {default}" for name, ty, default, _ in _SINK_OWN)
    return (
        f"    def sink(self, format: {_SINK_ARG} = None, *, {own}, {', '.join(keywords)}) -> pl.Expr:\n"
        f'        """{doc}\n        """\n'
        f"        return self._sink(format, {{{values}}}, opt_flags)\n"
    )


def sink_constructor(fmt: dict[str, Any]) -> str:
    """Render ``Sink.<format>``: the format's own fields, keyword-only; one
    the format requires is required, any other defaults to ``None`` (not
    sent, so the format's own default applies)."""
    params = ["cls"]
    if fmt["fields"]:
        params.append("*")
    for field in fmt["fields"]:
        ty = annotation(_required(field["type"]))
        required = "default" not in field and field["type"]["kind"] != "optional"
        params.append(
            f"{field['name']}: {ty}"
            if required
            else f"{field['name']}: {ty} | None = None"
        )
    values = ", ".join(f'"{f["name"]}": {f["name"]}' for f in fmt["fields"])
    doc = _indent(
        docstring({"doc": fmt["doc"], "fields": fmt["fields"]}), "        "
    ).lstrip()
    return (
        "    @classmethod\n"
        f"    def {fmt['python']}({', '.join(params)}) -> Sink:\n"
        f'        """{doc}\n        """\n'
        f'        return cls("{fmt["name"]}", {{{values}}})\n'
    )


_SINK_CLASS = '''\
class Sink:
    """One output's sink: a format and the parameters given for it.

    Accepted wherever ``sink()`` takes a format name, and as a value of its
    multi-output dict, where each output takes parameters of its own::

        expr.sink({"x": Sink.array(shape=[224, 224, 3]), "thumb": Sink.jpeg(quality=85)})

    Build one with the constructor named after its format. A parameter left
    out (``None``) is not sent, so the format's own default applies.
    """

    __slots__ = ("format", "params")

    def __init__(self, format: str, params: Mapping[str, Any]) -> None:
        self.format = format
        self.params = {k: v for k, v in params.items() if v is not None}

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Sink) and (self.format, self.params) == (
            other.format,
            other.params,
        )

    __hash__ = None  # type: ignore[assignment]  # holds a dict

    def __repr__(self) -> str:
        args = ", ".join(f"{k}={v!r}" for k, v in self.params.items())
        return f"Sink.{self.format}({args})"

'''


def sink_class(io: dict[str, Any]) -> str:
    """The ``Sink`` value: one constructor per sink format."""
    return _SINK_CLASS + "\n".join(
        sink_constructor(fmt) for fmt in sorted(io["sinks"], key=lambda f: f["name"])
    )


def source_method(io: dict[str, Any]) -> str:
    """Render ``source()``: every typed source field, keyword-only, ``None``
    meaning the chosen format's own default.

    Each keyword's ``Args:`` entry says which formats take it, with each
    format's doc for it; the format argument lists every format's doc.
    """
    docs = _keyword_docs(io["sources"])
    fields = source_fields(io)
    formats = " ".join(
        f"``{f['name']}``: {' '.join(f['doc'].split())}" for f in io["sources"]
    )
    desc = {
        "doc": io["source_doc"],
        "fields": [
            {"name": "format", "doc": f"How to decode the input column. {formats}"},
            *({"name": name, "doc": docs[name]} for name in fields),
        ],
    }
    params = [
        "self",
        f"format: str = {io['default_source']!r}",
        "*",
        *(f"{name}: {annotation(ty)} | None = None" for name, ty in fields.items()),
    ]
    values = ", ".join(f'"{name}": {name}' for name in fields)
    doc = _indent(docstring(desc), "        ").lstrip()
    return (
        f"    def source({', '.join(params)}) -> Pipeline:\n"
        f'        """{doc}\n        """\n'
        f"        return self._with_source(format, {{{values}}})\n"
    )


def is_binary(op: dict[str, Any]) -> bool:
    """A ``lazy_only`` op whose only field is the other operand's node."""
    fields = op["fields"]
    return (
        op["visibility"] == "lazy_only"
        and len(fields) == 1
        and fields[0]["type"]["kind"] == "node"
    )


def lazy_method(op: dict[str, Any]) -> str:
    """Render one ``lazy_only`` op's ``LazyPipelineExpr`` method.

    The signature rule: each node field is a positional-or-keyword
    ``LazyPipelineExpr`` (a list of nodes, ``*others``), in declaration
    order; every other field is keyword-only, typed and defaulted as a
    ``Pipeline`` method's (:func:`method`).
    """
    reads_buffer = any(d["input"] == "buffer" for d in op["domains"])
    params, values, rest = ["self"], [], []
    variadic = False
    for field in op["fields"]:
        name, ty = field["name"], field["type"]
        if ty["kind"] == "node":
            params.append(f"{name}: LazyPipelineExpr")
            values.append(f'"{name}": {name}')
        elif ty["kind"] in ("array", "list") and ty["inner"]["kind"] == "node":
            params.append(f"*{name}: LazyPipelineExpr")
            values.append(f'"{name}": list({name})')
            variadic = True
        else:
            rest.append(field)
    if rest and not variadic:
        params.append("*")
    for field in rest:
        text = f"{field['name']}: {annotation(field['type'], op=reads_buffer)}"
        default = _default(field)
        if default is not None:
            text += f" = {default}"
        params.append(text)
        values.append(f'"{field["name"]}": {field["name"]}')
    doc = _indent(docstring(op), "        ").lstrip()
    return (
        f"    def {op['python']}({', '.join(params)}) -> LazyPipelineExpr:\n"
        f'        """{doc}\n        """\n'
        f'        return self._node_op("{op["name"]}", {{{", ".join(values)}}})\n'
    )


def _signature_of(field: dict[str, Any]) -> tuple[Any, ...]:
    """What a field contributes to a signature: name, type and default."""
    return (field["name"], field["type"], field.get("default"))


def masked_method(masked: dict[str, Any], catalog: list[dict[str, Any]]) -> str:
    """Render a ``mask_of`` op's entry: its base op's ``LazyPipelineExpr``
    method with a ``mask=`` keyword, which appends the masked op when given.

    The masked op has no method of its own. Its fields must be exactly the
    base op's plus ``mask: <node>`` (same names, types and defaults), so the
    one signature is both ops': any drift between them fails generation.
    """
    name = masked["mask_of"]
    bases = [op for op in catalog if op["name"] == name]
    if len(bases) != 1 or bases[0]["visibility"] != "public":
        msg = f"{masked['name']!r} is the masked form of {name!r}, not a public op"
        raise ValueError(msg)
    (base,) = bases
    nodes = [f for f in masked["fields"] if f["type"]["kind"] == "node"]
    rest = [f for f in masked["fields"] if f["type"]["kind"] != "node"]
    if [f["name"] for f in nodes] != ["mask"] or [_signature_of(f) for f in rest] != [
        _signature_of(f) for f in base["fields"]
    ]:
        msg = (
            f"{masked['name']!r} must have {name!r}'s fields plus `mask: node`; got "
            f"{[_signature_of(f) for f in masked['fields']]} for "
            f"{[_signature_of(f) for f in base['fields']]}"
        )
        raise ValueError(msg)
    (mask,) = nodes
    signature = method(base).split("\n", 1)[0]
    params = signature[signature.index("(") + 1 : signature.rindex(") -> Pipeline:")]
    if "*" not in params.split(", "):
        params += ", *"
    params += ", mask: LazyPipelineExpr | None = None"
    doc_op = {**base, "fields": [*base["fields"], mask]}
    doc = _indent(docstring(doc_op), "        ").lstrip()
    args = ", ".join(f"{f['name']}={f['name']}" for f in base["fields"])
    values = ", ".join(f'"{f["name"]}": {f["name"]}' for f in masked["fields"])
    return (
        f"    def {base['python']}({params}) -> LazyPipelineExpr:\n"
        f'        """{doc}\n        """\n'
        "        if mask is None:\n"
        f"            return self.pipe(self._continuation().{base['python']}({args}))\n"
        f'        return self._node_op("{masked["name"]}", {{{values}}})\n'
    )


def lazy_entry(op: dict[str, Any], catalog: list[dict[str, Any]]) -> str:
    """A ``lazy_only`` op's ``LazyPipelineExpr`` method: its own, or, for a
    masked form, its base op's with ``mask=``."""
    if "mask_of" in op:
        return masked_method(op, catalog)
    return lazy_method(op)


def _imports(methods: str) -> str:
    """The import block: only what the rendered methods name (ruff F401)."""
    aliases = sorted(
        name
        for name in (
            "BoolOrExpr",
            "CloudOptions",
            "FloatOrExpr",
            "FloatOrThisOrExpr",
            "IntOrExpr",
            "IntOrThisOrExpr",
        )
        if re.search(rf"\b{name}\b", methods)
    )
    lines = []
    abc = [name for name in ("Mapping", "Sequence") if f"{name}[" in methods]
    if abc:
        lines.append(f"from collections.abc import {', '.join(abc)}")
    lines.append("from dataclasses import dataclass")
    lines.append("from enum import Enum")
    typing = ["TYPE_CHECKING", "Any"]
    typing += [
        name for name in ("Literal", "overload") if re.search(rf"\b{name}\b", methods)
    ]
    # isort's order: constants, then classes, then functions.
    typing.sort(key=lambda n: (not n.isupper(), not n[0].isupper(), n))
    lines.append(f"from typing import {', '.join(typing)}\n")
    # At run time: `This`'s properties build one.
    lines.append("from polars_cv._this import ThisExpr\n\nif TYPE_CHECKING:")
    if "pl.Expr" in methods:
        lines.append("    import polars as pl\n")
    if "PipelineGraph" in methods:
        lines.append("    from polars_cv._graph import PipelineGraph")
    if "OptFlags" in methods:
        lines.append("    from polars_cv._optimize import OptFlags")
    if aliases:
        lines.append(f"    from polars_cv._types import {', '.join(aliases)}")
    if "LazyPipelineExpr" in methods:
        lines.append("    from polars_cv.lazy import LazyPipelineExpr")
    lines.append("    from polars_cv.pipeline import Pipeline")
    return "\n".join(lines)


def format_enum(name: str, kind: str, formats: list[dict[str, Any]]) -> str:
    """A ``str`` enum of one pipeline end's formats, one member per format."""
    members = "".join(
        f'    {f["name"].upper()} = "{f["name"]}"\n'
        for f in sorted(formats, key=lambda f: f["name"])
    )
    return (
        f"class {name}(str, Enum):\n"
        f'    """Every {kind} format (typed per format in ``src/formats/``)."""\n\n'
        f"{members}"
    )


def named_enum(desc: dict[str, Any]) -> str:
    """A registered Rust enum as a ``str`` enum, one member per spelling."""
    members = "".join(
        f'    {v.upper().replace("-", "_")} = "{v}"\n' for v in desc["variants"]
    )
    doc = _indent(desc["doc"], "    ").lstrip()
    return f'class {desc["name"]}(str, Enum):\n    """{doc}\n    """\n\n{members}'


def this_class(desc: dict[str, Any]) -> str:
    """``This``, one property per ``ThisAttr`` variant, and its instance
    ``this``: an attribute is added by adding the Rust variant."""
    props = "".join(
        f"    @property\n"
        f"    def {v}(self) -> ThisExpr:\n"
        f'        """``this.{v}``, the input\'s {v} (see :class:`This`)."""\n'
        f'        return ThisExpr("{v}")\n\n'
        for v in desc["variants"]
    )
    doc = _indent(desc["doc"], "    ").lstrip()
    return (
        "class This:\n"
        f'    """{doc}\n\n'
        "    Use the instance :data:`this`; each attribute is a :class:`ThisExpr`.\n"
        '    """\n\n'
        "    __slots__ = ()\n\n"
        f"{props}"
        "    def __repr__(self) -> str:\n"
        '        return "this"\n\n\n'
        "#: The buffer an op reads, as its parameters see it.\n"
        "this = This()\n"
    )


def opt_flag_fields(passes: list[dict[str, Any]]) -> str:
    """``OptFlags``' fields: one boolean per pass, on by default."""
    body = "".join(f"    {p['name']}: bool = True\n" for p in passes)
    return (
        "@dataclass(frozen=True)\n"
        "class _OptFlagFields:\n"
        '    """One boolean per optimisation pass, in catalogue order."""\n\n' + body
    )


def render(
    catalog: list[dict[str, Any]],
    io: dict[str, Any],
    enums: list[dict[str, Any]],
    passes: list[dict[str, Any]],
    geom: list[dict[str, Any]],
) -> str:
    """The whole generated module, formatted."""
    names = sorted(op["name"] for op in catalog)
    fields = {
        op["name"]: {f["name"]: f["type"] for f in op["fields"]} for op in catalog
    }
    methods = source_method(io) + "\n".join(
        method(op) for op in catalog if op["visibility"] != "lazy_only"
    )
    lazy_methods = (
        sink_method(io)
        + "\n"
        + "\n".join(
            lazy_entry(op, catalog) for op in catalog if op["visibility"] == "lazy_only"
        )
    )
    sink_value = sink_class(io)
    geom_methods = geom_mixins(geom, catalog)
    # Every enum this module defines, by name: `__all__` is read from the same
    # list that writes the classes, which is what `_types` re-exports.
    enum_classes = [
        (e["name"], named_enum(e)) for e in enums if e["name"] not in NOT_GENERATED
    ] + [
        ("SourceFormat", format_enum("SourceFormat", "source", io["sources"])),
        ("SinkFormat", format_enum("SinkFormat", "sink", io["sinks"])),
    ]
    enum_names = sorted(name for name, _ in enum_classes)
    (this_attrs,) = [e for e in enums if e["name"] == "ThisAttr"]
    (this_ops,) = [e for e in enums if e["name"] == "ThisOp"]
    text = (
        _HEADER.format(
            imports=_imports(methods + lazy_methods + geom_methods + sink_value)
        )
        + "\n\n#: The generated enums, which ``_types`` re-exports.\n"
        + f"__all__ = {enum_names!r}\n"
        + "\n\n"
        + "\n\n".join(text for _, text in enum_classes)
        + "\n\n"
        + this_class(this_attrs)
        + "\n\n#: The operators a ``this`` expression is built with (Rust's ``ThisOp``).\n"
        + f"THIS_OPERATORS: tuple[str, ...] = {tuple(this_ops['variants'])!r}\n"
        + "\n\n#: Ops whose wire form is typed (bare values and slots).\n"
        + f"TYPED_OPS: frozenset[str] = frozenset({names!r})\n\n"
        + "#: Every optimisation pass, in the order they apply: (name, tier, summary).\n"
        + "PASS_CATALOG: tuple[tuple[str, str, str], ...] = "
        + repr(tuple((p["name"], p["tier"], p["summary"]) for p in passes))
        + "\n\n\n"
        + opt_flag_fields(passes)
        + "\n\n"
        + "#: Each typed op's field types, as the catalogue describes them.\n"
        + f"OP_FIELDS: dict[str, dict[str, Any]] = {json.dumps(fields)}\n\n"
        + "#: Each typed op's declared defaults (``#[param(default)]``), which the\n"
        + "#: hand-written sugar reads rather than restating a literal.\n"
        + "OP_DEFAULTS: dict[str, dict[str, Any]] = "
        + json.dumps(
            {
                op["name"]: defaults
                for op in catalog
                if (
                    defaults := {
                        f["name"]: f["default"] for f in op["fields"] if "default" in f
                    }
                )
            }
        )
        + "\n\n"
        + "#: Each typed op's domain contract (the catalogue's ``domains``).\n"
        + "OP_DOMAINS: dict[str, list[dict[str, Any]]] = "
        + json.dumps({op["name"]: op["domains"] for op in catalog})
        + "\n\n"
        + "#: Each ``source()`` keyword's field type, across the formats.\n"
        + f"SOURCE_FIELDS: dict[str, dict[str, Any]] = {json.dumps(source_fields(io))}\n\n"
        + "#: Each sink format's field types, as the catalogue describes them.\n"
        + "SINK_FIELDS: dict[str, dict[str, Any]] = "
        + json.dumps(
            {
                f["name"]: {x["name"]: x["type"] for x in f["fields"]}
                for f in io["sinks"]
            }
        )
        + "\n\n\n"
        + sink_value
        + "\n\n"
        + "class _OpsMixin:\n"
        + '    """The generated builder methods ``Pipeline`` inherits."""\n\n'
        + "    if TYPE_CHECKING:\n\n"
        + "        def _append_typed(self, op_name: str, values: dict[str, Any]) -> Pipeline: ...\n"
        + "        def _with_source(self, format: str, values: dict[str, Any]) -> Pipeline: ...\n\n"
        + methods
        + "\n\nclass _LazyOpsMixin:\n"
        + '    """The generated ``lazy_only`` op methods ``LazyPipelineExpr`` inherits."""\n\n'
        + "    if TYPE_CHECKING:\n\n"
        + "        def _node_op(\n            self, op: str, values: dict[str, Any]\n        ) -> LazyPipelineExpr: ...\n"
        + "        def pipe(self, pipeline: Pipeline) -> LazyPipelineExpr: ...\n"
        + "        def _continuation(self) -> Pipeline: ...\n"
        + "        def _sink(\n            self,\n            format: Any,\n            values: dict[str, Any],\n"
        + "            opt_flags: OptFlags | bool | None,\n"
        + "        ) -> pl.Expr: ...\n\n"
        + lazy_methods
        + "\n\n"
        + geom_methods
    )
    # JSON's literals are Python's apart from these three.
    text = text.replace(": true", ": True").replace(": false", ": False")
    text = text.replace(": null", ": None")
    return ruff_format(text, filename="_ops_generated.py")


#: Where each name a forwarder's annotation may use comes from. A name not
#: here fails the render, rather than emitting an annotation nothing defines.
_FORWARDER_IMPORTS = {
    "pl": "import polars as pl",
    "Any": "from typing import Any",
    "Sequence": "from collections.abc import Sequence",
    "BoolOrExpr": "from polars_cv._types import BoolOrExpr",
    "CloudOptions": "from polars_cv._types import CloudOptions",
    "FloatOrExpr": "from polars_cv._types import FloatOrExpr",
    "FloatOrThisOrExpr": "from polars_cv._types import FloatOrThisOrExpr",
    "IntOrExpr": "from polars_cv._types import IntOrExpr",
    "IntOrThisOrExpr": "from polars_cv._types import IntOrThisOrExpr",
    "LazyPipelineExpr": "from polars_cv.lazy import LazyPipelineExpr",
    "Pipeline": "from polars_cv.pipeline import Pipeline",
}
_BUILTIN_NAMES = {"int", "float", "str", "bool", "None", "tuple", "list", "dict"}

_FORWARDERS_HEADER = '''\
# This file is generated by scripts/gen_ops.py from the built Pipeline class.
# Do not edit by hand: change Pipeline (or the Rust catalogue it is generated
# from), then rerun the generator.
"""``LazyPipelineExpr``'s chainable operations, one per ``Pipeline`` method."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
{imports}
'''


def forwarder(name: str, method: Any) -> tuple[str, set[str]]:
    """One ``LazyPipelineExpr`` method: ``Pipeline.name``'s signature, applying
    the op to this expression's continuation and piping the result back.

    Returns the rendered method and the annotation names it uses.
    """
    import inspect

    sig = inspect.signature(method)
    params = ["self"]
    args = []
    star = False
    used: set[str] = set()
    for p in list(sig.parameters.values())[1:]:
        if p.kind not in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY):
            msg = f"Pipeline.{name}: cannot forward a {p.kind.name} parameter"
            raise ValueError(msg)
        if p.kind is p.KEYWORD_ONLY and not star:
            params.append("*")
            star = True
        ann = str(p.annotation).strip("\"'")
        # A dotted name (`pl.Expr`) needs its head imported.
        heads = {n.split(".")[0] for n in re.findall(r"[A-Za-z_][\w.]*", ann)}
        used |= heads - _BUILTIN_NAMES
        text = f"{p.name}: {ann}"
        if p.default is not p.empty:
            text += f" = {p.default!r}"
        params.append(text)
        args.append(f"{p.name}={p.name}")
    summary = (inspect.getdoc(method) or "").strip().split("\n")[0]
    doc = f"{summary}\n\n        Lazy form of :meth:`Pipeline.{name}` on this expression's output."
    return (
        f"    def {name}({', '.join(params)}) -> LazyPipelineExpr:\n"
        f'        """{doc}\n        """\n'
        f"        return self.pipe(self._continuation().{name}({', '.join(args)}))\n",
        used,
    )


def _import_block(lines: list[str]) -> str:
    """Import lines grouped as ruff's isort wants them (stdlib, third-party,
    first-party), ``from`` imports of one module merged, indented for a
    ``TYPE_CHECKING`` block."""
    froms: dict[str, set[str]] = {}
    plain: set[str] = set()
    for line in lines:
        if line.startswith("from "):
            module, name = line[5:].split(" import ")
            froms.setdefault(module, set()).add(name)
        else:
            plain.add(line)

    def group(module: str) -> int:
        top = module.split(".")[0]
        return 2 if top == "polars_cv" else 1 if top == "polars" else 0

    rendered: dict[int, list[str]] = {0: [], 1: [], 2: []}
    for line in sorted(plain):
        rendered[group(line.split()[1])].append(line)
    for module in sorted(froms):
        names = ", ".join(sorted(froms[module]))
        rendered[group(module)].append(f"from {module} import {names}")
    return "\n\n".join(
        "\n".join(f"    {line}" for line in rendered[g])
        for g in (0, 1, 2)
        if rendered[g]
    )


def render_forwarders() -> str:
    """The forwarders module: one method per chainable ``Pipeline`` method
    that ``LazyPipelineExpr`` does not write itself.

    Reads the built class, so it runs after ``_ops_generated.py`` is written
    (and imports it fresh): the forwarders follow generated ops and
    hand-written sugar alike.
    """
    package = str(_PKG / "python")
    if package not in sys.path:
        sys.path.insert(0, package)
    if not FORWARDERS.exists():
        # The package imports this module, so the first render needs one to
        # exist; any earlier version imports (a forwarder only reaches
        # `Pipeline` when called).
        FORWARDERS.write_text("class _LazyForwardersMixin:\n    pass\n")
    from polars_cv._ops_generated import _LazyOpsMixin
    from polars_cv.lazy import LazyPipelineExpr, _chainable_pipeline_ops
    from polars_cv.pipeline import Pipeline

    methods = []
    used: set[str] = {"LazyPipelineExpr", "Pipeline"}
    for name in _chainable_pipeline_ops():
        if name in vars(LazyPipelineExpr):
            continue  # hand-written: it takes another node as an operand
        if name in vars(_LazyOpsMixin):
            continue  # generated with its masked form (`mask=`)
        text, names = forwarder(name, getattr(Pipeline, name))
        methods.append(text)
        used |= names
    unknown = used - _FORWARDER_IMPORTS.keys()
    if unknown:
        msg = f"forwarder annotations use {sorted(unknown)}; add their imports"
        raise ValueError(msg)
    imports = _import_block([_FORWARDER_IMPORTS[n] for n in used])
    text = (
        _FORWARDERS_HEADER.format(imports=imports)
        + "\n\nclass _LazyForwardersMixin:\n"
        + '    """The generated chainable operations ``LazyPipelineExpr`` inherits."""\n\n'
        + "    if TYPE_CHECKING:\n\n"
        + "        def pipe(self, pipeline: Pipeline) -> LazyPipelineExpr: ...\n"
        + "        def _continuation(self) -> Pipeline: ...\n\n"
        + "\n".join(methods)
    )
    return ruff_format(text, filename="_lazy_forwarders.py")


def generate() -> str:
    """Render from the committed catalogue."""
    return render(
        json.loads(CATALOG.read_text()),
        json.loads(IO_CATALOG.read_text()),
        json.loads(ENUM_CATALOG.read_text()),
        [
            {"name": name, "tier": tier, "summary": summary}
            for name, tier, summary in _graph_passes.GRAPH_PASSES
        ]
        + json.loads(PASS_CATALOG.read_text()),
        json.loads(GEOM_CATALOG.read_text()),
    )


def main() -> int:
    check = "--check" in sys.argv[1:]
    text = generate()
    if check and OUTPUT.read_text() != text:
        print(f"{OUTPUT.relative_to(_PKG)} is stale; run scripts/gen_ops.py")
        return 1
    if not check:
        OUTPUT.write_text(text)
        print(f"wrote {OUTPUT.relative_to(_PKG)}")
    # The forwarders read the Pipeline built from the module just written.
    forwarders = render_forwarders()
    if check:
        if FORWARDERS.read_text() != forwarders:
            print(f"{FORWARDERS.relative_to(_PKG)} is stale; run scripts/gen_ops.py")
            return 1
        return 0
    FORWARDERS.write_text(forwarders)
    print(f"wrote {FORWARDERS.relative_to(_PKG)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
