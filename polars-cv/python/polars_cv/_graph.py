"""
``PipelineGraph`` and ``GraphNode``: a DAG of pipelines, its optimisation phase,
its JSON serialization and the one plugin call it becomes.

This module provides the PipelineGraph class which represents a DAG of
pipeline operations and handles serialization for the Rust backend.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any

import polars as pl

from polars_cv._ops_generated import Sink
from polars_cv._types import SlotTable

if TYPE_CHECKING:
    import graphviz

    from polars_cv._optimize import OptFlags
    from polars_cv.pipeline import Pipeline


#: Rounds of the logical passes before ``PipelineGraph.optimize`` gives up on
#: them settling (each round that changes the graph removes, moves or merges
#: something, so real graphs settle in two or three).
_MAX_ROUNDS = 16

#: The graph-level per-row policies, by ``Pipeline`` attribute: wire key.
_POLICIES = {"_on_error": "on_error", "_on_null_param": "on_null_param"}


@dataclass
class GraphNode:
    """
    A node in the pipeline graph.

    A node reads exactly one of ``column`` (a root) and ``input`` (a
    continuation); the other nodes it depends on are the ones its pipeline's
    ops read (:meth:`PipelineGraph._dependencies`).

    Attributes:
        node_id: Unique identifier for this node.
        pipeline: The Pipeline specification for this node.
        column: The Polars column expression a root reads.
        input: The id of the node a continuation reads.
        alias: Optional user-defined alias for multi-output support.
    """

    node_id: str
    pipeline: "Pipeline"
    column: pl.Expr | None = None
    input: str | None = None
    alias: str | None = None

    def __post_init__(self) -> None:
        if (self.column is None) == (self.input is None):
            msg = (
                f"node '{self.node_id}' must read a column or another node: "
                "exactly one of the two"
            )
            raise ValueError(msg)


def as_sink(
    spec: object, shared: Mapping[str, Any], alias: str | None = None
) -> Sink | None:
    """The :class:`Sink` an output was asked for, with the keywords ``sink()``
    was given (*shared*) added to its own parameters; ``None`` for the
    output's own type (no format given), which the plugin reads off the plan.

    The one reading of what ``sink()`` and ``set_output``/``set_multi_output``
    accept as an output: ``None``, a format name (or ``SinkFormat``) or a
    ``Sink``. *alias* names the output in a refusal, for a multi-output.

    Raises:
        TypeError: If *spec* is none of those.
        ValueError: If a parameter is given both on the output and in *shared*,
            or a sink keyword is given with no format to apply to.
    """
    where = "" if alias is None else f"output '{alias}': "
    if spec is None:
        if shared:
            msg = (
                f"{where}{', '.join(repr(k) for k in sorted(shared))} given with "
                "no format: a sink keyword sets how a chosen format writes, and "
                "an output's own type has none. Name the format it belongs to."
            )
            raise ValueError(msg)
        return None
    if isinstance(spec, Sink):
        fmt, own = spec.format, spec.params
    elif isinstance(spec, str):
        fmt, own = (spec.value if isinstance(spec, Enum) else spec), {}
    else:
        msg = f"{where}expected None, a format name or a Sink, got {spec!r}"
        raise TypeError(msg)
    both = sorted(own.keys() & shared.keys())
    if both:
        msg = (
            f"{where}{', '.join(repr(k) for k in both)} given both on the "
            "output's own sink and as a keyword; give it once"
        )
        raise ValueError(msg)
    return Sink(fmt, {**shared, **own})


@dataclass
class GraphOutput:
    """
    Output specification for the pipeline graph (single output mode).

    Attributes:
        node_id: The node whose output to return.
        format: Output format (e.g., "tensor", "png").
        params: Additional output parameters.
    """

    node_id: str
    format: str | None
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class MultiGraphOutput:
    """
    Output specification for multi-output mode.

    Attributes:
        outputs: Mapping from alias names to (node_id, format, params).
    """

    outputs: dict[str, tuple[str, str | None, dict[str, Any]]] = field(
        default_factory=dict
    )


class PipelineGraph:
    """
    Represents a DAG of pipeline operations for fused execution.

    This class collects multiple LazyPipelineExpr nodes and their dependencies,
    serializes them to a JSON graph specification, and registers them as a
    single Polars plugin function call.

    The graph structure enables:
    - Zero intermediate materialization between composed operations
    - Single plugin call for the entire graph
    - Automatic topological ordering of execution
    - Multi-output support via aliases

    Example:
        >>> graph = PipelineGraph()
        >>> graph.add_node("img", img_pipeline, pl.col("image"), alias="original")
        >>> graph.add_node("blurred", blur_pipeline, input="img")
        >>> graph.set_output("mask", "tensor")  # Single output
        >>> from polars_cv import OptFlags
        >>> expr = graph.optimize(OptFlags.all()).to_expr()  # Returns fused pl.Expr
        >>>
        >>> # Or for multi-output:
        >>> graph.set_multi_output({"original": "png", "mask": "tensor"})
        >>> expr = graph.optimize(OptFlags.all()).to_expr()  # Struct expression
    """

    def __init__(self) -> None:
        """Initialize an empty pipeline graph."""
        self._nodes: dict[str, GraphNode] = {}
        self._output: GraphOutput | None = None
        self._multi_output: MultiGraphOutput | None = None
        # Mapping from alias names to node IDs
        self._alias_to_node: dict[str, str] = {}
        # Set by ``optimize()``. Serialization (``to_expr``) refuses to run on a
        # graph that has not passed through the optimization phase, so no exit
        # can silently emit an unoptimized graph — optimization lives in exactly
        # one place (``optimize()``, invoked by ``LazyPipelineExpr.sink``).
        self._optimized: bool = False
        # Engine-tier optimization toggles, set by ``optimize()`` from the
        # ``OptFlags`` and serialized in the graph's ``opt`` object for Rust.
        # Empty until optimized; an empty/absent object means all-on in Rust.
        self._opt_config: dict[str, bool] = {}
        # The graph the plugin runs, from ``optimize()``: Rust's answer
        # (``graph::optimize::Physical``) to the nodes as written.
        self._physical: dict[str, Any] | None = None
        # The optimized graph's JSON, built once: ``check()`` and ``to_expr()``
        # send the same text.
        self._json: str | None = None
        # Every node as written, while ``optimize()`` has narrowed ``_nodes``
        # to the ones the outputs read; ``_changed`` puts them back.
        self._written: dict[str, GraphNode] | None = None

    def _changed(self) -> None:
        """Forget what ``optimize()`` answered: it was for the nodes, aliases
        and outputs as they stood, and ``to_expr()`` refuses until it has run
        on them as they are now."""
        self._optimized = False
        self._physical = None
        self._json = None
        self._opt_config = {}
        if self._written is not None:
            self._nodes = self._written
            self._written = None

    def add_node(
        self,
        node_id: str,
        pipeline: "Pipeline",
        column: pl.Expr | None = None,
        *,
        input: str | None = None,  # noqa: A002
        alias: str | None = None,
    ) -> None:
        """
        Add a node to the pipeline graph.

        Args:
            node_id: Unique identifier for this node.
            pipeline: The Pipeline specification.
            column: The Polars column expression a root reads.
            input: The id of the node a continuation reads.
            alias: Optional user-defined alias for multi-output.

        Raises:
            ValueError: If the node reads both a column and a node, or neither.
        """
        self._changed()
        self._nodes[node_id] = GraphNode(
            node_id=node_id,
            pipeline=pipeline,
            column=column,
            input=input,
            alias=alias,
        )
        if alias is not None:
            self.add_alias(alias, node_id)

    def add_alias(self, alias: str, node_id: str) -> None:
        """Name ``node_id``'s output ``alias``. A node may carry several
        aliases; an alias names one node.

        Raises:
            ValueError: If ``alias`` already names a different node.
        """
        known = self._alias_to_node.get(alias)
        if known is not None and known != node_id:
            msg = (
                f"Alias {alias!r} names two different nodes; an alias names "
                "one output. Give each branch its own alias."
            )
            raise ValueError(msg)
        self._changed()
        self._alias_to_node[alias] = node_id

    def set_output(self, node_id_or_alias: str, sink: "str | Sink | None") -> None:
        """
        Set the output node and its sink for single-output mode.

        Args:
            node_id_or_alias: The node ID or alias whose output to return.
            sink: The output's sink: ``None`` for its own type, a format name
                (e.g. "tensor", "png") or a :class:`polars_cv.Sink` (a format
                with its parameters).
        """
        # Resolve alias to node_id if needed
        if node_id_or_alias in self._alias_to_node:
            node_id = self._alias_to_node[node_id_or_alias]
        elif node_id_or_alias in (self._written or self._nodes):
            node_id = node_id_or_alias
        else:
            raise ValueError(f"Node or alias '{node_id_or_alias}' not found in graph")

        sink = as_sink(sink, {})
        self._changed()
        self._output = GraphOutput(
            node_id=node_id,
            format=None if sink is None else sink.format,
            params={} if sink is None else dict(sink.params),
        )
        self._multi_output = None

    def set_multi_output(self, outputs: "Mapping[str, str | Sink | None]") -> None:
        """
        Set multiple outputs for multi-output mode.

        Args:
            outputs: Mapping from alias names to each output's sink: ``None``
                for its own type, a format name, or a :class:`polars_cv.Sink`
                for parameters of that output alone (``Sink.jpeg(quality=85)``).

        Raises:
            ValueError: If any alias is not found in the graph.
            TypeError: If an output is neither a format nor a ``Sink``.
        """
        multi = MultiGraphOutput()

        for alias, spec in outputs.items():
            sink = as_sink(spec, {}, alias)
            fmt = None if sink is None else sink.format
            own = {} if sink is None else dict(sink.params)

            # Find the node ID for this alias
            if alias not in self._alias_to_node:
                # List available aliases for helpful error message
                available = list(self._alias_to_node.keys())
                msg = (
                    f"Alias '{alias}' not found in graph. "
                    f"Available aliases: {available}. "
                    f"Use .alias('{alias}') to define it."
                )
                raise ValueError(msg)

            node_id = self._alias_to_node[alias]
            multi.outputs[alias] = (node_id, fmt, own)

        self._changed()
        self._multi_output = multi
        self._output = None

    # --- Optimization phase ---

    def optimize(self, flags: "OptFlags") -> "PipelineGraph":
        """Have Rust rewrite the logical graph into an equivalent physical one.

        The single optimization phase (see :mod:`polars_cv._optimize`).
        Construction and serialization never optimize. Python decides
        nothing here: it sends the nodes as written and the names of the
        enabled passes, and Rust (``graph::optimize``) answers with the graph
        the plugin runs, which :meth:`_to_dict` serializes.

        - **logical** passes (common-subexpression elimination, identity
          elimination, spatial-window pushdown) feed each other, so Rust
          repeats them until a round changes nothing.
        - **engine** passes are per-row lowering that runs later in Rust; their
          flags are captured into :attr:`_opt_config` and serialized in the
          graph's ``opt`` object (see :meth:`_to_dict`), gating the Rust
          ``OptConfig``.

        Every pass is output-preserving and byte-identical when toggled (see
        ``tests/test_optimize_equivalence.py``). The nodes as written are left
        as they are.
        """
        from polars_cv._lib import _optimize_nodes
        from polars_cv._optimize import LOGICAL_PASS_NAMES

        self._drop_unread_nodes()
        passes = [name for name in LOGICAL_PASS_NAMES if flags.enabled(name)]
        table = self._slot_table()
        named = {node_id: node_id for node_id in self._nodes}
        nodes: list[list[Any]] = []
        for node_id, node in self._nodes.items():
            if node.column is not None:
                reads: int | str = table.index(node.column)
            else:
                assert node.input is not None  # a node without a column reads one
                reads = node.input
            # As written: Rust binds each `this` where the plan decides it.
            nodes.append(
                [node_id, node.pipeline._to_node_dict(table.index, named, reads, False)]
            )
        written = {"nodes": nodes, "outputs": self._output_node_ids()}
        self._physical = json.loads(_optimize_nodes(json.dumps(written), passes))
        # Engine-tier flags do not rewrite the graph; they ride to Rust in the
        # serialized `opt` object, keyed by the Rust `OptConfig` field names.
        self._opt_config = flags.engine_opt()
        self._json = None
        self._optimized = True
        return self

    def _dependencies(self, node_id: str) -> list[str]:
        """The nodes ``node_id`` depends on: its input, then each node its ops
        read (``Plan.operands``, Rust's ``operands()``)."""
        node = self._nodes[node_id]
        found = [] if node.input is None else [node.input]
        for read in node.pipeline._plan.operands():
            if read not in found:
                found.append(read)
        return found

    def _graph_policy(self, attr: str) -> str:
        """A graph-level per-row policy (``_on_error``/``_on_null_param``):
        the one non-default value the composed pipelines set, or ``"raise"``.

        Raises:
            ValueError: If they set different non-default values.
        """
        policies = {
            getattr(node.pipeline, attr)
            for node in self._nodes.values()
            if getattr(node.pipeline, attr) != "raise"
        }
        if len(policies) > 1:
            msg = (
                f"Conflicting {_POLICIES[attr]} policies in composed pipelines: "
                f"{sorted(policies)}. All pipelines in a graph must agree."
            )
            raise ValueError(msg)
        return policies.pop() if policies else "raise"

    def _output_node_ids(self) -> list[str]:
        """The nodes the outputs read, in output order. Before an output is
        set, nothing says which nodes matter, so every node counts as one."""
        if self._multi_output is not None:
            return [node_id for node_id, _, _ in self._multi_output.outputs.values()]
        if self._output is not None:
            return [self._output.node_id]
        return list(self._nodes)

    def _drop_unread_nodes(self) -> None:
        """Keep only the nodes some output reads, directly or through others.

        Not an optimization: Rust executes only what the outputs reach, so an
        unread node (``merge_pipe``'s own node, a branch no alias selects)
        changes no output, only the wire, the cache key and ``show_graph``.
        """
        reached: set[str] = set()
        stack = self._output_node_ids()
        while stack:
            node_id = stack.pop()
            if node_id not in reached:
                reached.add(node_id)
                stack.extend(self._dependencies(node_id))
        if len(reached) < len(self._nodes):
            self._written = self._nodes
            self._nodes = {k: v for k, v in self._nodes.items() if k in reached}

    def to_expr(self) -> pl.Expr:
        """
        Convert the graph to a Polars expression.

        This serializes the entire graph to JSON and registers it as a
        single plugin function call.

        Returns:
            A Polars expression that executes the fused graph.
            - For single output ("_output" only): Binary column
            - For multi-output: Struct column with named Binary fields

        Raises:
            ValueError: If no output is set.
            RuntimeError: If the graph has not been optimized. Call
                ``optimize(flags)`` first (``.sink()`` does this).
        """
        import polars_cv._plugin as _plugin

        if self._output is None and self._multi_output is None:
            raise ValueError(
                "No output set. Call set_output() or set_multi_output() first."
            )

        # Serialization only serializes. Optimization (every logical pass) is
        # the explicit `optimize(flags)` phase — the single site, invoked by
        # `LazyPipelineExpr.graph()` (which `.sink()` runs). `to_expr()` refuses
        # an un-optimized graph rather than silently emitting one, so a graph
        # built by hand cannot diverge from `sink()`.
        if not self._optimized:
            raise RuntimeError(
                "PipelineGraph.to_expr() requires the optimization phase to run "
                "first. Use `.sink(...)` (which optimizes with opt_flags), or "
                "`graph.optimize(flags).to_expr()` for the low-level path."
            )

        # Unified graph execution handles both single and multi-output
        return _plugin.call(
            "vb_graph",
            args=self._inputs(),
            kwargs={"graph_json": self._to_json()},
        )

    def _slot_table(self) -> SlotTable:
        """The plugin's inputs, in order: each distinct root column, then each
        distinct expression parameter (identity by ``Expr.meta.eq``).

        Derived from the nodes as written, so every reader gets the same
        positions. The plugin is given the ones the optimized graph still
        reads (:meth:`_inputs`).
        """
        table = SlotTable()
        for node in self._nodes.values():
            if node.column is not None:
                table.add(node.column)
        for node in self._nodes.values():
            for expr in node.pipeline._get_expr_columns():
                table.add(expr)
        return table

    def _inputs(self) -> list[pl.Expr]:
        """The plugin's inputs, in order. Unoptimized, that is the whole slot
        table; optimized, the ones Rust says the physical graph reads, in the
        positions its JSON names: one authority for both, so positions and
        arguments cannot disagree."""
        columns = self._slot_table().columns
        if self._physical is None:
            return columns
        return [columns[i] for i in self._physical["inputs"]]

    def _output_spec(
        self, node_id: str, fmt: str | None, params: dict[str, Any]
    ) -> dict[str, Any]:
        """One output on the wire: its node and its sink (none for its own
        type). Everything else about the output is planned by Rust from the
        graph itself."""
        if fmt is None:
            return {"node": node_id}
        return {"node": node_id, "sink": {"format": fmt, **params}}

    def check(self) -> None:
        """Refuse a graph the plugin would refuse, now: compile and plan it,
        and check every output's sink, through the plugin's own code
        (``_lib.check_graph``). Raises ``ValueError``."""
        from polars_cv._lib import check_graph

        check_graph(self._to_json())

    def explain(self) -> str:
        """The graph as the plugin will run it, as text.

        Each node in execution order (``n0``, ``n1``, … as on the wire): what
        it reads, then each op with the state the planner gives its result
        (domain, dtype, shape with ``?`` where a size is not known until a
        row runs). Ops marked ``|`` form one fused segment, which the engine
        passes named on the last line rewrite as each row's layout is
        planned. Then each output (each struct field, ``_error`` included)
        with its sink and planned Polars dtype.

        Described by the plugin from the planning ``check()`` runs and the
        schema's output types, so it cannot describe another graph; the
        planning is done without the input columns' types, which polars
        supplies only when the query is planned, so a source that takes its
        dtype or sizes from its column shows them unknown, and an output whose
        type the column decides says so. :meth:`show_graph` draws the same
        description.
        """
        from polars_cv._lib import explain_graph

        return explain_graph(self._to_json(), self._input_names())

    def _input_names(self) -> list[str]:
        """Each plugin input's expression, as the description names it."""
        return [str(expr) for expr in self._inputs()]

    def _wire_ids(self) -> dict[str, str]:
        """Each node's id on the wire, keyed by its build-time id.

        Node ids are generated per build (``uuid4``), so the wire names each
        node by its position instead (ops that read a node included, through
        ``Plan.to_spec``): the same pipeline built twice then serializes to the
        same JSON, which is what lets polars' CSE merge the two plugin calls
        (it compares their kwargs) and the compiled-graph cache reuse one
        entry.
        """
        return {node_id: f"n{i}" for i, node_id in enumerate(self._nodes)}

    def _physical_nodes(self) -> dict[str, Any]:
        """The nodes the plugin runs, by wire id: Rust's once optimized, the
        nodes as written before."""
        if self._physical is not None:
            return self._physical["nodes"]
        return self._written_nodes(self._wire_ids())

    def _written_nodes(self, wire: dict[str, str]) -> dict[str, Any]:
        """The nodes as written, on the wire (an unoptimized graph's)."""
        table = self._slot_table()
        nodes: dict[str, Any] = {}
        for node_id, node in self._nodes.items():
            if node.column is not None:
                reads: int | str = table.index(node.column)
            else:
                assert node.input is not None  # a node without a column reads one
                reads = wire[node.input]
            nodes[wire[node_id]] = node.pipeline._to_node_dict(table.index, wire, reads)
        return nodes

    def _to_dict(self) -> dict[str, Any]:
        if self._output is None and self._multi_output is None:
            raise ValueError("No output set")

        if self._physical is not None:
            # Optimized: the nodes are Rust's, and each output reads the node
            # Rust says now computes it.
            wire = dict(zip(self._output_node_ids(), self._physical["outputs"]))
        else:
            wire = self._wire_ids()
        nodes_dict = self._physical_nodes()

        # Build unified outputs dict (always use "outputs" format)
        outputs_spec: dict[str, Any] = {}

        if self._multi_output is not None:
            # Multi-output mode
            for alias, (node_id, fmt, params) in self._multi_output.outputs.items():
                outputs_spec[alias] = self._output_spec(wire[node_id], fmt, params)
        else:
            # Single output mode - use "_output" as the key
            assert self._output is not None
            outputs_spec["_output"] = self._output_spec(
                wire[self._output.node_id], self._output.format, self._output.params
            )

        graph_spec = {
            # Wire-format version; the Rust side refuses any other instead of
            # misparsing it.
            "version": 2,
            "nodes": nodes_dict,
            "outputs": outputs_spec,
            # Engine-tier optimization toggles → Rust `OptConfig`. Keys are the
            # `OptConfig` field names; missing keys default on. Distinct opt
            # settings key distinct compiled-graph cache entries, so a per-query
            # toggle actually re-executes.
            "opt": self._opt_config,
        }

        # Both per-row policies are graph-level settings collected from the
        # composed pipelines; distinct non-default policies are ambiguous.
        # Emitted only when non-default, so unaffected graphs serialize
        # byte-identically to before.
        for attr, key in _POLICIES.items():
            policy = self._graph_policy(attr)
            if policy != "raise":
                graph_spec[key] = policy

        return graph_spec

    def _to_json(self) -> str:
        """
        Serialize the graph to JSON for the Rust backend.

        Always uses unified "outputs" format. Single output uses "_output" key.
        The Rust backend determines whether to return Binary or Struct based on
        the number of outputs.

        Returns:
            JSON string representation of the graph.
        """
        if self._json is not None:
            return self._json
        text = json.dumps(self._to_dict())
        if self._optimized:
            self._json = text
        return text

    def topological_order(self) -> list[str]:
        """
        Get nodes in topological order (dependencies first).

        For multi-output graphs, includes all nodes reachable from any output.

        Returns:
            List of node IDs in execution order.
        """
        visited: set[str] = set()
        order: list[str] = []

        def dfs(node_id: str) -> None:
            if node_id in visited:
                return
            visited.add(node_id)

            if node_id in self._nodes:
                for dependency in self._dependencies(node_id):
                    dfs(dependency)
                order.append(node_id)

        # Get all output nodes
        output_nodes: set[str] = set()
        if self._output:
            output_nodes.add(self._output.node_id)
        if self._multi_output:
            for node_id, _, _ in self._multi_output.outputs.values():
                output_nodes.add(node_id)

        # DFS from all output nodes
        for node_id in output_nodes:
            dfs(node_id)

        return order

    def show_graph(self) -> "graphviz.Digraph":
        """The graph as the plugin will run it, drawn: the description
        :meth:`explain` prints, laid out (a box per node, an edge per read,
        every output into one ``SINK`` box). Needs the ``viz`` extra, and
        Graphviz's ``dot`` to render the result."""
        import json

        from polars_cv._graph_viz import draw
        from polars_cv._lib import describe_graph

        return draw(json.loads(describe_graph(self._to_json(), self._input_names())))
