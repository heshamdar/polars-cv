# AGENTS.md — Rust Plugin (`polars-cv/src/`)

> Read the [root AGENTS.md](../../AGENTS.md) first for project-wide context.
> Update this file when you change graph execution, source/sink handling, parameter resolution, or the plugin function interface.

## Purpose

The **Rust plugin layer** bridging the Python API with `view-buffer`. Responsible for:

- **Graph execution** — parsing JSON pipeline graphs and executing them topologically
- **Source decoding** — converting Polars Series data into `ViewBuffer` instances
- **Sink encoding** — converting `ViewBuffer` results back into Polars-compatible output
- **Parameter resolution** — resolving literal vs expression parameters per-row
- **Output dtype inference** — determining Polars output types at planning time
- **Cloud I/O** — reading from S3, GCS, Azure, HTTP/HTTPS

**This is execution-time code.** It runs when Polars evaluates the expression, not when the user constructs the pipeline.

## Key Files

What each module is for is in [`MODULES.md`](../../MODULES.md), generated from
the modules' `//!` headers (first sentence = summary); the rest of each header
says more. A new module needs one.

**The graph wire format is closed, struct by struct.** `GraphNode`,
`UnifiedGraph`, `OutputSpec` and `GraphKwargs` carry
`#[serde(deny_unknown_fields)]`, and every op, geometry function, source and
sink is a variant of a `#[derive(Ops)]` family, whose wire refuses an unknown
field by construction — so anything Python sends must be declared
on the Rust struct — including `domain`/`output_dtype`, which only the Python
visualizer consumes. It was permissive before, which is how node-level
`shape_hints` went on being serialized long after the last reader was removed,
costing a distinct compiled-graph cache entry for pipelines that execute
identically (`graph_json` is the cache key).

**Each of them needs its own attribute**: serde's `deny_unknown_fields` does not
descend into nested types. Closing `GraphNode` alone left everything it holds
wide open, which mattered most for the source spec — it carries `allowed_roots`, so
a misspelled key deserialized to `None`, i.e. no path sandbox, silently. Adding
a struct to the wire format means adding the attribute to it too; the node's
being closed says nothing about its children.

Op and format names are closed too: `TypedOp` and `formats::from_wire`
dispatch by name and reject one no family defines.


## Core Architecture

### The `vb_graph` Expression

Single entry point for all pipeline execution, registered via `#[polars_expr]`:

- `inputs[0..n]` — source column(s)
- `inputs[n..]` — expression parameter columns (dynamic per-row values)
- `kwargs.graph_json` — JSON-serialized `UnifiedGraph`; an expression parameter
  is `{"$slot": i}`, the index of its input column (the Python `SlotTable`
  assigns them: root columns first, then each distinct expression by
  `Expr.meta.eq`). No names cross the boundary.

Returns a single `Series` (typed column for single output, Struct for multi-output).

### Graph Execution Flow

Execution is split into a cacheable **compile** phase and a per-call phase
(`graph/compiled/`):

1. `get_or_compile()` fetches a `CompiledGraph` from a process-wide cache
   keyed by `graph_json` with every `cloud_options` value redacted
   (`credentials::split`) — hash plus full string equality, never the hash
   alone. It returns the call's own parsed cloud options beside the graph;
   they go to `execute` and its fetchers and are never cached. On miss, `CompiledGraph::compile()` parses the JSON, computes the
   topological order, records the highest slot any param reads (each call
   checks it against the inputs supplied), and resolves
   all-literal ops once (`OpResolver::Static`); ops with dynamic params
   re-resolve per row through typed slot reads (`OpResolver::Dynamic`).
2. Per call: build `ParamCtx` (typed accessors over the input series) and
   `resolved_output_specs` (per-call `"auto"` dtype/ndim resolution from the
   input column type — shared with plan-time `unified_output_dtype`).
3. Per-row: decode sources → apply operations (ViewExpr chain) → encode outputs.
   Nodes run in the order `UnifiedGraph::scheduled` gives: dependencies first,
   a node nothing reads before one that leaves a buffer for others, then the
   branch already under way. A node's output goes to its last reader as its
   own (`PlannedInput::Node { take }`, `NodePlan::release`, from
   `last_readers`): written in place when nothing else holds its storage, and
   freed with that reader's work. A graph output is held to the row's end.
4. Collect row results into the appropriate Polars Series type

**Cache-safety invariant:** `CompiledGraph` must contain nothing derived from
the data (no input dtypes, shapes, row counts, or null masks) — one cached
graph must behave identically across heterogeneous inputs — and no
credential: `compile` takes only the redacted graph, so graphs differing only
in credentials share an entry and each call reads with its own. See the module
docs in `graph/compiled/mod.rs` and `tests/test_graph_cache.py`.

### Op resolution

The typed op is a `GraphStep<Wire>`; resolving it (derived: each per-row
field read from its column, then `check()` with every value known) gives the
`GraphStep<Exec>` that runs. Buffer ops are a view-buffer `ViewDto`
(`GraphStep::Buffer`), executed through `ViewExpr::apply_op`, which lowers an
op that runs as another (`ComputeOp::lowered`); ops that involve graph
topology (node references, per-row expression columns) are `GraphOp`s
(`GraphStep::Graph`) and never enter view-buffer's vocabulary — the executor
dispatches on their `Role`. An op with no per-row field resolves once at
compile time (`OpResolver::Static`); the rest resolve per row.

### Source Decoding (`graph/decode.rs`)

| Source Format | Decoding |
|---------------|----------|
| `auto` (the Python default) | Routed to the concrete source below, carrying the auto settings it reads, by `Source::route` (`formats/source.rs`) from the column dtype: String → `file_path`, List/Array → `list`/`array`, Binary → `blob` if the bytes start with `protocol::MAGIC_BYTES` else `image_bytes`. Routed once per batch (dtype is row-invariant), not per row; an unroutable dtype errors |
| `image_bytes` | Decode PNG/JPEG/TIFF via `ImageAdapter` → `ViewBuffer` (alpha channels preserved unless `channels="rgb"`). Where every reader of the image starts with a crop, a JPEG or PNG decode may make only the part they read (`NodeOutput::Part`; root `AGENTS.md`, "What of a decoded image a row reads") |
| `blob` | VIEW protocol binary (header + data) → `ViewBuffer` |
| `raw` | Raw bytes with explicit dtype → `ViewBuffer` |
| `file_path` | Two stages: `fetch.rs` reads the bytes from local/cloud/HTTP, then they decode as `image_bytes` (alpha channels preserved unless `channels="rgb"`). The fetch stage is also exposed on its own as `.cv.read_bytes()` (`read_bytes.rs`) — same code, decode omitted |
| `contour` | Decode geometry into `Outline`s (regions and open lines, `is_closed`), in the contour domain; a mask is the separate `rasterize` op, which fills regions (lines are drawn by `stroke` first, `transforms::stroke`); every region op (`area`, `offset`, `union_all`, …) refuses a line through `Outline::region` (the one rule and message the `.contour` accessors share). `ContourColumn` (`namespaces/columns.rs`, the plugin's one contour reader, over the column's Arrow arrays) accepts either shape the column takes — one contour per row (`Struct`) or the whole set (`List(Struct)`, what `extract_contours().sink()` emits) — dispatching on the list's *element dtype*, since a `List` of point structs is one contour's ring. `rasterize` paints a set as a union via `geometry::rasterize::rasterize` |
| `list` / `array` | Zero-copy (when contiguous) or copy from Polars nested types |

Alpha channels are preserved during image decoding unless the source fixes the channel layout. RGBA → `[H, W, 4]`, GrayA → `[H, W, 2]`. With `channels="rgb"` (`ChannelLayout::Rgb`), `decode_image_bytes` turns every decoded image into `[H, W, 3]` after the orientation step (`ImageAdapter::to_rgb`: gray repeated in all three, as `convert_color` gray → rgb does it, alpha sliced off as a view), and `plan::source_state` plans the channel axis as 3; an `auto` source refuses it over a column that routes to no image decode (`Source::route`, and at plan time `Source::check_column`). Each op's `OpShape` gives its output channel count (axis 2), which the Rust planner (`plan::step`) reads for planning-time channel inference; Rust implements the corresponding behavior based on the buffer's actual channel count.

### Sink Encoding (`graph/encode.rs`)

| Sink Format | Output Type | Encoding |
|-------------|-------------|----------|
| `tensor` | `polars_cv.ndarray` | Zero-copy struct with `{data, dtype, shape, strides, offset}`, tagged (`ExtType::NdArray`) |
| `png` / `jpeg` / `webp` / `tiff` | Binary | Encode `ViewBuffer` to image format bytes. `encode_sink` (`execute.rs`) rejects non-`u8` for JPEG/WebP before encoding; PNG carries bit depth through (`ImageAdapter::to_dynamic_image` builds 8-bit variants for `U8`, 16-bit for `U16`, and rejects anything else); TIFF handles float |
| `blob` | Binary | VIEW protocol serialization |
| `list` | List(...) | Typed nested list preserving dtype |
| `array` | Array(..., shape) | Fixed-size array preserving dtype |
| *(none)*: `sink()` | Varies | The output's own type (a buffer has none): scalar → its planned dtype (Float64 unless cast), vector → List, contour → List[Struct], histogram buckets → Struct. The only form a scalar, contour or histogram has; a vector also takes `array` |

### Planning-Time Type Inference (`unified_output_dtype`)

Runs at Polars planning time (NOT execution time). Parses the graph JSON, resolves `auto` dtypes, and returns the Polars `Field` with the correct output `DataType`.

**Critical invariant:** The dtype returned here MUST match what `execute_graph` produces. Divergence causes Polars errors at collect time.

An input column of a type its field could read from no row is refused here, for a source (`Source::check_column`) and for every per-row parameter and data operand (`params::check_input_type`).

## Contour/Bbox Plugin Functions

`namespaces/point.rs` and `namespaces/contour.rs` expose direct plugin expression functions for `.point` / `.contour` / `.bbox` namespaces. These **bypass `vb_graph`** and operate on Struct/List columns directly. `image_metadata.rs` and `read_bytes.rs` bypass it the same way for the `.cv` namespace's non-pipeline methods.

`tests/test_registry_parity.py::test_namespace_plugin_symbols_match_registrations` pins both directions of this surface — add any new module carrying a namespace `#[polars_expr]` to the file list it scans, or the symbol silently escapes the check.

These functions bypass `vb_graph` but use its per-row wire form. Each parses its own typed definition (`namespaces/fns.rs`: a `ContourFn`/`PointFn`/`BBoxFn` variant, or the `GeometryOp` a pipeline op shares) with `GeomParams::parse`, strictly by name: a field is `M::V<T>` — the literal, or `{"$slot": n}` naming the extra input the generated Python `_GeomNamespace._call` appended — or a `ColumnRef` data operand. `GeomParams` resolves them through the same `ParamCol` accessors `params.rs` uses, and rejects an out-of-range slot or an extra input no field reads, so a builder/reader drift fails loudly instead of silently dropping an operand. The Python methods are generated from `tests/golden/geom_catalog.json`.

Key functions in `namespaces/contour.rs`:
- `contour_pairwise_iou`, `contour_correspond`, `contour_label_reduce`
- `bbox_pairwise_iou`, `bbox_correspond` (these two live in `namespaces/bbox.rs`) — rectangle overlap is a two-interval
  intersection, so these stay analytic (`pairwise::bbox_iou`) rather than going
  through general polygon boolean ops. Both share `pairwise_rows` /
  `correspond_rows` (and `pairwise::greedy_assign`) with the contour matcher,
  so the greedy matching policy lives in one place.
- Graph-side `label_reduce` (`GraphOp::LabelReduce` in `catalog/graph.rs`: buffer + contour column operand → vector)

`contour_label_reduce` and the graph-side `label_reduce` are two entry points onto
**one** implementation: `view_buffer::geometry::label`'s `region_pixels` (which pixels
a region holds) then `reduce_regions` (the reduction over them), which
`score_contours_on_buffer` composes. The graph side takes the regions through the row's
`RegionCache` (`graph/row.rs`), so every `label_reduce` over the same contours in a row
(`region_stats` runs one per map) shares one scan. Both parse their
`reduction`/`region_mode` against that module's `NAMED` tables. Do not
reintroduce a plugin-local scorer — the previous one drifted into a second dialect with
no `boundary` mode and no centroid fallback, and the only parity test covered `bbox`,
the one mode where the two happened to agree.

## Output-size budget

The memory limit on one op's output is the engine's
(`view_buffer::ops::validation::check_output_size`, the one statement of the
rule and its error). The plugin never restates it: a fused op meets it in
`ViewExpr::try_apply_op`, a geometry op in the engine's `validate_concrete`
(`run_geometry_op`), every other step in `GraphStep::validate_concrete`
(`step_buffers`), and `crops`, whose count only the row knows, calls
`validation::check_output_shape` once it has it. So does the list sink for the
lists of an array without elements (`refuse_lists_of_nothing`).

## Adding a New Operation (Rust Side)

1. **`view-buffer`**: Implement the op — see [`view-buffer/AGENTS.md`](../../view-buffer/AGENTS.md)
2. **The family**: add the op as a variant of its family enum (the view-buffer engine enum, or `GraphOp` in `catalog/graph.rs` for a graph-level step) with `#[op(name, sample)]` and wire-typed fields (`M::V<T>`/`M::L<T>`); its family's generic `shape()`/`check()` cover it. Then re-bless the catalogue and run `scripts/gen_ops.py`
3. **Test**: Ensure the operation works end-to-end via Python tests

## Error Handling

- Data-dependent errors are `Result`s: every op's required `Op::validate` runs against the concrete input before the op executes (`ViewExpr::try_apply_op` for buffer segments; direct calls for the other steps), so a shape the plan never saw is a row error. A remaining panic is an engine bug: it is caught per row in `CompiledGraph::execute_rows`, reported as "internal error: the engine panicked: …", and follows the `RowErrorPolicy`. A call-level catch around the whole of `CompiledGraph::execute` is the backstop for everything outside a row (call setup, a range's own loop, `build_series_from_spec`): "Pipeline batch failed (…): internal error: the engine panicked: …", under every policy. Without it the panic reaches pyo3-polars' FFI catch, which reports a bare `PanicException` with no message. `tests/test_engine_no_panics.py` guards the no-panic property.
- Source decoding errors produce `polars_err!(ComputeError: ...)` with descriptive messages
- Null inputs produce null outputs (null propagation)
- `on_error="null"` on source spec: decode errors produce `None` for that node instead of propagating (read once at compile into the node's `PlannedDecode.source_null`)
- Graph-level `RowErrorPolicy` (`graph.on_error`: `raise` | `null` | `null_with_message`): any `Result` error while producing a row either fails the expression (raise), nulls all of that row's outputs (null), or additionally records the message in a reserved `_error: String` struct field (null_with_message — forces struct output even for single-output graphs; `unified_output_dtype` mirrors this so plan==exec). Set from Python via `Pipeline.on_error()`. Engine panics are covered: they are caught per row and treated as that row's error.
- `NullParamPolicy` (`params.rs`; `graph.on_null_param`: `raise` | `null`) — a **null in a per-row expression parameter column**, which is not the same thing as an error. It is a shared mechanism, not per-op: every null reaches `ParamCol::on_null`, the only caller of the null error, which flags the `ParamCtx` (`null_hit: Cell<bool>`) under `Null` and always returns `Err` so resolution short-circuits with no placeholder value reaching an op. One site in `graph/compiled/run.rs` clears the flag before a fallible resolution and tests it after — dynamic op resolution (a source has no per-row parameter) — and a flagged error ends the node there with no output, once the steps before it have run (one of them failing is the row's failure, as it is when the steps are separate nodes). That is the *existing* null-propagation path (`source(on_error="null")`), so nulling is **node-scoped**: only outputs depending on that node go null. Set from Python via `Pipeline.on_null_param()`; the geometry namespaces get it as an `on_null` kwarg applied by `GeomParams::row`. Independent of `RowErrorPolicy`, so it records no `_error` message and does not weaken any other error reporting.
- A step reads another node only as one of its `GraphStep::operands`, through `RowOutputs::operands` (`graph/row.rs`): the positions are compiled once from `operands()`, and a node with no output this row nulls the reader there, for every step alike, so a null operand propagates node-scoped like a null input. `RowOutputs`'s storage is private to its module and `run_step` receives only the gathered operands, so a step that reads another node some other way does not compile; a new operand-reading op only declares the operand in `operands()`. A reference to a node the graph does not have is refused when the graph is parsed (`UnifiedGraph::check_references`), never at a row.
- One exception, and it is not a parameter: `GraphOp::LabelReduce` (`Role::LabelReduce`) reads its *contours operand* by column name through `ParamCol::at` (the column and its broadcast row, read by `ContourColumn`) and maps a null to an **empty score vector**, not a null. That is a data operand with pre-existing semantics, deliberately left alone — `at` is the one accessor with no `on_null` path.

## Dependencies

`polars-cv/Cargo.toml` lists them, each with the reason for its features.
There is deliberately no `tokio` dependency: futures run on polars' `ASYNC`
runtime (`polars_core::runtime::ASYNC`, the plugin's copy), and the root
`clippy.toml` refuses building another tokio runtime.
