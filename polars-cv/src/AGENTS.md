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

## Build

```bash
cd polars-cv
maturin develop            # Builds cdylib (debug) and installs into .venv
```

Debug, not `--release`: it is what CI and `scripts/verify.sh` build, every test
passes against it, and `--release` re-optimises the whole polars stack for
several minutes. Benchmarks build with `--profile benchmark` (release with thin
LTO); `--release` is for distributable wheels.

## Key Files

| File | Responsibility |
|------|---------------|
| `lib.rs` | PyO3 module entry, `vb_graph` expression function, `unified_output_dtype`, and the `#[pymodule]` that registers every Python-visible class and function, and the `#[pyfunction]` catalogue/check FFI (`enum_catalog`, `op_catalog`, `io_catalog`, `geom_catalog`, `check_graph`, `explain_graph`/`describe_graph`, `check_geom_call`, the geometry `*_schema` functions). The `Plan`/`PlanState` classes and `_plan_from_json`/`_plan_state_from_json` are defined in `plan.rs`, `pass_catalog` in `passes.rs`, `ArrowBytes` and `binary_rows` in `output.rs` |
| `image_metadata.rs` | Header-only metadata plugin functions (`image_width`, `image_height`, `image_channels`, `image_dtype`) |
| `fetch.rs` | Stage one of every path-based read: path column → bytes through `Fetcher` (one per call and path column: each row fetches its path and a window of the next rows' on polars' `ASYNC`, distinct paths once, a body freed after its last row; `bytes`, `header`) and `parse_on_error`. Shared by the `file_path` source and `read_bytes.rs`; owns `PathPolicy`, the `allowed_roots` sandbox both of them check against. Fetch concurrency is **not** a knob here — it is polars-io's `POLARS_CONCURRENCY_BUDGET` semaphore (the plugin's copy, separate from the host's), taken one permit per request in `cloud.rs` |
| `read_bytes.rs` | `read_file_bytes` plugin function — `fetch.rs` with the decode omitted, for byte-identical passthrough |
| `graph/types.rs` | `UnifiedGraph`, `GraphNode`, `OutputSpec`, `RowResult` — graph execution engine, `on_error` handling |
| `graph/compiled/` | `CompiledGraph`: `compile.rs` (parse, slot-bound params, topo order, output planning, static op resolution), `cache.rs` (the process-wide compiled-graph cache, `get_or_compile`), `run.rs` (the row loop: `ExecState`, fused engine segments and their per-layout plan cache, `Carried`, the output-schema guard); the module docs hold the cache-safety invariants |
| `graph/row.rs` | `RowOutputs` — one row's node outputs, read for a step only through `RowOutputs::operands` (positions compiled from the step's `operands()`; a null operand nulls the reader), and `run_step`, every non-fusable step's body, given its input and operands already gathered and validated |
| `graph/decode.rs` | Source decoding: a row of an input column to the buffer a node starts from (blob/raw/image bytes, in place where the bytes allow; list/array columns) |
| `graph/encode.rs` | Sinks: `dtype_for_output` (the planned output dtype), `encode_node_output` (each row's value), `build_series_from_spec` (the Series the rows assemble into) |
| `graph/explain.rs` | `describe`: the graph as it will run (`Description`), built from `planned_node_states` and the schema's output types; its `Display` is `explain()`, its JSON what `show_graph()` draws |
| `namespaces/exec.rs` | `execute_geometry_op` / `execute_region_op` — the one geometry-step runner, shared by the pipeline graph and the op-backed `.contour` accessors |
| `catalog/` | The typed op catalogue: `typed_ops!` lists the op families (view-buffer's engine enums, and `catalog/graph.rs`'s `GraphOp` for graph-only ops), each generic over `Mode` and deriving `Ops`/`Resolve`; `TypedOp` holds the `Wire` op, resolved per row to the `Exec` op and wrapped as a `GraphStep`; `op_catalog.json` is generated from it |
| `formats/` | Typed sources and sinks: the `Source`/`Sink` families (`#[derive(Ops)]`, one variant per format), tagged by `"format"` (`io_catalog.json`) |
| `execute.rs` | Decode/encode helpers shared by graph execution |
| `graph/step.rs` | `GraphStep<M>` — a node's operation, generic over the mode: `Buffer(ViewDto)`, the domain-changing engine families (geometry, reduction, histogram, perceptual hash), `Lut(LutOp)` (a buffer op that can fail on a value) and `Graph(GraphOp)`. `GraphStep<Wire>` is the typed op; its rule methods are what the planner and the FFI read |
| `allocator.rs` | The global allocator: polars' own (its `polars.polars._allocator` capsule), except in the lib's unit tests, where `test_alloc` counts allocations. pyo3-polars' `PolarsAllocator` with an allocation-free capsule lookup (C API only, no `Python::attach`): under pyo3 0.29.3 `PolarsAllocator` re-entered itself on macOS and the extension segfaulted on import (pola-rs/polars#29731); a re-entered lookup now aborts with that reason. `_lib.__allocator__` reports the allocator it chose and `tests/test_allocator.py` requires `"polars"`: without the capsule it falls back to the system `malloc` |
| `row_split.rs` | `run_split`/`split` — the one row splitter: a call's rows in contiguous ranges, run on the calling thread and on whatever `THREAD_POOL` threads are idle, results in row order. A call first times a few rows on its own thread (`Probe`) and invites one helper per 200 µs of the work that measurement says is left, so the count never depends on how fast the host wakes a thread. One plugin-wide budget (`BUSY`, the pool's size) counts every thread running rows; nothing outlives a call, so how one query ran cannot decide how the next runs. Tests asserting thread counts take `exclusive_pool()`. Geometry functions reach it only through `GeomParams::map_rows`, which adds the per-range null-parameter context |
| `namespaces/columns.rs` | `ContourColumn`, `PointColumn`, `BBoxColumn` — the one reader per geometry type: rows read straight from the column's Arrow arrays, numeric fields by name (`POINT_FIELD_SPELLINGS`, `BBOX_FIELD_NAMES`), a null field an error naming the row. Every geometry consumer reads through them (the `.contour`/`.point`/`.bbox` functions, the `contour` source, `label_reduce`) |
| `params.rs` | `ParamCtx`/`ParamCol` — the per-call view of expression-parameter columns every typed `Param<T>` reads through, with the null policy. The planner never resolves an op: it reads the `Wire` op's rules, where a per-row value is unknown |
| `output.rs` | Numpy/torch zero-copy struct output (`NumpyRowOutput`, `build_numpy_series`) |
| `ext_types.rs` | `ExtType`: the polars-cv Arrow extension types. Builds tagged *outputs* only (`ExtType::tag` / `dtype`, e.g. `SinkKind::NdArray`); inputs never arrive tagged because `polars_cv._plugin.call` passes `.ext.storage()`, so nothing registers with polars-core's extension registry |
| `cloud.rs` | Cloud storage and HTTP file reads via `object_store` + `reqwest` |
| `cloud_auth.rs` | Bearer-token sourcing for the OAuth backends (GCS/Azure): federated ADC delegation to `gcloud`, `token_command`, expiry-aware caching |
| `namespaces/contour.rs` | Contour namespace plugin functions (IoU, matching, label_reduce) and the matching drivers the bbox matchers share |
| `namespaces/bbox.rs` | BBox namespace plugin functions (per-box measures and transforms, NMS, `bbox_pairwise_iou`, `bbox_correspond`) |
| `namespaces/point.rs` | Point geometry plugin functions |
| `namespaces/params.rs` | `GeomParams` — per-row resolution of those namespace functions' typed kwargs (`Param<T>` fields, `ColumnRef` operands), with the shared null policy and the check that every extra input is read exactly once |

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
   keyed by `graph_json` — hash plus full string equality, never the hash
   alone. On miss, `CompiledGraph::compile()` parses the JSON, computes the
   topological order, records the highest slot any param reads (each call
   checks it against the inputs supplied), and resolves
   all-literal ops once (`OpResolver::Static`); ops with dynamic params
   re-resolve per row through typed slot reads (`OpResolver::Dynamic`).
2. Per call: build `ParamCtx` (typed accessors over the input series) and
   `resolved_output_specs` (per-call `"auto"` dtype/ndim resolution from the
   input column type — shared with plan-time `unified_output_dtype`).
3. Per-row: decode sources → apply operations (ViewExpr chain) → encode outputs
4. Collect row results into the appropriate Polars Series type

**Cache-safety invariant:** `CompiledGraph` must contain nothing derived from
the data (no input dtypes, shapes, row counts, or null masks) — one cached
graph must behave identically across heterogeneous inputs. See the module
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
| `image_bytes` | Decode PNG/JPEG/TIFF via `ImageAdapter` → `ViewBuffer` (alpha channels preserved unless `channels="rgb"`) |
| `blob` | VIEW protocol binary (header + data) → `ViewBuffer` |
| `raw` | Raw bytes with explicit dtype → `ViewBuffer` |
| `file_path` | Two stages: `fetch.rs` reads the bytes from local/cloud/HTTP, then they decode as `image_bytes` (alpha channels preserved unless `channels="rgb"`). The fetch stage is also exposed on its own as `.cv.read_bytes()` (`read_bytes.rs`) — same code, decode omitted |
| `contour` | Decode geometry into `Outline`s (regions and open lines, `is_closed`), in the contour domain; a mask is the separate `rasterize` op, which fills regions (lines are drawn by `stroke` first, `transforms::stroke`); every region op (`area`, `offset`, `union_all`, …) refuses a line through `Outline::region` (the one rule and message the `.contour` accessors share). `ContourColumn` (`namespaces/columns.rs`, the plugin's one contour reader, over the column's Arrow arrays) accepts either shape the column takes — one contour per row (`Struct`) or the whole set (`List(Struct)`, what `extract_contours().sink()` emits) — dispatching on the list's *element dtype*, since a `List` of point structs is one contour's ring. `rasterize` paints a set as a union via `geometry::rasterize::rasterize` |
| `list` / `array` | Zero-copy (when contiguous) or copy from Polars nested types |

Alpha channels are preserved during image decoding unless the source fixes the channel layout. RGBA → `[H, W, 4]`, GrayA → `[H, W, 2]`. With `channels="rgb"` (`ChannelLayout::Rgb`), `decode_image_bytes` turns every decoded image into `[H, W, 3]` after the orientation step (`ImageAdapter::to_rgb`: gray through the `convert_color` gray → rgb conversion, alpha sliced off as a view), and `plan::source_state` plans the channel axis as 3; an `auto` source refuses it over a column that routes to no image decode (`Source::route`, and at plan time `Source::check_column`). Each op's `OpShape` gives its output channel count (axis 2), which the Rust planner (`plan::step`) reads for planning-time channel inference; Rust implements the corresponding behavior based on the buffer's actual channel count.

### Sink Encoding (`graph/encode.rs`)

| Sink Format | Output Type | Encoding |
|-------------|-------------|----------|
| `tensor` | `polars_cv.ndarray` | Zero-copy struct with `{data, dtype, shape, strides, offset}`, tagged (`ExtType::NdArray`) |
| `png` / `jpeg` / `webp` / `tiff` | Binary | Encode `ViewBuffer` to image format bytes. `encode_sink` (`execute.rs`) rejects non-`u8` for JPEG/WebP before encoding; PNG carries bit depth through (`ImageAdapter::to_dynamic_image` builds 8-bit variants for `U8`, 16-bit for `U16`, and rejects anything else); TIFF handles float |
| `blob` | Binary | VIEW protocol serialization |
| `list` | List(...) | Typed nested list preserving dtype |
| `array` | Array(..., shape) | Fixed-size array preserving dtype |
| *(none)*: `sink()` | Varies | The output's own type (a buffer has none): scalar → Float64, vector → List, contour → List[Struct], histogram buckets → Struct. The only form a scalar, contour or histogram has; a vector also takes `array` |

### Planning-Time Type Inference (`unified_output_dtype`)

Runs at Polars planning time (NOT execution time). Parses the graph JSON, resolves `auto` dtypes, and returns the Polars `Field` with the correct output `DataType`.

**Critical invariant:** The dtype returned here MUST match what `execute_graph` produces. Divergence causes Polars errors at collect time.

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

## Module Notes

### `execute.rs`

Source decoding (`decode_image_bytes`) and byte-sink
encoding (`encode_sink`), shared by the graph executor. Every reduced decode
(`decode_max_size`'s scaled JPEG, `decode_from_plan`'s) checks
`ImageAdapter::within_decode_budget` before it allocates and declines to the
full decoder, which refuses what is over it.

### Output-size budget

The memory limit on one op's output is the engine's
(`view_buffer::ops::validation::check_output_size`, the one statement of the
rule and its error). The plugin never restates it: a fused op meets it in
`ViewExpr::try_apply_op`, a geometry op in the engine's `validate_concrete`
(`run_geometry_op`), every other step in `GraphStep::validate_concrete`
(`step_buffers`), and `crops`, whose count only the row knows, calls
`validation::check_output_shape` once it has it.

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
- `NullParamPolicy` (`params.rs`; `graph.on_null_param`: `raise` | `null`) — a **null in a per-row expression parameter column**, which is not the same thing as an error. It is a shared mechanism, not per-op: every null reaches `ParamCol::on_null`, the only caller of the null error, which flags the `ParamCtx` (`null_hit: Cell<bool>`) under `Null` and always returns `Err` so resolution short-circuits with no placeholder value reaching an op. One site in `graph/compiled/run.rs` clears the flag before a fallible resolution and tests it after — dynamic op resolution (a source has no per-row parameter) — and turns a flagged error into `continue 'nodes`, leaving the node without an output. That is the *existing* null-propagation path (`source(on_error="null")`), so nulling is **node-scoped**: only outputs depending on that node go null. Set from Python via `Pipeline.on_null_param()`; the geometry namespaces get it as an `on_null` kwarg applied by `GeomParams::row`. Independent of `RowErrorPolicy`, so it records no `_error` message and does not weaken any other error reporting.
- A step reads another node only as one of its `GraphStep::operands`, through `RowOutputs::operands` (`graph/row.rs`): the positions are compiled once from `operands()`, and a node with no output this row nulls the reader there, for every step alike, so a null operand propagates node-scoped like a null input. `RowOutputs`'s storage is private to its module and `run_step` receives only the gathered operands, so a step that reads another node some other way does not compile; a new operand-reading op only declares the operand in `operands()`. A reference to a node the graph does not have is refused when the graph is parsed (`UnifiedGraph::check_references`), never at a row.
- One exception, and it is not a parameter: `GraphOp::LabelReduce` (`Role::LabelReduce`) reads its *contours operand* by column name through `ParamCol::at` (the column and its broadcast row, read by `ContourColumn`) and maps a null to an **empty score vector**, not a null. That is a data operand with pre-existing semantics, deliberately left alone — `at` is the one accessor with no `on_null` path.

## Dependencies

| Crate | Purpose |
|-------|---------|
| `view-buffer` | The kernel library (path dependency `../view-buffer`) |
| `polars` | DataFrame operations, Series types |
| `pyo3` / `pyo3-polars` | Python bindings, `#[polars_expr]` derive macro |
| `image` | Image decoding/encoding |
| `object_store` | Cloud storage (S3, GCS, Azure) |
| `reqwest` | HTTP file fetching |
| `serde` / `serde_json` | JSON graph deserialization |
| (no `tokio` dependency) | Futures run on polars' `ASYNC` runtime (`polars_core::runtime::ASYNC`, the plugin's copy); root `clippy.toml` refuses building another tokio runtime |
