# AGENTS.md — polars-cv

> **Read this file first when starting any task in this repository.**
> After making changes, update any relevant AGENTS.md file.

## Quick Navigation

| File | Scope |
|------|-------|
| [`CLAUDE.md`](CLAUDE.md) | Working agreements (how to change this code) and the commands. Read it before changing anything |
| [`MODULES.md`](MODULES.md) | Every module and what it is for, generated from the modules' own doc headers |
| [`GLOSSARY.md`](GLOSSARY.md) | One meaning per overloaded word (view, plan, node, step, graph, …) and the type names that use a word another way |
| [`polars-cv/python/polars_cv/AGENTS.md`](polars-cv/python/polars_cv/AGENTS.md) | Python API — pipeline builder, lazy composition, graph serialization (schema inference is the Rust `Plan`'s) |
| [`polars-cv/python/polars_cv/geometry/AGENTS.md`](polars-cv/python/polars_cv/geometry/AGENTS.md) | Geometry subsystem — point/contour/bbox schemas and namespaces |
| [`polars-cv/src/AGENTS.md`](polars-cv/src/AGENTS.md) | Rust plugin — graph execution, source/sink encoding, op dispatch |
| [`view-buffer/AGENTS.md`](view-buffer/AGENTS.md) | Kernel library (the engine) — ViewBuffer, ViewExpr, operations, execution |
| [`polars-cv/tests/AGENTS.md`](polars-cv/tests/AGENTS.md) | Testing conventions and fixtures |
| [`polars-cv/tests/parity/AGENTS.md`](polars-cv/tests/parity/AGENTS.md) | The generative parity suite |
| [`polars-cv/benchmarks/AGENTS.md`](polars-cv/benchmarks/AGENTS.md) | Benchmark framework |

## What Is polars-cv?

A Polars plugin for vision and array operations; the overview and a first
example are in [`CLAUDE.md`](CLAUDE.md#what-this-project-is).

This is a **pre-release, largely AI-developed project**. Fix inconsistencies when you encounter them, or document them in the relevant AGENTS.md.

## Guiding Principles

1. **Zero-copy by default.** Prefer view operations (transpose, crop, flip) that only modify metadata (strides/offsets) over operations that allocate new memory. Materialization should be explicit and deliberate.

2. **Lazy evaluation.** Follow Polars' paradigm: build the plan at planning time, execute at execution time. The Python layer builds pipeline specifications; the Rust layer executes them. No computation should happen in Python at pipeline construction time.

3. **Explicit over implicit.** No hidden assumptions. If a dtype is needed, the user must specify it or the system must infer it deterministically. Planning-time schema (`collect_schema()`) must match execution-time schema — never assume at planning time something that could differ at execution time.

4. **Strong contracts at planning time.** Catch errors early. Types, domains, shapes should be validated when the pipeline is built, not when it runs. When something is unknowable at planning time (e.g., dtype from decoded image bytes), mark it as `auto` and surface the implications to the user.

5. **Composition with low coupling.** Pipeline operations are independent, composable units. `LazyPipelineExpr` allows chaining, merging, and multi-output pipelines without operations knowing about each other.

6. **Python appends, Rust plans and executes.** Python is the builder: it records what the user wrote (ops, expressions, node references), composes graphs and serializes them. Every decision about a pipeline is Rust's: `plan::step` runs once per appended op (`Plan.push`) and owns the domain check, the schema fold, the shape and every parameter check, and `.sink()` checks the whole graph with the plugin's own compile (`check_graph`). Python holds no op list to edit and no schema rule of its own. A Python-side special case for an op's schema or validity means the op's Rust contract is incomplete: fix the contract.

7. **Priorities, in order: correctness, ergonomics, maintainability, performance.** Performance is last on purpose — the plugin runs over frames the engine already carries, so a clear, obviously-correct formula beats a fast one. Reject a design on performance grounds only when it is clearly suboptimal (an unnecessary per-row allocation, an O(n) pass where O(1) exists), never to shave constants at the cost of the three above it.

## Architecture

The project has three layers:

```
┌─────────────────────────────────────────────────────────┐
│  Python: polars_cv                                      │
│  Pipeline builder (generated from the catalogues),      │
│  expression namespaces, DAG construction, lazy          │
│  composition, geometry APIs                             │
├──── Plan (planning, per op) · JSON graph (execution) ───┤
│  Rust: polars-cv (the plugin)                           │
│  Plan: schema inference and validation as ops are       │
│  appended; vb_graph: graph execution, source decoding,  │
│  sink encoding, per-row parameter resolution, cloud I/O │
├────────────── Rust crate dependency ────────────────────┤
│  Rust: view-buffer (the engine)                         │
│  ViewBuffer, ViewExpr, stride-aware ops, kernel fusion, │
│  zero-copy interop (Arrow, ndarray, image)              │
└─────────────────────────────────────────────────────────┘
```

### Data Flow

1. The user builds a `Pipeline` in Python, which internally creates a `PipelineGraph` (a DAG of `GraphNode`s).
2. `.sink(...)` on a `LazyPipelineExpr` serializes the graph to JSON and calls `_plugin.call("vb_graph", graph_json, input columns)`. That is the only route to `register_plugin_function`: it pins the exact `.so` and hands the plugin storage rather than extension types.
3. Polars calls the Rust `vb_graph` expression function with the JSON and any per-row expression parameters.
4. Rust deserializes the JSON into a `UnifiedGraph` and compiles it once into a process-wide cache (`graph/compiled/`: parsed spec, topological order, slot-bound params). Repeat calls (e.g. per streaming morsel) pay only a hash lookup. It then executes topologically, per row: decode source → apply ops (`ViewExpr`/`ViewBuffer`) → encode sink.
5. It returns a Polars `Series` (dtype depends on the sink: Binary, Float64, Struct, List, Array).

### Expression Namespaces

| Namespace | Purpose |
|-----------|---------|
| `.cv` | Image/array pipelines via `.pipe()` → `.sink()`, byte access (`.read_bytes()`), metadata (`.width()`, `.height()`, `.channels()`, `.image_dtype()`) |
| `.point` | Point geometry ops (normalize, distance, etc.) |
| `.contour` | Contour geometry ops (area, perimeter, IoU, matching) |
| `.bbox` | Bounding box ops (pairwise IoU, match detections) |

The three geometry namespaces also carry `on_null("raise"|"null")`, which says
what a null in a per-row expression parameter means. `.cv` deliberately has no
`on_null` — its parameters belong to a `Pipeline`, so the control there is
`Pipeline.on_null_param()`.

## Directory Structure

```
./                       # Repository root (the Cargo workspace)
├── view-buffer/         # Rust kernel library (the engine)
├── polars-cv/           # Main package: src/ (Rust plugin), python/polars_cv/, tests/,
│                        # benchmarks/ (regression suite over the checkout), examples/,
│                        # docs/ (MkDocs user guide), scripts/ (generators and utilities)
├── polars-cv-macros/    # Proc macros: #[derive(Ops)], #[derive(Resolve)] for the typed catalogue
├── scripts/             # Repo tooling: verify.sh, with-pyo3-env.sh, dev-clean.sh
├── benchmarks/          # Published-wheel comparison against PIL, OpenCV and others
├── docker/              # Linux build container (Dockerfile, compose.yaml)
└── .github/             # CI and publish workflows, issue and PR templates
```

What each source file is for is in [`MODULES.md`](MODULES.md), generated from
the modules' own doc headers; do not restate it here.

See root [`CONTRIBUTING.md`](CONTRIBUTING.md) for the release process and CI, and
[`docker/README.md`](docker/README.md) for the Docker build environment. The two
`benchmarks/` directories (repository root and `polars-cv/`) are explained in
[`benchmarks/README.md`](benchmarks/README.md).

## Task Routing

| If you're... | Read these AGENTS.md files |
|---|---|
| Adding a new image operation | Root → Python API → Rust Plugin → view-buffer |
| Working on pipeline builder or lazy composition | Root → Python API |
| Working on geometry (points, contours) | Root → Geometry |
| Working on graph execution or sources/sinks | Root → Rust Plugin |
| Working on view-buffer ops or ViewExpr | Root → view-buffer |
| Writing or fixing tests | Root → Tests |
| Working on benchmarks | Root → Benchmarks |
| Fixing schema inference or dtype contracts | Root → Python API → Rust Plugin |

## Adding a New Operation

1. Implement in **view-buffer** (`view-buffer/src/ops/`) if it is a buffer→buffer
   engine op — its contract and `execute` entry in the appropriate `ops/` module,
   its kernel body in `kernels/` (the rule is in `view-buffer/AGENTS.md`, "Where
   code goes"), truthful `Op` contracts (shape/dtype/domain/channel rules), and
   register it in `ViewDto`
   (`tests/it/apply_op_coverage.rs` requires a probe per variant). Graph-level
   steps (node references, input columns) become `GraphOp` variants in
   `polars-cv/src/catalog/graph.rs` instead, each given a `Role`.
2. Define it in the **typed catalogue**: a variant of its family enum —
   the engine enum in view-buffer (`ImageOpKind<M>`, `ComputeOp<M>`, …) for an
   engine op, `GraphOp<M>` in `polars-cv/src/catalog/graph.rs` for a graph-level
   one — with `#[op(name = "...", sample = {...})]` (plus `python = ` /
   `visibility = ` where needed: `PlanOnly` for an op only the optimizer makes,
   which has no builder method). Its fields are the wire's: `M::V<T>` (may be
   per-row) or `M::L<T>` (structural), each with a doc comment (the generated
   `Args:` entry) and, where Python has one, `#[param(default = ...)]` (an op's
   only required field is generated positional-or-keyword, every other
   keyword-only); the variant's doc comment is the Python docstring. The
   family's one generic `shape()` covers the variant (a per-row field reads
   `Sym::PerRow` via `M::sym`/`size`), and its `check()` refuses any
   parameter combination no row can run. Kernels match the `Exec` variant,
   where `M::V<u32>` *is* `u32`. A new family is one `typed_ops!` line.
   Every `Op` rule is generic over the mode, reading a per-row field through
   `M::sym`/`known` and saying nothing about one it does not know. An op
   that executes as another (`ComputeOp::lowered`, inside
   `ViewExpr::apply_op`) keeps its shape (`a_lowered_op_keeps_its_shape`). A
   parameter read only under some branch becomes an enum variant, never an
   optional field that can be ignored. The Python planner picks up the op's
   schema effect through `Plan.push` — no Python-side schema special cases.
3. Re-bless the catalogue (`POLARS_CV_BLESS=1 scripts/with-pyo3-env.sh cargo
   test -p polars-cv catalog_matches`), regenerate the builder (`python
   scripts/gen_ops.py`) and `maturin develop`. The generated method appends
   through `Pipeline._append_typed` → `_push` → `Plan.push`, the only way in. The same run writes the matching `LazyPipelineExpr` method into
   `_lazy_forwarders.py` from the built `Pipeline`, and every `lazy_only`
   op's (node fields as `LazyPipelineExpr` operands, the rest typed and
   defaulted as for `Pipeline`) into `_LazyOpsMixin` — do **not** hand-mirror
   either. Hand-written `Pipeline` methods are for sugar over generated
   ones (`flip_h`, `sobel`, …), each declaring the ops it lowers to with
   `@_sugar(...)` (its `Domain:` line is composed from them, and
   `test_sugar_appends_exactly_the_ops_it_declares` holds it to them); a
   `lazy_only` op is never hand-written on `LazyPipelineExpr`
   (`test_every_lazy_only_op_is_a_generated_lazy_method`).
4. Write tests covering both unit (builder validation) and integration (actual execution) cases.

**What makes an op "not implemented properly" here is not style, it is
reachability.** The registries are what make an op resolvable, planned,
and surfaced to Python. An op that skips one of them does not get a degraded
experience — it gets rejected: no `Op` contract means no compile, no
`typed_ops!` line means the wire rejects it as "Unknown operation" and no
builder is generated for it, and a shape effect the contract does not describe invalidates the hints rather
than publishing a schema execution cannot produce. If you are tempted to add a
Python-side special case for an op's schema, that is the signal the op's Rust
contract is incomplete — fix the contract.

## Build and Development

The commands are in [`CLAUDE.md`](CLAUDE.md#commands). The rules behind them:

- **One dev build: `maturin develop` (debug).** `--release` is for the wheels
  CI builds. Benchmarks need an optimised build, `maturin develop --profile
  benchmark` (release with thin LTO; `run_suite` refuses a debug one): see
  `polars-cv/benchmarks/regression/README.md`.
- **Always `uv sync --no-install-project`.** polars-cv uses the maturin
  backend, so a plain `uv sync` compiles the whole polars stack under
  `[profile.release]` (fat LTO), which `maturin develop` then overwrites.
  `[tool.uv] package = false` in `pyproject.toml` keeps `uv run` from building
  the project. A `uv sync --no-install-project` without `--inexact` uninstalls
  the editable project: re-run `maturin develop` after one.
- **Toolchain.** Every crate sets `rust-version = "1.96"` (the MSRV), so cargo
  refuses to compile on anything older (`error: rustc <old> is not supported`).
  A fresh container often ships a stale `stable`: run `rustup update stable`.
  Without a build the plugin-dependent suite self-skips silently
  (`@plugin_required`), so a green-looking run can be one that tested nothing.
  Bump `rust-version` only deliberately.
- **Keep `target/` small.** `scripts/dev-clean.sh` drops `target/release` and
  the wheels (`--all` also drops `target/debug`). Add a view-buffer integration
  test as a module of `tests/it/main.rs`, never as a new `tests/*.rs`: one test
  binary, not one per file. The workspace's own crates keep debuginfo inline
  (`split-debuginfo = "off"` per package in the root `Cargo.toml`).
- **Web sessions** are provisioned by the SessionStart hook
  (`.claude/hooks/session-start.sh`, async): it updates the Rust toolchain,
  syncs the `dev` and `docs` groups, exports the PyO3 env to the session,
  installs the pre-commit hook and `cargo-deny`, clears a stale release tree,
  and cleans `target/` when `rustc -vV` changes. **It does not build: run
  `maturin develop` yourself** (from `polars-cv/`) before testing or
  committing. `.claude/hooks/.session-start.done` appears once it has finished.

`test_build_efficiency.py` holds the `uv sync` flags, the profile settings, the
single test binary and what the hook does.

Local x86_64 builds pick up `target-cpu=x86-64-v3` from [`.cargo/config.toml`](.cargo/config.toml)
(per-triple, not `[build].rustflags` — a global flag breaks aarch64 Darwin/`ring`).
CI and wheel jobs clear it with `RUSTFLAGS=""`.

## Known Issues

- **f64-accumulated chains stay unfused:** the FusedKernel computes in f32, so the float-promoting scalar family is correct-but-unfused for inputs whose `DType::accumulator` is f64 — f64 and the 32/64-bit integers. They execute correctly (in f64) but are excluded from kernel fusion (`view-buffer/src/kernels/elementwise/mod.rs::lower_to_scalars`).

Open work — defects, performance gaps, pending decisions and upstream reports — is tracked in
[GitHub issues](https://github.com/heshamdar/polars-cv/issues), not in the repository.

## Design decisions

Settled by the owner; recorded here so they are not reopened by accident. A
change to one of them is a new decision, raised as a GitHub issue first.

- **No stable API until 1.0** (2026-11-13). Every name, signature and the
  wire may change in a minor release; each break is listed in the CHANGELOG
  with a migration guide. No deprecation path is built.
- **Bit-identical output is the default.** An optimisation never changes
  pixels. Deliberate output changes so far: exact z-score statistics and
  contrast mean, the warp's border fill stored by the conversion rule, and
  JPEG decoding, now libjpeg-turbo's pixels at every scale.
  Bug fixes that changed wrong output each got a CHANGELOG "Fixed" entry and
  a guard.
- **EXIF orientation: the default is `"stored"`** (2026-11-11). An image
  source decodes the pixels as the file stores them, as PIL's `Image.open`
  does; `orientation="exif"` is the opt-in.
- **`sink("tensor")` is always tagged `polars_cv.ndarray`, with no
  `dtype`/`ndim` metadata** (2026-11-12). The planner often cannot know
  either, one column can hold several dtypes, and metadata would enter type
  equality. A column of fixed, known shape and dtype has `sink("array")`.
  Geometry outputs stay plain structs (opt-in tagging: #219).
- **JPEG files are the ones `image`'s encoder writes** (2026-09-28).
  `jpeg-encoder` passed the speed gate (1.62–1.65× geomean, ΔPSNR ≤ 0.04 dB)
  but writes 5–13% larger files on smooth content. IJG stays out of
  `deny.toml`. Since 2026-12-24 our own kernel writes those files, byte for
  byte (`kernels/jpeg_encode.rs`): speed changed, the output did not.
  `chroma="half"` (4:2:0, 2026-12-25) is an opt-in: colour in full resolution
  stays the default.
- **A resize of more than 4 channels is refused** by its contract, not split
  into channel groups (`TestResizeChannelLimit`).
- **Integer `invert` is `MAX + MIN − x`** (`!x`) in the input dtype.
- **A converting `list` row goes through polars' `strict_cast`** (15.8 µs per
  64×64 `i64 → u8` row against 2.2 for an in-place one). It is a
  convenience path, and a typed pass would need a second copy of polars'
  cast rules.
- **Metrics collect with `engine="auto"`** (2026-10-08): streaming by default
  in Polars 2.0, following `pl.Config.set_engine_affinity`;
  `tests/test_engine_choice.py` refuses a literal `engine=`.
- **Drawing primitives** (2026-10-16/17). The pipeline contour domain carries
  open lines as well as regions; region ops refuse a line with the
  accessors' error, and `boundary()`/`close()` convert. An op whose result
  can split a region (`offset`, the set operations, `union_all`) always
  returns a set. An `apply_lut` index past the table is a row error;
  clamping is an explicit `clamp(0, n - 1, out_dtype=...)` first. Signed
  distance is negative inside, measured to the pixel-edge boundary
  `extract_contours` traces. No built-in colormaps: `apply_lut` takes
  explicit tables. Line width, cap and join belong to `stroke()`, never to
  `rasterize`, which fills regions only; `offset` takes `join` alone.
## Changelog

[`CHANGELOG.md`](CHANGELOG.md) is for **users deciding whether and how to
upgrade**. It is not a design log: the reasoning, measurements and internals of
a change belong in its commit message and PR. Every user-visible change adds a
line under `[Unreleased]`; a change no user would notice adds nothing.

- **Sections**, only these and in this order: Breaking changes, Security,
  Added, Changed, Fixed, Performance, Removed.
- **One bullet per change, one or two sentences** (60 words at most, aim for
  under 35), leading with the API in backticks. No bold lead-in titles.
- **Breaking changes** say what to write instead
  (`` `a(x=)` is now `b(x=)`; results are unchanged. ``), and a changed result
  says which inputs it affects. A release with either also gets a migration
  guide (`CONTRIBUTING.md`, "Release process").
- **Fixed** says what was wrong, from the user's side, in a clause.
  **Performance** gives the headline figure only, never the methodology.
- **Leave out** internal refactors, file paths, private type names, test or
  guard names, CI and tooling changes, issue/PR numbers and commit hashes, and
  the history behind a change ("it used to… because…").
- A release's summary (above its first section) is at most two sentences plus
  the migration-guide link.

`polars-cv/tests/test_changelog_style.py` holds the file to the mechanical
part of this (sections, order, bullet and summary length, no ledger ids); its
limits live in `tests/_changelog_style.py`. Brevity beyond those limits, and
leaving internals out, is on the author.

## Durable Architecture Notes

These are the load-bearing design decisions worth internalizing before making
changes; they explain *why* the code is shaped the way it is.

- **Single schema authority (view-buffer).** Each op's schema effect — output
  domain, dtype, rank, and channel count — is declared once, on the op itself in
  Rust (`OpShape` in `view-buffer/src/ops/shape_rule.rs`: rank is its length,
  channels its axis 2; `OutputDTypeRule` for dtype), and applied in Rust by `plan::step` (once per appended op,
  `polars-cv/src/plan.rs`). A pipeline's ops live in its Rust `Plan`, with the
  state at every op boundary; the logical passes run in Rust too, over the
  whole graph (`polars-cv/src/graph/optimize.rs`, `polars-cv/src/passes.rs`). The planner contains no per-op
  special cases and no parallel contract table. Planning-time schema must equal
  execution-time schema; guarded by `tests/test_plan_equals_exec.py`.
- **Graph steps vs engine ops.** Graph-level steps (`GraphStep` in
  `polars-cv/src/graph/step.rs`: binary ops, masks, geometry, reductions,
  histograms, perceptual hash, lookup tables) are separate from
  engine-executable buffer ops (`ViewDto` in view-buffer). Anything that
  changes the data domain lives in `GraphStep`, and so does a buffer op that
  can fail on its *values* (`LutOp`: a value past the table): a `ViewDto` op
  cannot report a data error (its `validate` sees shapes and dtypes only, and
  a kernel panic is an engine bug), so such an op is its own family whose
  `execute` returns `Result`, as `HistogramOp`'s does.
- **Compiled-graph cache.** The `vb_graph` plugin compiles each graph once into a
  process-wide cache (`graph/compiled/`: parsed spec, topo order, slot-bound
  params, pre-resolved static ops). The streaming engine invokes the plugin per
  morsel, so repeat calls pay only a hash lookup, and graph structure is validated
  at compile time instead of failing late.
- **Kernel fusion.** Consecutive scalar compute ops (scale/relu/clamp/gamma/invert)
  plus casts fold into one `FusedKernel` pass (any-numeric read → f32 ops →
  out-dtype write). `out_dtype` is pinned to what the unfused chain would produce,
  so fusion never changes the planned schema. Promote-family inputs whose
  accumulator is f64 stay unfused (see Known Issues).
- **Rotation/affine unification.** `rotate()` with arbitrary angles routes through
  `ComputeOp::RotateAffine` → `AffineParams::from_rotation()` → `apply_affine_warp()`,
  sharing the affine code path; 90/180/270 stay zero-copy via `ViewOp`. Consecutive
  affine ops are not fused: each resamples in turn (the `affine_fusion` pass was
  removed because it changed pixels).
- **Lazy parity.** `LazyPipelineExpr` inherits a forwarder for every chainable
  `Pipeline` method, written as real methods into `_lazy_forwarders.py` by
  `scripts/gen_ops.py` from the built `Pipeline` (freshness:
  `test_the_committed_catalog_is_the_built_one`; drift:
  `test_lazy_pipeline_method_parity`). There is no stub: type checkers read the
  code.
- **One mandatory append path.** A `Pipeline`'s ops are its Rust `Plan`
  (`polars_cv._lib.Plan`), an immutable object Python cannot edit. The only
  ways to change it are its methods — `push` (an append), `select` (a slice,
  reorder or deletion), `with_source` and `rebased` (a continuation onto an
  upstream node) — and each plans every op it keeps with
  `plan::step`: the input-domain check, the schema fold (domain/dtype/ndim) and
  the shape, before anything changes. Builders reach `push` through
  `Pipeline._push`; the lazy continuation is a `rebased` plan, which is what
  makes `.pipe(p.op())` and `.pipe(p).op()` agree by construction. Guarded by
  the frozen pyclass itself, the Rust `plan::tests`, and an eager/lazy parity
  sweep in `tests/test_append_contract.py` whose op table is
  completeness-asserted against the real chainable-op list.

## Canonical Paths

The concrete list behind the "canonical paths are mandatory" principle in the
root [`CLAUDE.md`](CLAUDE.md#canonical-paths-are-mandatory-and-bypasses-are-rejected). Each row is a fact with exactly
one authority, the mechanism that owns it, and the guard that rejects a second
declaration. **Read from the authority; never restate it.** If you need
something the authority cannot express, extend the authority — do not open a
side channel.

| Fact | Single authority | Rejection mechanism |
|------|------------------|---------------------|
| Appending an op to a `Pipeline` (domain check + schema fold + shape, one `plan::step`) | The Rust `Plan` (`Plan.push`; every other rewrite is a `Plan` method that plans each op again) | Structural: `Plan` is a frozen pyclass with no setter, so Python holds no op list to edit (`test_the_plan_cannot_be_edited_from_python`); `select_plans_the_kept_ops_again_from_the_state_entering_them` |
| An op's shape / rank / channel / dtype / memory / spatial / identity contract | `Op` trait methods (generic over the mode; a graph op's rules are exhaustive over its `Role`), **no defaults**; identity rules never depend on parameter values (`OpShape::preserves` decides) | Compile error: a new op that omits one does not build; `test_op_schema_rules_are_required_not_defaulted` pins the no-default form; `#[deny(clippy::wildcard_enum_match_arm)]` on every `impl Op` refuses a `_ =>` default inside a rule; `every_op_declared_a_view_shares_its_inputs_storage` holds a `View` claim to the storage |
| An op's accepted input domains | Rust `GraphStep::input_domains` (exhaustive — no catch-all arm), checked by `plan::step` | Structural: the domain vocabulary is `Domain::NAMED` (no wildcard variant), generated into Python like every registered enum; execution reads the same contract (`input_domains`, `operand_domains`) in `graph/row.rs`'s one buffer gather rather than restating it per arm |
| A graph node's input (decode a column through a source, or read a node) | `NodeInput` (`graph/types.rs`), written only by `Plan::node_spec` (`Plan.to_node`, through `Pipeline._to_node_dict`) | Structural: an enum, so a node cannot both decode and read a node, or do neither; `deny_unknown_fields` and `GRAPH_VERSION` refuse the version-1 fields by name (`the_version_1_node_form_is_refused`); `node_spec` refuses a source its input contradicts (`a_plan_writes_its_node_and_refuses_an_input_its_source_contradicts`) |
| A node's dependencies | Its input plus its ops' `GraphStep::operands` (Rust `GraphNode::dependencies`; Python `LazyPipelineExpr._dependencies` / `PipelineGraph._dependencies` read the same `operands()` through `Plan.operands`, plus `merge_pipe`'s `_merged` branches) | There is no list to restate them in (`an_operand_named_only_in_its_op_is_a_dependency`, `test_an_operand_is_a_dependency_once`, `test_a_node_depends_on_what_its_ops_read_not_on_stale_references`); every reference is checked once at parse (`check_references`, `a_dangling_node_reference_is_one_compile_error_for_every_reading_op`) |
| A step's reads of other nodes' outputs | `GraphStep::operands`, compiled once to plan positions and read per row by `RowOutputs::operands` (`graph/row.rs`) | Compile error: `RowOutputs`'s storage is private to its module and `run_step` receives only the operands already gathered; `a_null_operand_nulls_the_node_for_every_reading_op` sweeps every operand-reading sample op |
| An op's H/W effect | view-buffer `OpShape` (`Op::shape`, generic over the mode), read from the `Wire` op by `plan::step` and identity elimination | one generic definition per family; `a_lowered_op_keeps_its_shape` for an op that executes as another |
| Which ops exist | Rust `catalog::TypedOp` (`typed_ops!` registry) → generated Python `TYPED_OPS` | `catalog_matches_the_committed_file` (the reviewed op set), `test_every_op_is_emitted_by_a_builder` (works with no `.so`); an unregistered name fails deserialization |
| A typed op's fields, types, defaults, docs and Python signature | Its variant of a `#[derive(Ops)]` family (an engine enum in view-buffer, or `GraphOp`), via `tests/golden/op_catalog.json` → `scripts/gen_ops.py` → `_ops_generated.py` | the derived wire rejects an unknown/missing/mistyped field and applies a declared default; `catalog_matches_the_committed_file` (Rust) and `test_the_committed_catalog_is_the_built_one` (built `.so` + generated module) |
| A kernel's AVX2 build (runtime CPU dispatch) | `view-buffer/src/core/dispatch.rs`: `SimdKernel` + `dispatch()` (whole body compiled with AVX2, never FMA); `IntrinsicKernel` + `dispatch()` for a kernel that names intrinsics (it is told which build is running); `SimdKernelMut` + `dispatch_mut()` for one that rewrites a slice in place; `SimdKernelInto` + `dispatch_into()` for one that fills memory its caller provides | In every debug build each of them runs both builds and asserts byte-identical output (a NaN's sign and payload aside), so any test reaching a kernel checks it (`the_parity_check_rejects_outputs_that_differ`); CI builds for the wheels' baseline, where the two builds differ |
| Converting an element between dtypes (round/saturate rule) | `view-buffer/src/core/convert.rs`: `CastFrom`, the store of every kernel that computes a value (the element-wise engine, the warp, the blur, typed grayscale), applied in bulk as the `Convert` map (`convert_slice`, `convert_view`, so `cast_to`); `ViewBuffer::to_f16_bits` is the half-precision sink's conversion on top of it | `convert::tests` (ties, NaN, ±inf, saturation, every loop remainder; f16 bits against per-element `f16::from_f32` over binary16's edges, dtypes and layouts); `cast_round_tests` |
| How a per-value compute op runs (scalar ops, scale, relu, clamp, invert, gamma, contrast, normalize, fused chains) | `view-buffer/src/kernels/elementwise/`: `apply` lowers the op, then `strategy` picks, once: integer arithmetic (an integer affine kernel over 8/16-bit input into the same dtype, e.g. `invert`), a lookup table (kernels that cannot vectorise, `powf`, over 8/16-bit input) or blocked f32 passes; each is an element map the one traversal (`core::map`) runs | `elementwise::tests` compares every op × dtype × layout (a channel-first view and images of several blocks included), shared and sole-owned, bit for bit with the pre-engine code kept verbatim as `legacy.rs`; `copy_counts.rs` pins which cases allocate |
| Lowering a compute op to scalar ops | `kernels::elementwise::lower_to_scalars`, read by both fusion (`expr.rs::try_fuse`) and standalone execution | There is no second lowering to disagree with; the fusion tests and the oracle parity tests both run through it |
| Where a value stands in its dtype's order (to select by, count by or index a table by) | `view-buffer/src/core/order.rs`: `Ranked` (`key`, an integer that orders as `total_cmp`; `rank`, an 8/16-bit value's place) | `test_only_the_authority_maps_an_element_to_its_place` (a source scan for a second mapping); `the_small_types_ranks_count_their_values_in_order`, `a_wide_integers_key_orders_as_it_does`, `a_floats_key_orders_as_total_cmp` |
| Counting an 8/16-bit buffer by value (equalization, histograms, percentiles) | `view-buffer/src/kernels/counts.rs`: `Counts`, where `is_countable` says it pays | `counts_are_one_increment_per_element`, `a_type_is_counted_once_its_elements_outnumber_its_values` |
| Summing elements in f64 (every sum, mean, standard deviation, z-score and contrast statistic) | `view-buffer/src/kernels/sum.rs`: `sum`/`sum_terms`, the bits of adding in element order, in integers where that is proved the same; `kernels/axis.rs` folds the lines of an axis reduction in the same order | `a_sum_is_one_addition_after_another`, `axis_lines_match_a_per_element_reference`; `a_whole_buffer_reduces_as_its_values_do` holds a block's, a region's and a masked line's statistic (`Reduction::of`) to the same bits |
| What a window or a pad reads outside the image | `BorderMode::index` (`view-buffer/src/ops/filter.rs`), asked by `convolve2d`, `rank_filter` and the `edge` and `symmetric` pads | `a_border_reads_these_pixels`, `a_kernel_wider_than_the_image_goes_on_reading_its_border` |
| Running a per-value or per-pixel kernel over a buffer (in place or into a new one; how a view is read) | `view-buffer/src/core/map.rs`: a kernel is an `ElementMap` (value → value, told its run's position for per-channel maps) or a `PixelMap` (`C` channels → one value); `map_owned` writes in place when `unique_contiguous_mut` allows, else `map_new`/`map_pixels` write into spare capacity, reading any view in `Walk` runs (whole pixels for a pixel map), all dispatched. The engine's strategies, `cast`, `threshold`, `grayscale` and the f16 conversion are maps; statistics read `map::for_each_run` | `copy_counts.rs` (`per_value_ops_on_a_view_allocate_only_their_output`, `threshold_of_any_view_allocates_only_its_output`, `grayscale_of_any_view_allocates_only_its_output`, each watched failing at 2 allocations); `a_run_holds_whole_grains_in_every_layout` and the parity tests' channel-first layouts, watched failing with the grain ignored |
| Reading a view's elements in logical order (packing, `append_to`/`write_to`, every map over a view) | `view-buffer/src/core/strided.rs`: `Walk::of` coalesces the layout once into packed units, evenly spaced rows and outer axes (inline: no allocation); `copy_to` packs (`copy_elements_into`, so `to_contiguous` and every list/array sink), an outer axis together with the row where the two make a plane (a transpose, `HWC` to `CHW` and back); the leaf copies of a row or a plane of units are `core/units.rs`; `for_each_run` hands out runs, each a whole number of a given grain (a pixel's channels), calling its consumer directly, never through `dyn`, so it inlines into a dispatched build | `strided::tests`: the coalescing fixture table, a random-view property test (rank 1–4 permutes/flips/slices × u8/u16/f32/f64) against a per-element reference, a sweep of every image layout over the block and tile edges, and the grain test, all watched failing against mutations; a bound check on every walk, in release builds too |
| Reading a JPEG (its size, colour and orientation, and its pixels at any scale) | `view_buffer::Jpeg` (`view-buffer/src/interop/jpeg.rs`) on the vendored `zune-jpeg`, read by `ImageAdapter::decode`, the plugin's `decode_jpeg` and the header metadata; a file whose headers no decode takes has no metadata either. Of its two decodes, the crate's `decode_sound` (undamaged baseline and progressive files, 64-bit ARM and x86-64 with AVX2) is asked first on Apple silicon and x86-64, and its `decode` for whatever that leaves: the pixels are the same. `Jpeg::decode_window` is `decode_sound` alone, for a part of the image | Clippy: `zune_jpeg::JpegDecoder`'s constructors are `disallowed-methods` entries in `clippy.toml`, allowed only inside `Jpeg::open`; `every_decode_is_libjpeg_turbos`, `test_a_jpeg_no_source_reads_has_no_metadata`; `tests/it/jpeg_sound.rs` and `jpeg_progressive.rs` hold the two decodes to each other, and windows of every file, damaged ones too, to the pixels cut out of `decode`'s |
| What of a decoded image a row reads, so that its decode may make no more | `ViewOp::reads` (`view-buffer/src/ops/view.rs`): the rows and columns a crop reads of an input of a given shape, asked once the image's headers are parsed (`CompiledGraph::reads`, over the nodes `crop_readers` finds: each of the root's readers starts with a crop, literal, per row or placed by `this`). A JPEG's decode asks always, a PNG's under `decode_from_plan="approximate"`. What they make is a `NodeOutput::Part`, and the crop runs as written, moved to where the part lies (`ViewOp::moved_to`) | A `Part` is no buffer: a step that is not a crop refuses it. `a_leading_crop_says_what_it_reads`, `a_leading_crop_of_a_jpeg_is_decoded_alone` (no image-sized allocation), `a_crop_reads_what_it_says` (every crop over the part alone); `tests/test_jpeg_crop.py` and `test_crop_pushdown.py` against the same crop over the full decode |
| Inflating a PNG or a TIFF | The vendored `fdeflate`, under the vendored `png` and in `interop/tiff.rs`. On Apple silicon and on x86-64 with BMI2 (`fdeflate::IN_LANES`) its lanes (`lanes.rs` and `lanes_x86_64.rs` in `vendor/fdeflate/src`) decode a block at several places at once and stop before anything unusual, which its own loops then decode or refuse; `png` joins `IDAT` chunks for them | `tests/it/inflate.rs`: streams of random codes, whole, cut short and damaged, against the bytes they were written from |
| Reading and writing a TIFF | `ImageAdapter::decode_tiff` and `encode_tiff` (`view-buffer/src/interop/image.rs`: colour types, shape), then `view-buffer/src/interop/tiff.rs`: the `tiff` crate has the file and its directory; strips are made here, and the usual kinds of strips and tiles unpacked here (LZW in `kernels/lzw.rs`, zlib by `fdeflate`). Whatever is unusual or damaged is left to the crate's `read_image` | `compressed_files_are_as_the_crate_reads_them` (random strips and tiles, whole and damaged); `strips_and_views_round_trip` |
| Writing a PNG | `ImageAdapter::encode` (`view-buffer/src/interop/image.rs`) through `image` to the vendored `png`, whose adaptive filter is chosen in one pass (`vendor/png/src/filter/mod.rs`) and whose compressor is the vendored `fdeflate`'s (`vendor/fdeflate/src/compress.rs`), the one the TIFF encode uses. Both write the releases' files byte for byte | `tests/it/png_encode.rs`: the checksums of the releases' files over random rows, runs of zeros and masks, watched failing against 13 mutations |
| Decoding a lossy WebP | The vendored `image-webp`, through `image`. On x86-64 processors with AVX2, asked for at run time (`avx2::is_supported`), a path of its own (`vendor/image-webp/src/lossy/avx2/`) does every step, on all others the crate's portable code; what is rare (the end of the data, very large coefficients) it leaves to that too | `tests/it/webp_lossy.rs`: random frames, whole and damaged, against the checksums of what they decoded to before there was that path, watched failing against 18 of 19 mutations of it (not without the range check of the Y2 block's results, which random frames hardly reach); a debug build decodes every frame both ways and compares them; `tests/test_webp_decode.py` against libwebp |
| Writing a JPEG | `ImageAdapter::encode_jpeg` (`view-buffer/src/interop/image.rs`: size check, 16-bit samples to 8) → `view-buffer/src/kernels/jpeg_encode.rs`, which writes `image`'s file byte for byte, or with `ChromaResolution::Half` the same with 4:2:0 chroma, both through one scan loop; `ImageAdapter::encode(.., Jpeg)` is it at quality 75 | `jpeg_encode::tests` against `image`'s encoder (every size to 40 × 40, every quality, the largest coefficients, 4,096 colours; the quantiser over every table entry and DCT output), watched failing against 15 mutations; `a_jpeg_is_the_image_crates_for_every_layout_and_dtype`; half chroma against a plain encoder (`half_chroma_is_the_plain_encoders_file_*`), and read back by libjpeg-turbo (`test_jpeg_chroma.py`) |
| Handing a buffer to fast_image_resize (every resize op) | `view-buffer/src/interop/fir.rs`: `FirViewAdapter<P>` (`ExternalLayout::FastImageResize` = `LayoutFacts::is_dense_rows`), rows from `ViewBuffer::dense_rows`; `kernels/resize.rs::resize_pixels::<P>` packs only what the adapter refuses | `tests/it/resize_views.rs`: crop / flip_v / both × u8/u16/f32 × rank 2 and 1–4 channels × three filters against fir's own `ImageRef` over the packed pixels, watched failing against mutated row reads; `copy_counts.rs` (`resizing_a_view_with_packed_rows_allocates_only_its_output`); the layout fixture `fast_image_resize_takes_any_view_with_packed_rows` |
| The colours of an RGB TIFF with more bands | `read_unusual` (`view-buffer/src/interop/tiff.rs`), for what is not unpacked there. The crate's `read_image` has pixels wrong in tiles and after a predictor (image-tiff 400 and 425), so each strip or tile is read by itself, after a predictor as one of a gray image (`Gray`) | the `bands_beyond_the_colours_*` tests; `test_bands_beyond_the_colours_are_left_out`, on files of GDAL and tifffile |
| What a TIFF may ask the `tiff` crate for | `check_claims` (`view-buffer/src/interop/tiff.rs`), before the crate reads any strip or tile: strips and tiles that are in the file, rows of tiles and JPEG strips within the crate's limit for an image, and JPEG strips of the image's width (their headers read by `interop/jpeg.rs`: `Jpegs::frame`, with the parse of `Jpeg::open`). `read_tiles` holds a strip or tile with all its bands to the same limit | `a_tile_wider_than_an_image_may_be_large_is_refused`, the `a_jpeg_strip_*` tests, `no_strip_is_read_that_the_crate_would_not_get_to`, `a_strip_or_tile_that_is_not_in_the_file_is_refused`, the `*_held_to_the_limit_of_an_image` tests, `an_image_says_that_it_is_gray_in_its_directory_alone`; `test_damaged_files.py` |
| Reading an OpenEXR file's pixels | `view-buffer/src/interop/exr.rs`, with the header reader and the codecs of the `exr` crate, which `view-buffer/Cargo.toml` holds at 1.74.0. The chunks are looked up, checked and unpacked here, those in hand within the decode budget (but for one alone), and shared with the threads of the caller's `Team` as a JPEG's are: the crate believes the header, and a panic in the threads that it starts ends the process | `sound_files_decode_as_image_decodes_them` (every compression, sample type and window against `image`'s decoder), `a_chunk_too_short_for_its_pixels_is_refused`, `a_panic_in_another_thread_comes_to_the_caller` |
| Why an `unsafe` block is sound | A `// SAFETY:` comment on the block, stating the invariant it relies on and the code that establishes it (for FFI and allocator sites, the polars / pyo3 / arrow contract) | `clippy::undocumented_unsafe_blocks = "deny"` in `[workspace.lints.clippy]`, inherited by every member (`[lints] workspace = true`); `test_every_unsafe_block_needs_a_safety_comment_in_every_member` holds the inheritance |
| Whether a buffer may be written in place | `ViewBuffer::unique_contiguous_mut` (contiguous, own Rust allocation, sole owner) | `copy_counts.rs` in-place cases (`a_shared_u8_invert_allocates_its_output_once` pins the refusal) |
| The runtime `DType` → element-type match | `with_dtype!` in `view-buffer/src/core/dtype.rs` (exhaustive, no default arm) | Compile error when a dtype is added; `test_no_second_dtype_spelling_table` |
| Every spelling of a dtype (short / VIEW wire code / numpy), and its cast-only source names (the last column of a row: Polars `Boolean` -> `u8`) | `dtype_table!` in `view-buffer/src/core/dtype.rs` | `dtype_single_authority.rs` + `test_no_second_dtype_spelling_table` (a partial dispatch is reported) |
| Enum variant names crossing the FFI | `named_variants!` + `naming::REGISTRY` (engine) chained with `naming::PLUGIN_REGISTRY` (plugin-owned enums: `RowErrorPolicy`, `NullParamPolicy`, `FetchErrorPolicy`) | `every_named_enum_is_registered` (a `NAMED` table not in the registry fails), `registered_enums_have_unique_names`, `plugin_enums_have_unique_names`, `plugin_enums_do_not_shadow_engine_enums`; the Python classes are generated from the registries (`enum_catalog.json` → `gen_ops.py`, bar the stated `NOT_GENERATED` exceptions), pinned by `enum_catalog_matches_the_committed_file` and `test_the_committed_catalog_is_the_built_one` |
| A graph policy's wire spelling (`on_error`, `on_null_param`) | Its `NAMED` table, read by `catalog::param::literal_field` (no serde derive on the enum) | `graph_policies_parse_through_their_named_tables`; there is no second spelling to compare |
| An op's domain transitions (the "Domain:" docstring line) | Its Rust `input_domains`/`output_domain`, read by `catalog_json` over the op's structural choices → `domains` in `op_catalog.json` → the generated line; sugar composes its declared ops' (`@_sugar`, `polars_cv/_domains.py` renders both) | `the_domain_contract_is_read_off_the_op`, `test_sugar_appends_exactly_the_ops_it_declares`, `test_every_public_pipeline_method_has_one_kind` |
| A parameter's default | `#[param(default = ...)]` on the field: the wire applies it when the field is absent, and the catalogue gives it to the generated signature (an `Option` field declares none) | `an_absent_field_takes_its_declared_default`; the derive refuses an `Option` field with a default |
| Source/sink formats, and which parameters each reads | One variant per format of the `Source`/`Sink` families in `polars-cv/src/formats/` (`#[derive(Ops)]` → `tests/golden/io_catalog.json` → generated `SourceFormat`/`SinkFormat`, `source()` and `sink()` with a typed keyword per field, the `Sink.<format>` constructors, and `SOURCE_FIELDS`/`SINK_FIELDS`); what `sink()` accepts as an output (a name or a `Sink`) is read once, by `_graph.as_sink`; the builder checks what the caller passed with `Plan.with_source` (which also plans the source's state), and `.sink()` checks the whole graph with `check_graph` (the plugin's own compile, planning and `decode::output_schema`) | Deserialization: an unknown format or field is refused, and a field the format does not read names where it applies (`formats::from_wire`); `io_catalog_matches_the_committed_file` and `test_the_committed_catalog_is_the_built_one`; `test_param_applicability.py` sweeps parameter × format grids from the catalogue and checks the `quality` claim against the encoders; `test_sink_signature.py` holds `sink()`'s keywords and each `Sink` constructor to the catalogue's fields (no `**kwargs`: a misspelled keyword is a `TypeError`, and a type checker sees it), and `format_fields` refuses a field with two types across formats; `test_sink_names_in_text.py` refuses a sink a message, docstring or guide names that the catalogue lacks |
| Parsing JSON the Python builder wrote (a graph, a plan, an op, a source, a geometry call's arguments) | `polars-cv/src/wire.rs`: `wire::from_str`, whose error is the diagnosis without `serde_json`'s `at line L column C` | Clippy: `serde_json::from_str` is a `disallowed-methods` entry in `clippy.toml`, allowed only inside `wire::from_str`; `a_refusal_is_the_diagnosis_without_a_position`; `test_message_hygiene.py` runs a table of deliberate failures and refuses a Rust `Debug` struct, a JSON position or a build-time node id in any message (checker fixtures in the same file) |
| The shape of a `CHANGELOG.md` entry (sections and their order, bullet and summary length, no ledger ids) | `polars-cv/tests/_changelog_style.py` (`SECTIONS`, `MAX_BULLET_WORDS`, `MAX_SUMMARY_WORDS`); the prose rule is "Changelog" above | `test_the_changelog_follows_its_style` over the real file, with known-good and known-bad fixtures in `test_changelog_style.py` (`test_a_departure_is_reported`) |
| Which image formats a source decodes | The `image` entry of `[workspace.dependencies]` in the root `Cargo.toml` (named features, no defaults), which both crates take with `workspace = true`; JPEG and TIFF files go to their own decoders (`interop/jpeg.rs`, `interop/tiff.rs`) whatever its features, and are listed there with the rest | `test_decode_formats.py`: a committed file per feature (`tests/fixtures/formats/`) is decoded through the pipeline, and the feature list, the files and the table in `docs/user-guide/concepts/sources.md` are compared as sets; a crate declaring `image` on its own fails `test_each_crate_takes_the_workspace_entry` |
| `LazyPipelineExpr`'s method surface | generated by `gen_ops.py`: forwarders from the built `Pipeline` into `_lazy_forwarders.py`, and every `lazy_only` op into `_LazyOpsMixin` | `test_lazy_pipeline_method_parity`, `test_every_lazy_only_op_is_a_generated_lazy_method`, `test_the_committed_catalog_is_the_built_one` |
| Which builder parameters are positional | Derived, never declared: `gen_ops.positional` (an op's only required field is positional-or-keyword, the rest keyword-only) | `tests/golden/signatures.json` (`test_the_call_surface_matches_the_snapshot`); `test_documented_pipeline_calls_bind` binds every documented `Pipeline()` call; the derive refuses a `#[param(positional)]` key |
| Which column types a field can read (refused as a query is planned, under every `on_error`) | `params::check_input_type`, by the field's own type: a `Param<T>`'s `WireKind`, or the `K` of a `ColumnRef<K>` (`view_buffer::mode::holds`), which `namespaces::columns::check_column_type` asks of the column's reader over an empty column. A root's is `Source::check_column`. Asked by `planned_node_states` for a graph and by `namespaces::params::output_field` for an accessor | `test_wrong_columns.py`: every accessor's every column, every source format |
| An output's planned schema | Planned by Rust from the graph itself (`resolved_output_specs`: each node's source state, then `plan::step` per op); the wire output is only `OutputRequest { node, sink }` | `an_output_carries_only_its_node_and_sink` (a `planned`/`expected_*` field is refused), `output_facts_are_planned_from_the_ops` |
| A shape declaration (`assert_shape`) | The internal `assert_shape` typed op: planned by `plan::declare`, checked per row by `GraphStep::AssertShape` | `a_declaration_the_state_contradicts_is_refused`, the `AssertShape` case of `every_graph_step_variant_executes` |
| The graph wire format's node fields | `GraphNode` with `#[serde(deny_unknown_fields)]` | Deserialization error — a stale or misspelled key fails the query |
| What a path reader (`file_path` source, `read_bytes`, header metadata) may read, including what an absent `allowed_roots` means | `fetch::PathPolicy::resolve` (the only constructor; no `Default`), required by `Fetcher::new` / `HeaderFetcher::new`; the three readers resolve before reading any row. Absent denies local paths and remote URLs alike (#180) | Compile error for a reader without a policy; `tests/test_path_sandbox.py` sweeps all three surfaces for absence (local, and `s3://`/`gs://`/`https://`), `["*"]`, `[]`, the mixed list and the denial (each watched failing against the old open default); `an_absent_allowed_roots_is_refused_naming_the_option_and_both_ways_out` |
| Where a source's `cloud_options` values live | `graph::compiled::credentials::split`, run by `get_or_compile` (the one way to the cache): every value is redacted in the cache key and compiled graph and handed back per call; `CompiledGraph::compile` takes only its `RedactedGraph`, and `execute` and its fetchers take the call's `Credentials` | Compiler: no `CompiledGraph` field holds options and `compile` refuses a `&str`; `no_credential_reaches_the_graph_cache` (keys, `Debug` of the cached graph, `explain`) and `each_call_reads_with_its_own_credentials` (one shared entry, each call's fetcher reads its own token) |
| How `token_command` runs | `cloud_auth::run_token_command`: `Command::new(argv[0]).args(rest)`, no shell on any platform; the wire is a JSON argument vector parsed by `cloud::parse_token_command` | `token_command_arguments_reach_the_program_literally` (`;` and `$(...)` stay text), `token_command_refuses_everything_but_an_argument_vector` (the old string is refused), Python `CloudOptions` raising on a `str` |
| Null parameter handling | `NullParamPolicy` on `ParamCtx`, via `ParamCol::on_null` | Reviewed by hand: never add per-op or per-parameter null keywords |
| What a `(domain, sink format)` pair produces | `SinkKind::resolve` in `src/graph/sink_kind.rs` | Compile error: the four halves of the sink contract (`dtype_for_output`, `encode_node_output`, `null_row_result_for_spec`, `build_series_from_spec`) match on the enum, so a new kind is non-exhaustive in all four at once; `every_kind_is_produced_by_some_pair` rejects a kind no pair names |
| Which files a source-scanning guard reads | `tests/_discovery.py` — every accessor raises rather than returning empty | `test_scans_go_through_discovery` (AST walk: a direct `glob`/`rglob` in `tests/` fails unless the file is in `_DISCOVERY_EXEMPT` with a reason), `test_discovery_fixtures.py` |
| Which guards exist, and which rule each holds | This table: its third column is the index of guards (`tests/_guard_index.py` parses it) | `test_every_guard_the_index_names_exists` (a cited test, test file or Rust guard that resolves to nothing fails); `test_every_source_scanning_test_file_is_in_the_index` (a `test_*.py` that reads source must be cited by file or by one of its tests); parser fixtures in `test_guard_index.py` |
| The `rotate_and_scale` matrix | `AffineParams::rotation_matrix_2d` (view-buffer), evaluated per row when `ComputeOp::RotateAndScale` lowers | Structural: `rotate_and_scale` is a typed op, so its angle, centre and scale reach the engine as parameters and Python holds no trig to drift (a polars `.radians()` copy rounded differently: `test_per_row_arguments_match_literals`) |
| A `Pipeline`'s state, when copied | `Pipeline._clone` — copies every field (lists copied, the immutable plan shared); `to_graph` derives through it, then replaces the plan | `test_a_derived_pipeline_keeps_every_setting_and_shares_no_list` |
| Whether the compiled extension matches the sources | `POLARS_CV_SOURCE_HASH` from `build.rs`, recomputed by `build_info()` | `test_compiled_plugin_matches_the_rust_sources` — the version comparison cannot fire within a release cycle |
| Dtype spellings on the Python side | `python/polars_cv/_dtype_names.py`, generated from `dtype_table!` by `scripts/gen_dtype_names.py` | `test_dtype_names_module_is_current` (regenerate-and-diff; the generator also rejects a cast-only name that is a dtype spelling), `test_engine_dtype_names_match_the_generated_table` pins `_types.DType` to it without the plugin |
| Whether a window may be taken before a filter | The filter's `SpatialDependency::Neighborhood(radius)` (how far it reads) and what the declarations allow, `view_buffer::ops::window_past`. A plan moves a window of literals by `passes::widen_windows` and `ViewOp::dilated(radius)` (the `crop_halo` before the filter and the window after it), a row one placed per row by the engine's `row_window_pushdown` (`ViewExpr::windowed`). None names an op. The engine's pass would move a literal window too, but only within one run of engine ops: the plan's passes stay for a window past `apply_lut`, and to put it first, where a decode sees it | `a_window_before_a_filter_is_the_window_after_it` (`graph/window_parity.rs`): every catalogue op the passes apply to, run as written and both ways on real pixels, bytes and refusals compared; its `SWEPT` list fails when the set of ops changes. `a_halo_one_pixel_short_is_seen` holds each radius from below, `a_random_chain_is_the_same_with_its_window_taken_early` runs random chains, and `test_a_window_taken_before_a_filter_is_refused_as_written` compares the messages. `TestNeighborhoodPushdownEquivalence` for whole pipelines |
| Whether a pass may remove an op or move a window past it | `passes::legal` (`polars-cv/src/passes.rs`): the one place the conditions are written. It reads the op's `is_static()` (no per-row parameter: a null one ends the row where the op stands), `Op::refusal()` (required, no default: `OnLayout` only where the op refuses a row on rank, channels or dtype alone) and `spatial_dependency()`, the last two through `view_buffer::ops::window_past`, which the engine's own window pass asks once every parameter is known. A pass asks; it does not read those for itself | `an_op_that_refuses_on_layout_alone_takes_any_size_and_value` (`graph/window_parity.rs`): every catalogue op declaring `OnLayout`, run over sizes and extreme values, must take all or refuse all; watched failing with `apply_lut` declared `OnLayout`. `tests/test_optimize_regressions.py` holds one case per past violation |
| Which plan-time optimizations exist | Each where it runs: the logical passes (CSE and the node-scope ones) in Rust `LogicalPass` (`polars-cv/src/passes.rs`), applied by `graph::optimize`, and the engine's in `engine_passes!` (view-buffer, which also declares `OptConfig`), via `tests/golden/pass_catalog.json`. `scripts/gen_ops.py` → generated `PASS_CATALOG` / `OptFlags` fields → `OPTIMIZATION_PASSES` | `pass_catalog_matches_the_committed_file` and `test_the_committed_catalog_is_the_built_one`; a `LogicalPass` variant nothing applies does not compile (the `match` in `passes::run`); `OptConfig` refuses an unknown engine key (`an_unknown_engine_toggle_is_refused`), and `_optimize_nodes` an unknown pass. Optimization is one explicit phase (`PipelineGraph.optimize`); construction and serialization never optimize (`TestStaging`), and toggling a pass changes only the physical graph, never the output (`test_optimize_equivalence.py`) |
| A polars-cv extension type's name and storage | Rust `ext_types::ExtType` (storage read from `namespaces::schema` / `output::numpy_output_dtype`), mirrored by `polars_cv.extension_types.EXTENSION_TYPES` so `import polars_cv` can register without the `.so` | `test_python_types_match_the_rust_declaration` (names, order and full storage dtype over the `extension_types` FFI, both directions); `all_lists_every_variant_once` holds `ExtType::ALL` to the enum; `ext_from_params` returns polars' generic `Extension` for our name over any other storage, so an instance of our class *is* the canonical layout |
| How Python reaches the compiled plugin | `polars_cv._plugin.call` — pins polars to the file the import system loads and passes every argument as `.ext.storage()`, so Rust never receives an extension dtype and only builds tagged outputs (`ExtType::tag`) | `test_only_the_plugin_module_registers_plugin_functions` (AST scan of the package, fixtures in `test_plugin_entry_point.py`); `test_accessors_accept_tagged_inputs` sweeps every accessor case table with tagged inputs; `test_plugin_path_is_the_file_python_imports` |
| The compiled module's Python-visible signatures (`polars_cv._lib`) | The `#[pyfunction]`/`#[pyclass]` definitions registered in `polars-cv/src/lib.rs`; `python/polars_cv/_lib.pyi` is a hand-written restatement for `ty`, not an authority | `test_lib_stub_parity.py` (via `tests/_stub_parity.py`, fixtures in `test_stub_parity_fixtures.py`): every stub entry must exist in the built `_lib` with the same signature and every export must be stubbed, bar the reasoned `UNSTUBBED` table; self-skips without the `.so` |
| Which tests pre-commit runs (`-m structural`) | Each source-scanning module's `pytestmark` (`structural`, or `slow` for a heavy one); `.pre-commit-config.yaml` runs the lane and the CI Python linters | `test_every_source_scanning_module_declares_its_lane`, `test_the_structural_lane_is_not_empty`, `test_the_precommit_hook_runs_the_structural_lane`, `test_the_precommit_hook_runs_the_ci_python_linters` (`test_structural_lane.py`) |
| Where the suite's shared fixtures live (the plugin probe, PNG factories, image data) | `tests/conftest.py` (`plugin_required`, `create_test_png`, `encode_png`, `sample_image_bytes`) | `test_no_local_plugin_available_definitions`, `test_no_local_png_factories`, `test_no_unguarded_local_image_data_fixtures` (`test_suite_conformance.py`) |
| Whether a channel count carries alpha (2 = gray + alpha, 4 = RGBA) | `view_buffer::ops::color::has_alpha` / `color_channels`, read by the resamplers' premultiply, the shape rule's carried alpha, grayscale and the colour conversions | Source scan: `test_only_the_declaration_tests_for_alpha` (fixtures in `test_alpha_authority.py`) reports a channel-count comparison restating the rule |
| The package's import layering (`__init__` re-exports; nothing in core imports the root) | Named modules hold implementations; `__init__.py` re-exports them | `test_no_import_cycle_and_no_root_import` (scanner `tests/_import_layering.py`, fixtures in `test_import_layering_fixtures.py`); `test_each_module_imports_alone` imports each module in a fresh process |
| Which engine a query collects on | polars' default (`engine="auto"`) or the user's affinity, forwarded where a caller chose one; the package never passes a literal engine (`polars_cv.StreamingEngine` is one the user passes) | `test_the_package_never_chooses_an_engine` (`test_engine_choice.py`, with fixtures); in the suite, `test_no_test_pins_the_in_memory_engine` (`test_engine_pin_guard.py`): only the lane's engine, or both side by side; and no eager query of the plugin, which polars runs in memory in every lane (`tests/_eager.py` refuses one where it runs, `eager_call(why)` lets a wanted one through; `test_eager_guard.py` reads guides, docstrings, scripts, child programs and the tests themselves, with fixtures) |
| Rows per morsel of a query | `polars_cv._engine._MORSEL_ROWS`: Polars has one size for the process, which it reads from the environment whenever a `pl.Config` context ends, so `StreamingEngine` holds its own there and never in `os.environ`, which contexts save and put back (one that ends puts back a size the user has set, over a running query's, until that query's next batch or end); overlapping queries share the smallest size, and after the last of them what `os.environ` says holds again | `test_overlapping_queries_share_the_smallest_size`, `test_a_config_context_does_not_take_a_running_querys_size`, `test_a_config_context_that_overlaps_a_query_leaves_nothing_behind`; `test_every_run_has_the_engines_morsels` reads each run's size from the plugin, and `test_the_runs_are_every_method_polars_has` fails when Polars adds a way to run a query |
| Per-row work inside a query | The Rust plugin; the package runs no Python UDF (`map_batches`, `map_elements`, `map_groups`) | `test_the_package_has_no_python_udfs` (AST scan, fixtures in `test_no_python_udfs.py`) |
| How tests read planner state (a pipeline's source, ops, planned states, expressions) | `tests/_plan_view.py`, the one seam over `Plan` and `_exprs` | `test_tests_read_planner_state_only_through_the_seam` (textual scan, fixtures in `test_plan_view_seam.py`); `test_every_exemption_names_a_real_file` |
| How an error names its row | `polars-cv/src/row_ref.rs`, attached by the code that owns each row loop | `test_rows_are_named_only_through_row_ref` (`tests/_row_ref_scan.py`, fixtures in `test_row_ref_guard.py`) rejects a hand-rolled `(row {})` |
| Which checks a local verification runs (every CI check, each engine lane, each `uvx` tool's version) | `scripts/verify.sh`, held to `.github/workflows/ci.yml` | `test_verify_script_covers_every_ci_check`, `test_no_ci_check_is_missing_from_the_verify_script`, `test_verify_script_runs_every_engine_lane_ci_runs` (a CI lane's `POLARS_ENGINE_AFFINITY`, read from the YAML `env:`), `test_every_uvx_tool_runs_one_version_everywhere` (workflows, verify.sh, pre-commit); scanner fixtures in `test_verify_script.py` |
| The uv version CI installs | `.tool-versions` at the repo root, read by every `setup-uv` step (and no `python` entry, which would override each job's matrix) | `test_every_setup_uv_step_installs_the_pinned_uv`, `test_tool_versions_pins_an_exact_uv` (fixtures in `test_ci_tool_pins.py`) |
| Which license files the published sdist carries | `scripts/check_sdist.py`, run by `publish.yml` on the sdist before any upload | `test_publish_checks_the_sdist_before_uploading` and the archive fixtures in `test_sdist_metadata.py`; `test_sdist_build.py` builds one and runs the check |
| Which wheels a release uploads, and that each was tested first | `WHEEL_TARGETS` in `.github/workflows/wheels.yml`: the one list both its build and its test matrix are made from; `publish.yml` uploads only after that workflow passes | `test_publish_uploads_only_tested_wheels` (`tests/_wheel_gate.py`: the upload job needs the wheels job, the test matrix is the build matrix, the test job installs the artifact and compiles nothing; fixtures in `test_wheel_gate.py`); `test_ci_and_publish_test_wheels_through_one_workflow` |
| What each module is for (the module index) | The module's own doc header: a Rust file's leading `//!` block, a Python module's docstring; its first sentence is the summary. `scripts/gen_module_index.py` collects them into `MODULES.md` | `test_every_module_has_a_doc_header_that_summarises_it`, `test_modules_md_is_current` (regenerate-and-diff), `test_the_index_lists_every_module_discovery_finds`; checker fixtures in `test_module_index.py` |
| File paths the agent docs cite (`AGENTS.md`, `CLAUDE.md`, `GLOSSARY.md`, `CONTRIBUTING.md`) | The tree: a cited path names a file (`tests/_doc_paths.py` says how one resolves) | `test_the_agent_docs_cite_only_files_that_exist`; a deliberate mention of a removed file is listed in its `REMOVED`, held by `test_every_removed_path_is_still_cited_and_still_gone`; fixtures in `test_doc_paths.py` |
| That every example script still runs | `polars-cv/examples/`, every file run by `test_examples.py` (slow lane) | `test_examples_run` |
| A vendored crate's local changes | `vendor/patches/manifest.json` and the crate's `vendor/patches/<crate>-local.patch`: the vendored tree is the pinned upstream plus that patch and nothing else | `scripts/check_vendor.py` (run in CI's cargo-deny job and by `scripts/verify.sh`): rebuilds each crate from upstream plus its patch and refuses a vendored tree that differs |
| One implementation of each shared mechanism in Rust: a traversal over a view's memory, an element conversion, an HTTP client, a child process, a user-path file open | `core::strided`/`core::map`/`core::units` (the traversal; `view-buffer/src/core/mod.rs`), `core::convert::CastFrom`, `cloud::http_client`, `cloud_auth::run_token_command`, `cloud::open_regular_file` behind `fetch::LocalFile::open` | Compiler: `strided`, `map` and `units` are `pub(in crate::core)`, so a loop over a view in `ops/`, `geometry/` or `execution/` does not compile. Clippy: `clippy.toml` `disallowed-methods` entries for `num_traits::NumCast::from`/`cast`, `reqwest::Client::new`/`builder`, `std::process::Command::new` and `std::fs::File::open`, each allowed only at its authority (and the two `NumCast` test oracles) |

An enum that belongs to the plugin rather than the engine declares itself with
the same exported `named_variants!` and lands in `PLUGIN_REGISTRY`, which the
enum catalogue chains onto the engine's `REGISTRY`. Registering is what
generates its Python class; there is no FFI arm or Python mirror to add.

## The Single-Authority Refactor

This is written down because it was not. The phased plan behind the
single-authority work existed only in the agent session that produced it, so
recovering it meant reading commit messages and the guards named by the
invariant each checks (`test_plan_equals_exec.py`, `test_registry_parity.py`,
`test_enum_parity.py`; all indexed by the Canonical Paths table).
A plan that lives in a session is a plan that ends with it — keep this section
current instead.

**Done.**

1. *The mandatory op-append contract.* One way to append an op, applying the
   whole plan-time effect (now the Rust `Plan.push`). Fixed the `transpose` /
   `channel_select` / `channel_merge` shape desyncs and the lazy continuation's
   dead shape replay.
2. *Deleting what nothing reached.* view-buffer's pipeline-composition layer
   (`ops/io.rs`) and cost-reporting subsystem (`ops/cost.rs`),
   `rasterize(anti_alias=)`, node-level `shape_hints`, the geometry validation
   module.
3. *One declaration per fact.* `dtype_table!`, the `naming::REGISTRY`,
   the op registry (now the typed catalogue), input domains read from the
   Rust contract.
   Two planned items were examined and dropped as not real (a table-driven
   `resolve_op`, a `node_outputs` newtype) — recorded here so they are not
   re-proposed.
4. *Guards that fail closed.* The dtype ratchet under its own fixtures (the
   `resolve_op` arm scan went with `resolve_op` itself), `scripts/verify.sh` as
   one verification entry point.
5. *The sink contract.* `encode_node_output` keyed on the planned domain rather
   than the runtime `NodeOutput` variant, so the dtype the planner publishes and
   the value execution produces come from one key.
6. *Path sandboxing (default-deny, #171).* `fetch::PathPolicy` and the
   `allowed_roots` option on `source("file_path", ...)` (and an `auto` source
   over a path column), `.cv.read_bytes(...)` and the header-metadata methods.
   A path column is data, so a reader that is not told where it may read reads
   nothing: an absent `allowed_roots` is an error naming the option and both
   ways out (a list of roots, or `allowed_roots=["*"]`, the explicit
   unrestricted opt-in), whatever `on_error` says, raised before any row is
   read, for remote URLs as for local paths (#180). `[]` and `"*"` beside real
   roots are refused too. `PathPolicy::resolve` is the only constructor (no
   `Default`), and both fetch functions take the policy as a *required*
   argument. Remote roots: an object-store root (`s3://`, `gs://`, …) is a URI
   prefix; an `http(s)://` root is compared by scheme, host, port and whole
   path segments (a query or fragment is not part of the path), and a
   redirect's target is checked too. A remote path with a `.` or `..` segment,
   as written or percent-decoded, is refused; local and remote roots never
   admit each other's paths; `["*"]` admits both.

7. *The typed op protocol (0.29.0).* One typed Rust definition per op, source and sink; a
   generated Python builder, enums and pass flags; a Rust planner
   (`Plan`, `check_graph`) with
   symbolic shapes (`OpShape`). It replaces the name + untyped-param-map
   protocol. It is not the "table-driven `resolve_op`" dropped above: that
   kept the untyped map and moved the arms into a table; this removes the
   untyped map, so the registries, parity tests and read-tracker that guard it
   are deleted rather than re-tabulated. The 0.29.0 CHANGELOG entry records
   what changed for users.

**Where deferred work is tracked.** Verified *defects* — a behaviour the code
should have but does not — are pinned executably in
`polars-cv/tests/test_known_gaps.py`, one `xfail(strict=True)` each, so a fix
turns the suite red rather than passing unnoticed; prefer adding an entry there
to extending a prose list, and name its GitHub issue in the `xfail` reason.
Everything else open (cleanups, coverage holes, performance gaps, pending
decisions and upstream drafts) is a
[GitHub issue](https://github.com/heshamdar/polars-cv/issues); the repository
holds no ledger or plan files, and code comments state the invariant rather
than cite an issue id. Settled questions are in
[Design decisions](#design-decisions).

**Known non-defect gaps.**

- **`shear` / `rotate_and_scale` take `output_size` (and `center`) as required
  arguments.** This is by design, not a missing feature: the output shape is
  part of the plan-time schema, and an image source's height/width are unknown
  until execution, so there is no plan-time value to auto-compute from. The
  signatures enforce it (a required keyword-only argument) instead of raising
  late. Auto-sizing could be offered *only* for sources whose shape is already
  known at plan time (e.g. a `list` source with explicit dims, or post-`resize`);
  making it a silent conditional default would violate "explicit over implicit",
  so it is intentionally not done.
