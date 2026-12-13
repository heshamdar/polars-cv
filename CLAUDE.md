# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What This Project Is

**polars-cv** is a Polars plugin for high-performance vision and array operations. It lets users build image-processing pipelines that run as Polars expressions over DataFrame columns — zero-copy by default, lazy evaluation, explicit over implicit.

```python
pipe = Pipeline().source("image_bytes").resize(height=224, width=224).grayscale()
df.with_columns(processed=pl.col("image").cv.pipe(pipe).sink("tensor"))
```

The project is a Rust/Python hybrid built with [Maturin](https://github.com/PyO3/maturin) (PyO3). The Python package lives under `polars-cv/`, and `view-buffer/` is a separate Rust crate that is the kernel library (the engine) its ops execute with.

---

## Working Agreements

How to tackle problems here. These apply to every task in this repository.

### Canonical paths are mandatory, and bypasses are rejected

This codebase's defining rule: **for anything with a shared mechanism, the
shared mechanism is the only way in.** A second implementation is not a
shortcut, it is a divergence waiting to be discovered by a user.

The enforcement standard is stricter than "prefer the shared path":

- **A bypass must fail, not degrade.** Code that sidesteps a canonical
  mechanism must be *actively rejected* — a compile error, a raised exception,
  or a failing guard test — never silently accepted with reduced behaviour. An
  op that declines to declare its dtype rule must not simply be treated as
  `PreserveInput`; it must not compile. A dtype string nothing recognises must
  not fall back to `u8`; it must error.
- **Prefer a mechanism callers cannot step around to a test that lists what
  they must remember.** A ratchet enumerating "you must also call X" fails the
  day someone adds Y. Make the sequence unskippable instead: one entry point
  that does the whole thing.
- **No defaulted contract methods on op traits.** `Op::shape`,
  `output_dtype_rule`,
  `memory_effect`, `spatial_dependency`, `refusal` and `identity_rule` are
  required with
  no default so a new op cannot inherit a lie (a graph op's rules are
  exhaustive matches over its `Role`). Adding a default to any of them is a regression,
  however convenient.
- **One authority per fact, named once.** A dtype's spellings live in
  `dtype_table!`; enum variant names live in `named_variants!` + the
  `naming::REGISTRY`; op names live in the typed catalogue (`catalog::TypedOp`),
  which Python's `TYPED_OPS` is generated from; an op's input domain lives
  in its Rust contract. If you find yourself writing a `match` that
  re-enumerates one of those, you are creating the second copy — read from the
  authority instead.
- **Registering is the same act as being checked.** Adding an enum to the
  registry is what surfaces it over FFI *and* what generates its Python class;
  adding an op's line to `typed_ops!` is what makes it deserializable,
  resolvable, described to Python *and* covered by the registry-driven tests.
  Never add a hand-written arm alongside the registry.

The concrete table (every fact, its single authority, and the guard that
rejects a second declaration) is [Canonical Paths in `AGENTS.md`](AGENTS.md#canonical-paths).
Read from the authority; if it cannot express what you need, extend it rather
than open a side channel.

### Deleting is part of the work

- A parameter that is accepted and ignored, a field nothing reads, a subsystem
  no caller reaches — delete it, do not document it as "not yet implemented".
  Dead paths are not free: they enter op identity (breaking CSE and the
  compiled-graph cache), they enter every `match`, and they read as coverage.
- A deletion is guarded by the mechanism that replaced it, not by a tombstone.
  Rust-side removals are guarded by the compiler; a Python method, parameter or
  wire field that no longer exists is refused by the generated signatures and
  the closed (`deny_unknown_fields`) wire. Do not add tests that only assert a
  name is absent — say why it went in the commit message (and, if users
  notice, one CHANGELOG line).
- When a fallback arm exists only to hide the case it cannot handle, remove the
  arm and raise.

### Guards must be watched failing

- A new guard is not done until you have watched it fail **for the reason it
  claims**. A checker that silently matches nothing reads as green forever.
- A guard with non-trivial logic gets committed fixtures (see
  `tests/_dtype_ratchet.py` and `tests/test_dtype_ratchet_fixtures.py`): both
  known-bad snippets it must reject and known-good ones it must not.
- Prefer compiler exhaustiveness > runtime assertion > source scanning, in that
  order. Reach for a source scan only when the first two cannot express the
  property, and state its limits in the docstring.
- Verify at the user-facing entry point, not the helper.

### Verification

- Run `scripts/verify.sh` from the repo root (add `--slow` for the slow lane,
  CI's weekly job: before a release and after engine changes). It runs every
  check CI runs on a push or PR, captures each exit code directly, and prints
  one PASS/FAIL computed from those codes. Under `--slow`, Miri and fuzz are
  reported as `skip` when view-buffer is as it was when they last passed;
  `--slow --rerun` runs them regardless.
- Run ad-hoc cargo commands as `scripts/with-pyo3-env.sh cargo …` (or
  `source` it once per shell). A bare `cargo clippy`/`cargo test` lacks the PyO3
  environment `maturin develop` sets, so the two keep invalidating each other's
  builds.
- **Never read a filtered view of a check and call it green.** `grep | head`
  cuts the failing suite below the fold; `maturin ... | tail` reports tail's
  exit code, not maturin's.
- The install is editable: Python edits take effect immediately, the compiled
  `.so` does not. After touching Rust, re-run `maturin develop` or you are
  testing old Rust against new Python — plugin tests self-skip rather than
  fail, so the window is silent. `polars_cv.build_info()` reports the versions
  that must agree and the source hash that detects a stale `.so`.
- Build **debug** (`maturin develop`, no `--release`): it is what CI and
  `verify.sh` use and the whole suite passes against it.
- Never edit or weaken an existing test to make it pass without saying so
  explicitly and getting agreement. Updating a test because the behaviour it
  pins was *deliberately* removed is fine — and the removal gets its own guard.

### Changelog entries

- Add one short bullet per user-visible change under `[Unreleased]` in
  `CHANGELOG.md`; an internal change gets no entry. Reasoning, measurements,
  internals and history go in the commit message and the PR.
- The full rule is "Changelog" in [`AGENTS.md`](AGENTS.md#changelog), and
  `test_changelog_style.py` fails on the mechanical part. Do not raise its
  limits to fit a long entry: shorten the entry.

### Dependencies and documentation

- Assume your internal knowledge of any dependency, library, framework or tool
  is outdated. This applies to all dependencies, not just external APIs.
- Fetch current documentation before writing code against one — use the
  `context7` MCP tool if available, otherwise web search/fetch. Do not write
  from memory and hope.

### Communication

- Lead with the outcome: the first sentence answers "what happened" or "what
  did you find". Supporting detail follows.
- Keep it brief and direct. Match written deliverables to substance — no filler
  sections, redundant summaries or boilerplate.
- Before the first tool call, say in one sentence what you are about to do.
  While working, give an update only when you find something important or
  change direction.
- Correct an earlier statement only when the error changes the user's code,
  conclusions or decisions. State the fix plainly and move on.
- If the request seems mistaken or a better approach exists, say so in one
  sentence prefixed with `💡 [SUGGESTION]` and continue with the task as asked.
  Deliver the scope requested — do not quietly narrow, widen or transform it.
- If required information is missing or no available tool fits, say so directly
  rather than guessing. Never use placeholders or invented parameters.

### Action defaults

- Implement changes directly rather than only proposing them. Infer intent and
  use tools to discover details rather than guessing.
- Issue independent tool calls in parallel.
- Editing files, running linters and running the test suite need no approval.
  Ask first for destructive or hard-to-reverse commands: `rm -rf`, dropping
  tables, `git push --force`, `git reset --hard`, rewriting published history,
  `--no-verify`, and anything touching shared infrastructure or external APIs
  with side effects.
- Delegate to subagents only for genuinely independent, parallelizable
  investigations. Do not delegate work you can finish in a handful of tool
  calls, and do not use a subagent to double-check your own work.
- Do not stop early over token budget — context is compacted automatically.
  Before a context refresh, save progress to a file or to Git history; after
  one, read that state back before acting.
- Clean up scratchpad scripts and temporary test files at the end of a session.
- Inspect large files surgically. Several test files exceed 1,000 lines: grep
  for the symbol first, then read with `offset`/`limit` around the hit. Read a
  file whole only when you genuinely need the whole file.

---

## Commands

All commands should be run from the `polars-cv/` subdirectory unless noted otherwise.

### Build

```bash
uv sync --group dev --no-install-project   # Python dev deps only; never a plain `uv sync`
maturin develop                            # Compile Rust plugin (debug) — THE dev build
maturin build --release                    # Build distributable wheels (rarely; CI does this)
scripts/dev-clean.sh                        # Reclaim disk: drop target/release + wheels, keep debug
```

If a build fails, check `rustc --version` against the crates' `rust-version`
first. The build rules (toolchain, the `uv sync` trap, `target/` size, web
sessions, the benchmark profile) are in
[`AGENTS.md`](AGENTS.md#build-and-development).

### Test

```bash
uv run pytest tests/                            # Full suite; plugin tests self-skip if unbuilt
uv run pytest tests/ -n auto                    # The same on every core (pytest-xdist), as verify.sh runs it
uv run pytest tests/test_pipeline_builder.py   # Single test file
uv run pytest tests/ -k "test_resize"          # Single test by name
python scripts/test_multiple_python.py --all   # Test across Python 3.11–3.13
```

Markers, CI lanes and test conventions are in
[`polars-cv/tests/AGENTS.md`](polars-cv/tests/AGENTS.md).

Rust unit tests, from the repo root:
```bash
scripts/with-pyo3-env.sh cargo test -p view-buffer --all-features   # view-buffer engine tests
scripts/with-pyo3-env.sh cargo test -p polars-cv                    # Rust plugin tests
```

### Lint & Format

```bash
uvx ruff check python tests benchmarks         # Python lint (matches CI)
uvx ruff format python tests benchmarks        # Python format
cargo fmt --all -- --check       # Rust format check
../scripts/with-pyo3-env.sh cargo clippy --all-targets --all-features -- -D warnings  # Rust lint
```

A [pre-commit](https://pre-commit.com/) config (`.pre-commit-config.yaml` at
the repo root) wires these up, with the structural test lane. Install the hooks
from the repo root:

```bash
cd "$(git rev-parse --show-toplevel)" && uv run --directory polars-cv pre-commit install
```

### Docs

```bash
uv sync --group docs             # Install docs dependencies
uv run mkdocs serve              # Live-preview the MkDocs site locally
uv run mkdocs build --strict     # Build the site (fails on broken links/nav)
```

---

## Where Things Are

- [`MODULES.md`](MODULES.md) — every module and what it is for, generated from
  the modules' own doc headers (`python scripts/gen_module_index.py`). A new
  module needs a header whose first sentence summarises it; do not restate
  module lists by hand.
- [`AGENTS.md`](AGENTS.md) — architecture and data flow, guiding principles,
  design decisions, the [Canonical Paths](AGENTS.md#canonical-paths) table,
  [Adding a New Operation](AGENTS.md#adding-a-new-operation), build rules,
  known issues.
- [`GLOSSARY.md`](GLOSSARY.md) — one meaning for each overloaded word (view,
  plan, node, step, graph, …) and the type names that use one another way. Use
  the glossary meaning in prose.

Each subsystem (Python API, geometry, Rust plugin, view-buffer, tests,
benchmarks) has its own `AGENTS.md`, listed under
[Quick Navigation](AGENTS.md#quick-navigation): read the one for the directory
you are changing.
