# Design: one reduction API

Status: **proposal, awaiting approval.** Breaking; targets 0.43 (unreleased).

## Problem

polars-cv has one reduction vocabulary (`Reduction`: `"sum"`, `"mean"`,
`"min"`, `"max"`, `"std"`, `"median"`, `"count"`, `"pNN"`, parsed once in
`view-buffer/src/ops/reduction.rs`) but many entry points to it. Six of them
are a second spelling of `reduce(name)`, and three pairs differ only in a
detail a parameter could carry:

| Today | Is |
|---|---|
| `reduce(reduction, axis=)` | the general form |
| `reduce_sum()` | `reduce("sum")`, and has no `axis` |
| `reduce_mean(axis=)` | `reduce("mean", axis=)`, same kernel |
| `reduce_min(axis=)` / `reduce_max(axis=)` | `reduce("min"/"max", axis=)`, but keeps the input dtype |
| `reduce_std(axis=, ddof=)` | `reduce("std", axis=)` when `ddof=0` |
| `reduce_percentile(q)` | `reduce("pNN")`, no `axis`, `q` may be per row |
| `reduce_masked(mask, reduction=, axis=)` | `reduce` restricted to the pixels a mask selects |
| `statistics(include, mask=)` → `pl.Expr` | several `reduce`s, merged and sunk |
| `statistics_lazy(include, mask=)` → `LazyPipelineExpr` | the same, not sunk, fields prefixed `stat_` |
| `block_reduce(height=, width=, reduction=)` | per block: a different output shape |
| `label_reduce(contours, reduction=)` / `region_stats(...)` | per region: a different output shape |
| `reduce_argmax(axis)` / `reduce_argmin(axis)` | an index, not a value (i64) |
| `reduce_popcount()` | set bits, not a value statistic |
| `masked_select(mask)` | the selection itself (1-D values), not a reduction |

`reduce("mean")` already runs `reduce_mean`'s kernel (`reduce_by` in
`kernels/reduction.rs` dispatches to the dedicated ops), so the dedicated ops
are wire names, not separate implementations.

## Principle

One method per **output shape**:

| Output | Method |
|---|---|
| one value, or one per line along an axis | `reduce(reduction, axis=None, *, mask=None)` |
| several of those at once, as a struct | `statistics(include, *, mask=None, prefix="")` |
| one per block (`[ceil(H/h), ceil(W/w), C]`) | `block_reduce` (unchanged) |
| one per region (a list per row) | `label_reduce` / `region_stats` (unchanged) |

Ops that are not a reduction *by a `Reduction`* stay as they are:
`reduce_argmax`/`reduce_argmin` (an index, i64), `reduce_popcount` (bits),
`masked_select` (a selection).

## Proposal, method by method

### `reduce` gains `mask=` (lazy only); `reduce_masked` goes

```python
# before
heat.reduce_masked(breast, reduction="median", axis=1)
# after
heat.reduce("median", axis=1, mask=breast)
```

Same op on the wire (`reduce_masked`, a `GraphOp` with a `NodeRef`), same
kernel, same output. What changes is only how Python reaches it.

`mask=` exists on `LazyPipelineExpr.reduce` only: a `Pipeline` has no other
node to name. `Pipeline().reduce(...)` keeps its signature.

**Mechanism (so it is not a hand-written fork).** The repo forbids a
hand-written `LazyPipelineExpr` method for a `lazy_only` op
(`test_every_lazy_only_op_is_a_generated_lazy_method`) and a lazy-only name on
`Pipeline`. So the link is declared in the catalogue and generated:

- `#[op(name = "reduce_masked", visibility = LazyOnly, mask_of = "reduce", ...)]`
  on `GraphOp::ReduceMasked`: a new `#[op]` key, emitted in `op_catalog.json`.
- `scripts/gen_ops.py` then generates no `reduce_masked` method, and the
  lazy forwarder for `reduce` takes `mask: LazyPipelineExpr | None = None`,
  appending `reduce_masked` when it is given and forwarding to the `Pipeline`
  op when not.
- The generator **fails** unless the masked op's fields are exactly the base
  op's plus `mask: NodeRef`, with the same types and defaults. A drift in
  either op is a generation error, not a silently different signature.
- `ReduceMasked.reduction` loses its `"mean"` default to match `reduce`,
  where the reduction is required.

`masked_select` stays: it is the selection, and `statistics(mask=)` gathers
through it once for every statistic.

The same key fits `normalize_percentile_masked` → `normalize_percentile(mask=)`.
That is not a reduction and is **out of scope**; listed as a follow-up.

### Dedicated `reduce_*` ops: remove all six

| Removed | Write instead |
|---|---|
| `reduce_sum()` | `reduce("sum")` (now also along an axis) |
| `reduce_mean(axis=a)` | `reduce("mean", axis=a)` |
| `reduce_percentile(q=90)` | `reduce("p90")` (now also along an axis) |
| `reduce_percentile(pl.col("q"))` | `reduce(pl.format("p{}", pl.col("q")))` |
| `reduce_min(axis=a)` / `reduce_max(axis=a)` | `reduce("min"/"max", axis=a)`; add `.cast("u8")` for the input dtype |
| `reduce_std(axis=a)` | `reduce("std", axis=a)` |
| `reduce_std(ddof=1)` | `reduce("sample_std")` (see below) |

The two reasons the reductions page gives for keeping them:

**dtype-keeping `reduce_min`/`reduce_max` does not justify an op.**

- Whole-image: a scalar always sinks as `Float64` (`SinkKind::Scalar` in
  `graph/encode.rs`), so the kept dtype is invisible. No change for users.
- Along an axis: `reduce("max", axis=1)` is f64, so a u8 image's per-row
  maximum becomes f64 instead of u8. `.cast("u8")` restores it exactly: a
  min/max is one of the input's values, and f64 holds every u8–i32/u32/f32
  value exactly. Only i64/u64 values above 2^53 lose precision, and
  `reduce("max")` already does that today.
- Making `reduce`'s dtype follow a literal `"min"`/`"max"` is not possible
  without breaking a rule: `reduction` may be per row, and a per-row
  parameter must not change the output dtype (CLAUDE.md, "Parameter
  Values"). It would mean `reduce("max")` and `reduce(pl.lit("max"))`
  have different dtypes.

**`ddof` is better as a named reduction than as an op.** A `ddof` field on
`reduce` read only for `"std"` is the optional-field-ignored-under-a-branch
shape the catalogue rules forbid. Instead add one `Statistic`:

- `"sample_std"`: standard deviation with `ddof=1` (NumPy's `std(ddof=1)`,
  Polars' default `std()`); NaN over fewer than two values.

Because every reducer reads `Reduction::of`, it then works in `reduce`,
`reduce(mask=)`, `block_reduce`, `label_reduce`, `region_stats` and
`statistics` at once; today sample std exists only in `reduce_std`.
`ddof >= 2` and a per-row `ddof` are dropped: nothing in the repo uses
either, and both are one expression away (`std * sqrt(n / (n - ddof))`).

*Alternative, if you would rather not add a statistic:* keep `reduce_std`
as the one dedicated op, for `ddof`. The rest of the proposal is unchanged.

### `statistics` and `statistics_lazy` become one method

With `merge_pipe(...).sink()` writing every branch (branch
`claude/merged-sink-all-outputs-437027`, commit `1eb8f72b`, **not on
`origin/main` yet**), the only remaining difference is that `statistics()`
calls `.sink()` for you. So:

```python
def statistics(self, include=None, *, mask=None, prefix="") -> LazyPipelineExpr
```

```python
# before
df.with_columns(stats=img.statistics(["mean", "p90"]))
both = img.merge_pipe(gray, gray.statistics_lazy())
# after
df.with_columns(stats=img.statistics(["mean", "p90"]).sink())
both = img.merge_pipe(gray, gray.statistics(prefix="stat_"))
```

- Returns a merge node, **always**, so `.sink()` is a struct even for one
  statistic (today `statistics(["mean"])` is a one-field struct; a bare
  aliased node would sink as a scalar).
- `prefix=` replaces `statistics_lazy`'s fixed `"stat_"`. Two `statistics()`
  merged without distinct prefixes are already refused (`add_alias`: "Alias
  'mean' names two different nodes").
- An un-sunk `statistics()` passed to `with_columns` must fail, not be
  coerced: to be checked in implementation (Polars should raise on a
  `LazyPipelineExpr` it cannot turn into an expression).

This step lands **after** the merged-sink commit; the rest does not depend on
it.

### Unchanged

`block_reduce`, `label_reduce`, `region_stats`, `masked_select`,
`reduce_argmax`, `reduce_argmin`, `reduce_popcount`, the `Reduction`
spellings.

## What breaks

| Code | Error after | Fix |
|---|---|---|
| `.reduce_sum()`, `.reduce_mean()`, `.reduce_min()`, `.reduce_max()`, `.reduce_std()`, `.reduce_percentile()` | `AttributeError`; on the wire, "Unknown operation" | the table above |
| `.reduce_masked(m, reduction=r, axis=a)` | `AttributeError` | `.reduce(r, axis=a, mask=m)` |
| `.reduce_masked(m)` (default `"mean"`) | `AttributeError` | `.reduce("mean", mask=m)` |
| `.statistics(...)` used as a `pl.Expr` | type error from Polars | `.statistics(...).sink()` |
| `.statistics_lazy(...)` | `AttributeError` | `.statistics(..., prefix="stat_")` |
| `reduce_min/max(axis=)` read as the input dtype | silently f64 | `.cast(<dtype>)` |
| `reduce_min`/`max`/`percentile` over an empty axis | was refused at plan time; `reduce` gives NaN, as it does today | check the extent if it matters |

The f64-instead-of-u8 row is the one change that does not raise. It changes
a column's dtype (`Array(UInt8)` → `Array(Float64)`), which the lazy schema
reports, so a downstream `.cast`/schema check sees it, but a numeric
consumer would not. Called out first in the migration guide.

## Migration-guide entry (`docs/user-guide/migration-0.43.md`)

```markdown
## One reduction method: `reduce`

**The dedicated reductions are `reduce(name)`.** `reduce_sum`, `reduce_mean`,
`reduce_min`, `reduce_max`, `reduce_std` and `reduce_percentile` are gone:

    .reduce("sum")                    # was .reduce_sum()
    .reduce("mean", axis=2)           # was .reduce_mean(axis=2)
    .reduce("p95")                    # was .reduce_percentile(q=95)
    .reduce(pl.format("p{}", pl.col("q")))  # was .reduce_percentile(pl.col("q"))
    .reduce("sample_std")             # was .reduce_std(ddof=1)

**`reduce("min"/"max", axis=)` is f64.** `reduce_min`/`reduce_max` along an
axis kept the input's dtype; add `.cast("u8")` (or the input's dtype) for it.
A whole-image min or max was already a Float64 column.

**`reduce_masked` is `reduce(mask=)`.**

    heat.reduce("median", axis=1, mask=breast)  # was .reduce_masked(breast, reduction="median", axis=1)

**`statistics()` returns a pipeline expression; `statistics_lazy` is gone.**

    img.statistics(["mean", "p90"]).sink()       # was img.statistics(["mean", "p90"])
    img.merge_pipe(gray.statistics(prefix="stat_"))  # was gray.statistics_lazy()
```

## CHANGELOG (`### Breaking changes`)

- `reduce_sum`, `reduce_mean`, `reduce_min`, `reduce_max`, `reduce_std` and
  `reduce_percentile` are gone: write `reduce("sum")`, `reduce("p95")`, …
  Along an axis, min and max are now f64; `.cast()` back.
- `reduce_masked(mask, reduction=r)` is `reduce(r, mask=mask)`.
- `statistics()` returns a pipeline expression: add `.sink()`.
  `statistics_lazy()` is `statistics(prefix="stat_")`.

Under `### Added`:

- A `"sample_std"` reduction (`ddof=1`), in every op that takes a reduction.

## Performance

No new kernel; every path below runs the code it runs today.

- `reduce("sum"/"mean"/"std"/"pNN")` already dispatch to the dedicated ops'
  kernels in `reduce_by`. Identical.
- `reduce("min"/"max", axis=)`: the output is f64, so `reduce_by` casts it
  (one pass over the *output*, `1/extent` of the input) and the column is
  8× wider for u8 input. A `.cast("u8")` adds one more output pass.
  Negligible beside the input scan; the dtype, not speed, is the cost.
- Whole-image min/max: unchanged (the scalar was f64 at the sink already).
- `reduce(mask=)` is the `reduce_masked` wire op. Identical.
- `statistics()`: the same nodes (one `masked_select` under a mask, one
  `reduce` per statistic, CSE-shared backbone). Identical.
- Per-row percentile through a string column: one parse per row instead of
  a float read. Negligible.
- `"sample_std"` in `block_reduce`/`label_reduce`/masked paths goes through
  `Reduction::of` over collected f64 values, as `"std"` does there.

Benchmarks to run after: `benchmarks/scenarios/workflows.py` and
`benchmarks/bench/curate.py` use `reduce_mean`/`reduce_std` (migrated, not
compared), and `--changed` over the reduction cases.

## Implementation plan (after approval)

1. **view-buffer**: remove `Max`, `Min`, `Mean`, `Std`, `Sum`, `Percentile`
   from `ReductionOp`; their kernels become free functions in
   `kernels/reduction.rs` that `reduce_by` calls (keeping dtype-generic
   loops). Add `Statistic::SampleStd` (`"sample_std"`) to `Reduction::of` and
   `reduce_by`. Move the variants' unit tests onto `reduce_by`. Update
   `apply_op_coverage`, `copy_census`, `dtype_sweep` as the compiler points
   them out.
2. **macros + catalogue**: the `mask_of` `#[op]` key, emitted in
   `op_catalog.json`; `GraphOp::ReduceMasked` declares `mask_of = "reduce"`
   and drops its default. Re-bless.
3. **gen_ops.py**: the `mask=` forwarder and the fields check (watched
   failing on a deliberately mismatched field); regenerate.
   `test_every_lazy_only_op_is_a_generated_lazy_method` learns that a
   `mask_of` op is reached through its base method.
4. **lazy.py** (after merged-sink lands): one `statistics()`, always a merge
   node; delete `statistics_lazy`.
5. **Callers**: `masks.py` (IoU/Dice `reduce_sum`), tests, examples,
   benchmarks, README, `reductions.md`, AGENTS.md mentions.
6. CHANGELOG, migration guide; `maturin develop`, `scripts/verify.sh`.

## Open questions

1. `"sample_std"` statistic, or keep `reduce_std` for `ddof`?
2. Land `statistics` here by merging `claude/merged-sink-all-outputs-437027`
   into this branch, or wait for it on `main` and do steps 1–3 and 5–6 now?

## Follow-ups (not in this change)

- `normalize_percentile_masked` → `normalize_percentile(mask=)` through the
  same `mask_of` key.
