# Design: one reduction API

Status: **implemented** (0.43, unreleased). Breaking; the migration guide is
[Migrating from 0.42 to 0.43](../user-guide/migration-0.43.md).

## Problem

polars-cv had one reduction vocabulary (`Reduction`: `"sum"`, `"mean"`,
`"min"`, `"max"`, `"std"`, `"median"`, `"count"`, `"pNN"`, parsed once in
`view-buffer/src/ops/reduction.rs`) but many entry points to it. Six were a
second spelling of `reduce(name)`, and three pairs differed only in a detail
a parameter could carry:

| Before | Was |
|---|---|
| `reduce(reduction, axis=)` | the general form |
| `reduce_sum()` | `reduce("sum")`, with no `axis` |
| `reduce_mean(axis=)` | `reduce("mean", axis=)`, same kernel |
| `reduce_min(axis=)` / `reduce_max(axis=)` | `reduce("min"/"max", axis=)`, keeping the input dtype |
| `reduce_std(axis=, ddof=)` | `reduce("std", axis=)` when `ddof=0` |
| `reduce_percentile(q)` | `reduce("pNN")`, no `axis`, `q` per row |
| `reduce_masked(mask, reduction=, axis=)` | `reduce` restricted to a mask's pixels |
| `statistics(include, mask=)` → `pl.Expr` | several `reduce`s, merged and sunk |
| `statistics_lazy(include, mask=)` → `LazyPipelineExpr` | the same, not sunk, fields prefixed `stat_` |
| `region_stats(...)` → `pl.Expr` | several `label_reduce`s, merged and sunk |

`reduce("mean")` already ran `reduce_mean`'s kernel (`reduce_by` dispatched to
the dedicated ops), so the dedicated ops were wire names, not separate
implementations.

## Principle

One method per **shape of result**, and every method **lazy first**: it
returns a `LazyPipelineExpr`, which the caller sinks or merges. No method
sinks for the caller, so none needs a `_lazy` twin.

| Result | Method |
|---|---|
| one value, or one per line along an axis | `reduce(reduction, axis=None, *, mask=None)` |
| several of those at once, as a struct | `statistics(include, *, mask=None, prefix="")` |
| one per block (`[ceil(H/h), ceil(W/w), C]`) | `block_reduce` (unchanged) |
| one per region (a list per row) | `label_reduce`, `region_stats` |

Ops that are not a reduction *by a `Reduction`* stay as they are:
`reduce_argmax`/`reduce_argmin` (an index, i64), `reduce_popcount` (bits),
`masked_select` (a selection).

## Decisions

### `reduce` takes `mask=`; `reduce_masked` has no method

`heat.reduce_masked(breast, reduction="median", axis=1)` is now
`heat.reduce("median", axis=1, mask=breast)`.

The wire op is still `reduce_masked` (a `GraphOp` with a `NodeRef`), with the
same kernel and output; only how Python reaches it changed. `mask=` exists on
`LazyPipelineExpr.reduce` only: a `Pipeline` has no other node to name.

The link is declared in the catalogue and generated, not hand-written (the
repo forbids a hand-written method for a `lazy_only` op):

- `#[op(name = "reduce_masked", visibility = LazyOnly, mask_of = "reduce", ...)]`
  — a new `#[op]` key, emitted as `"mask_of"` in `op_catalog.json`. The macro
  refuses `mask_of` on an op that is not `LazyOnly`.
- `scripts/gen_ops.py` (`masked_method`) generates no `reduce_masked` method;
  it writes `LazyPipelineExpr.reduce` with a trailing `mask=None`, appending
  `reduce_masked` when it is given and forwarding to `Pipeline.reduce` when not.
- Generation **fails** unless the masked op's fields are exactly the base
  op's (names, types, defaults) plus `mask: NodeRef`. So
  `ReduceMasked.reduction` lost its `"mean"` default to match `reduce`'s
  required one. `tests/test_masked_form.py` holds the guard to seven drifts.

### The six dedicated `reduce_*` ops are removed

| Removed | Write instead |
|---|---|
| `reduce_sum()` | `reduce("sum")` |
| `reduce_mean(axis=2)` | `reduce("mean", axis=2)` |
| `reduce_percentile(q=95)` | `reduce("p95")` |
| `reduce_percentile(pl.col("q"))` | `reduce(pl.format("p{}", pl.col("q")))` |
| `reduce_max(axis=1)` | `reduce("max", axis=1).cast("u8")` |
| `reduce_std(ddof=1)` | `reduce("sample_std")` |

The two reasons the old reductions page gave for keeping them:

**dtype-keeping `reduce_min`/`reduce_max` did not justify an op.** A scalar
always sinks as Float64, so the whole-image kept dtype was invisible. Along an
axis, `.cast()` restores it exactly (a min or max is one of the input's
values; f64 holds every u8–i32/u32/f32 value). Making `reduce`'s dtype follow
a literal `"min"`/`"max"` is ruled out: `reduction` may be per row, and a
per-row parameter must not change the output dtype.

**`ddof` is a named reduction, not an op.** A `ddof` field read only for
`"std"` is the optional-field-under-a-branch shape the catalogue forbids.
`"sample_std"` (`ddof=1`) is a `Statistic`, so it works in every reducer
(`reduce`, `reduce(mask=)`, `block_reduce`, `label_reduce`, `region_stats`,
`statistics`). `ddof >= 2` and a per-row `ddof` were dropped; nothing used
them.

The kernels moved into `reduce_by` (`kernels/reduction.rs`), one per
statistic, dtype-generic; the golden corpus shows every value unchanged, with
min/max now f64.

### `statistics` and `statistics_lazy` are one method

`img.statistics(["mean", "p90"])` is now sunk by the caller,
`img.statistics(["mean", "p90"]).sink()`, and `gray.statistics_lazy()` is
`gray.statistics(prefix="stat_")`.

This relies on `merge_pipe(...).sink()` writing every branch (merged into
this branch from `claude/merged-sink-all-outputs-437027`). `statistics()`
always returns a merge node, so `.sink()` is a struct even for one
statistic. `prefix=` replaces the fixed `"stat_"`; two merged
`statistics()` with the same field names are refused (`add_alias`). An
un-sunk `statistics()` given to `with_columns` raises `TypeError` from
Polars rather than being coerced.

### `region_stats` returns a pipeline expression

`region_stats(...)` is now sunk by the caller, `region_stats(...).sink()`.

The same rule as `statistics`: lazy first, sunk or merged by the caller.

### Why `label_reduce` stays its own method

It is per region, not per image or per line: its output is a vector (one
value per contour, so a list whose length varies by row), and its regions
are a *column* of contours (`ColumnRef`) read beside the image, with a
`region_mode`. Folding it into `reduce` as `regions=` would make `reduce`'s
output domain depend on which keyword is given, and give it a
`region_mode` that is ignored without `regions` — the
optional-field-under-a-branch shape again. `block_reduce` stays apart for
the same reason (its own output shape). All three share the one `Reduction`.

## What breaks

| Code | After | Fix |
|---|---|---|
| `.reduce_sum()`, `.reduce_mean()`, `.reduce_min()`, `.reduce_max()`, `.reduce_std()`, `.reduce_percentile()` | `AttributeError`; on the wire, unknown op | `reduce(name)` |
| `.reduce_masked(m, reduction=r, axis=a)` | `AttributeError` | `.reduce(r, axis=a, mask=m)` |
| `.normalize_percentile_masked(m, low=, high=)` | `AttributeError` | `.normalize_percentile(low=, high=, mask=m)` |
| `.statistics(...)` used as a `pl.Expr` | `TypeError` from Polars | `.statistics(...).sink()` |
| `.statistics_lazy(...)` | `AttributeError` | `.statistics(..., prefix="stat_")` |
| `region_stats(...)` used as a `pl.Expr` | `TypeError` from Polars | `region_stats(...).sink()` |
| `mask_iou`/`mask_dice`/`hamming_distance`/`hash_similarity` used as a `pl.Expr` | `TypeError` from Polars | add `.sink()` |
| `reduce_min/max(axis=)` read as the input dtype | **f64, silently** | `.cast(<dtype>)` |
| `reduce_min`/`max`/`percentile` over an empty axis | was refused at plan time; now NaN, as `reduce` always gave | check the extent |

The f64 row is the one change that does not raise. The lazy schema reports it
(`Array(UInt8)` → `Array(Float64)`), and the migration guide leads with it.

## Performance

No new kernel; every path runs the loops it ran before.

- `reduce("sum"/"mean"/"std"/"pNN")`: the same per-line loops, now called
  directly by `reduce_by` instead of through the dedicated ops.
- `reduce("min"/"max", axis=)`: the min/max is taken in the input type, then
  widened per output value (one pass over the *output*, `1/extent` of the
  input); the old path built a typed buffer and cast it, the same work. The
  output is 8× wider for u8, and a `.cast("u8")` adds one output pass.
- `reduce(mask=)` is the `reduce_masked` wire op; `statistics()` builds the
  same nodes as before. Identical.
- A per-row percentile through a string column: one parse per row. Negligible.

### Arithmetic on scalars, and lazy mask and hash metrics

`mask_iou`, `mask_dice`, `hamming_distance` and `hash_similarity` sank their
reductions and finished in Polars (`inter / (union + eps)`), because no op
read a scalar. Now:

- A single-buffer engine op that is pointwise with its shape preserved (read
  off its contract: `step::reads_a_scalar`) takes a scalar and gives one; it
  runs on a one-value buffer. An op that reads neighbours, channels or an
  image shape refuses a scalar where it is built (`threshold`,
  `channel_swap` and `normalize_preset` by their own shape checks).
- A binary op takes two scalars. A scalar meets only a scalar, refused at
  plan time even against a buffer of unknown rank.
- A scalar output's column has its planned dtype (Float64 unless cast), so
  `hamming_distance` keeps its UInt32 column as `reduce_popcount().cast("u32")`.

All four helpers return a `LazyPipelineExpr` with the same values as before.

### `normalize_percentile(mask=)`

`normalize_percentile_masked` took the same key: its fields were already
`normalize_percentile`'s plus `mask`, so `mask_of = "normalize_percentile"`
is the whole change, and its method is gone. No op has a `_masked` method
now.
