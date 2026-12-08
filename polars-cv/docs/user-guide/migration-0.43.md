# Migrating from 0.42 to 0.43

0.43 makes a sink's format optional, so an output with one form is written
with `sink()`, gives every reduction one method, `reduce`, and narrows
`perceptual_hash(hash_size=)` to the sizes every algorithm hashes exactly. This page lists what to check coming from 0.42; the
[changelog](../changelog.md) has the full list, including the new
`Pipeline.crops`, `source(channels="rgb")` and `decode_from_plan`.

## An output's own type is `sink()`

**`sink("native")` is `sink()`.** No format means the output's own type: a
scalar's number, a vector's list, a contour set's structs, a histogram's
buckets. `"native"` is refused as an unknown format, in a mapping too:

```python
area = pipe.area().sink()  # was .sink("native")
out = merged.sink({"thumb": "png", "mean": None})  # was {"mean": "native"}
```

**A vector takes `sink()` or `sink("array")`, not `sink("list")`.** The list
was its own type under a second name; the column is unchanged.

```python
hash = pl.col("image").cv.pipe(hash_pipe).sink()  # was .sink("list")
```

**A histogram's buckets take `sink()` only.** `"list"` and `"native"` wrote
them before; any format is now refused.

An image still needs a format (`tensor`, `png`, `list`, ...): `sink()` on one
raises and names the formats it takes. Sink keywords (`shape=`, `dtype=`, ...)
with no format raise too.

## One reduction method: `reduce`

**`reduce("min"/"max", axis=)` is f64.** `reduce_min`/`reduce_max` along an
axis kept the input's dtype. Cast back for it; the values are exact. A
whole-image min or max was already a Float64 column. This is the one change
here that does not raise:

```python
rows = gray.reduce("max", axis=1).cast("u8")
```

**The dedicated reductions, the `_masked` methods and `statistics_lazy` are gone.**
`"sample_std"` is the sample standard deviation (`ddof=1`), and a sum and a
percentile now also take `axis`:

| 0.42 | 0.43 |
|---|---|
| `reduce_sum()` | `reduce("sum")` |
| `reduce_mean(axis=2)` | `reduce("mean", axis=2)` |
| `reduce_min(axis=1)`, `reduce_max(axis=1)` | `reduce("min", axis=1)`, `reduce("max", axis=1)`, then `.cast()` |
| `reduce_std()`, `reduce_std(ddof=1)` | `reduce("std")`, `reduce("sample_std")` |
| `reduce_percentile(q=95)` | `reduce("p95")` |
| `reduce_percentile(pl.col("q"))` | `reduce(pl.format("p{}", pl.col("q")))` |
| `reduce_masked(mask, reduction="median", axis=1)` | `reduce("median", axis=1, mask=mask)` |
| `normalize_percentile_masked(mask, low=1.0, high=99.0)` | `normalize_percentile(low=1.0, high=99.0, mask=mask)` |
| `statistics_lazy()` | `statistics(prefix="stat_")` |

**`statistics()`, `region_stats()`, `mask_iou()`, `mask_dice()`,
`hamming_distance()` and `hash_similarity()` return a pipeline expression**,
so sink them, or merge them with other outputs first. An un-sunk one given to
`with_columns` raises `TypeError`. The columns are as before: Float64, and
UInt32 for `hamming_distance`.

```python
stats = img.statistics(["mean", "p90"]).sink()
both = img.merge_pipe(gray.statistics(prefix="stat_")).sink()
regions = polars_cv.region_stats(pl.col("regions"), maps).sink()
iou = polars_cv.mask_iou(pred, target).sink()
bits = polars_cv.hamming_distance("hash", "hash_b").sink()
```

## `perceptual_hash(hash_size=)`

**`hash_size` is the square of a power of two from 16:** 16, 64, 256, 1024,
... A size between those (8, 32, 128, 512) was hashed on a smaller grid or
failed, and is now refused where the pipeline is built. Use 64 for 32, and
256 for 128 or 512; hashes of the sizes that were already exact are
unchanged.

## Results that change

**Null members of a contour or box set keep their place.**
`correspond` and `pairwise_iou` indices name members as stored, where they
shifted past a null member; per-member results are null at a null member;
`crops` and member-wise pipeline steps refuse a set with a null member.
Sets without nulls are unchanged.

**A `merge_pipe` expression writes every branch.** `sink()`, or one format
such as `sink("png")`, now writes a struct with a field per branch alias, as
the dict form does; it wrote the first branch alone. Sink that branch for its
output alone, and alias every branch (or use a dict) or it is refused:

```python
first = hash_.sink()  # was hash_.merge_pipe(brightness).sink()
both = hash_.merge_pipe(brightness).sink()  # {brightness, hash}
```

**A `"bilinear"` resize that shrinks neither side** of a u8 grayscale or
RGB image runs a faster kernel, and a pixel may differ from 0.42 by 1 level.

**Contour `offset()`, `stroke()` and the set operations** (`union()`,
`intersection()`, `difference()`, `symmetric_difference()`), in pipelines
and on `.contour`, may place vertices slightly differently.

**A TIFF with an unspecified extra sample** (RGB plus an unlabelled band, say)
decodes to its colour channels alone: 3 channels where 0.42 read 4.

**An unknown output is refused where `.sink()` is written** when no input
column can supply it (a PNG's dtype read with a list column, for instance);
it used to pass there and fail when the query was planned.
