# Reductions

A reduction summarises pixel values. There is one method for each shape of
result:

| Result | Method |
|---|---|
| one value, or one per line along an axis | `reduce(reduction, axis=None, mask=None)` |
| several of those at once, as a struct | `statistics(include, mask=None, prefix="")` |
| one value per block | `block_reduce(height=, width=, reduction=)` |
| one value per contour region | `label_reduce(contours, reduction=)`, `region_stats(...)` |

Each takes the same reduction names: `"sum"`, `"mean"`, `"min"`, `"max"`,
`"std"` (population, NumPy's default), `"sample_std"` (`ddof=1`, Polars'
default), `"median"`, `"count"`, or a percentile `"pNN"` (`"p90"`,
`"p62.5"`, or `"p1e-05"` as an f-string writes a small float; NumPy's linear
interpolation). Every percentile — `"pNN"`, `rank_filter(q)`,
`normalize_percentile`'s edges — is refused outside [0, 100] by the same rule. Over no values each is NaN, except
`"sum"` and `"count"` (0); `"sample_std"` is NaN over one value.

## `reduce`

```python
gray = Pipeline().source("image_bytes").grayscale()

gray.reduce("mean")                    # one value per row
gray.reduce("p90")                     # a percentile
gray.reduce("sample_std")              # ddof=1
gray.reduce(pl.col("which"))           # a reduction chosen per row
gray.reduce(pl.format("p{}", pl.col("q")))  # a percentile chosen per row
```

With `axis`, the axis is reduced away and the rest stay:

```python
Pipeline().source("image_bytes").reduce("mean", axis=2)               # [H, W]: per pixel over channels
Pipeline().source("image_bytes").grayscale().reduce("max", axis=1)    # one per row of pixels
Pipeline().source("image_bytes").grayscale(keepdims=False).reduce("median", axis=0)  # one per column
```

The result is f64, so a min or max of a u8 image is a float. When you need
the input's dtype, cast it back; the value is exact, since a min or max is
one of the input's values:

```python
gray.reduce("max", axis=1).cast("u8")
```

### Under a mask

`reduce(mask=)` reduces only the pixels a mask selects (u8 or float,
`[H, W]` or `[H, W, 1]`, set where > 0): every one, or one value per column
(`axis=0`) or row (`axis=1`). A line with no masked pixel is NaN (0 for
`"sum"` and `"count"`). `apply_mask` zeroes outside a mask, and a reduction
then counts those zeros; `mask=` does not. A mask is another expression, so
`mask=` exists on the expression (`LazyPipelineExpr.reduce`), not on a
`Pipeline`.

```python
heat = pl.col("heat").cv.pipe(Pipeline().source("array"))
breast = pl.col("breast").cv.pipe(Pipeline().source("array"))

heat.reduce("median", axis=1, mask=breast).sink("tensor")    # per row
heat.reduce("p75", axis=0, mask=breast).sink("tensor")
```

`masked_select` is the selection itself, NumPy's `image[mask > 0].ravel()`:
a 1-D buffer of the image's dtype, as long as the row's selection. Any
buffer op reads it, so a histogram of the masked values is a pipe away;
`reduce(r, mask=mask)` with no axis is `masked_select(mask)` then
`reduce(r)`.

```python
heat.masked_select(breast).pipe(Pipeline().histogram(bins=32)).sink()
```

### Arithmetic on reductions

A reduction's value stays in the pipeline. A value-by-value op (`add_constant`,
`scale`, `cast`, `abs`, `neg`, ...) maps a scalar as it maps each pixel, and a
binary op (`add`, `subtract`, `multiply`, `divide`, `maximum`, `minimum`)
combines two scalars, so a ratio of two reductions is one expression. A scalar
combines only with a scalar; reduce the other side first. A scalar's column
has its planned dtype: `.cast("u32")` gives a UInt32 column.

```python
heat = pl.col("heat").cv.pipe(Pipeline().source("array"))
lesion = pl.col("lesion").cv.pipe(Pipeline().source("array"))

inside = heat.reduce("mean", mask=lesion)
everywhere = heat.reduce("mean")
lf.with_columns(contrast=inside.divide(everywhere.add_constant(1e-7)).sink())
```

`mask_iou`, `mask_dice`, `hamming_distance` and `hash_similarity` are built
this way, so each returns a pipeline expression too: sink it, or merge it with
other outputs.

## `statistics`

Several reductions of one buffer at once. The result is a pipeline
expression like any other: `.sink()` writes a struct with a field per
statistic, and `merge_pipe` composes it with other outputs. The buffer is
computed once for all of them, and under `mask=` the masked values are
gathered once.

```python
img = pl.col("image").cv.pipe(Pipeline().source("image_bytes").grayscale())

lf.with_columns(stats=img.statistics().sink())  # {mean, std, min, max}
lf.with_columns(stats=heat.statistics(["mean", "median", "p10", "p90", "count"], mask=breast).sink())

# With other outputs in one struct: prefix the fields so they cannot collide
thumb = img.pipe(Pipeline().resize(height=64, width=64)).alias("thumb")
lf.with_columns(out=thumb.merge_pipe(img.statistics(["mean", "p90"], prefix="stat_")).sink(
    {"thumb": "png", "stat_mean": None, "stat_p90": None}
))
```

## `block_reduce`

Each `height` x `width` block reduced to one value per channel, so
`[H, W, C]` becomes `[ceil(H / height), ceil(W / width), C]`. The last row
and column of blocks are partial when the size does not divide.

```python
Pipeline().source("array").block_reduce(height=20, width=20, reduction="mean")
```

## Per region: `label_reduce` and `region_stats`

`label_reduce` scores each contour of a row against the buffer: one value
per contour, a list per row. The contours are a column (`List[Contour]`),
read alongside the image.

```python
pipe = Pipeline().source("image_bytes").grayscale().normalize()
lf.with_columns(
    scores=pl.col("heatmap").cv.pipe(pipe).label_reduce(
        contours=pl.col("contours"),
        reduction="max",
        region_mode="interior",
    ).sink()
)
```

**Region modes:** `"interior"` (filled area), `"boundary"` (with the
contour edge), `"bbox"` (bounding rectangle).

`region_stats` reduces several maps over the same regions — regionprops for
any per-pixel map. Like `statistics`, it returns a pipeline expression:

```python
stats = polars_cv.region_stats(pl.col("regions"), {
    "heat_max": (heat, "max"),
    "heat_p90": (heat, "p90"),
    "skin_min": (skin_distance, "min"),
})
lf.with_columns(stats=stats.sink()).unnest("stats").explode(["heat_max", "heat_p90", "skin_min"])
```

## Not reductions by name

```python
gray.reduce_argmax(axis=1)   # index of the maximum along an axis (i64)
gray.reduce_argmin(axis=1)   # index of the minimum
Pipeline().source("image_bytes").threshold(128).reduce_popcount()  # set bits
```
