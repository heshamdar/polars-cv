# Multi-Output Pipelines

Extract multiple intermediate results from a single optimized execution.

## Overview

polars-cv's multi-output feature enables:

- Extracting multiple pipeline stages
- Automatic CSE (Common Subexpression Elimination)
- Single execution pass for all outputs
- Struct column with named fields

## Basic Multi-Output

Use `.alias()` to name checkpoints and dict `.sink()` for multi-output:

```python
import polars as pl
from polars_cv import Pipeline

# Build pipeline with named checkpoints
base = (
    pl.col("image")
    .cv.pipe(Pipeline().source("image_bytes").resize(height=128, width=128))
    .alias("resized")
)

gray = base.pipe(Pipeline().grayscale()).alias("gray")
thresh = gray.pipe(Pipeline().threshold(128)).alias("thresh")

# Merge branches for multi-output
merged = thresh.merge_pipe(gray)

# Sink multiple outputs
result = lf.with_columns(
    outputs=merged.sink({
        "resized": "png",
        "gray": "png",
        "thresh": "png",
    })
).collect()

# outputs is a Struct column with fields: resized, gray, thresh
```

Without a dict, a merged expression writes every branch it merges, one field
per alias, so each branch needs one. `sink()` writes each as its own type and
`sink("png")` writes each as PNG:

```python
# A Struct column with fields: thresh, gray (both PNG)
outputs = merged.sink("png")
```

## Extracting Outputs

Access individual outputs from the Struct column:

```python
# Extract individual fields
resized = result.select(pl.col("outputs").struct.field("resized"))
gray = result.select(pl.col("outputs").struct.field("gray"))

# Or extract all at once
extracted = result.select(
    pl.col("outputs").struct.field("resized").alias("resized_img"),
    pl.col("outputs").struct.field("gray").alias("gray_img"),
    pl.col("outputs").struct.field("thresh").alias("thresh_img"),
)
```

## Debugging Intermediate Maps

To look at an intermediate map on a few rows, alias it and sink it beside the
result in an image format; `show_images` takes an expression, such as a field of
the struct:

```python
from polars_cv import show_images

strip = img.pipe(Pipeline().crop_clip(left=8, width=24)).alias("strip")
final = strip.pipe(Pipeline().blur(2.0)).alias("out")

debug = (
    lf.head(4)
    .with_columns(maps=final.sink({"out": "png", "strip": "png"}))
    .collect()
)
show_images(debug, pl.col("maps").struct.field("strip"))
```

## Common Subexpression Elimination (CSE)

Within one `.sink()`, each distinct value is computed once: the same op on the
same inputs is one step, however the pipelines were written. Branches built
from separate `Pipeline`s share their decode and whatever leading ops they
have in common, branches below a shared node share theirs, and duplicates
built twice merge all the way down, operands included. Then each linear run
of ops that nothing else reads becomes one node, so a chain written as several
`.pipe()` calls runs as one.

```mermaid
flowchart LR
    subgraph Before["As written"]
        S1[decode] --> A1[resize] --> B1[grayscale] --> C1[blur]
        S2[decode] --> A2[resize] --> B2[grayscale] --> D1[threshold]
        S3[decode] --> F1[flip_h]
    end

    subgraph After["After CSE"]
        S[decode] --> A[resize · grayscale]
        A --> C[blur]
        A --> D[threshold]
        S --> F[flip_h]
    end
```

```python
base = Pipeline().source("image_bytes").resize(height=100, width=100)
img = pl.col("image").cv

# Three pipelines, each written as if it stood alone.
blur = img.pipe(base.grayscale().blur(2.0)).alias("blur")
thresh = img.pipe(base.grayscale().threshold(128)).alias("thresh")
flipped = img.pipe(Pipeline().source("image_bytes").flip_h()).alias("flipped")

# One decode, one resize and one grayscale per row feed all three.
result = lf.with_columns(
    outputs=blur.merge_pipe(thresh, flipped).sink(
        {"blur": "png", "thresh": "png", "flipped": "png"}
    )
).collect()
```

`expr.explain(format)` prints the graph that runs: each node in execution
order, each op with the dtype and shape the planner gives its result, the
fused segments (`|`) and the outputs with their Polars dtypes.
`explain(format, optimized=False)` prints it as written, and
`expr.show_graph(format)` draws it (with `polars-cv[viz]`). Every output is
the same array either way, value for value. Two things are outside that: the
`tensor` sink's uncompacted `data` is the buffer a row is a view into, which
can be a smaller buffer when a crop runs before a filter (`compact=True`
gives the array alone), and a source with `decode_from_plan="approximate"`
is approximate by its own contract.

### Across expressions

Polars (2.0 and later) also eliminates common subexpressions between whole
plugin calls in one lazy query (an eager one runs them all). The same pipeline
written twice — two columns built from one helper, say — runs once:

```python
def thumb() -> pl.Expr:
    return pl.col("image").cv.pipe(
        Pipeline().source("image_bytes").resize(height=64, width=64)
    ).sink("png")

lf.with_columns(a=thumb(), missing=thumb().is_null())  # one decode per row
```

Polars merges calls whose pipeline *and* sink are equal, and nothing less:
each remaining `.sink()` is one plugin call, and a call shares nothing with
another. Two columns built from the same pipeline with different sinks, or
from pipelines that only start alike, each decode the image and repeat the
common steps:

```python
img = pl.col("image").cv.pipe(Pipeline().source("image_bytes"))
gray = img.grayscale()

# Two calls: the image is decoded and converted to gray twice per row.
lf.with_columns(
    thumb=gray.resize(height=64, width=64).sink("png"),
    level=gray.reduce("mean").sink(),
)
```

To share work between outputs, make them one call: alias each branch, merge
them and sink once. Everything the branches have in common then runs once per
row, and each output is a field of the result:

```python
thumb = gray.resize(height=64, width=64).alias("thumb")
level = gray.reduce("mean").alias("level")

# One call: one decode and one grayscale per row feed both.
out = lf.with_columns(
    out=thumb.merge_pipe(level).sink({"thumb": "png", "level": None})
).unnest("out").collect()
```

This is the only way work is shared across outputs. There is no cache
between calls, so what decides the cost is how many `.sink()`s a query has,
not how many times a helper is called inside one of them.

Sharing compares what each step is given, the source's settings included.
Branches meant to share a decode should start from one `source(...)`: two
sources of one column that differ in `dtype` or `channels` are two decodes,
since each asks for different pixels.

## Merge Patterns

### Merging Multiple Branches

```python
# Create several branches
branch1 = base.pipe(ops1).alias("out1")
branch2 = base.pipe(ops2).alias("out2")
branch3 = base.pipe(ops3).alias("out3")

# Merge all into one graph
merged = branch1.merge_pipe(branch2).merge_pipe(branch3)
```

### Including Earlier Stages

```python
base = expr.cv.pipe(pipe).alias("base")
processed = base.pipe(more_ops).alias("processed")

# Include base in output
merged = processed.merge_pipe(base)
result = lf.with_columns(
    outputs=merged.sink({"base": "png", "processed": "png"})
).collect()
```

## Mixed Output Formats

Different outputs can have different formats:

```python
result = lf.with_columns(
    outputs=merged.sink({
        "display": "png",           # For display
        "analysis": "tensor",        # For NumPy analysis
        "raw_data": "list",         # As Polars List
    })
).collect()
```

### Per-output sink parameters

Keyword arguments to `sink()` apply to every output, and a parameter that does
not apply to an output's format is refused. To give one output its own
parameters, write its sink as a `Sink`, which has one constructor per format
taking that format's parameters:

```python
from polars_cv import Sink

result = lf.with_columns(
    outputs=merged.sink({
        "x": Sink.array(shape=[224, 224, 3]),  # array needs its shape
        "thumb": Sink.jpeg(quality=85),        # jpeg takes a quality
    })
).collect()
```

A `Sink` is accepted wherever a format name is, so `sink(Sink.jpeg(quality=85))`
is `sink("jpeg", quality=85)`. Naming a parameter both on an output's own
`Sink` and as a shared keyword is refused rather than resolved by precedence.

## Multi-Source Multi-Output

Combine multiple input columns with multiple outputs:

```python
# Two different input columns
img = pl.col("image").cv.pipe(Pipeline().source("image_bytes").resize(height=128, width=128))
mask = pl.col("mask_contour").cv.pipe(Pipeline().source("contour").rasterize(shape=img))

# Apply mask
masked = img.apply_mask(mask).alias("masked")

# Merge for multi-output
merged = masked.merge_pipe(img.alias("original")).merge_pipe(mask.alias("mask"))

result = lf.with_columns(
    outputs=merged.sink({
        "original": "png",
        "mask": "png",
        "masked": "png",
    })
).collect()
```

## Performance Benefits

| Approach | Execution Passes | Memory |
|----------|-----------------|--------|
| A `.sink()` per output | N (one per output) | N buffers |
| Multi-output with `.sink({...})` | 1 | Shared buffers |

## Best Practices

1. **Use `.alias()`**: Name every checkpoint you want to output
2. **Merge All Branches**: Call `.merge_pipe()` to include all in graph
3. **CSE is Automatic**: No need to manually deduplicate
4. **Match Output Names**: Sink dict keys must match alias names
5. **Extract Early**: Pull out needed fields to avoid carrying the whole Struct

## Next Steps

- [Binary Operations](binary-ops.md) - Combine pipeline outputs
