# Quickstart

This guide will get you started with polars-cv in 5 minutes.

## Your First Pipeline

A polars-cv pipeline has three parts:

1. **Source**: How to interpret input data
2. **Operations**: Transformations to apply
3. **Sink**: Output format

```python
import polars as pl
from polars_cv import Pipeline

# 1. Define a pipeline
pipe = (
    Pipeline()
    .source("image_bytes")  # Decode image bytes (PNG/JPEG/TIFF)
    .resize(height=224, width=224)
)

# 2. Apply to a column and specify sink
lf = pl.LazyFrame({"image": [png_bytes]})
result = lf.with_columns(
    resized=pl.col("image").cv.pipe(pipe).sink("tensor")
).collect()
```

The `source()` call is required; its argument is not. `source()` defaults to
`"auto"`, which infers the decode path from the column's dtype (see
[Sources](../user-guide/concepts/sources.md#the-auto-source-default)). The
examples below spell it out to show which kind of input they expect.

## Common Operations

### Image Processing

```python
# Grayscale conversion
Pipeline().source("image_bytes").grayscale()

# Blur with sigma=3
Pipeline().source("image_bytes").blur(sigma=3.0)

# Threshold to binary
Pipeline().source("image_bytes").grayscale().threshold(128)

# Crop region
Pipeline().source("image_bytes").crop(top=10, left=10, height=100, width=100)

# Flip horizontally
Pipeline().source("image_bytes").flip_h()
```

### Normalization

```python
# MinMax normalization [0, 1]
Pipeline().source("image_bytes").normalize(method="minmax")

# ZScore normalization (mean=0, std=1)
Pipeline().source("image_bytes").normalize(method="zscore")

# Given per-channel statistics, (x - mean[c]) / std[c] (ImageNet)
from polars_cv import IMAGENET_MEAN, IMAGENET_STD
Pipeline().source("image_bytes").cast("f32").scale(1 / 255).normalize_preset(
    mean=IMAGENET_MEAN, std=IMAGENET_STD
)
```

## Dynamic Parameters

A parameter can be a Polars expression, resolved per row at execution time,
whenever it does not change the output rank or dtype at planning time (a size
may be per-row, and is then unknown until the row runs) —
which covers the numeric parameters, the individual elements of list-valued ones,
and the non-structural enums and flags:

```python
# Resize each image to different dimensions
lf = pl.LazyFrame({
    "image": [img1, img2, img3],
    "target_h": [64, 128, 256],
    "target_w": [64, 128, 256],
})

pipe = (
    Pipeline()
    .source("image_bytes")
    .resize(height=pl.col("target_h"), width=pl.col("target_w"))
)

result = lf.with_columns(
    resized=pl.col("image").cv.pipe(pipe).sink("tensor")
).collect()
```

Structural parameters — the ones that fix the output rank or dtype, such
as `cast(dtype=)` or a reduction `axis` — stay literal-only and raise
`TypeError` at build time if given an expression. See
[Parameters & Errors](../user-guide/concepts/parameters.md) for the full rule.

A null in a parameter column fails the query by default;
`.on_null_param("null")` nulls just the rows that depend on it instead — see
[Null parameter values](../user-guide/concepts/parameters.md#null-parameter-values).

## Output Formats (Sinks)

| Format | Description | Use Case |
|--------|-------------|----------|
| `tensor` | One zero-copy tensor per row, typed `polars_cv.ndarray` (see [Extension Types](../user-guide/concepts/extension-types.md)) | NumPy, PyTorch, OpenCV, data loaders |
| `png` | Re-encode as PNG bytes | Storage, display |
| `jpeg` | Re-encode as JPEG bytes | Web usage |
| `webp` | Re-encode as WebP bytes | Web usage (smaller files) |
| `tiff` | Re-encode as TIFF bytes | Scientific imaging |
| `blob` | Self-describing VIEW binary | Round-tripping buffers between pipelines |
| `list` | Polars nested List | Internal Polars analysis |
| `array` | Fixed-size Polars Array | Fixed-shape tensors |
| *(no format)*: `sink()` | The output's own type | Scalars (Area, Mean), vectors, contours |

The `tensor` sink accepts `dtype="f16"` to downcast the output tensor
to half precision at the encode boundary — halving the output bytes and
host→device transfer. (The engine has no native f16 dtype; only the sink container
is f16.)

```python
# Half-precision output tensor
result = lf.with_columns(
    processed=pl.col("image").cv.pipe(pipe).sink("tensor", dtype="f16")
).collect()
```

!!! tip
    These queries are lazy, so Polars' streaming engine runs them a batch of
    rows at a time, on every core. For data larger than memory, start from a
    `scan_*` and read the result with `collect_batches()`, not `collect()` — see
    [Streaming & Scaling](../user-guide/concepts/streaming.md).

## Reading from Files

```python
# Read from local paths or URLs. A path column is data, so reading it is
# default-deny: allowed_roots names where it may read (["*"] opts in to anywhere).
lf = pl.LazyFrame({"path": ["/path/to/image.png", "https://example.com/img.jpg"]})
pipe = (
    Pipeline()
    .source("file_path", allowed_roots=["/path/to/", "https://example.com/"])
    .resize(height=224, width=224)
)

result = lf.with_columns(
    processed=pl.col("path").cv.pipe(pipe).sink("tensor")
).collect()
```

## Auto DType and Planning-Time Requirements

`image_bytes` and `file_path` decode dtype at runtime, so pipelines from these sources begin with dtype `auto` unless explicitly constrained.

- Common decodes: PNG/JPEG -> `u8`, 16-bit PNG -> `u16`
- TIFF may produce `u8`, `u16`, `f32`, or `f64`

For `sink("tensor")`, `sink("png")`, `sink("jpeg")`, etc., this is usually fine.
For `sink("list")` or `sink("array")`, dtype must be known during planning.

```python
# Option 1: pin dtype at source
pipe = Pipeline().source("image_bytes", dtype="f32").resize(height=224, width=224)

# Option 2: resolve dtype in the pipeline
pipe = (
    Pipeline()
    .source("file_path", allowed_roots=["/srv/images"])
    .resize(height=224, width=224)
    .cast("f32")
)

result = lf.with_columns(values=pl.col("path").cv.pipe(pipe).sink("list")).collect()
```

## Troubleshooting

**`cannot create expression literal for value of type LazyPipelineExpr`.**
The pipeline was never finished. `.cv.pipe(...)` returns a pipeline still
being built, not a Polars expression, and Polars does not know what to do
with one. End it with `.sink(...)`:

```python
lf.with_columns(out=pl.col("image").cv.pipe(pipe))                 # TypeError
lf.with_columns(out=pl.col("image").cv.pipe(pipe).sink("tensor"))   # an expression
```

**`this pipeline has no source ...`.** A pipeline applied to a column has to
say how to decode it, so it starts with `.source()`:

```python
pl.col("image").cv.pipe(Pipeline().resize(height=224, width=224))           # ValueError
pl.col("image").cv.pipe(Pipeline().source().resize(height=224, width=224))  # decodes
```

A pipeline with no source is what continues another one:
`pl.col("image").cv.pipe(base).pipe(Pipeline().grayscale())`.

**`Parameter column 'h' has a null value`.** A per-row parameter read a null.
Give the row a value (`pl.col("h").fill_null(224)`), or have the row's result
be null instead of failing the query: `pipe.on_null_param("null")`. See
[Parameters & Errors](../user-guide/concepts/parameters.md).

**`Failed to decode image ...`.** The row is not an image in one of the
[formats a source decodes](../user-guide/concepts/sources.md#image-formats),
or the file is cut short. The message names the column and the row within its
batch. `source(on_error="null")` nulls such rows instead of failing.

## Next Steps

- [Pipelines](../user-guide/concepts/pipelines.md) and [Sources](../user-guide/concepts/sources.md): the model in full
- [Multi-Output](../user-guide/composition/multi-output.md): several results from one decode
- [Image Operations](../user-guide/operations/image-ops.md) and [Geometry](../user-guide/operations/geometry.md): what is available
