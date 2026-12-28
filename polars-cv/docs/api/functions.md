# Functions

Utility functions for working with polars-cv outputs.

## NumPy Conversion

### numpy_from_struct

Convert a row of `sink("tensor")` output to a NumPy array.

The tensor sink returns a `polars_cv.ndarray` column (`NdArrayType`) whose
storage is a Polars Struct (`NUMPY_OUTPUT_SCHEMA`):
- `data`: Binary - raw bytes of the array
- `dtype`: String - NumPy dtype name (e.g., "float32")
- `shape`: List[UInt64] - shape of the array
- `strides`: List[Int64] - byte strides, so non-contiguous outputs keep their layout
- `offset`: UInt64 - byte offset into `data`

`numpy_from_struct` reads a row of it, and the same struct without the tag.

```python
from polars_cv import numpy_from_struct

# From a Series element (dict)
arr = numpy_from_struct(result["tensor"][0])
print(f"Shape: {arr.shape}, dtype: {arr.dtype}")

# Or pass a Series directly (takes first element)
arr = numpy_from_struct(result["tensor"])
```

### numpy_from_column

Read every row of a numpy/ndarray sink column as a NumPy array, without
copying. Each array is a read-only view of the column's own Arrow memory, with
the row's shape, dtype and byte strides, and keeps that memory alive after the
column is gone; null rows are `None`. Pass `copy=True` for owned, writable,
C-contiguous arrays.

```python
from polars_cv import numpy_from_column

arrays = numpy_from_column(result["tensor"])
batch = [a for a in arrays if a is not None]
```

Prefer it to `numpy_from_struct` over `.to_list()` rows, which copies every
row into Python `bytes` first.

### numpy_batch

Read a numpy/ndarray sink column whose rows all have one shape as one array,
`(rows, *shape)`: what `np.stack(numpy_from_column(column))` gives, copied by all
of polars-cv's threads and not by one. A null row, or rows of different shapes, are
an error.

```python
from polars_cv import numpy_batch

batch = numpy_batch(result["tensor"])
```

## Extension Types

::: polars_cv.extension_types
    options:
      members:
        - NdArrayType
        - PointType
        - ContourType
        - BBoxType
        - EXTENSION_TYPES
        - register_extension_types

## Mask Metrics

### mask_iou

Compute IoU between two mask pipelines.

```python
from polars_cv import mask_iou, Pipeline
import polars as pl

pred_pipe = Pipeline().source("image_bytes").grayscale().threshold(128)
gt_pipe = Pipeline().source("contour").rasterize(width=256, height=256)

result = lf.with_columns(
    iou=mask_iou(
        pl.col("prediction").cv.pipe(pred_pipe),
        pl.col("ground_truth").cv.pipe(gt_pipe),
    ).sink()
).collect()
```

### mask_dice

Compute Dice coefficient between two mask pipelines.

```python
from polars_cv import mask_dice

result = lf.with_columns(
    dice=mask_dice(
        pl.col("prediction").cv.pipe(pred_pipe),
        pl.col("ground_truth").cv.pipe(gt_pipe),
    ).sink()
).collect()
```

## Hash Comparison

### hamming_distance

Count the bits two perceptual hashes differ in (`UInt32`). Each side is a hash
pipeline or a stored hash column (`sink()`/`sink("array")`), as an
expression or a column name.

```python
from polars_cv import hamming_distance, Pipeline
import polars as pl

hash_pipe = Pipeline().source("image_bytes").perceptual_hash()

result = lf.with_columns(
    distance=hamming_distance(
        pl.col("image_a").cv.pipe(hash_pipe),
        pl.col("image_b").cv.pipe(hash_pipe),
    ).sink()
).collect()
```

### hash_similarity

Compute the percentage of bits two perceptual hashes share, out of the
hashes' own length (a 256-bit hash is scored out of 256). Takes the same
hashes as `hamming_distance`.

```python
from polars_cv import hash_similarity

result = lf.with_columns(
    similarity=hash_similarity(
        pl.col("image_a").cv.pipe(hash_pipe),
        pl.col("image_b").cv.pipe(hash_pipe),
    ).sink()
).collect()
```

## Parameters From the Buffer

`this` is the buffer an op reads, as its parameters see it
(see [Parameters](../user-guide/concepts/parameters.md)).

::: polars_cv.This
    options:
      show_root_heading: true
      heading_level: 3

::: polars_cv.ThisExpr
    options:
      show_root_heading: true
      heading_level: 3

## Region Statistics

::: polars_cv.region_stats
    options:
      show_root_heading: true
      heading_level: 3

## Cloud Access

::: polars_cv.check_cloud_access
    options:
      show_root_heading: true
      heading_level: 3

::: polars_cv.CloudCredentialError
    options:
      show_root_heading: true
      heading_level: 3

## Display

### show_images

Display images from a binary column in Jupyter notebooks. Falls back to a text summary outside notebook environments.

```python
from polars_cv import show_images

show_images(df, "image_column", max_rows=10, max_width=200)
```

Supports PNG, JPEG, WebP, TIFF, BMP, GIF, VIEW protocol blobs, and tensor-sink columns. Format is auto-detected.

## Types

### ColorSpace

Color space identifiers for `convert_color`.

```python
from polars_cv import ColorSpace

ColorSpace.RGB
ColorSpace.BGR
ColorSpace.HSV
ColorSpace.LAB
ColorSpace.YCBCR
ColorSpace.GRAY
```

### CloudOptions

Configuration for cloud storage access. Named fields cover the common
credentials; `storage_options` forwards arbitrary options to the underlying
`object_store` backend using its native config keys (winning over named fields
on collision); `gcs_bearer_token` supplies a pre-obtained GCS OAuth access
token for credential types object_store cannot load natively (e.g. federated
`external_account_authorized_user` ADC).

```python
from polars_cv import CloudOptions

options = CloudOptions(
    aws_region="us-east-1",
    aws_access_key_id="...",
    aws_secret_access_key="...",
)

# GCS via an Application Default Credentials file:
options = CloudOptions(
    storage_options={"google_application_credentials": "/path/adc.json"}
)

# GCS via a pre-minted OAuth access token (federated / brokered credentials):
options = CloudOptions(gcs_bearer_token=token)

pipe = Pipeline().source(
    "file_path", cloud_options=options, allowed_roots=["s3://my-bucket/images/"]
)
```

### dtype_name_for

Name a Polars dtype the way `source(dtype=)` and `cast()` take it
(`pl.Float32` → `"f32"`), for building a pipeline over a column whose dtype is
only known at run time.

```python
from polars_cv import Pipeline, dtype_name_for

pipe = Pipeline().source("list", dtype=dtype_name_for(df.schema["values"].inner))
```

### IntOrExpr / FloatOrExpr / BoolOrExpr

The annotations of a parameter that takes a literal or a per-row Polars
expression (`int | pl.Expr`, `float | pl.Expr`, `bool | pl.Expr`), exported for
code that wraps such a parameter in a signature of its own:

```python
from polars_cv import FloatOrExpr, Pipeline

def binarise(threshold: FloatOrExpr = 0.5) -> Pipeline:
    return Pipeline().source("auto").threshold(value=threshold)
```

### IMAGENET_MEAN / IMAGENET_STD

The ImageNet per-channel RGB mean `[0.485, 0.456, 0.406]` and standard
deviation `[0.229, 0.224, 0.225]`, on a `[0, 1]` scale.

### HashAlgorithm

Perceptual hash algorithm selection.

```python
from polars_cv import HashAlgorithm

Pipeline().perceptual_hash(algorithm=HashAlgorithm.PERCEPTUAL)
Pipeline().perceptual_hash(algorithm=HashAlgorithm.AVERAGE)
Pipeline().perceptual_hash(algorithm=HashAlgorithm.DIFFERENCE)
Pipeline().perceptual_hash(algorithm=HashAlgorithm.BLOCKHASH)
```

## Threading

How the plugin's thread pool and Polars' share the cores is described in
[Streaming & Scaling](../user-guide/concepts/streaming.md#two-pools-one-budget).

::: polars_cv.set_row_parallelism
    options:
      show_root_heading: true
      heading_level: 3

::: polars_cv.row_parallelism
    options:
      show_root_heading: true
      heading_level: 3

## Streaming

How many rows to a morsel, and why it matters for images, is described in
[Streaming & Scaling](../user-guide/concepts/streaming.md#how-big-a-call-is).

::: polars_cv.StreamingEngine
    options:
      show_root_heading: true
      heading_level: 3
      members: false

## Optimization

::: polars_cv.OptFlags
    options:
      show_root_heading: true
      heading_level: 3

## Build Information

::: polars_cv.build_info
    options:
      show_root_heading: true
      heading_level: 3
