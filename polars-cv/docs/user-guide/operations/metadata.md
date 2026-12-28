# Image Metadata & Display

Query image properties directly from binary columns and visualize results in Jupyter notebooks.

## Image Metadata

The `.cv` namespace provides lightweight metadata methods that extract header information from encoded image bytes without decoding the full image.

```python
import polars as pl

result = lf.with_columns(
    w=pl.col("image").cv.width(),
    h=pl.col("image").cv.height(),
    ch=pl.col("image").cv.channels(),
    dt=pl.col("image").cv.image_dtype(),
).collect()
```

| Method | Return Type | Description |
|--------|------------|-------------|
| `.cv.width()` | `Int64` | Image width in pixels |
| `.cv.height()` | `Int64` | Image height in pixels |
| `.cv.channels()` | `Int64` | Number of channels (1, 3, 4, etc.) |
| `.cv.image_dtype()` | `String` | Element dtype name (e.g., `"uint8"`, `"float32"`) |
| `.cv.image_info()` | `Struct` | All four, and the orientation tag, from one header read: `{width, height, channels, dtype, orientation}` |

These methods work on binary columns containing encoded images (every
[format a source decodes](../concepts/sources.md#image-formats)) and on **path** columns. A local file is read only as far as its header
needs (a JPEG's frame header may sit behind large EXIF or comment segments, so
the read grows until it is found). A remote object is read the same way: its
first 64 KiB (an HTTP `Range` / object-store ranged read), and the whole object
only when these do not settle it, as for a WebP with EXIF or XMP metadata, which
it keeps behind the pixels. An empty file has no header: null. Path columns take the same `cloud_options`, `on_error` and `allowed_roots` as
`read_bytes()`, and `allowed_roots` is **required** there: path reads are
default-deny (see [Path sandbox](../concepts/sources.md#path-sandbox-allowed_roots)). Asking for more than one field? `image_info()` reads each
header once:

```python
lf.with_columns(
    info=pl.col("path").cv.image_info(allowed_roots=["/srv/images"])
).unnest("info")
```

### Orientation

`width` and `height` are the **stored** size: what `source()` decodes by
default. A camera often stores a portrait photo as landscape pixels plus an
orientation tag (EXIF `Orientation`, or TIFF's own tag) that says how to turn
them. `image_info()` reports that tag as `orientation`, 1 to 8, null when the
file has none; the other four functions do not read it.

To get the image as a viewer shows it, decode with
[`source(orientation="exif")`](../concepts/sources.md#orientation). Tags 5 to
8 turn the image a quarter, so for those rows the displayed width is the
stored `height` and the displayed height the stored `width`:

```python
info = pl.col("img").cv.image_info()
lf.with_columns(
    turned=info.struct.field("orientation").is_between(5, 8).fill_null(False)
)
```

Annotations drawn in a viewer (boxes, contours, masks) usually refer to the
displayed image. Decode with `orientation="exif"` before applying them, or
they land on the stored pixels turned the wrong way.

Sizes are `Int64`, so arithmetic on them can go below zero and be refused as
the negative value it is: `pl.col("path").cv.width() - 32` on a 31-wide image
is -1, not a wrapped `UInt32`.

When the same rows are also decoded, fetch once with
[`read_bytes()`](../concepts/sources.md#reading-bytes-without-decoding) and
read both the header and the pixels from that column, rather than fetching the
object for each expression.

### Use Case: Filtering by Size

```python
large_images = lf.filter(
    (pl.col("image").cv.width() > 1024) | (pl.col("image").cv.height() > 1024)
).collect()
```

### Use Case: Dynamic Resize

```python
from polars_cv import Pipeline

pipe = Pipeline().source("image_bytes").resize(
    height=pl.col("image").cv.height() // 2,
    width=pl.col("image").cv.width() // 2,
)
```

## Display Utility

`show_images` renders images from a binary column directly in Jupyter notebooks. Outside notebooks, it prints a text summary.

```python
from polars_cv import show_images

show_images(df, "image_column")
show_images(df, "processed", max_rows=5, max_width=300)
```

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `df` | `pl.DataFrame` | required | DataFrame containing the image column |
| `column` | `str` | required | Name of the binary column to display |
| `max_rows` | `int` | `10` | Maximum number of images to show |
| `max_width` | `int` | `200` | Maximum display width per image (pixels) |
| `format` | `str` | `"auto"` | Force a specific format instead of auto-detecting |

Supported formats: PNG, JPEG, WebP, TIFF, BMP, GIF, VIEW protocol blobs, and tensor-sink columns.
