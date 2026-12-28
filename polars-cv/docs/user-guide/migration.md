# Migration Guides

polars-cv is 0.x, so a minor release may change the API or a result. Each
release with something to check has a page listing exactly that; the
[changelog](../changelog.md) has everything else. Upgrading across several
releases, read each page from your version up.

| Upgrading from | To | What to check |
|---|---|---|
| 0.42 | [0.43](migration-0.43.md) | `sink()` for an output's own type (`"native"` is gone); one `reduce()` for every reduction; `perceptual_hash` sizes; null set members keep their place |
| 0.41 | [0.42](migration-0.42.md) | One `sink("tensor")` and `expr.graph()`; path reads need `allowed_roots`; metrics move to polars-eval |
| 0.40 | [0.41](migration-0.41.md) | `normalize_preset` replaces `method="preset"`; `LabelReduction` is `Statistic`; `Int64` image sizes |
| 0.39 | [0.40](migration-0.40.md) | Every hash algorithm packs bits MSB-first; `hash_similarity` loses `hash_bits=`; graph wire version 2 |
| 0.38 | [0.39](migration-0.39.md) | Binary ops no longer broadcast; `channel_select` keeps the channel axis; `apply_mask`'s mask scale |
| 0.37 | [0.38](migration-0.38.md) | Two corrected results; a switch for the plugin's thread pool |
| 0.36 | [0.37](migration-0.37.md) | Two metrics results |
| 0.35 | [0.36](migration-0.36.md) | One new parameter, one edge-case result |
| 0.34 | [0.35](migration-0.35.md) | Fixes and performance; two results you may have pinned |
| 0.33 | [0.34](migration-0.34.md) | Polars 2.0 |
| 0.32 | [0.33](migration-0.33.md) | Weighted bootstrap intervals |
| 0.31 | [0.32](migration-0.32.md) | The detection-metrics layer; a higher Polars floor |
| 0.30 | [0.31](migration-0.31.md) | A removed spelling; inputs now read as written |
| 0.29 | [0.30](migration-0.30.md) | Every op computes in the dtype it declares |
| 0.28 | [0.29](migration-0.29.md) | Generated builder methods: keyword-only parameters |

## Unreleased

What to check when the next release comes, coming from 0.44. No method or
parameter is gone, and a query plan stored by 0.44 still runs. JPEG pixels
change, so most pipelines that start from JPEG files give slightly different
results.

### JPEG pixels

**A JPEG decodes to libjpeg-turbo's pixels**, the ones OpenCV and Pillow give.
Of 200 COCO photos every one changed, by at most 3 levels in about 1% of its
values. A damaged file can change more. Re-record snapshots of anything
computed from a JPEG, and let a test that compares with stored values allow
for it.

**With `decode_max_size` the change is visible.** Reduced decodes were wrong at
coloured edges: the same photos at `decode_max_size=256` change by up to 85
levels, and two thirds of their values change. Recompute thumbnails, statistics
and features that were made with it, rather than mixing old and new ones.

**`decode_max_size` applies to CMYK and to truncated JPEGs too.** They decoded
at full size, so their images are now smaller. A step with fixed offsets after
it, such as a `crop`, reads another part of them.

**Stored perceptual hashes stay usable, but not for exact matches.** Of the 200
photos, at most 4 had another 64-bit hash with any one algorithm, and 14 with
`decode_max_size=256`, each by 2 bits at most. Compare them by distance, or hash
the old files again:

```python
near = polars_cv.hamming_distance("hash", "stored_hash").sink() <= 4
```

### Other results that change

**A fractional fill value is rounded on an integer image** by `pad`,
`pad_to_size`, `letterbox` and `crop_pad`, as `rotate` does: 7.5 is stored as
8, where it was 7. Pass `value=7` to keep the old border.

**A reduction cast to an integer dtype keeps it.** In
`reduce("max").cast("u8")` followed by another step, the next step could compute
in `f64`, depending on what else the query asked for. Two of them combined in
`f64` too, and a sum that does not fit was null. They now saturate, as images
do: 200 + 100 in `u8` is 255. Leave the cast out, or put it last, for the plain
number:

```python
total = a.reduce("max").add(b.reduce("max")).sink()  # 300.0
```

**A `resize` to the size an image already has changes nothing.** With
`filter="area"` it cleared the colours of fully transparent pixels, as did every
filter but `"nearest"` on `f64` images.

**`source(orientation="exif")` turns WebP files written by sharp or libvips**, and
animated ones by Pillow, where they have an orientation tag. It was taken for
missing, by `image_info()` too.

**`convolve2d(border="reflect")` with a kernel over twice as wide as the image**
reads other pixels at the edge, and **an RGB TIFF with an unlabelled fourth
band**, tiled or with a predictor, has the right ones. **A sparse TIFF** is refused;
an uncompressed one had bytes of its header for pixels. The changelog's "Fixed"
section has the rarer cases.

### Encoded files

**`sink("tiff")` compresses with Deflate, not LZW.** The pixels are the same.
Photos come out about 30% smaller, masks and label maps anything from a quarter
of the size to twice as large. OpenCV and Pillow read them; check any other
reader you use.

**Do not compare encoded files by checksum across the upgrade.** TIFF files
always differ, WebP ones often do for the same pixels, and any file made from a
JPEG source follows its new pixels. `sink("png")` and `sink("jpeg")` write the
same bytes for the same pixels.

### Refused where it is written

**`histogram()` without `output=` takes no further step.** `reduce` read its
buckets as a table of numbers and mixed edges, counts and shares. Ask for the
numbers you want:

```python
pixels = gray.histogram(bins=8, output="counts").reduce("sum").sink()
```

`current_domain()` of such a pipeline is now `"buckets"`, not `"vector"`.

**`flip` refuses an axis named twice**, such as `flip([0, 0])`, which read
memory outside the image. Name each axis once.

**A column of the wrong type is refused when the query is planned**, by
`collect_schema()` or as `collect()` starts: numbers where a source expects
image bytes, say, or text where a parameter expects a number. It used to fail
at the first row, and under `on_error="null"` it gave a column of nulls. Name
the right column, or cast it. A column that is all null still gives nulls.

### Rows that failed and now succeed

If you count on a null or an error from these, test for the condition itself:

- `erode`, `dilate`, `morphology_open`, `morphology_close` and
  `morphology_gradient` take any number of channels, and filter each on its
  own, alpha included. They refused all but one.
- Paths with `s3a://`, `gcs://`, `azure://` or `adl://` are read from cloud
  storage. They failed as missing local files, without a request being made.
