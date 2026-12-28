# Sources

Sources define how the input column should be interpreted before operations are applied.

## The `auto` Source (default)

`source()` defaults to `"auto"`, which picks the decode path from the input
column's Polars dtype:

| Column dtype | Resolves to |
|--------------|-------------|
| `String` | `file_path` |
| `List` | `list` |
| `Array` | `array` |
| `Binary` carrying the VIEW protocol magic | `blob` |
| `Binary` otherwise | `image_bytes` |
| The tensor sink's struct (`sink("tensor")`), tagged or not | `tensor` |

```python
from polars_cv import Pipeline

# Reads image bytes from a Binary column, or paths from a String column
# (a path column also needs allowed_roots: see "Path sandbox" below)
pipe = Pipeline().source(allowed_roots=["/srv/images"]).resize(height=224, width=224)
```

The column dtype is constant across rows, so the resolution happens once per
batch — the default path adds no per-row cost. Options that apply to the
resolved format still apply to `auto`: `cloud_options`, `allowed_roots` and the
windowed remote fetch (over a `String` URL column), `decode_max_size`,
`decode_from_plan`, and `require_contiguous`.

Pass an explicit format when the dtype cannot be routed — a plain numeric
column raises and names the alternatives — or when you want to override the
inference (for example `source("raw", dtype="u8")` over a `Binary` column that
would otherwise be treated as encoded image bytes).

## Image Sources: `image_bytes` and `file_path`

Both `image_bytes` and `file_path` decode images with automatic format and dtype detection:

- PNG/JPEG usually decode to `u8`
- 16-bit PNG decodes to `u16`
- TIFF may decode to `u8`, `u16`, `f32`, or `f64`

Decoded images are treated as 3D buffers (`[H, W, C]`).

### Image formats

The format is detected from the bytes, never from a file name. These are the
formats the build decodes, each named by the feature of the Rust `image` crate
that reads it; anything else is a decode error (a row error under `on_error`).

| Format | `image` feature | Decodes to |
|--------|-----------------|------------|
| PNG | `png` | `u8` or `u16`; grey, grey+alpha, RGB or RGBA |
| JPEG | `jpeg` | `u8`; grey or RGB |
| WebP | `webp` | `u8`; RGB or RGBA |
| TIFF | `tiff` | `u8`, `u16`, `f32` or `f64` |
| BMP | `bmp` | `u8`; RGB or RGBA |
| GIF | `gif` | `u8` RGBA; the first frame |
| PNM (PBM, PGM, PPM, PAM) | `pnm` | `u8` or `u16`; grey or RGB |
| QOI | `qoi` | `u8`; RGB or RGBA |
| ICO | `ico` | `u8` RGBA; the largest icon |
| DDS | `dds` | `u8` RGBA; DXT1, DXT3 and DXT5 only |
| farbfeld | `ff` | `u16` RGBA |
| Radiance HDR | `hdr` | `f32` RGB |
| OpenEXR | `exr` | `f32`; RGB or RGBA |

AVIF, HEIC and JPEG 2000 are not decoded, and neither is Truevision TGA,
which has no signature to detect. The encoders are the four image sinks:
`png`, `jpeg`, `webp` and `tiff`.

```python
from polars_cv import Pipeline

bytes_pipe = Pipeline().source("image_bytes")
path_pipe = Pipeline().source("file_path", allowed_roots=["/srv/images"])
```

### Scaled Decoding: `decode_max_size`

Both image sources accept `decode_max_size=<n>`, asserting the pipeline needs at
most `n` pixels on the decoded long side. JPEG decoding then uses IDCT scaling
(1/8, 1/4, 1/2) to skip work — a large CPU and memory saving for curation passes.
Non-JPEG formats, and a JPEG with no reduction to make (smaller than twice `n`),
decode at full size, exactly as without the option.

```python
pipe = Pipeline().source(
    "file_path", decode_max_size=256, allowed_roots=["/srv/images"]
)
```

Because a scaled decode + resize is not bit-identical to a full decode + the same
resize, this is an opt-in (see [Scaled decode](../operations/image-ops.md#scaled-decode)).

### Crops

Put a crop first, right after the source. On Apple silicon, and on x86-64 processors
with AVX2 (nearly all since 2013), a JPEG is then decoded only as far as the crop
reads: the rows below it are left out, and the pixels
beside and above it are never made. Random resized crops of photos decode in about
three quarters of the time, smaller crops in less, and only the crop is held in
memory. This needs no option: `crop`, `crop_box`, `crop_clip` and `crop_pad` give the
pixels they give after a full decode, whether their windows are literals, expressions
or placed by `this`, and the same rows fail. Several branches that each start with
a crop share one decode of what they read together.

### Decoding From the Plan: `decode_from_plan`

`decode_from_plan="approximate"` lets a decode skip what the node's own first
steps discard, instead of you stating a size:

- before a literal `resize(height=H, width=W)` (first, or right after a leading
  `grayscale`), the JPEG decodes at the smallest IDCT scale whose width is at
  least `W` and height at least `H`; the resize still runs;
- before a leading `grayscale` (with or without that resize after it), a colour
  JPEG decodes only its luma channel (with no `dtype`, or `dtype="u8"`). That
  is usually within a level of the grayscale of the full decode; strongly
  saturated colours, which the full decode clips to RGB, can differ by ten or
  more;
- before a leading [crop](#crops), a PNG decodes only down to the crop's last
  row. Its pixels are exactly those of the full decode, but the rows below are
  never read, so a file damaged or cut short there decodes instead of failing
  (interlaced, palette and transparency-key PNGs decode in full).

```python
pipe = (
    Pipeline()
    .source("image_bytes", decode_from_plan="approximate")
    .resize(height=224, width=224)
)
```

The output's shape and dtype are those of `"off"` (the default), and a JPEG's
pixels are close to, not identical with, them. Other encodings, an image with
nothing to skip, and a `resize` to per-row (expression) sizes decode exactly as
with `"off"`.
Setting it together with `decode_max_size` raises: both decide how much of the
JPEG to decode.

### Orientation

A camera stores the sensor's pixels and tags how to turn them for display
(EXIF `Orientation`; TIFF has its own tag). The image sources take
`orientation=`:

| Value | Decodes | Like |
|---|---|---|
| `"stored"` (default) | The pixels as the file stores them; the tag is ignored | `PIL.Image.open` |
| `"exif"` | The image turned for display by its tag | `PIL.ImageOps.exif_transpose`, `cv2.imdecode` |

```python
pipe = Pipeline().source("image_bytes", orientation="exif")
```

The turn is flips and a transpose, which are views: nothing is copied. A file
with no tag, or an EXIF block that does not parse, decodes the same under
both. With `decode_max_size`, the scale is chosen from the stored size and the
result is then turned. It applies to JPEG, PNG, WebP and TIFF. To see a file's
tag without decoding it, read
[`image_info()`](../operations/metadata.md#orientation).

### Channel layout

Each image decodes with the channels its file stores: gray `[H, W, 1]`, gray
with alpha `[H, W, 2]`, RGB `[H, W, 3]`, RGBA `[H, W, 4]`. A column that mixes
them would need a pipeline per layout. The image sources (and `auto`) take
`channels=` to fix the layout instead:

| Value | Decodes | Like |
|---|---|---|
| `"stored"` (default) | The file's own channels | `PIL.Image.open`, torchvision `ImageReadMode.UNCHANGED` |
| `"rgb"` | `[H, W, 3]`: a gray channel repeated in all three, an alpha channel dropped (not composited) | `PIL.Image.convert("RGB")`, torchvision `ImageReadMode.RGB`, `cv2.IMREAD_COLOR` (in RGB order) |

```python
pipe = Pipeline().source("image_bytes", channels="rgb").resize(height=224, width=224)
```

The dtype is kept (a 16-bit gray PNG decodes to `u16` RGB), and the planner
knows the output has 3 channels, so with a `dtype=` and a resize the whole
shape is known and an `array` sink needs no `shape=`. An `auto` source with
`channels="rgb"` refuses a column that does not hold encoded images or paths.

### Error Handling

`source(..., on_error="null")` turns a row that fails to decode into a null
instead of failing the query. That, the pipeline-wide `.on_error(...)` and
`.on_null_param(...)` for null parameter columns are covered in
[Parameters & Errors](parameters.md#errors).

## Auto DType Behavior

For `image_bytes` and `file_path`, dtype is runtime-dependent, so the pipeline starts with dtype `auto`.
An `auto` source starts there too, since its decode path is not chosen until execution.

You can resolve dtype by:

- providing `dtype` in `source(...)`
- using an operation with deterministic output dtype (for example `normalize`, `threshold`, or `cast`)

```python
# Assert and enforce dtype at source
pipe = Pipeline().source("image_bytes", dtype="f32").resize(height=224, width=224)
```

## Planning-Time Requirement for `list`/`array` Sinks

`sink("list")` and `sink("array")` require known element dtype at planning time.

`list`/`array` sources — and an `auto` source over a `List`/`Array` column —
resolve their leaf dtype and rank from the Polars column when the plan sees the
input, so these sinks type-check without any extra help. An `auto` source over a
`Binary`/`String` (image) column does not: its dtype is only known after decode.

For image sources, resolve dtype before these sinks:

```python
# Option 1: source dtype
pipe = (
    Pipeline()
    .source("file_path", dtype="u8", allowed_roots=["/srv/images"])
    .resize(height=224, width=224)
)

# Option 2: cast in pipeline
pipe = Pipeline().source("image_bytes").resize(height=224, width=224).cast("f32")
```

## `file_path` and Cloud Access

`file_path` supports local paths (bare, or `file:///absolute/path` URIs,
percent-decoded; a `file://` URI naming a host is refused) and remote URIs (for
example `s3://`, `gs://`, `az://`, `http://`).
Use `CloudOptions` when credentials or provider settings are needed:

```python
from polars_cv import CloudOptions, Pipeline

options = CloudOptions(
    aws_region="us-east-1",
    aws_access_key_id="...",
    aws_secret_access_key="...",
)

pipe = Pipeline().source(
    "file_path", cloud_options=options, allowed_roots=["s3://my-bucket/images/"]
)
```

`cloud_options` also applies to the default `auto` source, since it can resolve
to `file_path` from a `String` column. It is ignored (with a warning) for
sources that never read remotely.

### Path sandbox: `allowed_roots`

A path column is data, and data can come from somewhere you do not control, so
path reading is **default-deny**. A `file_path` source (or an `auto` source over
a `String` column), `.cv.read_bytes()` and the header-metadata methods
(`.cv.width()`, `.cv.image_info()`, ...) read nothing until `allowed_roots` says
where they may. That covers remote URLs as well as local paths: credentials are
rarely scoped to one prefix, and `http(s)://` has no credential boundary at all,
so a cloud pipeline names its buckets too (`allowed_roots=["s3://bucket/"]`).
With it missing, the query fails with an error that names the option, whatever
`on_error` is: a missing sandbox is never turned into a column of nulls.

```python
# Specific locations: local directories and/or remote URI prefixes.
Pipeline().source("file_path", allowed_roots=["/srv/images", "s3://bucket/public/"])

# The explicit opt-in: any path the process can read, local or remote.
Pipeline().source("file_path", allowed_roots=["*"])
```

- A **local root** is a directory. Paths are canonicalized first, so `..` and
  symlinks cannot escape, and matching is component-wise (`/srv/images` does not
  admit `/srv/images-private`). A relative root is relative to the working
  directory.
- A **remote root** is a URI prefix (`s3://`, `gs://`, `az://`, `http(s)://`). A
  remote path is admitted only if it starts with one (so `s3://bucket/public`
  does not admit `s3://bucket/public-evil/...`) and contains no `..` segment.
  A denied remote path is never requested. Local roots never admit a remote
  path, and remote roots never admit a local one.
- `["*"]` admits every path, local and remote, and only as the whole list:
  `["*", "/srv"]` is refused, as is `[]`.
- A path that matches no root is refused with an error naming the path and the
  roots, and that refusal is an ordinary read failure: it follows `on_error`
  (`"null"` nulls just that row).
- `allowed_roots` applies to path columns only. `image_bytes`, `blob` and the
  other sources reject it, and the metadata methods reject it on a binary
  column.

Remote requests are **signed by default**. To read from a public bucket without
credentials, opt into anonymous access explicitly with
`CloudOptions(anonymous=True)` (honored for S3, GCS, and Azure).

!!! note "Stores are built by polars, and shared"

    `s3://`, `gs://` and `az://` reads go through polars' own object-store
    layer, so connections, credentials and retries behave exactly as they do for
    `pl.scan_parquet("s3://…")`. Stores are cached per bucket **and credential**
    for the life of the process, which is what lets a connection outlive the
    morsel that opened it; supplying a new credential for the same bucket builds
    a new store rather than reusing the old one.

    Two consequences worth knowing. Ambient AWS configuration is honoured:
    `~/.aws/config` and `~/.aws/credentials` are consulted for a region and keys
    when the options do not supply them, so a machine with an unrelated AWS
    profile may sign a request that used to go unsigned — pass
    `anonymous=True` for a public bucket. And when no region is set, one
    `HEAD` per bucket is issued to discover it (cached thereafter).

### Passing arbitrary backend options

`CloudOptions` exposes named fields for the common credentials, but any option
the underlying `object_store` backend understands can be supplied through
`storage_options`, keyed by that backend's native config names. Keys in
`storage_options` win over the named fields on collision.

```python
CloudOptions(storage_options={"aws_endpoint": "https://minio.local:9000"})
CloudOptions(storage_options={"google_application_credentials": "/path/adc.json"})
```

### GCS authentication matrix

| How | Option |
| --- | --- |
| Service-account JSON file | `gcs_service_account_key="/path/sa.json"` (or `storage_options={"google_service_account": ...}`) |
| Inline service-account JSON | `storage_options={"google_service_account_key": inline_json}` |
| Application Default Credentials file | `storage_options={"google_application_credentials": "/path/adc.json"}` |
| Federated / workload identity | automatic via `gcloud` (see below) |
| Token from a custom command | `token_command=["my-broker", "get-token"]` |
| Pre-obtained OAuth access token | `gcs_bearer_token=token` |
| Public bucket | `anonymous=True` |

Federated ADC (type `external_account` or `external_account_authorized_user`,
e.g. an OIDC identity exchanged through a workload/workforce identity pool)
cannot be parsed by `object_store`. polars-cv handles it by delegating to
`gcloud`: when it detects a federated ADC — from `GOOGLE_APPLICATION_CREDENTIALS`,
an explicit `google_application_credentials` option, or the well-known gcloud
path — it runs `gcloud auth application-default print-access-token` and uses the
resulting token, caching it until just before it expires. This needs the
`gcloud` CLI on `PATH`; set `POLARS_CV_DISABLE_GCS_FEDERATION=1` to disable it.
To source the token another way, set `token_command` to the argument vector of
a program that prints an access token (it takes precedence over the automatic
`gcloud` delegation), or pass `gcs_bearer_token` to supply one yourself.

`token_command` is a non-empty `list[str]`: the program first, then its
arguments. It is run directly, **never through a shell**, on every platform, so
an argument holding `;`, `$(...)` or a backtick reaches the program as that
literal text. This is deliberate: a value built from data (a bucket or profile
name taken from a column) cannot run anything. A string is refused when the
`CloudOptions` is built, and shell syntax has to be asked for by naming the
shell (`["sh", "-c", "my-broker get-token | head -1"]`, or
`["cmd", "/C", "..."]` on Windows). On Windows a batch wrapper is named with its
extension (`"gcloud.cmd"`): the program is looked up as written.

`polars_cv.check_cloud_access(path, cloud_options=...)` resolves the
credential a read of `path` would use and exercises it once (a `HEAD`, or a
one-level listing of a prefix ending in `/`), before any row is read. It
returns `{"backend", "credential_source", "status"}` (`status` is `"ok"` or
`"not_found"`) and raises `polars_cv.CloudCredentialError`, naming the
credential, when the credential cannot be obtained or is refused.

`token_command` is provider-agnostic across the OAuth-bearer backends: the same
option works for **Azure** Blob Storage (e.g.
`["az", "account", "get-access-token", "--resource", "https://storage.azure.com/", "--query", "accessToken", "-o", "tsv"]`).
It does **not** apply to S3, which authenticates with SigV4 rather than a bearer
token — supplying it, or `gcs_bearer_token`, with an `s3://` source raises; use
the `aws_*` fields or `storage_options` for AWS credentials instead.

## Reading Bytes Without Decoding

The `file_path` source is two stages: fetch the bytes a path names, then decode
them as an image. `.cv.read_bytes()` is the first stage on its own — same fetch
mechanism, same credentials, same concurrency, no decode.

```python
import polars as pl

lf.with_columns(raw=pl.col("path").cv.read_bytes(allowed_roots=["/srv/images"]))  # -> Binary
```

Bytes come back **verbatim**, so an encoded file survives the round trip
unchanged:

```python
raw = lf.with_columns(raw=pl.col("path").cv.read_bytes(allowed_roots=["/srv/images"])).collect()
assert raw["raw"][0] == Path(p).read_bytes()
```

That matters because decoding is one-way. Re-encoding a decoded JPEG never
reproduces the original file, and no image sink carries EXIF or ICC metadata —
so even a PNG loses information through a decode/encode round trip.
`read_bytes` is the only lossless path.

The [header-only metadata methods](../operations/metadata.md) take its bytes as
they take paths, so that a file is fetched once for them and for the decode:

```python
out = (
    lf.with_columns(
        raw=pl.col("path").cv.read_bytes(cloud_options=options, allowed_roots=["s3://my-bucket/"])
    )
    .filter(pl.col("raw").cv.width() > 512)                     # header-only, no decode
    .with_columns(thumb=pl.col("raw").cv.pipe(pipe).sink("png"))
    .collect()
)
out.select("path", "raw")                                       # originals, untouched
```

The fetch happens once here and both the predicate and the pipeline read the
same column — where two separate expressions over a path column would each
fetch independently.

| Argument | Meaning |
|----------|---------|
| `cloud_options` | Credentials/settings for remote reads. Same `CloudOptions` (or dict) the `file_path` source takes. |
| `allowed_roots` | Required: where the column may read from (see [Path sandbox](#path-sandbox-allowed_roots)); `["*"]` opts in to any path. |
| `on_error` | `"raise"` (default): an unreadable path fails the query; `"null"` yields null for that row only. |

### Memory and streaming

Fetching is per plugin call — one morsel under the streaming engine, which for
a Parquet scan is a whole row group. Within a call, remote paths are fetched a
window ahead of the rows being read (exactly as the `file_path` source does):
each row starts fetching its own path and those of the next rows, up to the
concurrency budget below, then decodes or copies its bytes while the window
downloads. So network time overlaps decoding, and a call holds about a
window's worth of encoded files per row thread, not the whole call's. Each
distinct path is still fetched once per call, and its bytes are freed once
the last row naming it has read them. Local files are read per row.

How many are in flight is **not** per call: every remote request takes one
permit from one budget shared by all of polars-cv's reads, so the total is
bounded however many morsels are running. Set it with
`POLARS_CONCURRENCY_BUDGET` (default: the larger of the thread count and 10).
polars-cv is a plugin with its own copy of Polars' I/O layer, so this budget is
separate from the one Polars' own scans use, though both read the same
variable: a query that scans remote Parquet while polars-cv fetches remote
images can have up to twice the budget in flight. The fetches run on Polars'
async runtime (the plugin's copy), sized by `POLARS_ASYNC_THREAD_COUNT`.

Under the streaming engine (what a lazy `.collect()` uses by default since
Polars 2.0) a bytes column is therefore morsel-bounded: if you filter on it and
drop it, only a morsel's worth is resident at a time, and projection pushdown
skips it entirely when nothing downstream uses it. It only becomes
corpus-resident if you select it in the final projection — which is the point
when you want the originals.

Under the **in-memory engine there is no such bound** — an eager
`DataFrame.with_columns`, or `collect(engine="in-memory")`: it materializes the
whole column, so `read_bytes` over a million-path frame holds every file at
once. A local file can have almost 4 GiB, the most that a `Binary` value holds,
and a remote one 1 GiB (or `POLARS_CV_MAX_REMOTE_BYTES`); up to that, whatever the
path names is read in full. Go through a `LazyFrame` (or slice the frame) when the
corpus does not fit in memory.

!!! warning "`allowed_roots=[\"*\"]` reads anything"
    `read_bytes` returns any file it is allowed to read verbatim, rather than
    one that has to survive an image decode, and an `http://` path is fetched
    as-is, which reaches link-local addresses such as cloud instance-metadata
    endpoints. Name the roots that apply; reserve `["*"]` for path columns you
    control.

## Contour Source and Shape Inference

The `contour` source decodes a column of contour structs (one per row, or a set)
to the contour domain, where the geometry operations apply. `rasterize()` turns
it into a binary mask buffer, with dimensions given explicitly or inferred from
another pipeline expression.

```python
from polars_cv import Pipeline

# Explicit dimensions
mask_pipe = Pipeline().source("contour").rasterize(width=200, height=200)

# Infer dimensions from an image pipeline
img = pl.col("image").cv.pipe(Pipeline().source("image_bytes").resize(height=200, width=200))
mask_pipe = Pipeline().source("contour").rasterize(shape=img)
```

With `shape=`, the contour mask dimensions automatically match the
referenced pipeline's output size. The referenced expression becomes an upstream
dependency of the mask, so it executes first whether or not the graph consumes
it anywhere else — referencing it *only* as `shape=` is fine. If its row is null
(null bytes, `on_error="null"`, or a null parameter under `on_null_param("null")`),
the mask for that row is null too.

## Other Sources

- `auto` (default): infer the decode path from the column dtype (see above)
- `raw`: raw bytes, requires explicit `dtype`
- `blob`: self-describing binary VIEW protocol
- `tensor`: the struct `sink("tensor")` writes, read at its own shape, strides and offset (a `float16` row reads as `f32`). Each row carries its own dtype and shape, so declare `dtype=` (checked per row) where a later sink needs it at planning time
- `list`/`array`: infer from Polars column type (or override with `dtype`)
- `contour`: decodes contour structs to the contour domain; add `.rasterize(...)` for a mask buffer (see above)
