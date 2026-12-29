# Streaming & Scaling

## Every call uses every core

A `.cv.pipe(...)` call splits its rows into ranges and runs them on the
plugin's thread pool, then reassembles them in order. So every query is
multi-core, whatever the column's chunking and whichever engine runs it:

```python
result = lf.with_columns(
    processed=pl.col("image").cv.pipe(pipe).sink("tensor")
).collect()
```

The pool is sized by `POLARS_MAX_THREADS`, like Polars' own. A call's results
and errors are those of a row-by-row run: rows come back in order, and under
`on_error="raise"` it reports its earliest failing row's error. Polars may run
several calls at once: one per morsel when streaming, and in memory too, for
instance one per chunk of the frame. If rows in two of them fail, the later
row's error may be the one you see.

### Two pools, one budget

The plugin's pool is its **own** — a plugin links its own copy of Polars, so it
cannot join the host's — and both are sized by `POLARS_MAX_THREADS`. Every
call runs its rows on the Polars thread that made it, and the plugin's idle
pool threads join in while the threads running polars-cv rows number fewer
than `POLARS_MAX_THREADS`. How many threads a call gets therefore depends only
on what is running at that moment:

- **A call running alone** — an eager `with_columns`, or one large morsel —
  uses the whole pool.
- **Concurrent calls** — the streaming engine running one call per morsel, or
  the in-memory engine evaluating several `.cv`/geometry expressions of one
  `select` at once — each keep their rows on their own thread once the budget
  is used up, so a row's buffers do not move between threads.
- **A large call beside small ones** (a big Parquet row group next to a small
  one) picks up the threads the small calls free as they finish.
- **A call of a few huge images** has threads its rows cannot use. They share
  the decode of each JPEG of a megapixel or more, on Apple silicon and on x86-64
  with AVX2: on an M4 Max 11 megapixels take 2 ms on 14 cores, not 9 on one. That
  holds the image's coefficients meanwhile, some 40 MB for 11 megapixels, or 80
  where chroma is at full size. An image whose coefficients take over 256 MB is not
  shared, nor is a decode of reduced size (`decode_max_size`). If the helpers come late, as other
  processes have the cores, the next images are decoded on one thread.
  Every other step of a row runs on one thread, as does the decode of a
  progressive JPEG.

Threads running polars-cv rows stay within `POLARS_MAX_THREADS`, except that
each concurrent call always runs on its own thread, and a pool thread that
joined finishes the range it started before it leaves. If a query with many
plugin expressions still shows a load average well above the core count —
most likely on machines with mixed performance/efficiency cores — lower
`POLARS_MAX_THREADS` (set it before importing Polars).

A call invites one pool thread for every 200 µs of work it measures is
left, rather than the whole pool at once. It first runs a few rows on its own
thread, timing them (one row, then 1, 2, 4, … until about 50 µs of rows),
and invites from that measurement; later ranges refine it. A call of image
rows (milliseconds each) so reaches the whole pool after a row or two, while
a call of cheap rows (point or contour measures, header reads) stays on a
thread or two, or finishes before waking any, instead of keeping every idle
pool thread searching for work.

### Turning the plugin's pool off

`polars_cv.set_row_parallelism(False)` stops every plugin call — pipelines
and the `.contour`/`.point`/`.bbox` accessors alike — from splitting its rows:
each call runs them on the thread Polars called it on, and the plugin's pool
is never woken. The only parallelism left is Polars' own: one call per morsel
on the streaming engine, or one thread per expression on the in-memory engine.

```python
import polars_cv

previous = polars_cv.set_row_parallelism(False)  # returns the old setting
try:
    out = lf.collect(engine="streaming")
finally:
    polars_cv.set_row_parallelism(previous)

polars_cv.row_parallelism()  # True: on, the default
```

Turn it off when the streaming engine already keeps every core busy with
morsels, or on hosts where waking pool threads costs more than the rows do
(many hyperthreaded cores, cheap rows). Leave it on for eager calls: a single
`with_columns` over an image column then runs on one core.

It is a process-wide setting, not a `sink()` argument, because it never
changes what a pipeline computes: outputs, row order and `on_error` behave
identically either way, so it stays out of the pipeline's wire form, its CSE
and the compiled-graph cache. A non-`bool` is refused with `TypeError`.

| Setting | What it controls | When it is read |
|---------|------------------|-----------------|
| `POLARS_MAX_THREADS` | Size of Polars' pool and the plugin's, and the budget of threads running polars-cv rows | Once, when Polars is imported |
| `polars_cv.set_row_parallelism(bool)` | Whether a call may split its rows over the plugin's pool | At the start of every call |
| `polars_cv.StreamingEngine(rows)` | Rows per morsel, so rows per call, of the queries it runs ([below](#how-big-a-call-is)) | While its query runs |
| `pl.Config.set_streaming_chunk_size(n)` | The same, for every query of the process | When a query starts, and at each file it opens |

## Use the streaming engine for larger-than-memory data

The streaming engine processes the column in *morsels* and spills
intermediate state to disk when memory is tight. Since Polars 2.0 it is what a
lazy `.collect()` uses by default. An eager `DataFrame.with_columns` or `select`
always runs in memory, on every row at once, even when `POLARS_ENGINE_AFFINITY`
or `pl.Config.set_engine_affinity` names the streaming engine: start from a scan
or `df.lazy()` to stream.

```python
result = (
    df.lazy()
    .with_columns(processed=pl.col("image").cv.pipe(pipe).sink("blob"))
    .collect()  # the streaming engine (Polars >= 2.0)
)
```

For images, pass `polars_cv.StreamingEngine()`, which runs the same query a few
rows at a time: less memory, and as fast or faster ([below](#how-big-a-call-is)).

```python
result = lf.collect(engine=polars_cv.StreamingEngine())
```

The plugin's graph is compiled once and cached process-wide, so per-morsel
overhead is just a hash lookup.

Spilling applies to the operators that buffer — `sort`, `group_by`, joins and
windows — and every polars-cv output survives it unchanged, including the
`polars_cv.ndarray`/`point`/`contour`/`bbox` extension types. The memory
polars-cv allocates counts toward the same budget, so a query whose decoded
images fill memory spills like any other. Polars' knobs, set before it is
imported:

| Variable | Meaning |
|----------|---------|
| `POLARS_OOC_MEMORY_BUDGET_FRACTION` | Spill past this share of system memory (default 0.8) |
| `POLARS_OOC_MEMORY_BUDGET_MB` | ... or past this many MB, if lower |
| `POLARS_OOC_SPILL_DIR` | Where spill files go (Linux default `/var/tmp/polars-$USER/spill`) |
| `POLARS_OOC_DISK_BUDGET_MB` | Abort the query past this much spilled data (default 64 GB) |

### How big a call is

The streaming engine hands polars-cv one *morsel* per plugin call, and a call
holds every output row of its morsel until it returns (plus, for remote paths,
a [window of fetched files](sources.md#memory-and-streaming)). Spilling cannot
reach inside a call. So a query's peak memory is roughly:

```text
rows per call  x  output bytes per row  x  calls at once (about POLARS_MAX_THREADS)
```

A JPEG decode adds to that. Each thread keeps 2 to 4 MB of working memory for the
next image, the threads of both Polars and the plugin's pool, and while idle threads share
a JPEG of over about a megapixel, its coefficients take once or twice as much as its
pixels. None of it grows with the rows. On a machine with many cores,
[`set_row_parallelism(False)`](#turning-the-plugins-pool-off) saves the pool's part of it.

Polars sizes morsels by **rows**, not bytes (`POLARS_IDEAL_MORSEL_SIZE`,
100,000 by default). For image rows that matters:

- A **Parquet scan** gives a call one row group at a time (a row group over
  1.5× the ideal size is split). A row group of 20,000 images sunk to
  224×224×3 `f32` is 20,000 × 602 KB ≈ 12 GB in one call.
- An **in-memory frame** is split into at least one morsel per thread.

Two things bound it:

1. **A few rows per morsel**, with `polars_cv.StreamingEngine(rows=12)` in place
   of `engine="streaming"`, wherever Polars takes an engine:

    ```python
    engine = polars_cv.StreamingEngine()  # 12 rows per morsel
    lf.sink_parquet("out.parquet", engine=engine)
    for batch in lf.collect_batches(chunk_size=256, engine=engine):
        ...
    ```

    To stop before the last batch, read them in a `with` block
    (`with lf.collect_batches(engine=engine) as batches:`), which gives Polars
    its own size back there, after an error too. The query ends at its next
    batch; one that sorts, groups or joins does that first, at Polars' size.
    Batches kept but not read to the end leave every other query at the small
    size.

    An Arrow reader needs the block even to read them all: it does not say when
    it is done, so the size lasts exactly as long as the batches do. Read inside
    it. A pyarrow reader that outlives the batches goes on at Polars' own size,
    and a DuckDB relation opens them only when it is fetched. A `sink_delta` that
    merges runs its query after it returns, so at Polars' own size.

    The image sizes do not have to be known: decoding an image takes far longer
    than starting a morsel does. 20,000 COCO photos from Parquet (500 to a row
    group) on 14 cores of an M4 Max:

    | Rows per morsel | 224×224 `f32` tensors | Peak memory | JPEG thumbnails | Peak memory |
    |---|---:|---:|---:|---:|
    | 500 (the row group) | 11,318 img/s | 16.0 GB | 13,954 img/s | 4.4 GB |
    | 64 | 12,411 | 7.5 GB | 13,851 | 3.4 GB |
    | 16 | 14,029 | 4.4 GB | 13,809 | 3.0 GB |
    | 12 | 15,251 | 4.0 GB | 13,800 | 3.0 GB |
    | 4 | 15,561 | 3.6 GB | 13,797 | 3.0 GB |
    | 1 | 14,523 | 3.1 GB | 12,665 | 2.6 GB |

    12 is the default because it is never much worse than Polars' own size:
    over seven jobs of the
    [comparison suite](https://github.com/heshamdar/polars-cv/tree/main/benchmarks),
    from memory and from files, it is 7% slower at worst, 37% faster at best and
    8% faster on average.

    The fastest sizes keep a morsel's output under 8 MiB, as 12 of those tensors
    are: Polars' allocator gives a larger block back to the system as soon as it
    is free, and each new one costs page faults. So go lower where a row's output
    is over 0.7 MB.

    Use it for the query that runs the images, not for everything. A morsel
    costs a few microseconds: nothing beside an image, a lot beside a number.
    A group-by of two million plain rows takes 0.4 s, not 3 ms, so join and
    aggregate large tables in a query of their own.

    Polars has one such size for the process, which the engine lowers while
    its query runs. So a query that runs at the same time under another engine
    gets the smaller size too, and a process started meanwhile inherits it
    (unless it is given `env=os.environ`).
    `pl.Config.set_streaming_chunk_size(n)` sets it for every query. Use one or
    the other: a `pl.Config` context that ends while the engine's query runs
    would put `n` back.

2. **Row groups of a few hundred images.** A row group is read whole, however
   small the morsels are. Size it by the encoded images, not by Polars' default
   of 262,144 rows:

    ```python
    df.write_parquet("images.parquet", row_group_size=500)
    ```

A row is still one call's indivisible unit of work: an image is decoded,
processed and encoded whole, so a single image must fit in memory.

## Feeding a training loop

`LazyFrame.collect_batches` runs a query on the streaming engine and hands
Python its result a batch at a time, so a dataset larger than memory can feed
a training loop. The `tensor` sink hands each row over without a copy,
`numpy_batch` makes a batch one NumPy array, which is the one copy a batch takes:

```python
pipe = (
    Pipeline()
    .source("file_path", dtype="u8", allowed_roots=["/srv/images"])
    .resize(height=224, width=224)
)
batches = (
    pl.scan_parquet("images.parquet")
    .select(x=pl.col("path").cv.pipe(pipe).sink("tensor"))
    .collect_batches(chunk_size=256)
)
for batch in batches:
    x = numpy_batch(batch["x"])  # (256, 224, 224, 3) uint8
    train_step(x)
```

`chunk_size` sets the rows per batch you receive; how many rows each plugin
call processes is the morsel size above. `numpy_batch` refuses a null row (from
`on_error="null"`), which is `None` among the views of `numpy_from_column`. Polars
documents `collect_batches` as unstable.

An `array` sink and `to_numpy()` give the same array, but slower after a streamed
query: its column comes in as many pieces as there were morsels, which `to_numpy()`
joins on one core.

## Cheaper decoding for curation passes

When scaling over large image sets, you often only need a cheap signal (a
perceptual hash, a mean, a quality score) to *filter* before doing full-resolution
work. Decode a downscaled thumbnail first with
[`source(..., decode_max_size=N)`](../operations/image-ops.md#scaled-decode) (JPEG
IDCT-scaled decode), compute the signal, filter, then full-decode only the survivors in a
second pass.

When the filter only needs image *dimensions*, you can skip decoding on the
first pass entirely — and skip the second fetch. Read the bytes once with
[`read_bytes()`](sources.md#reading-bytes-without-decoding), filter on the
header-only metadata methods, and decode only what survives:

```python
lf = (
    pl.scan_parquet("images.parquet")
    .with_columns(raw=pl.col("path").cv.read_bytes(allowed_roots=["/srv/images"]))
    .filter(pl.col("raw").cv.width() > 512)
    .with_columns(thumb=pl.col("raw").cv.pipe(pipe).sink("png"))
    .drop("raw")
)
lf.collect()
```

Dropping `raw` before collecting keeps it morsel-bounded; keep it in the
projection when you want the original bytes as an output.

## Next Steps

- [Pipelines](pipelines.md)
- [Sources](sources.md)
- [Domains](domains.md)
