# polars-cv vs PIL, OpenCV, torchvision, Daft and Hugging Face datasets

A reproducible comparison on COCO val2017: three whole-job workflows (ML
preprocessing, dataset curation, object crops) and four single-operation
workloads, eleven implementations, up to three input sources, one thread and
all cores. Every implementation is held to the PIL reference by parity tests
before anything is timed, and every number below comes from `results/*.json`,
which also records the hardware and every library version.

This directory is its own uv project. It benchmarks the **published**
`polars-cv` wheel (pinned in `pyproject.toml`), which is what users install,
not the local checkout. The regression suite that measures the checkout lives
in [`polars-cv/benchmarks/`](../polars-cv/benchmarks/).

The pin is polars-cv `0.42.0`, with every competitor at its current release.
The workflow and single-operation (w1–w4) results below are from a
development build instead (see the workflows' section). The older w1–w4
results kept for the 50k set and the 1-thread cells were measured before
0.38.0 reached PyPI, with a wheel built from the 0.38.0 release commit by
`maturin build --release`, the profile the published wheels use (source hash
`51bf4cc9965f3148`).

## Workflows

Three jobs a polars-cv user would actually choose a tool for, each timed from
its inputs (files, bytes in memory, or a Parquet file) to its finished output,
and each library written the way that library is meant to be used.

| | Job | Output | Data |
|---|---|---|---|
| **prep** | ML preprocessing, torchvision's ImageNet recipe stated exactly: decode RGB, shorter side 256 (long side floored), centre crop 224 (round-half-even offset), float32, ImageNet mean/std, channels first | one `(N, 3, 224, 224)` float32 array | COCO val2017, 5,000 images |
| **curate** | header size, file size, brightness, blur (variance of the interior 3x3 Laplacian) and pHash per image; then drop near-duplicates (pHash within 6 bits) and low-quality images (short side < 256, blur < 50, brightness outside 16-240) | the per-image table and a Parquet manifest of what survives | val2017 + 250 injected near-duplicates (JPEG q70, half size, 5% crop), 5,250 images |
| **crops** | every COCO object (not a crowd, at least 32x32) cropped with 10% context and resized to 128x128 | `(M, 128, 128, 3)` uint8 crops and `(M,)` labels | val2017 instances, 21,221 objects on 4,847 images |

**Fair-comparison rules**:
- **Same output.** Every library's output is held to the PIL reference by
  `tests/test_parity.py` before anything is timed.
- **Same specification.** Sizes, crop offsets and boxes are stated exactly,
  because a 1-pixel difference moves a crop window. curate's collection step
  (near-duplicate search, filters, writing the manifest) is the same Polars
  code for every library.
- **Every library at its best, on every core.** PIL and OpenCV run in a fork
  pool, and OpenCV also in a thread pool (`opencv-threads`), since it releases
  the GIL. torchvision uses a `DataLoader` with a worker per core. HF
  `datasets` runs `map(num_proc=N)` over a memory-mapped dataset and writes
  its output to memory-mapped cache files, as its docs recommend. Daft splits
  each frame into 64-row partitions (`into_batches`).
- **Inputs read inside the timer.** The `parquet` source (prep) reads one
  Parquet file of encoded images inside the timed job, as datasets are
  usually shipped.

### Results (Apple M4 Max, macOS)

Apple M4 Max (14 cores), macOS, on AC power, 2026-12-07. polars 2.2.0, torch
2.15.0 / torchvision 0.29.2, opencv-contrib 5.1.0, Pillow 13.0.0, datasets
5.2.0, daft 0.7.26. All 14 threads, files in the page cache. Each cell is the
median of 3 runs after a warm-up, and the faster of two such runs: the laptop
was in use, and other processes slowed some cells of each run by up to 2x. Raw
cells: [`results/workflows-m4max.json`](results/workflows-m4max.json), which
records this paragraph's facts in its `environment` block and each cell's
other run.

polars-cv here is a **development build**: a `maturin build --release` wheel of
the development branch (0.42.0 plus `source(channels="rgb")`, `crops()`,
the kernel optimisations and the vendored zune-core reader, plugin source
hash `1bcfa8ee4463e900`).

macOS is the reference platform for these numbers. It has no PSS, so the
summed RSS of a worker pool counts shared pages once per worker. Memory is left
out here; a fair memory comparison needs a Linux run. Every cell finished under
the 24 GiB cap on summed RSS.

**prep**, images/s:

| Library | path | bytes | parquet |
|---|---:|---:|---:|
| polars-cv, in-memory | 3,031 | **4,572** | **4,602** |
| polars-cv, streaming | 3,432 | 4,021 | 4,165 |
| polars-cv, streaming, no row pool | 3,381 | 4,128 | 3,301 |
| torchvision `DataLoader` | **3,469** | 3,765 | 3,353 |
| OpenCV, threads | 3,000 | 3,220 | 3,095 |
| OpenCV, processes | 1,851 | 1,928 | 1,773 |
| PIL, processes | 1,915 | 1,966 | 1,757 |
| Daft | 961 | 1,027 | 848 |
| HF datasets | 2,544 | 2,427 | 2,428 |

**curate**, images/s (duplicate recall against the 250 injected copies,
precision 1.0 for all):

| Library | path | bytes | recall |
|---|---:|---:|---:|
| polars-cv, in-memory | 3,045 | 4,952 | 0.73 |
| polars-cv, streaming | 4,465 | 5,293 | 0.73 |
| polars-cv, streaming, no row pool | 4,171 | 5,054 | 0.73 |
| torchvision `DataLoader` | n/a | n/a | |
| OpenCV, threads | 4,166 | 5,050 | 0.69 |
| OpenCV, processes | **5,495** | **5,861** | 0.69 |
| PIL, processes | 3,121 | 3,403 | 0.73 |
| Daft | 1,847 | 2,298 | 0.74 |
| HF datasets | 3,084 | 3,013 | 0.73 |

**crops**, objects/s:

| Library | path | bytes |
|---|---:|---:|
| polars-cv, in-memory | 22,213 | 23,647 |
| polars-cv, streaming | **23,278** | **24,855** |
| polars-cv, streaming, no row pool | 20,618 | 21,672 |
| torchvision `DataLoader` | 9,524 | 9,732 |
| OpenCV, threads | 17,853 | 20,352 |
| OpenCV, processes | 12,927 | 13,997 |
| PIL, processes | 13,683 | 14,418 |
| Daft | 3,078 | 3,959 |
| HF datasets | 9,291 | 8,800 |


**What these say**

- **prep.**
  - **Parquet input:** polars-cv's in-memory engine is 37% ahead of
    torchvision: it reads the file and preprocesses in one query, with no
    worker processes to feed.
  - **Bytes in memory:** polars-cv's in-memory engine is 21% ahead of
    torchvision.
  - **A directory of JPEGs:** torchvision's `DataLoader` and polars-cv
    streaming are level (1% apart).
  - **Eager vs streaming:** the in-memory engine leads on bytes and Parquet
    but trails streaming on paths, the known thread-scaling issue of eager
    calls (#205).
- **curate.** OpenCV's process pool leads: 23% ahead of polars-cv streaming
  on paths, 11% on bytes. One decode feeds polars-cv's blur, brightness and
  pHash (a multi-output sink). OpenCV's own pHash is cheaper than imagehash's
  algorithm, and it finds 6% fewer of the injected duplicates.
- **crops.** polars-cv is 22-30% ahead of OpenCV's thread pool and 2.4-2.6x
  torchvision. `crops()` decodes each image once for all its objects.
- **HF `datasets`** runs PIL in `num_proc` worker processes. It is 23-38%
  ahead of the PIL and OpenCV process pools on prep, 1-12% behind the PIL
  pool on curate, and 2-10% behind torchvision on crops.
- **Daft** is slowest throughout. Its decode, crop, fixed-size resize and
  pHash are native; prep's aspect-keeping resize and normalisation and
  curate's brightness and blur score are `@daft.func`s, as a Daft user writes
  them. In crops it decodes per object.

## Single-operation workloads (w1–w4)

Apple M4 Max (14 cores), macOS, on AC power, 2026-12-07: the machine,
library versions and polars-cv development build of the workflows above.
COCO val2017, 5,000 images, all 14 threads. Each cell is the median of 5 runs
after a warm-up, and the faster of two such runs (they agree within 10%
except in two process-pool cells). Peak memory is the physical footprint of
the process and its workers: their private memory, compressed pages included.
macOS has no PSS, so these figures are not comparable with the Linux tables
further down. Raw cells: [`results/w1-w4-m4max.json`](results/w1-w4-m4max.json).

![Throughput per workload at 14 threads, from file paths](results/summary.svg)

| Workload (5,000 images, from paths) | polars-cv eager / streaming | Best other | Next best | polars-cv peak memory |
|---|---:|---:|---:|---:|
| **w1** decode → 224² → gray → numpy | 5,503 / 5,778 | **OpenCV threads 6,642** | OpenCV processes 6,532 | 706–918 MiB (OpenCV threads 715, torchvision 1,115) |
| **w2** thumbnail → JPEG | 3,079 / 3,695 | **OpenCV processes 6,566** | OpenCV threads 6,352 | 290–327 MiB (OpenCV threads 206) |
| **w3** size + pHash → duplicate groups | 4,563 / 4,062 | **OpenCV processes 7,171** | OpenCV threads 6,823 | 180–225 MiB (OpenCV threads 134) |
| **w4** per-row crop + resize | 6,055 / 6,098 | **OpenCV threads 6,700** | OpenCV processes 6,342 | 846–885 MiB (OpenCV threads 761, torchvision 2,530) |

**What these say**

- **OpenCV leads every workload on 14 cores.** On w1 and w4 polars-cv is
  13% and 9% behind OpenCV's thread pool from paths, and 22% and 18% from
  bytes. There OpenCV does less work: `INTER_LINEAR` does not antialias when
  it shrinks (see Caveats).
- **w2: OpenCV is 1.5–1.8x faster.** polars-cv's JPEG encoder, the pure-Rust
  `image` crate's, is the cost, as on the older machine below.
- **w3: OpenCV is 1.2x faster from bytes and 1.6x from paths.** Its pHash is
  another, cheaper algorithm than imagehash's, which polars-cv computes.
- **Against the rest**, polars-cv is ahead of torchvision on w1 (5-8%) and w4
  (34-40%), and of the PIL pool, Daft and HF `datasets` on w1, w3 and w4.
  torchvision is ahead on w2, and from paths so are the PIL pool and HF
  `datasets`.
- **Memory**: polars-cv and OpenCV's thread pool have the smallest
  footprints. Process pools pay for each worker's copy of what it touches,
  and HF `datasets`, at 3.4–10.0 GiB, the most.
- **The ranking changed with the machine.** On the 4-vCPU container below,
  polars-cv led w1 and w4 by 1.4–1.5x. With 14 cores the thread and process
  pools scale further.
- **polars-cv's own pool** (`polars-cv-streaming-nopool` turns it off): within
  9% of `polars-cv-streaming` on every workload, and never more than 1%
  faster.

<details>
<summary>Full tables (M4 Max, 14 threads)</summary>

#### coco-5k, w1, bytes source

| library | img/s (IQR) | peak MiB |
|---|---:|---:|
| polars-cv-eager | 5,898 (5,879–5,956) | 2,065 |
| polars-cv-streaming | 6,338 (6,279–6,357) | 2,544 |
| polars-cv-streaming-nopool | 6,105 (5,901–6,154) | 2,510 |
| pil-mp | 5,080 (5,076–5,148) | 3,081 |
| opencv-mp | 7,354 (7,117–7,411) | 2,851 |
| opencv-threads | 8,074 (8,042–8,116) | 1,485 |
| torchvision | 5,855 (5,795–5,874) | 2,787 |
| daft | 3,998 (3,872–4,011) | 5,277 |
| hf-datasets | 4,006 (3,952–4,024) | 10,016 |

#### coco-5k, w2, bytes source

| library | img/s (IQR) | peak MiB |
|---|---:|---:|
| polars-cv-eager | 4,965 (4,964–5,016) | 1,895 |
| polars-cv-streaming | 5,190 (5,156–5,196) | 1,930 |
| polars-cv-streaming-nopool | 4,837 (4,823–4,929) | 1,861 |
| pil-mp | 4,848 (4,839–4,929) | 2,327 |
| opencv-mp | 7,550 (7,379–7,716) | 2,081 |
| opencv-threads | 7,637 (7,616–7,651) | 1,022 |
| torchvision | 5,998 (5,846–6,011) | 2,525 |
| daft | n/a | — |
| hf-datasets | 4,197 (4,188–4,198) | 8,024 |

#### coco-5k, w3, bytes source

| library | img/s (IQR) | peak MiB |
|---|---:|---:|
| polars-cv-eager | 6,900 (6,813–7,039) | 1,781 |
| polars-cv-streaming | 7,229 (7,165–7,232) | 1,826 |
| polars-cv-streaming-nopool | 6,622 (6,585–6,656) | 1,767 |
| pil-mp | 4,740 (4,679–4,746) | 2,571 |
| opencv-mp | 8,403 (8,348–8,607) | 1,940 |
| opencv-threads | 8,370 (8,350–8,397) | 947 |
| torchvision | n/a | — |
| daft | 5,291 (5,244–5,314) | 5,175 |
| hf-datasets | 4,135 (4,127–4,175) | 7,930 |

#### coco-5k, w4, bytes source

| library | img/s (IQR) | peak MiB |
|---|---:|---:|
| polars-cv-eager | 6,578 (6,151–6,600) | 2,497 |
| polars-cv-streaming | 6,753 (6,745–6,759) | 2,491 |
| polars-cv-streaming-nopool | 6,527 (6,518–6,551) | 2,436 |
| pil-mp | 5,405 (5,393–5,455) | 3,948 |
| opencv-mp | 7,050 (6,996–7,097) | 3,148 |
| opencv-threads | 8,247 (8,196–8,252) | 1,496 |
| torchvision | 4,827 (4,752–4,837) | 4,234 |
| daft | n/a | — |
| hf-datasets | 4,648 (4,594–4,732) | 8,643 |

#### coco-5k, w1, path source

| library | img/s (IQR) | peak MiB |
|---|---:|---:|
| polars-cv-eager | 5,503 (5,376–5,516) | 706 |
| polars-cv-streaming | 5,778 (5,687–5,822) | 918 |
| polars-cv-streaming-nopool | 5,795 (5,750–5,815) | 896 |
| pil-mp | 4,820 (4,794–4,821) | 1,434 |
| opencv-mp | 6,532 (6,522–6,543) | 1,141 |
| opencv-threads | 6,642 (6,589–6,658) | 715 |
| torchvision | 5,504 (5,492–5,511) | 1,115 |
| daft | 2,567 (2,536–2,618) | 3,588 |
| hf-datasets | 4,148 (4,063–4,149) | 5,556 |

#### coco-5k, w2, path source

| library | img/s (IQR) | peak MiB |
|---|---:|---:|
| polars-cv-eager | 3,079 (3,060–3,106) | 290 |
| polars-cv-streaming | 3,695 (3,677–3,703) | 327 |
| polars-cv-streaming-nopool | 3,659 (3,487–3,661) | 262 |
| pil-mp | 4,605 (4,552–4,620) | 674 |
| opencv-mp | 6,566 (6,469–6,622) | 417 |
| opencv-threads | 6,352 (6,346–6,379) | 206 |
| torchvision | 5,582 (5,515–5,583) | 899 |
| daft | n/a | — |
| hf-datasets | 4,221 (4,169–4,253) | 3,439 |

#### coco-5k, w3, path source

| library | img/s (IQR) | peak MiB |
|---|---:|---:|
| polars-cv-eager | 4,563 (4,519–4,596) | 180 |
| polars-cv-streaming | 4,062 (4,049–4,092) | 225 |
| polars-cv-streaming-nopool | 4,057 (4,015–4,070) | 164 |
| pil-mp | 4,211 (4,168–4,219) | 933 |
| opencv-mp | 7,171 (7,135–7,202) | 308 |
| opencv-threads | 6,823 (6,757–6,880) | 134 |
| torchvision | n/a | — |
| daft | 3,097 (3,050–3,134) | 3,107 |
| hf-datasets | 4,176 (4,129–4,215) | 3,546 |

#### coco-5k, w4, path source

| library | img/s (IQR) | peak MiB |
|---|---:|---:|
| polars-cv-eager | 6,055 (6,009–6,114) | 885 |
| polars-cv-streaming | 6,098 (5,971–6,110) | 846 |
| polars-cv-streaming-nopool | 6,124 (6,028–6,150) | 831 |
| pil-mp | 5,150 (5,113–5,185) | 1,677 |
| opencv-mp | 6,342 (6,138–6,344) | 1,888 |
| opencv-threads | 6,700 (6,633–6,746) | 761 |
| torchvision | 4,539 (4,504–4,554) | 2,530 |
| daft | n/a | — |
| hf-datasets | 4,725 (4,694–4,740) | 5,093 |

</details>

Charts: [throughput, 5k, paths](results/throughput-coco-5k-path.svg) ·
[throughput, 5k, bytes](results/throughput-coco-5k-bytes.svg)

### Earlier results: 4-vCPU Linux container, polars-cv 0.38.0

These ran before the M4 Max runs above, on another machine and wheel, and
with the earlier HF `datasets` and Daft code (`keep_in_memory=True`, one
Daft partition). They are kept for the 50k set, the 1-thread cells and
memory as PSS, which the M4 Max runs do not cover.

4 threads (all cores), COCO val2017, files read from paths, polars-cv 0.38.0.
Images per second is the median of 5 runs, with the interquartile range in the
full tables. Peak memory is the PSS of the process and its workers.

| Workload (5,000 images) | polars-cv eager / streaming | Best other | Next best | polars-cv peak memory |
|---|---:|---:|---:|---:|
| **w1** decode → 224² → gray → numpy | **988 / 1,025** | torchvision 701 | OpenCV 665 | **631–849 MiB** (OpenCV 992, torchvision 1,094) |
| **w2** thumbnail → JPEG | 690 / 728 | **OpenCV 939** | torchvision 705 | 247–250 MiB (OpenCV 194) |
| **w3** size + pHash → duplicate groups | 1,098 / 1,048 | **OpenCV 1,180** | PIL 650 | 138–143 MiB (OpenCV 120) |
| **w4** per-row crop + resize | **1,119 / 1,132** | OpenCV 751 | torchvision 704 | **678–686 MiB** (OpenCV 2,238, torchvision 1,879) |

**Where polars-cv won (4 vCPU)**

- **w1 and w4 run 1.4–1.5× faster than the best alternative, in less
  memory**: w1 in up to 40% less than torchvision, w4 in under a third of
  OpenCV's. Decode, resize and grayscale run in Rust on one
  pool with no per-image Python, and w4's per-row crop box and size are just
  column expressions. The process-pool libraries pickle every result back to
  the parent; polars-cv writes straight into one Arrow buffer.
- **It holds up at 50,000 images.** w1 runs at 1,035 img/s (eager) and 1,062
  (streaming), against 757 for torchvision and 603 for OpenCV, and peaks at
  4.9–5.1 GiB, the lowest of all (torchvision 5.3, Daft 5.4, PIL and OpenCV
  11.0–11.2). Most of that is the 2.3 GiB output array itself. Hugging Face
  `datasets` passed the 12 GiB cap on w1 at 50k and was stopped. On w3 at 50k
  polars-cv and OpenCV are level (1,077–1,122 against 1,119 img/s), and every
  library finds the same 5,000 duplicate groups.

**Where polars-cv lost, and why (4 vCPU)**

- **w2: OpenCV is 1.3× faster.** polars-cv decodes and resizes as fast as
  OpenCV, but its JPEG encoder, the pure-Rust `image` crate's, takes 3.2 ms
  for a 256-px thumbnail where libjpeg-turbo takes 0.27 ms (single thread,
  measured separately). OpenCV's `INTER_LINEAR` is also cheaper than an
  antialiased resize (see Caveats).
- **w3: OpenCV is 1.1× faster at 5,000 images.** A single thread spends 3.4–3.6
  ms per image in polars-cv, decode and hash together, against 3.1 ms in
  OpenCV.

**What changed since 0.37.0**

- **w3 is 2.1× faster and correct.** `perceptual_hash()` is now standard
  pHash (imagehash's algorithm, within 2 bits of it on each of the 40 parity
  images). In
  0.37.0 it ran at 491–506 img/s here, put 236 of the 5,000 distinct val2017
  images into 64 false "duplicate" groups, and found 4,828 groups instead of
  5,000 at 50k. It now finds 0 and 5,000, like every other library.
- **Elsewhere the changes are within a run-to-run spread of a few percent**:
  w4 +7% (eager and streaming), w2 +1% eager and +16% streaming, w1 -7% eager
  and +6% streaming. The 0.37.0 numbers came from another run two days
  earlier on the same hardware type, and re-measuring w1 hours apart in this
  run moved torchvision by 5-15%, so the host accounts for part of each. A
  same-session A/B of the two wheels, alternated over three rounds, put
  0.38.0 at or above 0.37.0 on w1 and w4.

**polars-cv's own pool, on and off (4 vCPU)**

`polars-cv-streaming-nopool` is the streaming engine with
`polars_cv.set_row_parallelism(False)`: each plugin call runs its rows on the
thread polars called it on, so the engine's morsels are the only parallelism.
At 4 threads it is within ±5% of `polars-cv-streaming` on every workload (w1
963 against 1,025, w2 754 against 728, w3 1,134 against 1,048, w4 1,086
against 1,132), and identical at 1 thread. While every core already runs a
morsel the pool has no idle thread to lend, so it mostly helps at the end of
a query, when the last morsels run with cores to spare. The switch is for
hosts where waking the pool costs more than that, not a speed-up here.

Every result, with both sources and both thread counts (the 1-thread cells
were measured for the 5k set), is in the tables below and in `results/*.json`.

<details>
<summary>Full tables (4 vCPU)</summary>

#### coco-50k, w1, path source

| library | 4 thr img/s (IQR) | 4 thr peak MiB |
|---|---:|---:|
| polars-cv-eager | 1,035 (1,032–1,051) | 5,258 |
| polars-cv-streaming | 1,062 (1,040–1,068) | 4,975 |
| polars-cv-streaming-nopool | 1,077 (1,072–1,089) | 5,090 |
| pil-mp | 446 (441–448) | 11,424 |
| opencv-mp | 603 (579–608) | 11,284 |
| torchvision | 757 (753–763) | 5,470 |
| daft | 277 (274–286) | 5,549 |
| hf-datasets | memory-limit | — |

#### coco-50k, w3, path source

| library | 4 thr img/s (IQR) | 4 thr peak MiB |
|---|---:|---:|
| polars-cv-eager | 1,077 (1,069–1,110) | 168 |
| polars-cv-streaming | 1,092 (1,092–1,095) | 158 |
| polars-cv-streaming-nopool | 1,122 (1,112–1,127) | 160 |
| pil-mp | 609 (604–616) | 297 |
| opencv-mp | 1,119 (1,108–1,140) | 173 |
| torchvision | n/a | — |
| daft | 432 (426–442) | 2,813 |
| hf-datasets | 569 (561–584) | 8,619 |

#### coco-5k, w1, bytes source

| library | 4 thr img/s (IQR) | 4 thr peak MiB |
|---|---:|---:|
| polars-cv-eager | 934 (906–949) | 2,185 |
| polars-cv-streaming | 992 (984–1,007) | 2,412 |
| polars-cv-streaming-nopool | 953 (923–968) | 2,376 |
| pil-mp | 466 (454–488) | 2,010 |
| opencv-mp | 667 (666–675) | 1,971 |
| torchvision | 678 (665–716) | 1,927 |
| daft | 102 (100–102) | 10,257 |
| hf-datasets | 394 (394–406) | 5,311 |

#### coco-5k, w2, bytes source

| library | 4 thr img/s (IQR) | 4 thr peak MiB |
|---|---:|---:|
| polars-cv-eager | 665 (643–671) | 1,801 |
| polars-cv-streaming | 714 (695–733) | 1,806 |
| polars-cv-streaming-nopool | 677 (657–682) | 1,795 |
| pil-mp | 510 (479–541) | 1,013 |
| opencv-mp | 833 (819–855) | 990 |
| torchvision | 719 (704–721) | 1,639 |
| daft | n/a | — |
| hf-datasets | 519 (503–548) | 3,147 |

#### coco-5k, w3, bytes source

| library | 4 thr img/s (IQR) | 4 thr peak MiB |
|---|---:|---:|
| polars-cv-eager | 969 (923–978) | 1,689 |
| polars-cv-streaming | 1,015 (996–1,065) | 1,695 |
| polars-cv-streaming-nopool | 897 (847–928) | 1,684 |
| pil-mp | 601 (592–608) | 1,027 |
| opencv-mp | 1,132 (1,113–1,187) | 916 |
| torchvision | n/a | — |
| daft | 90 (90–91) | 9,341 |
| hf-datasets | 565 (552–578) | 2,053 |

#### coco-5k, w4, bytes source

| library | 4 thr img/s (IQR) | 4 thr peak MiB |
|---|---:|---:|
| polars-cv-eager | 1,094 (1,056–1,103) | 2,229 |
| polars-cv-streaming | 1,132 (1,119–1,171) | 2,239 |
| polars-cv-streaming-nopool | 1,052 (1,024–1,067) | 2,228 |
| pil-mp | 560 (554–584) | 3,138 |
| opencv-mp | 800 (734–837) | 3,503 |
| torchvision | 720 (711–722) | 2,647 |
| daft | n/a | — |
| hf-datasets | 309 (299–357) | 8,243 |

#### coco-5k, w1, path source

| library | 4 thr img/s (IQR) | 4 thr peak MiB |
|---|---:|---:|
| polars-cv-eager | 988 (970–1,006) | 631 |
| polars-cv-streaming | 1,025 (1,014–1,059) | 849 |
| polars-cv-streaming-nopool | 963 (921–988) | 844 |
| pil-mp | 501 (494–503) | 867 |
| opencv-mp | 665 (661–688) | 992 |
| torchvision | 701 (665–704) | 1,094 |
| daft | 303 (300–308) | 2,461 |
| hf-datasets | 492 (440–497) | 2,753 |

#### coco-5k, w2, path source

| library | 4 thr img/s (IQR) | 4 thr peak MiB |
|---|---:|---:|
| polars-cv-eager | 690 (681–702) | 247 |
| polars-cv-streaming | 728 (706–738) | 250 |
| polars-cv-streaming-nopool | 754 (723–760) | 245 |
| pil-mp | 587 (577–606) | 214 |
| opencv-mp | 939 (882–968) | 194 |
| torchvision | 705 (683–706) | 824 |
| daft | n/a | — |
| hf-datasets | 538 (530–567) | 1,760 |

#### coco-5k, w3, path source

| library | 4 thr img/s (IQR) | 4 thr peak MiB |
|---|---:|---:|
| polars-cv-eager | 1,098 (1,080–1,100) | 138 |
| polars-cv-streaming | 1,048 (972–1,058) | 143 |
| polars-cv-streaming-nopool | 1,134 (1,067–1,164) | 121 |
| pil-mp | 650 (625–652) | 232 |
| opencv-mp | 1,180 (1,168–1,224) | 120 |
| torchvision | n/a | — |
| daft | 478 (468–481) | 2,496 |
| hf-datasets | 577 (576–593) | 1,355 |

#### coco-5k, w4, path source

| library | 4 thr img/s (IQR) | 4 thr peak MiB |
|---|---:|---:|
| polars-cv-eager | 1,119 (1,117–1,181) | 678 |
| polars-cv-streaming | 1,132 (1,071–1,148) | 686 |
| polars-cv-streaming-nopool | 1,086 (1,072–1,132) | 677 |
| pil-mp | 593 (572–603) | 2,813 |
| opencv-mp | 751 (749–841) | 2,238 |
| torchvision | 704 (682–744) | 1,879 |
| daft | n/a | — |
| hf-datasets | 332 (300–373) | 6,708 |

wrote SVGs to /tmp/claude-0/-home-user-polars-cv/dd6d2399-d7a6-5794-b2e6-273873ba73d8/scratchpad/plotcheck

</details>

Charts (this machine): [throughput, 50k](results/throughput-coco-50k-path.svg) ·
[memory, 5k](results/memory-coco-5k.svg) · [memory, 50k](results/memory-coco-50k.svg)


## Reproduce

```bash
cd benchmarks
uv sync                                   # exact versions from uv.lock
uv run python -m bench.data --scale 50000 # COCO val2017 images (815 MB) and annotations (253 MB), checksummed;
                                          # the Parquet, curate and crops sets; a 50k set
uv run --group dev pytest                 # parity first; -m "not slow" skips the 5k-image check
uv run python run.py --workload prep,curate,crops --mem-limit-gib 24   # the workflows
uv run python run.py --workload w1,w2,w3,w4 --source bytes,path --mem-limit-gib 16
uv run python run.py --threads 1,max --out results/coco-5k.json   # the older 5k run, with 1 thread
uv run python run.py --dataset coco-50k --source path --workload w1,w3 \
    --mem-limit-gib 12 --out results/coco-50k.json
uv run python plot.py results/*.json
```

`run.py` takes `--workload`, `--library`, `--threads` (all cores by default; `1,max` adds the 1-thread cells),
`--source` (`bytes,path`), `--dataset`, `--runs` and `--warmup`, so a single
cell is, for example,
`uv run python run.py --workload w1 --library polars-cv-eager --threads 4 --source path`.
A manually triggered workflow (`.github/workflows/benchmark-comparison.yml`)
runs the parity tests and a 200-image smoke version on a GitHub runner.

## Methodology

### Data

COCO val2017: 5,000 JPEGs, mostly 640 px on the long side, 10 of them
single-channel. `bench/data.py` downloads `val2017.zip` from cocodataset.org
(or the fast.ai S3 mirror of the same file) and verifies COCO's published MD5
and a pinned SHA-256. `coco-5k.parquet` lists the images with their header
dimensions and workload 4's parameters, drawn from a seeded RNG. `coco-50k`
repeats the 5k images ten times under new file names (hard links), so the bytes
are real and identical copies exist for workload 3 to find.

Two sources: **bytes** means the encoded files are already in memory (a Polars
`Binary` column, a Python list of `bytes`, a memory-mapped `datasets` Arrow
file, a Daft frame), and **path** means each job reads the files. The files sit
in the page cache, so `path` measures the read path's CPU cost, not disk speed.

### Workloads

| | Work | Output |
|---|---|---|
| **w1** ML preprocessing | decode → bilinear resize to 224×224 → grayscale (BT.601) | one `(N, 224, 224)` uint8 array |
| **w2** thumbnails | decode → fit in 256×256, keep aspect, never upscale (bilinear) → JPEG quality 85 | N JPEG byte strings |
| **w3** dataset QA | width, height, channels and a 64-bit pHash per image → group equal hashes | a per-image table and the duplicate groups |
| **w4** per-row crop | crop a box and resize to a size, both read per row from columns (bilinear) | N arrays of varying shape |

### Implementations

Each library does the work the way someone who knows it would write it. The
code is in [`bench/workloads.py`](bench/workloads.py).

| Library | How |
|---|---|
| `polars-cv-eager` | `Pipeline` → `.cv.pipe(...).sink(...)` in `df.lazy()...collect(engine="in-memory")`. w1 uses the fixed-shape `array` sink and `to_numpy()`. w3 reads width/height/channels from the header (`.cv.width()` etc.) and groups with `group_by`. w4's crop box and size are `pl.col(...)` parameters. |
| `polars-cv-streaming` | The same queries, `collect(engine="streaming")`. |
| `polars-cv-streaming-nopool` | The same streaming queries with `polars_cv.set_row_parallelism(False)`, so each plugin call runs its rows on the thread polars called it on and the morsels are the only parallelism. polars-cv 0.38 or newer (N/A before). |
| `pil` / `pil-mp` | A loop over `Image.open`. `-mp` is a `fork` `multiprocessing.Pool` sent indices, with the inputs inherited through the fork, so only results are pickled. w2 uses `Image.thumbnail` (which calls `draft()`), and w3 uses `imagehash.phash`. |
| `opencv` / `opencv-mp` | `cv2.imdecode`/`imread` (EXIF orientation off, as PIL), `cv2.resize(INTER_LINEAR)`, `cvtColor`, `imencode`. w3 uses `cv2.img_hash.pHash` (opencv-contrib). Workers call `cv2.setNumThreads(1)`. |
| `torchvision` | A `Dataset` + `DataLoader(batch_size=64, num_workers=N)` (0 workers at 1 thread), `torchvision.io.decode_image`, transforms v2 `Resize(antialias=True)`/`Grayscale`, `encode_jpeg`. |
| `daft` | The native runner (`set_runner_native(num_threads=N)`), each frame split into 64-row partitions (`into_batches(64)`), with `decode_image`, `resize`, `convert_image`, `crop`, `image_hash`, and `download` for paths. w3 groups with Daft's `groupby`. A step Daft has no function for is a `@daft.func`, as its users write it: prep's aspect-keeping resize, crop and normalisation (PIL inside), and curate's brightness and blur score (NumPy inside, on a BT.601 gray). |
| `hf-datasets` | A memory-mapped `Dataset` with an `Image()` feature and `map(batched=True, num_proc=N)` calling PIL ([`bench/hf.py`](bench/hf.py), the same call as the workflows'), its output written to memory-mapped cache files, caching disabled. w3 groups with `to_polars()`. w4 returns raw bytes and a shape, which avoids the per-element NumPy formatter. |

`pil` and `opencv` run at 1 thread only (a loop is one process), and `pil-mp`
and `opencv-mp` at all cores only (a pool of one is the loop plus overhead), so
each library's 1-thread and N-thread rows are the loop and the pool.

The workflows (prep, curate, crops; [`bench/prep.py`](bench/prep.py),
[`bench/curate.py`](bench/curate.py), [`bench/crops.py`](bench/crops.py)) use
the same libraries with these differences:

- **HF `datasets`**: one `map` call, [`bench/hf.py`](bench/hf.py). Its output
  goes to Arrow cache files in the job's temporary directory and is
  memory-mapped back (`keep_in_memory` left at its default, `False`), with
  `batch_size` and `writer_batch_size` at 64 rows (16 images for crops)
  rather than 1000, which the docs call "expensive if you are storing
  images". The output column is read with one slice,
  `with_format("numpy")[:]`, since `ds["x"]` is a lazy `Column`. With
  `keep_in_memory=True`, as before, each worker held its share of the output
  in memory and sent it back to the parent. One prep run then peaked at
  20.6 GiB of summed RSS (workers 19.2 GiB, parent 8.2 GiB) and took 11.3 s.
  It now takes 1.8 s and peaks at 12.1 GiB. Over a warm-up and 3 runs, the
  old call passed the 24 GiB cap on prep and crops.
- **Daft**: each frame is split into 64-row partitions with
  `into_batches(64)`. A frame built in memory is otherwise one partition,
  and `into_partitions` is a no-op on the native runner. That single
  partition ran prep 4x slower, and on crops it decoded every object's
  image before resizing any (its bytes cell passed the cap). The output is
  a fixed-shape tensor column, read with pyarrow's `to_numpy_ndarray()`.
  `@daft.func` keeps Daft's default `use_process`.
- **torchvision**: `DataLoader(batch_size=64, num_workers=N)` (16 images for
  crops), `fork` workers, `decode_image` and v2 transforms.
  `persistent_workers` and `pin_memory` stay off: one pass over the data, no
  GPU.

**Not applicable**, rather than replaced with something else:

| Library | Workload | Why |
|---|---|---|
| torchvision | w3 | No perceptual hash. A torchvision user would call imagehash on PIL images, which is the PIL row. |
| Daft | w2 | `resize()` takes a literal width and height, so it cannot keep each image's aspect ratio, and `encode_image()` has no JPEG quality setting. |
| Daft | w4 | `resize()` takes literal sizes. A per-row size needs a Python UDF around PIL, which is the PIL row. |
| Ray Data | all | Not run. A Ray cluster on a 4-core box adds a scheduler, an object store and per-task overhead that would dominate these workloads, and installing and tuning it fairly is a project of its own. |

### Correctness parity

`tests/test_parity.py` runs every applicable (library, workload, source) on a
40-image sample and compares it with the PIL reference. The sample holds all 10
single-channel images and 4 repeated images, so w3 has groups to find. Each
tolerance in [`bench/parity.py`](bench/parity.py) sits just above the measured
difference and states where the difference comes from. A wrong size or channel
count fails as a shape mismatch, and a flipped or un-grayed image moves the
mean by tens of levels, far above any bound. The measured differences are in
[`results/parity.json`](results/parity.json):

| Library | Measured against PIL (w1/w4: pixel levels, w2: decoded JPEG levels) | Why |
|---|---|---|
| polars-cv (all three) | w1 mean 0.17 (max 2); w2 mean 2.0, same sizes; w4 mean 0.16 (max 2); w3 within 0.15 bits of imagehash (max 2), same duplicate groups | Another JPEG decoder and encoder; the same area-weighted bilinear and BT.601 gray; the engine's own grayscale and Lanczos resize before the DCT |
| torchvision | w1 mean 0.66 (max 2); w2 mean 0.03; w4 mean 0.00 (max 1) | Antialiased bilinear with other rounding; libjpeg-turbo on both sides |
| OpenCV | w1 mean 4.2 (max 127); w2 mean 5.7; w4 mean 4.8 (max 136); w3 same sizes, same groups | `INTER_LINEAR` does not antialias when downscaling |
| Daft | w1 mean 1.2 (max 23); w3 within 0.5 bits of imagehash, same groups | Its resize filter support differs |
| PIL loop/pool, HF datasets | exact | They are the reference code |

The workflows are held to their PIL implementation the same way, on their own
samples (40 images for prep, 90 for curate including 30 injected copies, 110
objects for crops). prep and crops in 8-bit levels; curate's hash in bits:

| Library | prep: mean / max | crops: mean / worst crop's mean | curate: pHash bits, mean / max | Why |
|---|---|---|---|---|
| polars-cv | 0.18 / 2 | 0.12 / 0.22 | 0.13 / 2, same duplicate pairs | Its own JPEG decoder; the same antialiased bilinear |
| torchvision | 0.002 / 1 | 0.07 / 0.23 | n/a | Its own rounding of the antialiased bilinear |
| Daft | 0.01 / 2 | 0.17 / 0.21 | 0.84 / 4, one duplicate pair differs | Its own JPEG decoder; its pHash downscales the image differently from Pillow |
| OpenCV | 1.27 / 60 | 0.98 / 5.4 | its own pHash, not comparable | `INTER_AREA` is a box filter, not a widened bilinear |

Brightness and the blur score agree with PIL within 0.06 levels and 0.1% for
every library. A library whose pHash bits differ from imagehash's is scored by
its recall of the injected duplicates instead (the curate results table).

OpenCV's pHash, and polars-cv's before 0.38, are not bit compatible with
imagehash (about 32 differing bits, i.e. uncorrelated), so their bits are not
compared. The duplicate groups are, and must match. From 0.38 polars-cv
computes imagehash's algorithm, and its bits are held to it (mean at most 0.5,
max 3); the installed version decides which bound applies.

### Measurement

- **Process per cell.** Each (workload, library, threads, source) cell runs in a
  fresh interpreter. `POLARS_MAX_THREADS`, `OMP_NUM_THREADS`, `MKL_NUM_THREADS`,
  `OPENBLAS_NUM_THREADS`, `NUMEXPR_NUM_THREADS`, `RAYON_NUM_THREADS`,
  `DAFT_NUM_THREADS` and `VIPS_CONCURRENCY` are set to the thread count before
  anything is imported. Each library also gets its own setting: the Daft runner's
  `num_threads`, `torch.set_num_threads`, the pool, DataLoader or `num_proc`
  size, and `cv2.setNumThreads(1)`.
- **Time.** Setup (loading inputs into the library's container) is untimed. Then
  come 1 warmup run and 5 timed runs of the whole job, from inputs to a
  materialised result. That includes starting any process pool, as a one-shot
  batch job would. Reported: the median, the IQR (Q1–Q3 of the 5 runs), and
  images/s = N / median.
- **Memory guard.** Every 0.25 s, a cell is killed and recorded as
  `memory-limit` if its process tree passes `--mem-limit-gib`, or if the
  machine's free memory falls below `--min-free-pct` (20% by default),
  whatever holds it. A run stops rather than start a cell with less than
  `--start-free-pct` (50%) free. This fails the cell alone, instead of the
  kernel killing other processes or hanging. The 50k run used a 12 GiB cap
  on a 15.7 GiB machine.
- **Memory.** Peak memory of the process plus all its workers, sampled every
  50 ms during the timed runs. On Linux it is **PSS**, from
  `/proc/<pid>/smaps_rollup`: a shared page is split between the processes
  that map it, so forked workers are not charged for the parent's memory once
  each, as summed RSS would charge them. macOS has no PSS. There it is the
  **physical footprint** (`proc_pid_rusage`): each process's private memory,
  compressed pages included, the figure macOS itself acts on when memory runs
  short. RSS would leave the compressed pages out. Each cell also records its
  baseline (after imports and input loading) and the amount the job added.
- **Environment.** The M4 Max runs are described with their results, and
  their results files record it. The older runs: 4 vCPUs (Intel Xeon @ 2.80GHz), 15.7 GiB,
  Linux 6.18, Python 3.12.3, polars 2.0.0, Pillow 12.3.0, OpenCV 5.0.0
  (contrib), torch 2.14.1, torchvision 0.29.1, Daft 0.7.26, datasets 5.1.0,
  imagehash 4.3.2, polars-cv 0.38.0 (see above), commit `49c4cec`. A
  container restart stopped the 5k run after 91 of its 160 cells; the rest
  ran on the same hardware, wheel and data, and `coco-5k.json` records each
  part's environment under `resumed_environments`.
- **Every results file** has an `environment` block with the CPU
  model and count, memory, OS, Python, the installed version of every library,
  the same from `uv.lock`, the git commit and a timestamp.

## Caveats

- **Two machines, and the ranking moved between them.** The current numbers
  are from a 14-core Apple M4 Max laptop in use, the older w1–w4 tables from
  a 4-vCPU cloud container (Intel Xeon @ 2.80GHz, 15 GiB). On 4 cores
  polars-cv led w1 and w4; on 14, OpenCV's pools do. Neither need hold on
  another core count or OS. The laptop's other processes moved some cells by
  up to 2x, which the best of two runs reduces but cannot rule out.
- **OpenCV does less work in w1, w2 and w4.** `INTER_LINEAR` samples 2×2 pixels
  without antialiasing when downscaling, which is cheaper and visibly aliased
  (mean difference 4–6 levels against ~0.2 for polars-cv). `INTER_AREA` would
  be the like-for-like choice and is slower: 1.65 ms against 0.39 ms for a
  640→256 resize, single thread. The bilinear filter was pinned for
  everyone, so OpenCV runs its own bilinear.
- **pHash differs by library.** imagehash, Daft and polars-cv 0.38 agree to
  within a bit or two. OpenCV's hash is another pHash variant, and its bits
  are not comparable with imagehash's.
- **w2 for polars-cv uses a full decode.** Pillow's `thumbnail()` keeps a full
  JPEG decode at these sizes (`reducing_gap=2`), so polars-cv runs without
  `decode_max_size=` (then spelled `.thumbnail()`), which would decode at half
  scale and do less work. That
  makes polars-cv's w2 numbers conservative.
- **A release, not the checkout.** These numbers measure 0.38.0 (see the
  top of this page). A change on `main` after it is not measured until it is
  released.
