# polars-cv vs PIL, OpenCV, torchvision (CPU and GPU), Daft and Hugging Face datasets

A reproducible comparison on COCO val2017: three whole-job workflows (ML
preprocessing, dataset curation, object crops) and four single-operation
workloads, twelve implementations, up to three input sources, one thread and
all cores. Every implementation is held to the PIL reference by parity tests
before anything is timed, and every number below comes from `results/*.json`,
which also records the hardware and every library version.

This directory is its own uv project. It benchmarks the **published**
`polars-cv` wheel (pinned in `pyproject.toml`), which is what users install,
not the local checkout. The regression suite that measures the checkout lives
in [`polars-cv/benchmarks/`](../polars-cv/benchmarks/).

The pin is polars-cv `0.44.0`, with every competitor at its current release.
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

Apple M4 Max (14 cores, 32-core GPU), macOS, on AC power, 2026-12-26. polars 2.2.0, torch
2.15.0 / torchvision 0.29.2, opencv-contrib 5.1.0, Pillow 13.0.0, datasets
5.2.0, daft 0.7.26. All 14 threads, files in the page cache. Each cell is the
median of 3 runs after a warm-up, and the faster of two such runs, which are 1%
apart in the median and 10% at most. Raw cells:
[`results/workflows-m4max.json`](results/workflows-m4max.json), which records this
paragraph's facts in its `environment` block and each cell's other run.

polars-cv here is a **development build**: a `maturin build --release` wheel of
`main` at `00b876f5`, after 0.44.0. The published 0.44.0 runs these jobs at about
half the speed. Streaming means `polars_cv.StreamingEngine()`, Polars' streaming
engine with 12 images to a morsel, as polars-cv's guide advises; 0.44.0 and
earlier do not have it and run `engine="streaming"`.

macOS is the reference platform for these numbers. It has no PSS, so the
summed RSS of a worker pool counts shared pages once per worker. Memory is left
out here; a fair memory comparison needs a Linux run. Every cell finished under
the 24 GiB cap on summed RSS.

**prep**, images/s:

| Library | path | bytes | parquet |
|---|---:|---:|---:|
| polars-cv, in-memory | 7,371 | 10,757 | 10,107 |
| polars-cv, streaming | **9,132** | **11,554** | **11,212** |
| polars-cv, streaming, no row pool | 8,773 | 11,316 | 11,048 |
| torchvision `DataLoader`, CPU | 3,683 | 3,777 | 3,400 |
| torchvision, GPU | 2,130 | 1,988 | 1,951 |
| OpenCV, threads | 2,860 | 3,100 | 2,987 |
| OpenCV, processes | 1,831 | 1,922 | 1,796 |
| PIL, processes | 1,920 | 2,014 | 1,870 |
| Daft | 1,154 | 1,210 | 1,213 |
| HF datasets | 2,752 | 2,761 | 2,689 |

**curate**, images/s (duplicate recall against the 250 injected copies,
precision 1.0 for all):

| Library | path | bytes | recall |
|---|---:|---:|---:|
| polars-cv, in-memory | 4,569 | 10,439 | 0.73 |
| polars-cv, streaming | **8,963** | **11,305** | 0.73 |
| polars-cv, streaming, no row pool | 9,418 | 11,267 | 0.73 |
| torchvision `DataLoader`, CPU | n/a | n/a |  |
| torchvision, GPU | n/a | n/a |  |
| OpenCV, threads | 4,039 | 4,855 | 0.69 |
| OpenCV, processes | 5,509 | 5,803 | 0.69 |
| PIL, processes | 3,139 | 3,390 | 0.73 |
| Daft | 1,853 | 2,300 | 0.74 |
| HF datasets | 3,109 | 3,064 | 0.73 |

**crops**, objects/s:

| Library | path | bytes |
|---|---:|---:|
| polars-cv, in-memory | **48,191** | 56,517 |
| polars-cv, streaming | 47,894 | **58,047** |
| polars-cv, streaming, no row pool | 47,389 | 58,616 |
| torchvision `DataLoader`, CPU | 9,910 | 10,124 |
| torchvision, GPU | 6,453 | 6,042 |
| OpenCV, threads | 18,112 | 19,921 |
| OpenCV, processes | 15,054 | 15,805 |
| PIL, processes | 15,457 | 15,794 |
| Daft | 3,288 | 4,539 |
| HF datasets | 9,717 | 9,803 |

**What these say**

- **prep.** polars-cv is 2.5x torchvision's `DataLoader` from a directory of JPEGs,
  3.1x from bytes in memory and 3.3x from Parquet, where it reads the file and
  preprocesses in one query, with no worker processes to feed. Its streaming engine
  leads its in-memory one by 7-24%.
- **curate.** polars-cv streaming is 1.6x OpenCV's process pool from files and 1.9x from
  bytes. One decode feeds its blur, brightness and pHash (a multi-output sink).
  OpenCV's own pHash is cheaper than imagehash's algorithm, and it finds 6% fewer
  of the injected duplicates. From files the in-memory engine is half as fast as
  streaming.
- **crops.** polars-cv is 2.7-2.9x OpenCV's thread pool and 4.9-5.7x torchvision. `crops()`
  decodes each image once for all its objects.
- **torchvision on the GPU** is slower than on the CPU: see [On the GPU](#on-the-gpu).
- **HF `datasets`** runs PIL in `num_proc` worker processes. It is 37-44%
  ahead of the PIL and OpenCV process pools on prep, 1-10% behind the PIL
  pool on curate, and 2-3% behind torchvision on crops.
- **Daft** is slowest throughout. Its decode, crop, fixed-size resize and
  pHash are native; prep's aspect-keeping resize and normalisation and
  curate's brightness and blur score are `@daft.func`s, as a Daft user writes
  them. In crops it decodes per object.

## Single-operation workloads (w1–w4)

Apple M4 Max (14 cores), macOS, on AC power, 2026-12-26: the machine,
library versions and polars-cv development build of the workflows above.
COCO val2017, 5,000 images, all 14 threads. Each cell is the median of 5 runs
after a warm-up, and the faster of two such runs. They are 1% apart in the median
and 12% at most, but for polars-cv's thumbnails from paths, where the first run was
22-29% slower than the second; a third one agreed with the second. Peak memory is
the physical footprint of the process and its workers: their private memory,
compressed pages included. macOS has no PSS, so these figures are not comparable
with the Linux tables further down. Raw cells:
[`results/w1-w4-m4max.json`](results/w1-w4-m4max.json).

polars-cv runs twice where a workload resizes (w1, w2, w4). Its default
`"bilinear"` filter antialiases when it shrinks, as PIL does, which is what
the parity tests hold every library to. OpenCV has no antialiased bilinear:
`INTER_LINEAR` interpolates between neighbouring pixels without
antialiasing, and `INTER_AREA` is a box average. So
`polars-cv-streaming-linear-resize` resizes with `filter="linear"`,
OpenCV's `INTER_LINEAR`, for the like-for-like comparison with OpenCV. w3
has no resize and runs once.

![Throughput per workload at 14 threads, from file paths](results/summary.svg)

| Workload (5,000 images, from paths) | polars-cv eager / streaming | polars-cv, linear resize | Best other | Next best | polars-cv peak memory |
|---|---:|---:|---:|---:|---:|
| **w1** decode → 224² → gray → numpy | 11,517 / 11,994 | **13,601** | OpenCV processes 6,580 | OpenCV threads 6,454 | 751–819 MiB (OpenCV threads 690, torchvision 1,190) |
| **w2** thumbnail → JPEG | 8,666 / 11,789 | **12,978** | OpenCV processes 6,521 | OpenCV threads 6,168 | 346–426 MiB (OpenCV threads 211, torchvision 933) |
| **w3** size + pHash → duplicate groups | 9,073 / **13,919** |  | OpenCV processes 7,001 | OpenCV threads 6,619 | 216–325 MiB (OpenCV threads 142) |
| **w4** per-row crop + resize | 14,464 / 14,169 | **16,065** | OpenCV threads 6,577 | OpenCV processes 6,246 | 874–928 MiB (OpenCV threads 714, torchvision 2,645) |

**What these say**

- **polars-cv leads all four**, from paths by 1.8-2.2x over the best other library, from
  bytes by 1.9-2.4x. Most of that is its JPEG decode, about twice as fast as
  libjpeg-turbo's on Apple silicon, and on x86-64 with AVX2
  (`results/codecs-xeon6240.json`). Other processors have a slower one, so expect
  less there.
- **Resizing as OpenCV does** is another 10-19% faster than the antialiased
  default, which reads every source pixel under a widened filter.
- **Streaming or in memory**: streaming is level with or ahead of the in-memory
  engine, most of all from paths, where w3 runs 1.5x as fast.
- **Memory**: from paths OpenCV's thread pool has the smallest footprint, and
  polars-cv comes next. Process pools pay for each worker's copy of what it touches,
  and HF `datasets` and Daft the most.
- **polars-cv's own pool** (`polars-cv-streaming-nopool` turns it off): within
  2% of `polars-cv-streaming` on every workload.

<details>
<summary>Full tables (M4 Max, 14 threads)</summary>

#### coco-5k, w1, bytes source

| library | 14 thr img/s (IQR) | 14 thr peak MiB |
|---|---:|---:|
| polars-cv-eager | 13,720 (13,615–13,778) | 2,346 |
| polars-cv-streaming | 15,308 (15,042–15,523) | 2,419 |
| polars-cv-streaming-nopool | 15,124 (14,819–15,364) | 2,301 |
| polars-cv-streaming-linear-resize | 17,961 (17,675–18,226) | 2,400 |
| pil-mp | 4,992 (4,950–5,005) | 3,131 |
| opencv-mp | 7,313 (7,153–7,354) | 2,867 |
| opencv-threads | 7,920 (7,891–7,978) | 1,494 |
| torchvision | 5,878 (5,822–5,884) | 2,851 |
| torchvision-mps | 2,183 (2,161–2,209) | 3,295 |
| daft | 3,961 (3,893–3,983) | 5,374 |
| hf-datasets | 4,037 (3,888–4,041) | 10,012 |

#### coco-5k, w2, bytes source

| library | 14 thr img/s (IQR) | 14 thr peak MiB |
|---|---:|---:|
| polars-cv-eager | 14,213 (14,007–14,275) | 1,920 |
| polars-cv-streaming | 15,339 (15,294–15,361) | 2,009 |
| polars-cv-streaming-nopool | 15,315 (15,171–15,401) | 1,894 |
| polars-cv-streaming-linear-resize | 17,774 (17,576–17,906) | 2,016 |
| pil-mp | 4,737 (4,666–4,776) | 2,353 |
| opencv-mp | 7,568 (7,501–7,709) | 2,074 |
| opencv-threads | 7,454 (7,433–7,489) | 1,028 |
| torchvision | 5,774 (5,579–5,972) | 2,573 |
| torchvision-mps | 1,836 (1,831–1,837) | 2,214 |
| daft | n/a | — |
| hf-datasets | 4,218 (4,190–4,265) | 8,041 |

#### coco-5k, w3, bytes source

| library | 14 thr img/s (IQR) | 14 thr peak MiB |
|---|---:|---:|
| polars-cv-eager | 18,550 (17,964–18,686) | 1,818 |
| polars-cv-streaming | 19,198 (19,023–19,328) | 1,941 |
| polars-cv-streaming-nopool | 18,843 (18,834–18,982) | 1,826 |
| pil-mp | 4,598 (4,567–4,621) | 2,619 |
| opencv-mp | 8,398 (8,396–8,500) | 1,968 |
| opencv-threads | 8,215 (8,130–8,260) | 960 |
| torchvision | n/a | — |
| torchvision-mps | n/a | — |
| daft | 5,187 (5,150–5,235) | 5,137 |
| hf-datasets | 4,038 (3,976–4,058) | 7,902 |

#### coco-5k, w4, bytes source

| library | 14 thr img/s (IQR) | 14 thr peak MiB |
|---|---:|---:|
| polars-cv-eager | 19,368 (18,946–19,540) | 2,507 |
| polars-cv-streaming | 18,971 (18,491–18,991) | 2,553 |
| polars-cv-streaming-nopool | 18,845 (18,705–18,895) | 2,430 |
| polars-cv-streaming-linear-resize | 22,640 (22,242–22,987) | 2,536 |
| pil-mp | 5,352 (5,290–5,420) | 3,856 |
| opencv-mp | 6,871 (6,824–7,001) | 3,774 |
| opencv-threads | 8,076 (8,054–8,181) | 1,504 |
| torchvision | 4,737 (4,717–4,741) | 4,446 |
| torchvision-mps | 2,139 (2,120–2,145) | 2,089 |
| daft | n/a | — |
| hf-datasets | 4,675 (4,670–4,682) | 8,635 |

#### coco-5k, w1, path source

| library | 14 thr img/s (IQR) | 14 thr peak MiB |
|---|---:|---:|
| polars-cv-eager | 11,517 (11,492–11,613) | 751 |
| polars-cv-streaming | 11,994 (11,775–12,363) | 819 |
| polars-cv-streaming-nopool | 11,886 (11,782–12,197) | 715 |
| polars-cv-streaming-linear-resize | 13,601 (13,244–13,700) | 805 |
| pil-mp | 4,587 (4,569–4,644) | 1,408 |
| opencv-mp | 6,580 (6,516–6,599) | 1,124 |
| opencv-threads | 6,454 (6,433–6,500) | 690 |
| torchvision | 5,477 (5,476–5,517) | 1,190 |
| torchvision-mps | 2,411 (2,401–2,419) | 2,492 |
| daft | 2,511 (2,510–2,539) | 3,685 |
| hf-datasets | 3,965 (3,841–3,986) | 5,595 |

#### coco-5k, w2, path source

| library | 14 thr img/s (IQR) | 14 thr peak MiB |
|---|---:|---:|
| polars-cv-eager | 8,666 (8,610–8,739) | 346 |
| polars-cv-streaming | 11,789 (11,757–11,836) | 426 |
| polars-cv-streaming-nopool | 11,623 (11,516–11,718) | 317 |
| polars-cv-streaming-linear-resize | 12,978 (12,876–13,078) | 424 |
| pil-mp | 4,390 (4,390–4,404) | 710 |
| opencv-mp | 6,521 (6,500–6,551) | 433 |
| opencv-threads | 6,168 (6,141–6,204) | 211 |
| torchvision | 5,539 (5,518–5,544) | 933 |
| torchvision-mps | 1,855 (1,846–1,869) | 1,435 |
| daft | n/a | — |
| hf-datasets | 4,193 (4,159–4,203) | 3,554 |

#### coco-5k, w3, path source

| library | 14 thr img/s (IQR) | 14 thr peak MiB |
|---|---:|---:|
| polars-cv-eager | 9,073 (9,044–9,093) | 216 |
| polars-cv-streaming | 13,919 (13,845–13,931) | 325 |
| polars-cv-streaming-nopool | 13,711 (13,685–13,765) | 234 |
| pil-mp | 4,112 (4,068–4,115) | 978 |
| opencv-mp | 7,001 (6,986–7,051) | 325 |
| opencv-threads | 6,619 (6,605–6,660) | 142 |
| torchvision | n/a | — |
| torchvision-mps | n/a | — |
| daft | 3,062 (3,053–3,077) | 3,168 |
| hf-datasets | 4,099 (4,055–4,152) | 3,644 |

#### coco-5k, w4, path source

| library | 14 thr img/s (IQR) | 14 thr peak MiB |
|---|---:|---:|
| polars-cv-eager | 14,464 (14,306–14,489) | 874 |
| polars-cv-streaming | 14,169 (14,019–14,273) | 928 |
| polars-cv-streaming-nopool | 14,177 (13,952–14,205) | 827 |
| polars-cv-streaming-linear-resize | 16,065 (15,902–16,198) | 915 |
| pil-mp | 4,984 (4,982–4,988) | 2,139 |
| opencv-mp | 6,246 (6,207–6,302) | 1,874 |
| opencv-threads | 6,577 (6,563–6,582) | 714 |
| torchvision | 4,458 (4,422–4,502) | 2,645 |
| torchvision-mps | 2,360 (2,346–2,371) | 1,326 |
| daft | n/a | — |
| hf-datasets | 4,677 (4,598–4,690) | 5,028 |

</details>

Charts: [throughput, 5k, paths](results/throughput-coco-5k-path.svg) ·
[throughput, 5k, bytes](results/throughput-coco-5k-bytes.svg)

### On the GPU

polars-cv has no GPU support. `torchvision-mps` shows what a GPU does for the same
jobs: torchvision's own functions on the M4 Max's 32-core GPU, through PyTorch's
Metal backend ([`bench/mps.py`](bench/mps.py)).

It is slower than torchvision on the CPU in all five jobs it can do, at 32-53% of its
speed in w1, w2 and w4 and 53-65% in prep and crops. torchvision decodes JPEGs on a
GPU only with CUDA, so here the CPU does that, which is most of the work, and
encodes w2's thumbnails. And the images differ in size, so each goes to the GPU on
its own. This arrangement was the fastest of seven that were tried, with threads or
worker processes for the decode, and with images of one size stacked or not.

Without the decode a GPU has more of the work: 1,000 COCO photos cut to 448x448, all
in memory as one array, images/s
([`bench/decoded.py`](bench/decoded.py), [`results/decoded-m4max.json`](results/decoded-m4max.json)):

| Operation | polars-cv, CPU | torchvision, CPU | torchvision, GPU | the same, staying on the GPU |
|---|---:|---:|---:|---:|
| normalise: uint8 to float32, ImageNet mean and std, channels first | **14,866** | 12,630 | 6,845 | 9,638 |
| resize to 224x224, antialiased bilinear | **53,139** | 10,756 | 12,101 | 13,572 |
| resize to 224x224, bilinear, not antialiased | **89,960** | 13,482 | 29,263 | 40,125 |
| rotate by 30 degrees, bilinear | **20,616** | 4,987 | 13,629 | 17,454 |
| Gaussian blur, sigma 2 | **11,397** | 273 | 5,709 | 6,282 |
| blur, antialiased resize, normalise | **8,637** | 273 | 3,529 | 3,795 |

polars-cv's rows come out as views (`tensor`, `numpy_from_column`) and are stacked. The
GPU column has the copies there and back; the last one leaves them out, as for a
model on the same GPU. The outputs are at most a level apart. torchvision's CPU
column is the faster of an image per thread and batches on PyTorch's own threads.
Its blur is a full 13x13 convolution there, where polars-cv runs two passes.

- The GPU beats torchvision on the CPU at everything but normalising.
- polars-cv on the CPU is ahead of both at all six, and of the GPU even where the
  photos start and stay there.
- This says how good torchvision's Metal support is, not what a GPU can do. An NVIDIA
  GPU also decodes JPEGs (nvJPEG, through torchvision or DALI) and is likely to do much
  better. It is not measured on this machine.

On Linux with an NVIDIA GPU `run.py` also has `torchvision-cuda` and, with the results
left on the GPU, `torchvision-cuda-resident` ([`bench/cuda.py`](bench/cuda.py)).
`BENCH_CUDA_DECODE=gpu` has nvJPEG decode, `BENCH_CUDA_PROCESSES` and `BENCH_CUDA_BATCH`
set how many processes share the GPU and the batch size, and `python -m bench.dali_prep`
runs prep on NVIDIA DALI, which is not in `uv.lock`: `uv pip install
nvidia-dali-cuda130`. What a Xeon Gold 6240 and an RTX 2080 Ti gave is in
`results/*-xeon6240*.json`, not in the tables here: three builds of polars-cv against one
another and against these libraries, on 16 cores, one core and the whole machine.
The build called `perf/x86-64` had one change that was left out afterwards: it cleared
buffers of 8 MB or more itself, which had `sharpen` and `convolve2d` of 1024-pixel images
1.4x to 1.6x as fast.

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
| **w2** thumbnails | decode → fit in 256×256, keep aspect, never upscale (bilinear) → JPEG quality 85, colour at half the resolution (4:2:0; polars-cv 0.44.0 and earlier: in full) | N JPEG byte strings |
| **w3** dataset QA | width, height, channels and a 64-bit pHash per image → group equal hashes | a per-image table and the duplicate groups |
| **w4** per-row crop | crop a box and resize to a size, both read per row from columns (bilinear) | N arrays of varying shape |

### Implementations

Each library does the work the way someone who knows it would write it. The
code is in [`bench/workloads.py`](bench/workloads.py).

| Library | How |
|---|---|
| `polars-cv-eager` | `Pipeline` → `.cv.pipe(...).sink(...)` in `df.lazy()...collect(engine="in-memory")`. Pixels come out through the `tensor` sink and `numpy_from_column`, a view per row; w1 and prep stack them into the one array. w2 and w3 read width, height and channels with one header read (`.cv.image_info()`), and w3 groups with `group_by`. w4's crop box and size are `pl.col(...)` parameters. |
| `polars-cv-streaming` | The same queries, `collect(engine=polars_cv.StreamingEngine())`: Polars' streaming engine with 12 images to a morsel. `engine="streaming"` on polars-cv 0.44.0 and earlier, which do not have it. |
| `polars-cv-streaming-linear-resize` | The streaming queries of w1, w2 and w4 with `resize(..., filter="linear")`: bilinear without antialiasing, OpenCV's `INTER_LINEAR`. Only on the workloads that resize, and on a polars-cv that has `filter="linear"` (after 0.42.0). |
| `polars-cv-streaming-nopool` | The same streaming queries with `polars_cv.set_row_parallelism(False)`, so each plugin call runs its rows on the thread polars called it on and the morsels are the only parallelism. polars-cv 0.38 or newer (N/A before). |
| `pil` / `pil-mp` | A loop over `Image.open`. `-mp` is a `fork` `multiprocessing.Pool` sent indices, with the inputs inherited through the fork, so only results are pickled. w2 uses `Image.thumbnail` (which calls `draft()`), and w3 uses `imagehash.phash`. |
| `opencv` / `opencv-mp` | `cv2.imdecode`/`imread` (EXIF orientation off, as PIL), `cv2.resize(INTER_LINEAR)`, `cvtColor`, `imencode`. w3 uses `cv2.img_hash.pHash` (opencv-contrib). Workers call `cv2.setNumThreads(1)`. |
| `torchvision` | A `Dataset` + `DataLoader(batch_size=64, num_workers=N)` (0 workers at 1 thread), `torchvision.io.decode_image`, transforms v2 `Resize(antialias=True)`/`Grayscale`, `encode_jpeg`. |
| `torchvision-mps` | The CPU decodes in a thread pool (`decode_image`), and each image is copied to Apple's GPU, where v2's `resize`, `resized_crop` and `center_crop` run on it in float32; what follows, and the copy back, takes 64 images together. w2 encodes on the CPU (`encode_jpeg`). |
| `torchvision-cuda` | The same jobs on an NVIDIA GPU, in 8 processes that share it (16 for crops), each with its part of the images and of the threads: one alone, held by Python's lock, left the GPU half idle. 16 or 32 images go to a batch, whichever is faster for the job. The CPU decodes in the processes' threads, which also copy each image to the GPU, and encodes w2's thumbnails; results come back through page-locked buffers that are used in turn, straight into one array that the processes share. nvJPEG can do both (`BENCH_CUDA_DECODE=gpu`, `BENCH_CUDA_ENCODE=gpu`): its pixels are up to 3 levels from libjpeg-turbo's, and it stores colour in full. |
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
  `persistent_workers` and `pin_memory` stay off: one pass over the data, and no
  GPU to pin it for (`torchvision-mps` shares the CPU's memory).

**Not applicable**, rather than replaced with something else:

| Library | Workload | Why |
|---|---|---|
| torchvision, on either | w3, curate | No perceptual hash. A torchvision user would call imagehash on PIL images, which is the PIL row. |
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
| polars-cv (eager, streaming, nopool) | w1 mean 0.15 (max 2); w2 mean 1.1, same sizes; w4 mean 0.15 (max 1); w3 within 0.15 bits of imagehash (max 2), same duplicate groups | libjpeg-turbo's pixels; another JPEG encoder; the same area-weighted bilinear and BT.601 gray; the engine's own grayscale and Lanczos resize before the DCT |
| polars-cv, linear resize | w1 mean 4.2 (max 127); w2 mean 5.6; w4 mean 4.8 (max 136) | `filter="linear"` does not antialias when downscaling, as OpenCV's `INTER_LINEAR` |
| torchvision | w1 mean 0.66 (max 2); w2 mean 0.03; w4 mean 0.00 (max 1) | Antialiased bilinear with other rounding; libjpeg-turbo on both sides |
| torchvision, GPU | w1 mean 0.67 (max 2); w2 mean 0.80; w4 mean 0.14 (max 1) | Resized in float32 and rounded once, where PIL rounds after each pass |
| OpenCV | w1 mean 4.2 (max 126); w2 mean 5.7; w4 mean 4.8 (max 136); w3 same sizes, same groups | `INTER_LINEAR` does not antialias when downscaling |
| Daft | w1 mean 1.2 (max 23); w3 within 0.5 bits of imagehash, same groups | Its resize filter support differs |
| PIL loop/pool, HF datasets | exact | They are the reference code |

The workflows are held to their PIL implementation the same way, on their own
samples (40 images for prep, 90 for curate including 30 injected copies, 110
objects for crops). prep and crops in 8-bit levels; curate's hash in bits:

| Library | prep: mean / max | crops: mean / worst crop's mean | curate: pHash bits, mean / max | Why |
|---|---|---|---|---|
| polars-cv | 0.17 / 1 | 0.11 / 0.22 | 0.11 / 2, same duplicate pairs | The same antialiased bilinear, rounded differently |
| torchvision | 0.002 / 1 | 0.07 / 0.23 | n/a | Its own rounding of the antialiased bilinear |
| torchvision, GPU | 0.28 / 1 | 0.17 / 0.21 | n/a | Resized in float32, where PIL rounds after each pass |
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
  batch job would, with one exception: `torchvision-cuda`'s processes, which each
  set up PyTorch and the GPU, are started before the clock and stay (some 6 to 10 s).
  Reported: the median, the IQR (Q1–Q3 of the 5 runs), and images/s = N / median.
- **Memory guard.** Every 0.25 s, a cell is killed and recorded as
  `memory-limit` if its process tree passes `--mem-limit-gib`, or if the
  machine's free memory falls below `--min-free-pct` (20% by default),
  whatever holds it. A run stops rather than start a cell with less than
  `--start-free-pct` (50%) free. This fails the cell alone, instead of the
  kernel killing other processes or hanging. The 50k run used a 12 GiB cap
  on a 15.7 GiB machine.
- **Memory.** Peak memory of the process plus all its workers, sampled every
  50 ms during one more run after the timed ones: on Linux reading it holds up a
  process with gigabytes in small pages by 10% to 18%. (The results files of the
  M4 Max and of the older machine were made with the samples taken in the timed
  runs.) On Linux it is **PSS**, from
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

- **Two machines.** The current numbers are from a 14-core Apple M4 Max laptop
  in use, the older w1–w4 tables from a 4-vCPU cloud container (Intel Xeon @
  2.80GHz, 15 GiB) and a polars-cv from before most of its speed-ups. The current
  polars-cv on x86-64 is in `results/*-xeon6240*.json` alone. It has not been timed on
  an ARM server. The best of two runs reduces what the laptop's
  other processes do to a cell, but cannot rule it out.
- **OpenCV does less work in w1, w2 and w4.** `INTER_LINEAR` samples 2×2 pixels
  without antialiasing when downscaling, which is cheaper and visibly aliased
  (mean difference 4–6 levels against ~0.2 for polars-cv). `INTER_AREA` would
  be the like-for-like choice and is slower: 1.65 ms against 0.39 ms for a
  640→256 resize, single thread. The bilinear filter was pinned for
  everyone, so OpenCV runs its own bilinear, and polars-cv runs both: its
  antialiased default and `filter="linear"`, OpenCV's.
- **pHash differs by library.** imagehash, Daft and polars-cv 0.38 agree to
  within a bit or two. OpenCV's hash is another pHash variant, and its bits
  are not comparable with imagehash's.
- **w2 for polars-cv uses a full decode.** Pillow's `thumbnail()` keeps a full
  JPEG decode at these sizes (`reducing_gap=2`), so polars-cv runs without
  `decode_max_size=` (then spelled `.thumbnail()`), which would decode at half
  scale and do less work. That
  makes polars-cv's w2 numbers conservative.
- **A development build, not the release.** The M4 Max numbers are from `main`
  after 0.44.0 (see [Workflows](#workflows)). What `pip install` gives until the
  next release is about half as fast.
