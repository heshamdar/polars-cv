# AGENTS.md — Benchmarks (`polars-cv/benchmarks/`)

> Read the [root AGENTS.md](../../AGENTS.md) first for project-wide context.
> Update this file when you add new scenarios, frameworks, or change the benchmark harness.

> **Which benchmark tree?** This one measures the local checkout. The
> cross-library comparison of the *published* wheel is the separate uv project
> in [`benchmarks/`](../../benchmarks/README.md), which explains the split;
> do not restate it here.

## Purpose

This directory contains a comprehensive benchmarking suite for comparing polars-cv against other vision processing frameworks. The focus is on **batch preprocessing for inference** and **ETL workloads** — not training-time random augmentation.

## Scope

### What the benchmarks test:
- Batch image decoding and preprocessing
- Single operations (29 benchmarks: resize, grayscale, normalize, flip_horizontal, flip_vertical, crop_center, blur, threshold, rotate_90, rotate_45, invert, adjust_contrast, adjust_brightness, sharpen, pad, erode, dilate, histogram_equalize, canny, sobel_x, letterbox, adjust_gamma, to_hsv, laplacian, morphology_open, morphology_close, morphology_gradient, warp_affine, convolve2d_5x5). The authority is `get_single_op_benchmarks()` in `scenarios/single_ops.py`; `test_benchmark_list_is_current` pins this sentence to it.
- Multi-operation pipelines (light, medium, heavy), including detector
  letterboxing, document binarization, affine + photometric and edge-outline
  chains built from the newer ops
- Multi-branch workflows (`scenarios/workflows.py`): graphs that branch and
  rejoin — one decode feeding a tensor, a thumbnail and a statistic; unsharp
  masking; mask-gated statistics; mask → contours → areas — written once per
  library in its own idiom, from encoded bytes, and held to polars-cv's result
  by `tests/test_benchmark_workflows.py`
- End-to-end file-to-memory workflows
- Zero-copy ingestion performance
- The remote (`file_path`) fetch stage, against a loopback HTTP server —
  `scenarios/remote_source.py`. Every other scenario is handed bytes that are
  already in memory, so without this the `fetch.rs` / `cloud.rs` path that every
  `s3://`, `gs://`, `az://` and `http://` source goes through is unmeasured.

### What they do NOT test:
- Random augmentation (not supported by polars-cv)
- Training data loading with per-epoch variation
- GPU-based augmentation pipelines
- Real S3/GCS/Azure endpoints. Those need credentials and a bucket, so they
  cannot be a committed benchmark. `remote_source.py` measures the structure
  they share — one client built and one GET issued per file, windowed by
  `fetch::Fetcher` — with the wide-area latency removed, and can inject a
  synthetic latency (`--latency-ms`) when the point is to model the link.

## Directory Structure

```
benchmarks/
├── __init__.py
├── conftest.py                     # BenchmarkConfig, pytest CLI options
├── run_benchmarks.py               # CLI entry point
├── report.py                       # Saved run -> HTML comparison report (all arithmetic)
├── report_template.html            # The report page (draws what report.py computed)
├── inference_pipeline_comparison.py # Inference-focused comparisons
├── batch_throughput.py             # Batch decode/preprocess throughput benchmarks
├── plan_build.py                   # Time to build a pipeline (no execution)
├── plugin_overhead.py              # Per-call plugin/dispatch overhead measurement
├── ingestion_overhead.py           # Per-row source decode cost (list/array/raw/blob)
├── frameworks/                     # Framework adapters
│   ├── base.py                     # AbstractFrameworkAdapter
│   ├── polars_cv_adapter.py        # polars-cv (eager + streaming)
│   ├── opencv_adapter.py           # OpenCV adapter
│   ├── pillow_adapter.py           # PIL/Pillow adapter
│   ├── pyvips_adapter.py           # pyvips (libvips) adapter
│   └── torchvision_adapter.py      # torchvision (CPU + MPS)
├── scenarios/                      # Benchmark scenarios
│   ├── single_ops.py               # Individual operation benchmarks
│   ├── pipelines.py                # Multi-op pipeline benchmarks
│   ├── e2e_workflow.py             # End-to-end file-to-memory
│   ├── zero_copy_ingestion.py      # Zero-copy path benchmarks
│   ├── workflows.py                # Multi-branch workflows, one implementation per library
│   ├── remote_source.py            # Remote/cloud fetch path (loopback HTTP)
│   └── targeted.py                 # Geometry, tensor sinks, codecs, blob (direct, eager)
├── utils/                          # Shared utilities
│   ├── data_gen.py                 # Synthetic test data generation
│   ├── memory.py                   # Memory measurement
│   ├── results.py                  # Result formatting and comparison
│   ├── timing.py                   # Times one call, as every regression scenario reports it
│   └── validation.py               # Cross-framework result validation
├── regression/                     # Performance-regression harness (commit-to-commit)
│   ├── run_suite.py                # Run the regression suite
│   ├── compare.py                  # Compare runs / flag regressions
│   ├── selection.py                # `scenario[:glob]` selectors (--select)
│   ├── relevance.py                # Changed files -> selection (--changed)
│   ├── config.py                   # Regression thresholds + config
│   └── README.md                   # Regression framework docs
└── reports/                        # Dated benchmark runs + analysis writeups,
                                    # kept while they back an unreleased change
                                    # or a test; older ones are in git history
```

## Frameworks Compared

| Framework | Description |
|-----------|-------------|
| `polars-cv-eager` | polars-cv with standard `.collect()` |
| `polars-cv-streaming` | polars-cv with `.collect(engine="streaming")` |
| `opencv` | NumPy + OpenCV (industry standard baseline) |
| `pillow` | PIL/Pillow |
| `pyvips` | libvips through pyvips (demand-driven, tiled, threaded); operation cache disabled, every result materialised |
| `torchvision-cpu` | torchvision on CPU |
| `torchvision-mps` | torchvision on Apple Metal GPU |

## Running Benchmarks

```bash
cd polars-cv

# Install benchmark dependencies (bench is a [dependency-groups] group, NOT a
# [project.optional-dependencies] extra — `pip install ".[bench]"` installs
# nothing). Because bench is not a default group, run with `uv run --no-sync`
# below so uv does not re-sync and drop torch/torchvision.
uv sync --group bench --no-install-project

# Build the extension optimised (the suite refuses a debug build)
uv run --no-sync maturin develop --profile benchmark

# Run all benchmarks (must be `-m benchmarks.run_benchmarks`, not the script
# path, or the `benchmarks` package will not import)
uv run --no-sync python -m benchmarks.run_benchmarks

# Run specific scenario
uv run --no-sync python -m benchmarks.run_benchmarks --scenario single_ops

# Run specific frameworks (comma-separated)
uv run --no-sync python -m benchmarks.run_benchmarks --frameworks polars-cv-eager,opencv

# With validation (compare outputs against OpenCV reference)
uv run --no-sync python -m benchmarks.run_benchmarks --validate

# The comparison report: every scenario, all libraries, saved and rendered
uv run --no-sync python -m benchmarks.run_benchmarks \
    --sizes 256,512,1024 --counts 200 --warmup 2 --iterations 5 \
    --save-json run.json --html report.html
# Re-render a saved run (e.g. after changing the page)
uv run --no-sync python -m benchmarks.report run.json -o report.html

# Custom sizes and counts (comma-separated)
uv run --no-sync python -m benchmarks.run_benchmarks --counts 100,500 --sizes 256,512,1024
```

## Architecture

### Adapter Pattern

Each framework implements `BaseFrameworkAdapter` (in `frameworks/base.py`) which provides a consistent interface for:
- Single operations (benchmarks covering spatial, intensity, morphological, and edge detection operations)
- Pipeline execution (chained operations)
- End-to-end workflows (decode → process → encode)

New operations (rotate, erode, dilate, invert, contrast, brightness, sharpen, pad, histogram_equalize, canny, sobel) have default implementations that raise `NotImplementedError`. Adapters implement what their underlying framework supports; the benchmark runner catches errors for unsupported operations.

### BenchmarkConfig

Defined in `conftest.py`. Controls image counts, sizes, warmup/iterations, and output format. Can be configured via pytest CLI options (`--benchmark-counts`, `--benchmark-sizes`, etc.).

### Validation

`utils/validation.py` uses OpenCV as the reference implementation. Results are compared with configurable tolerance to verify correctness across frameworks.

## Adding a New Framework

1. Create `frameworks/<name>_adapter.py`
2. Implement `BaseFrameworkAdapter` (`frameworks/base.py`)
3. Register in `run_benchmarks.py`

## Adapter parity

A benchmark compares frameworks doing the *same* work.
`tests/test_benchmark_adapters.py` runs every single-op benchmark through the
OpenCV, Pillow and pyvips adapters and both polars-cv engines, and holds each pair to a
stated per-pixel tolerance — or lists the op as unsupported by that library,
whose adapter must then raise `NotImplementedError`. Adding a single-op
benchmark means adding its row there; an op missing from the tables fails.
Definitions a library has no call for (polars-cv's f32 contrast and brightness,
its rotation geometry) live once in `frameworks/base.py`. The torchvision
adapters are not covered: torch is not a dev dependency.

## Adding a New Scenario

1. Create `scenarios/<name>.py`
2. Define benchmark functions that accept adapters and config
3. Register in `run_benchmarks.py`
4. To make it selectable from the regression suite, add its name to
   `regression/config.py`'s `ALL_SCENARIOS`, a runner to
   `regression/run_suite.py`'s `_RUNNERS` and a case lister to
   `regression/selection.py`'s `_CASE_LISTS` (`None` if it runs as a whole) —
   both modules refuse to import while their keys differ from
   `ALL_SCENARIOS` — and point the relevant `regression/relevance.py` rules at
   it. Return
   `benchmarks.frameworks.BenchmarkResult` — a scenario with its own result type
   must convert at that branch (see `zero_copy_ingestion.to_suite_results`).
   `_run_once` rejects anything else, because appending a foreign record used to
   fail several frames later in `_aggregate_best`, naming a missing field rather
   than the scenario that produced it.
