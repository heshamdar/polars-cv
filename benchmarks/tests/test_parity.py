"""Every implementation computes what the PIL reference computes.

A benchmark is only a comparison if the libraries do the same work, so each
(library, workload) is run on a sample of COCO images, from both in-memory
bytes and file paths, and held to the PIL reference within the tolerance
``bench.parity.TOLERANCES`` documents for it. Resize kernels, JPEG decoders and
hash implementations differ between libraries, so the tolerances are not
zero. Each records why it is what it is, and the measured differences are
written to ``results/parity.json`` for the benchmark README.

A library that cannot do a workload raises ``NotApplicable`` with its reason.
It must never quietly run a different operation, so the N/A table is tested
too.

The sample is 40 images: the 10 single-channel images in val2017, 26 others,
and 4 of those repeated under new ids, so workload 3 has duplicate groups to
find.
"""

from __future__ import annotations

import json
import re
from typing import Any

import numpy as np
import polars as pl
import pytest

from bench import parity, prep, workloads
from bench.workloads import LIBRARIES, NOT_APPLICABLE, WORKLOADS, NotApplicable

REPORT: dict[str, dict] = {}


@pytest.fixture(scope="session")
def sample(manifest: pl.DataFrame) -> pl.DataFrame:
    gray = manifest.filter(pl.col("channels") == 1)
    color = manifest.filter(pl.col("channels") == 3).head(26)
    base = pl.concat([gray, color])
    dupes = base.slice(10, 4)
    return pl.concat([base, dupes]).drop("id").with_row_index("id")


@pytest.fixture(scope="session")
def curate_sample(curate_manifest: pl.DataFrame) -> pl.DataFrame:
    """30 injected copies (10 of each kind), their originals, and 30 images
    with no copy: duplicates to find and images that must stay apart."""
    copies = curate_manifest.filter(pl.col("dup_of").is_not_null()).head(30)
    originals = pl.col("id").is_in(copies["dup_of"].implode())
    return pl.concat(
        [
            curate_manifest.filter(originals),
            curate_manifest.filter(pl.col("dup_of").is_null() & ~originals).head(30),
            copies,
        ]
    ).sort("id")


@pytest.fixture(scope="session")
def crops_sample(manifest: pl.DataFrame, crops_manifest: pl.DataFrame) -> pl.DataFrame:
    """Every object of the grayscale images that have any, and of 12 colour
    images: 110 boxes, crops that shrink and crops that enlarge."""
    gray = manifest.filter(pl.col("channels") == 1)["id"].implode()
    has = crops_manifest["image_id"]
    images = pl.concat(
        [has.filter(has.is_in(gray)).unique(), has.unique().sort().head(12)]
    )
    return crops_manifest.filter(pl.col("image_id").is_in(images.implode()))


@pytest.fixture(scope="session")
def samples(
    sample: pl.DataFrame, curate_sample: pl.DataFrame, crops_sample: pl.DataFrame
) -> dict:
    own = {"curate": curate_sample, "crops": crops_sample}
    return {w: own.get(w, sample) for w in WORKLOADS}


@pytest.fixture(scope="session")
def reference(samples: dict) -> dict:
    return {
        w: workloads.to_common(w, workloads.prepare("pil", w, "path", samples[w], 1)())
        for w in WORKLOADS
    }


@pytest.fixture(scope="session", autouse=True)
def write_report():
    yield
    if REPORT:
        parity.write_report(REPORT)


CASES = [
    (lib, w, src)
    for lib in LIBRARIES
    for w in WORKLOADS
    for src in workloads.SOURCES[w]
    if (lib, w) not in NOT_APPLICABLE
]


@pytest.mark.parametrize(("library", "workload", "source"), CASES)
def test_matches_reference(library, workload, source, samples, reference) -> None:
    threads = 1 if library in workloads.SINGLE_THREAD_ONLY else 2
    job = workloads.prepare(library, workload, source, samples[workload], threads)
    out = workloads.to_common(workload, job())
    diff = parity.compare(workload, reference[workload], out)
    REPORT[f"{library}/{workload}/{source}"] = diff
    tol = parity.TOLERANCES[(library, workload)]
    failures = parity.check(diff, tol)
    if failures and (why := parity.is_over_as_expected(library, workload, diff)):
        pytest.xfail(f"{why}: {failures}")
    assert not failures, f"{library} {workload} {source}: {failures}; diff={diff}"


@pytest.mark.skipif(not workloads.cuda.HAS_CUDA, reason="no NVIDIA GPU here")
@pytest.mark.parametrize("workload", ["prep", "crops", "w2", "w4"])
def test_processes_on_one_gpu_make_what_one_makes(
    workload, samples, monkeypatch
) -> None:
    """Each kind of result that ``bench/cuda.py`` puts together from the parts of
    several processes: rows in order, crops at their places, files, images of any
    size. On samples that do not divide evenly."""

    def run(processes: int) -> Any:
        monkeypatch.setenv("BENCH_CUDA_PROCESSES", str(processes))
        m = samples[workload]
        job = workloads.prepare("torchvision-cuda", workload, "bytes", m, 4)
        return workloads.to_common(workload, job())

    diff = parity.compare(workload, run(1), run(3))
    assert not parity.check(diff, parity.EXACT), diff


@pytest.mark.parametrize(("library", "workload"), sorted(NOT_APPLICABLE))
def test_not_applicable_refuses(library, workload, sample) -> None:
    """An N/A pair raises with its reason instead of running something else."""
    with pytest.raises(
        NotApplicable, match=re.escape(NOT_APPLICABLE[(library, workload)])
    ):
        workloads.prepare(library, workload, "path", sample, 1)


def test_every_pair_is_covered() -> None:
    """Each (library, workload) has a tolerance or an N/A reason, never neither."""
    for lib in LIBRARIES:
        for w in WORKLOADS:
            assert ((lib, w) in parity.TOLERANCES) != ((lib, w) in NOT_APPLICABLE), (
                lib,
                w,
            )


def test_reference_is_exact_against_itself(reference) -> None:
    """The comparison reports zero difference for identical outputs.

    Guards ``compare`` against a metric that is always small.
    """
    for w in WORKLOADS:
        diff = parity.compare(w, reference[w], reference[w])
        assert not parity.check(diff, parity.EXACT), (w, diff)


def test_comparison_detects_a_wrong_output(sample, reference) -> None:
    """A different operation (no grayscale, wrong size) is caught."""
    wrong = workloads.prepare(
        "pil", "w4", "path", sample.with_columns(target_h=pl.col("target_h") + 1), 1
    )()
    diff = parity.compare("w4", reference["w4"], workloads.to_common("w4", wrong))
    assert parity.check(diff, parity.TOLERANCES[("polars-cv-eager", "w4")])
    flipped = reference["w1"][:, ::-1, :]
    diff = parity.compare("w1", reference["w1"], flipped)
    assert parity.check(diff, parity.TOLERANCES[("polars-cv-eager", "w1")])
    json.dumps(diff)  # the report must serialise


@pytest.mark.parametrize(
    "mistake",
    [
        pytest.param(lambda a: a[:, ::-1], id="bgr-not-rgb"),
        pytest.param(lambda a: np.roll(a, 1, axis=3), id="crop-one-pixel-off"),
        pytest.param(
            lambda a: (
                a * np.asarray(prep.STD, np.float32)[None, :, None, None]
                + np.asarray(prep.MEAN, np.float32)[None, :, None, None]
            ),
            id="not-normalised",
        ),
    ],
)
@pytest.mark.parametrize("library", ["polars-cv-eager", "opencv-threads"])
def test_prep_comparison_detects_a_wrong_output(reference, mistake, library) -> None:
    """Each mistake a preprocessing pipeline can make fails even the widest
    ``prep`` tolerance (OpenCV's)."""
    wrong = mistake(reference["prep"])
    diff = parity.compare("prep", reference["prep"], wrong)
    assert parity.check(diff, parity.TOLERANCES[(library, "prep")]), diff


# --- Workload 3 on the whole set: no false duplicates ---------------------------


@pytest.fixture(scope="session")
def full_groups(manifest: pl.DataFrame) -> dict:
    """Duplicate groups each library's pHash finds over all 5,000 images."""
    return {}


def _groups(library: str, manifest: pl.DataFrame, cache: dict) -> set:
    if library not in cache:
        threads = workloads.cpu_count()
        if library in workloads.SINGLE_THREAD_ONLY:
            threads = 1
        job = workloads.prepare(library, "w3", "path", manifest, threads)
        cache[library] = workloads.to_common("w3", job())[1]
    return cache[library]


@pytest.mark.slow
@pytest.mark.parametrize(
    "library",
    [
        pytest.param(
            "polars-cv-eager",
            marks=pytest.mark.xfail(
                not parity.PCV_STANDARD_PHASH,
                strict=True,
                reason=(
                    "polars-cv < 0.38 perceptual_hash() gives 236 distinct COCO "
                    "images identical hashes (64 groups); distinct images average "
                    "18 differing bits, against ~31 for imagehash, OpenCV and Daft"
                ),
            ),
        ),
        "opencv-mp",
        "daft",
    ],
)
def test_w3_full_set_finds_no_false_duplicates(library, manifest, full_groups) -> None:
    """COCO val2017 has no duplicate images; the reference finds no groups."""
    reference = _groups("pil-mp", manifest, full_groups)
    assert reference == set()
    found = _groups(library, manifest, full_groups)
    REPORT[f"{library}/w3/full-set-false-duplicate-groups"] = {"groups": len(found)}
    assert found == reference, f"{len(found)} false duplicate groups"


@pytest.mark.parametrize(
    "mistake",
    [
        pytest.param(
            lambda f, k: (f.with_columns(pl.col("blur").sqrt()), k), id="std-not-var"
        ),
        pytest.param(
            lambda f, k: (f.with_columns(pl.col("hash") ^ 0xFF), k), id="hash-8-bits"
        ),
        pytest.param(lambda f, k: (f, k[1:]), id="one-image-lost"),
    ],
)
def test_curate_comparison_detects_a_wrong_output(reference, mistake) -> None:
    """Each mistake fails polars-cv's ``curate`` tolerance."""
    wrong = mistake(*reference["curate"])
    diff = parity.compare("curate", reference["curate"], wrong)
    assert parity.check(diff, parity.TOLERANCES[("polars-cv-eager", "curate")]), diff


@pytest.mark.parametrize(
    "mistake",
    [
        pytest.param(lambda x, y: (x[..., ::-1], y), id="bgr-not-rgb"),
        pytest.param(lambda x, y: (np.roll(x, 2, axis=2), y), id="box-two-pixels-off"),
        pytest.param(lambda x, y: (x, np.roll(y, 1)), id="labels-misaligned"),
    ],
)
@pytest.mark.parametrize("library", ["polars-cv-eager", "opencv-threads"])
def test_crops_comparison_detects_a_wrong_output(reference, mistake, library) -> None:
    """Each mistake fails even the widest ``crops`` tolerance (OpenCV's)."""
    wrong = mistake(*reference["crops"])
    diff = parity.compare("crops", reference["crops"], wrong)
    assert parity.check(diff, parity.TOLERANCES[(library, "crops")]), diff
