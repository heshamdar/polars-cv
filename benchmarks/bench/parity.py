"""How far each implementation's output may be from the PIL reference, and why.

``compare`` reduces two normalised outputs (``workloads.to_common``) to a few
numbers. ``check`` holds those numbers to a tolerance. Every tolerance below
says where its slack comes from. A metric a tolerance names but ``compare``
did not produce is a failure, never a pass.

Sources of difference, which are expected:

- **JPEG decoding.** PIL, OpenCV and torchvision use libjpeg-turbo with
  different IDCT and upsampling settings, and Daft a pure-Rust decoder, as
  polars-cv did up to 0.44.0. The same file decodes a few levels apart at
  chroma edges. Later versions of polars-cv give libjpeg-turbo's own pixels.
- **Bilinear resize.** PIL, torchvision (``antialias=True``), polars-cv and
  Daft widen the filter when downscaling, so the result is area-weighted.
  OpenCV's ``INTER_LINEAR`` samples the 2x2 nearest source pixels at any
  scale, so on a 640 to 224 downscale it aliases. Its tolerance is wider for
  that reason, not because of a bug.
- **Grayscale rounding.** Everyone uses BT.601 weights (0.299, 0.587, 0.114),
  but they round at different points.
- **Thumbnail decode.** PIL's ``thumbnail`` and polars-cv's ``thumbnail``
  both decode a JPEG at a reduced scale, but each picks a different scale
  before resizing.
- **Perceptual hash.** imagehash, OpenCV's ``img_hash``, Daft and polars-cv
  each implement pHash (a DCT of a downscaled grayscale image), but they
  differ in the downscaling and the median, so the bits differ. Daft and
  polars-cv >= 0.38 follow imagehash's algorithm, so their bits are held to
  it within a few bits; OpenCV's and polars-cv < 0.38's are other variants,
  whose bits are not compared. Exact duplicates still collide in every
  implementation, so the duplicate groups must match exactly.
"""

from __future__ import annotations

import io
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image

from bench import workloads

RESULTS = Path(__file__).resolve().parents[1] / "results"


def _gray_if_ref_gray(ref: np.ndarray, out: np.ndarray) -> np.ndarray:
    """A 1-channel reference against a 3-channel copy of the same gray pixels."""
    if ref.shape[-1] == 1 and out.shape[-1] == 3:
        return out[..., :1]
    return out


def _decode(b: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(b)) as im:
        a = np.asarray(im)
    return a[..., None] if a.ndim == 2 else a


def compare(workload: str, ref, out) -> dict:
    if workload == "w1":
        if ref.shape != out.shape:
            return {"shape_mismatch": 1}
        d = np.abs(ref.astype(np.int16) - out.astype(np.int16))
        return {
            "shape_mismatch": 0,
            "mean_abs": float(d.mean()),
            "p99_abs": float(np.percentile(d, 99)),
            "max_abs": int(d.max()),
        }
    if workload == "w2":
        if len(ref) != len(out):
            return {"count_mismatch": 1}
        dims, means = [], []
        for r, o in zip(ref, out, strict=True):
            ra, oa = _decode(r), _decode(o)
            oa = _gray_if_ref_gray(ra, oa)
            dims.append(
                max(abs(ra.shape[0] - oa.shape[0]), abs(ra.shape[1] - oa.shape[1]))
            )
            if ra.shape[:2] != oa.shape[:2]:
                mode = "L" if oa.shape[-1] == 1 else "RGB"
                img = Image.fromarray(oa.squeeze(-1) if mode == "L" else oa, mode)
                oa = np.asarray(
                    img.resize((ra.shape[1], ra.shape[0]), Image.Resampling.BILINEAR)
                )
                oa = oa[..., None] if oa.ndim == 2 else oa
            if ra.shape != oa.shape:
                return {"count_mismatch": 0, "channel_mismatch": 1}
            means.append(
                float(np.abs(ra.astype(np.int16) - oa.astype(np.int16)).mean())
            )
        return {
            "count_mismatch": 0,
            "channel_mismatch": 0,
            "dims_max": int(max(dims)),
            "mean_abs": float(np.mean(means)),
            "worst_image_mean_abs": float(max(means)),
        }
    if workload == "w3":
        (rf, rg), (of, og) = ref, out
        if rf["id"].to_list() != of["id"].to_list():
            return {"meta_mismatch": len(rf)}
        meta = sum(
            r != o
            for r, o in zip(
                rf.select("width", "height", "channels").rows(),
                of.select("width", "height", "channels").rows(),
                strict=True,
            )
        )
        ham = [(a ^ b).bit_count() for a, b in zip(rf["hash"], of["hash"], strict=True)]
        return {
            "meta_mismatch": int(meta),
            "hash_mean_bits": float(np.mean(ham)),
            "hash_max_bits": int(max(ham)),
            "groups_equal": int(rg == og),
            "groups": len(og),
        }
    if workload == "prep":
        if ref.shape != out.shape:
            return {"shape_mismatch": 1}
        # Back to 8-bit levels: a normalised value is (x / 255 - mean) / std.
        scale = 255.0 * np.asarray(workloads.prep.STD, np.float32)[None, :, None, None]
        d = np.abs(ref - out) * scale
        return {
            "shape_mismatch": 0,
            "mean_abs": float(d.mean()),
            "worst_image_mean_abs": float(d.reshape(len(d), -1).mean(1).max()),
            "p99_abs": float(np.percentile(d, 99)),
            "max_abs": float(d.max()),
        }
    if workload == "curate":
        (rf, rk), (of, ok) = ref, out
        if rf["id"].to_list() != of["id"].to_list():
            return {"meta_mismatch": rf.height}
        facts = ("width", "height", "file_size")
        meta = sum(
            r != o
            for r, o in zip(
                rf.select(facts).rows(), of.select(facts).rows(), strict=True
            )
        )
        bright = (rf["brightness"] - of["brightness"]).abs()
        blur = (rf["blur"] - of["blur"]).abs() / rf["blur"].clip(lower_bound=1.0)
        ham = [(a ^ b).bit_count() for a, b in zip(rf["hash"], of["hash"], strict=True)]

        def pairs(f):
            return set(workloads.curate.near_duplicates(f.lazy()).collect().rows())

        return {
            "meta_mismatch": int(meta),
            "brightness_max_abs": float(bright.max()),
            "blur_max_rel": float(blur.max()),
            "hash_mean_bits": float(np.mean(ham)),
            "hash_max_bits": int(max(ham)),
            "dup_pairs_symdiff": len(pairs(rf) ^ pairs(of)),
            "kept_symdiff": len(set(rk) ^ set(ok)),
        }
    if workload == "crops":
        (rx, ry), (ox, oy) = ref, out
        if rx.shape != ox.shape:
            return {"shape_mismatch": 1}
        d = np.abs(rx.astype(np.int16) - ox.astype(np.int16))
        per_crop = d.reshape(len(d), -1).mean(1)
        return {
            "shape_mismatch": 0,
            "label_mismatch": int((ry != oy).sum()),
            "mean_abs": float(d.mean()),
            "worst_crop_mean_abs": float(per_crop.max()),
            "p99_abs": float(np.percentile(d, 99)),
        }
    if workload == "w4":
        if len(ref) != len(out):
            return {"shape_mismatch": len(ref)}
        bad, means, maxes = 0, [], []
        for r, o in zip(ref, out, strict=True):
            o = _gray_if_ref_gray(r, o)
            if r.shape != o.shape:
                bad += 1
                continue
            d = np.abs(r.astype(np.int16) - o.astype(np.int16))
            means.append(float(d.mean()))
            maxes.append(int(d.max()))
        if bad:
            return {"shape_mismatch": bad}
        return {
            "shape_mismatch": 0,
            "mean_abs": float(np.mean(means)),
            "worst_image_mean_abs": float(max(means)),
            "max_abs": int(max(maxes)),
        }
    raise ValueError(workload)


#: The sentinel tolerance: every metric zero and the groups equal.
EXACT: dict = {}

#: Lower-is-better metrics, except ``groups_equal`` (must be at least the
#: value given, i.e. 1).
_AT_LEAST = {"groups_equal"}


def check(diff: dict, tol: dict) -> list[str]:
    if tol is EXACT:
        return [
            f"{k}={v}"
            for k, v in diff.items()
            if (k in _AT_LEAST and v != 1)
            or (k not in _AT_LEAST and k != "groups" and v != 0)
        ]
    failures = []
    for key, limit in tol.items():
        if key not in diff:
            failures.append(f"{key} missing")
        elif key in _AT_LEAST:
            if diff[key] < limit:
                failures.append(f"{key}={diff[key]} < {limit}")
        elif diff[key] > limit:
            failures.append(f"{key}={diff[key]} > {limit}")
    return failures


# --- Tolerances -------------------------------------------------------------------
# Each value sits just above what the 40-image sample measured (results/
# parity.json), so a regression shows up, and the comment says where the gap
# comes from. A wrong operation fails anyway: a wrong size or channel count is
# a shape mismatch, and a flip or a missing grayscale moves mean_abs by tens of
# levels, far above any bound here.

_SAME_DECODER = "different JPEG decoder; same area-weighted bilinear and BT.601 gray"
_INTER_LINEAR = (
    "OpenCV INTER_LINEAR does not antialias when downscaling, so edges alias"
)
_PHASH = (
    "a different pHash algorithm and bit layout, so bits are not compared; "
    "exact duplicates must still form the same groups"
)

#: polars-cv 0.38.0 made ``perceptual_hash()`` standard pHash (imagehash's
#: algorithm); before it, the hash was another variant whose bits are not
#: comparable. The installed version decides which tolerance applies, so the
#: suite holds both the pinned wheel and a newer one to the right bound.
PCV_STANDARD_PHASH = workloads.PCV_VERSION >= (0, 38)
HASH_MEAN_BITS = 0.5
HASH_MAX_BITS = 3

TOLERANCES: dict[tuple[str, str], dict] = {}
WHY: dict[tuple[str, str], str] = {}


def _tol(libs: tuple[str, ...], workload: str, why: str, **limits) -> None:
    for lib in libs:
        TOLERANCES[(lib, workload)] = limits or EXACT
        WHY[(lib, workload)] = why


_PCV = tuple(
    lib
    for lib in workloads.POLARS_CV_MODES
    if (lib, "w1") not in workloads.NOT_APPLICABLE
    and lib not in workloads.LINEAR_RESIZE
)
_CV = ("opencv", "opencv-mp", "opencv-threads")
_REF = ("pil", "pil-mp", "hf-datasets")
for _w in workloads.WORKLOADS:
    _tol(_REF, _w, "the reference code (PIL, imagehash) itself")

_tol(_PCV, "w1", _SAME_DECODER, shape_mismatch=0, mean_abs=0.5, p99_abs=2, max_abs=4)
_tol(
    _PCV,
    "w2",
    "a different JPEG encoder: both outputs are lossy, re-decoded",
    count_mismatch=0,
    channel_mismatch=0,
    dims_max=0,
    mean_abs=3.0,
    worst_image_mean_abs=6.0,
)
if PCV_STANDARD_PHASH:
    _tol(
        _PCV,
        "w3",
        "standard pHash as imagehash computes it; the engine's own grayscale "
        "and Lanczos resize round differently from Pillow's",
        meta_mismatch=0,
        groups_equal=1,
        hash_mean_bits=HASH_MEAN_BITS,
        hash_max_bits=HASH_MAX_BITS,
    )
else:
    _tol(_PCV, "w3", _PHASH, meta_mismatch=0, groups_equal=1)
_tol(
    _PCV,
    "w4",
    _SAME_DECODER,
    shape_mismatch=0,
    mean_abs=0.5,
    worst_image_mean_abs=1.0,
    max_abs=4,
)

_tol(_CV, "w1", _INTER_LINEAR, shape_mismatch=0, mean_abs=5.0, p99_abs=40)
_tol(
    _CV,
    "w2",
    _INTER_LINEAR + "; libjpeg-turbo encoder with OpenCV's settings",
    count_mismatch=0,
    channel_mismatch=0,
    dims_max=0,
    mean_abs=7.0,
    worst_image_mean_abs=15.0,
)
_tol(_CV, "w3", _PHASH, meta_mismatch=0, groups_equal=1)
_tol(
    _CV, "w4", _INTER_LINEAR, shape_mismatch=0, mean_abs=6.0, worst_image_mean_abs=15.0
)

#: polars-cv resizing with ``filter="linear"``: OpenCV's interpolation, so
#: PIL's antialiased output is as far off as it is for OpenCV.
_LINEAR = (
    tuple(sorted(workloads.LINEAR_RESIZE)) if workloads.PCV_HAS_LINEAR_RESIZE else ()
)
_PCV_LINEAR = (
    "filter='linear' does not antialias when downscaling, as OpenCV's "
    "INTER_LINEAR; " + _SAME_DECODER.split(";")[0]
)
_tol(_LINEAR, "w1", _PCV_LINEAR, shape_mismatch=0, mean_abs=4.5, p99_abs=36)
_tol(
    _LINEAR,
    "w2",
    _PCV_LINEAR + "; a different JPEG encoder",
    count_mismatch=0,
    channel_mismatch=0,
    dims_max=0,
    mean_abs=6.5,
    worst_image_mean_abs=13.0,
)
_tol(
    _LINEAR,
    "w4",
    _PCV_LINEAR,
    shape_mismatch=0,
    mean_abs=5.0,
    worst_image_mean_abs=12.5,
)

_TV = (
    "torchvision",
    *(("torchvision-mps",) if workloads.HAS_MPS else ()),
    *(tuple(workloads.CUDA) if workloads.cuda.HAS_CUDA else ()),
)
_tol(
    _TV,
    "w1",
    "torchvision's antialiased bilinear rounds differently",
    shape_mismatch=0,
    mean_abs=1.0,
    p99_abs=2,
    max_abs=4,
)
_tol(
    ("torchvision",),
    "w2",
    "libjpeg-turbo on both sides; resize rounding",
    count_mismatch=0,
    channel_mismatch=0,
    dims_max=0,
    mean_abs=0.5,
    worst_image_mean_abs=1.0,
)
_tol(
    # What leaves its results on the GPU writes no files.
    tuple(lib for lib in _TV[1:] if (lib, "w2") not in workloads.NOT_APPLICABLE),
    "w2",
    "libjpeg-turbo on both sides; the GPU resizes in float32 and rounds once, PIL "
    "after each pass, and the JPEG encode widens a difference of one level",
    count_mismatch=0,
    channel_mismatch=0,
    dims_max=0,
    mean_abs=1.0,
    worst_image_mean_abs=1.5,
)
_tol(
    _TV,
    "w4",
    "torchvision's antialiased bilinear rounds differently",
    shape_mismatch=0,
    mean_abs=0.5,
    worst_image_mean_abs=0.5,
    max_abs=2,
)

_tol(
    ("daft",),
    "w1",
    "Daft's resize (Rust image crate) uses a different filter support",
    shape_mismatch=0,
    mean_abs=1.5,
    p99_abs=10,
    max_abs=30,
)
_tol(
    ("daft",),
    "w3",
    "Daft's phash follows imagehash; the DCT input resize differs slightly",
    meta_mismatch=0,
    groups_equal=1,
    hash_mean_bits=1.0,
    hash_max_bits=4,
)


_tol(
    _PCV,
    "prep",
    _SAME_DECODER.replace("BT.601 gray", "crop window"),
    shape_mismatch=0,
    mean_abs=0.3,
    worst_image_mean_abs=0.4,
    p99_abs=2,
    max_abs=4,
)
_tol(
    ("torchvision",),
    "prep",
    "torchvision's antialiased bilinear rounds differently",
    shape_mismatch=0,
    mean_abs=0.05,
    worst_image_mean_abs=0.05,
    p99_abs=1,
    max_abs=2,
)
_tol(
    _CV,
    "prep",
    "INTER_AREA, OpenCV's antialiased downscale, is a box (area) filter, not "
    "a widened bilinear, so sharp edges land a few levels apart",
    shape_mismatch=0,
    mean_abs=1.5,
    worst_image_mean_abs=3.5,
    p99_abs=15,
)

_tol(
    ("daft",),
    "prep",
    "Daft's decoder (the Rust image crate) differs from libjpeg-turbo by a "
    "level at chroma edges; the recipe itself is PIL's, in a @daft.func",
    shape_mismatch=0,
    mean_abs=0.05,
    worst_image_mean_abs=0.05,
    p99_abs=1.5,
    max_abs=3,
)


_tol(
    _PCV,
    "curate",
    "standard pHash as imagehash computes it, from the engine's own grayscale "
    "and resize; the same BT.601 gray, Laplacian and mean in float",
    meta_mismatch=0,
    brightness_max_abs=0.1,
    blur_max_rel=0.005,
    hash_mean_bits=HASH_MEAN_BITS,
    hash_max_bits=HASH_MAX_BITS,
    dup_pairs_symdiff=0,
    kept_symdiff=0,
)
_tol(
    _CV,
    "curate",
    "the same gray, Laplacian and mean; OpenCV's own pHash, whose bits and "
    "so whose duplicate pairs differ (scored against the injected duplicates "
    "instead: bench.curate.score)",
    meta_mismatch=0,
    brightness_max_abs=0.001,
    blur_max_rel=0.0001,
)

_tol(
    ("daft",),
    "curate",
    "Daft's own decoder and pHash (imagehash's algorithm, its DCT input "
    "resized by the Rust image crate), so a pair near the 6-bit threshold can "
    "fall either side: duplicates are scored against the injected copies "
    "instead (bench.curate.score); the BT.601 gray, Laplacian and mean in NumPy",
    meta_mismatch=0,
    brightness_max_abs=0.05,
    blur_max_rel=0.005,
    hash_mean_bits=1.0,
    hash_max_bits=4,
)


_CROPS = {"shape_mismatch": 0, "label_mismatch": 0}
_tol(
    _PCV,
    "crops",
    _SAME_DECODER.replace("BT.601 gray", "crop box"),
    **_CROPS,
    mean_abs=0.2,
    worst_crop_mean_abs=0.4,
    p99_abs=2,
)
_tol(
    ("torchvision",),
    "crops",
    "torchvision's antialiased bilinear rounds differently",
    **_CROPS,
    mean_abs=0.15,
    worst_crop_mean_abs=0.4,
    p99_abs=2,
)
_tol(
    ("daft",),
    "crops",
    "Daft's resize (Rust image crate) and decoder round differently",
    **_CROPS,
    mean_abs=0.3,
    worst_crop_mean_abs=0.4,
    p99_abs=2,
)
_tol(
    _CV,
    "crops",
    "INTER_AREA (a box filter) for a shrink, INTER_LINEAR for an enlargement: "
    "neither is a widened bilinear",
    **_CROPS,
    mean_abs=1.5,
    worst_crop_mean_abs=8.0,
    p99_abs=15,
)


_ONE_ROUNDING = "the GPU resizes in float32, PIL rounds to a level after each pass"
_tol(
    _TV[1:],
    "prep",
    _ONE_ROUNDING,
    shape_mismatch=0,
    mean_abs=0.35,
    worst_image_mean_abs=0.4,
    p99_abs=1,
    max_abs=2,
)
_tol(
    _TV[1:],
    "crops",
    _ONE_ROUNDING,
    **_CROPS,
    mean_abs=0.3,
    worst_crop_mean_abs=0.4,
    p99_abs=2,
)


#: Where a library is over a tolerance that stands, by the metric and how far it
#: goes: the test expects just that, and shows it as an expected failure.
OVER: dict[tuple[str, str], tuple[str, dict[str, float]]] = {
    (lib, workload): (
        (
            "nvJPEG's pixels are not libjpeg-turbo's: 0.03 levels apart on average, "
            "but up to 3, more than 2 in 0.003% of them; the CPU decode, which is the "
            "default, is within the tolerance"
        ),
        {"max_abs": 3.0},
    )
    for lib in workloads.CUDA
    for workload in ("prep", "w4")
    if workloads.cuda.HAS_CUDA and workloads.cuda.decodes_on_gpu()
}


def is_over_as_expected(library: str, workload: str, diff: dict) -> str | None:
    """Why ``diff`` is outside the tolerance, if ``OVER`` says it is, and it is in
    nothing else and no further."""
    if (library, workload) not in OVER:
        return None
    why, most = OVER[(library, workload)]
    return why if not check(diff, TOLERANCES[(library, workload)] | most) else None


def write_report(report: dict) -> Path:
    RESULTS.mkdir(parents=True, exist_ok=True)
    # A machine other than the README's keeps its own report.
    path = Path(os.environ.get("BENCH_PARITY_REPORT", RESULTS / "parity.json"))
    existing = json.loads(path.read_text()) if path.exists() else {}
    existing.update(report)
    path.write_text(json.dumps(dict(sorted(existing.items())), indent=1) + "\n")
    return path
