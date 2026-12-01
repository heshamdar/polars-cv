"""Fetch COCO val2017 and build the benchmark manifests.

    uv run python -m bench.data              # 5,000 images (coco-5k)
    uv run python -m bench.data --scale 50000  # + coco-50k (hard links)

The archive is checked against COCO's published MD5 and a SHA-256 pinned here.
The official host is tried first, then the fast.ai S3 mirror of the same file.

A manifest is a Parquet file with one row per image: ``path``, the header
dimensions, and the per-row parameters workload 4 reads (a crop box inside the
image and a target size), drawn from a seeded RNG so every run and every
library sees the same values. The scaled set replicates the 5k images by hard
link under new names: the bytes are identical, so near-duplicate search finds
real duplicate groups, and no extra disk is used.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import polars as pl
from PIL import Image

DATA = Path(__file__).resolve().parents[1] / "data"
ARCHIVE = DATA / "val2017.zip"
IMAGES = DATA / "val2017"
#: Each manifest's images as one Parquet file (``id``, ``image`` bytes), keyed
#: by its paths: the ``parquet`` source, a dataset as it is usually shipped.
PARQUET = DATA / "parquet"
#: Row groups of 256 images (about 40 MB): enough of them for a reader to
#: split the file across cores.
ROW_GROUP = 256
#: Workload ``curate``'s set: the 5k images plus ``N_DUPES`` near-duplicates
#: of distinct originals, each made one of ``DUPE_KINDS`` ways.
CURATE = DATA / "curate"
CURATE_MANIFEST = DATA / "coco-curate.parquet"
N_DUPES = 250
DUPE_KINDS = ("jpeg-q70", "half-size", "crop-5pct")
#: Workload ``crops``: COCO's val2017 object annotations.
ANNOTATIONS = DATA / "annotations_trainval2017.zip"
ANNOTATIONS_URL = (
    "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
)
ANNOTATIONS_MEMBER = "annotations/instances_val2017.json"
#: MD5 from cocodataset.org's download page; SHA-256 pinned here.
ANNOTATIONS_MD5 = "f4bbac642086de4f52a3fdda2de5fa2c"
ANNOTATIONS_SHA256 = "113a836d90195ee1f884e704da6304dfaaecff1f023f49b6ca93c4aaae470268"
CROPS_MANIFEST = DATA / "coco-crops.parquet"
#: Objects smaller than this on either side are left out (COCO's "small").
MIN_BOX = 32
#: Context around each box, as a fraction of its width and height.
CONTEXT = 0.1
URLS = (
    "http://images.cocodataset.org/zips/val2017.zip",
    "https://s3.amazonaws.com/fast-ai-coco/val2017.zip",
)
#: From cocodataset.org's download page.
MD5 = "442b8da7639aecaf257c1dceb8ba8c80"
SHA256 = "4f7e2ccb2866ec5041993c9cf2a952bbed69647b115d0f74da7ce8f4bef82f05"
N_IMAGES = 5000
SEED = 20261013


def _digest(path: Path, algo: str) -> str:
    h = hashlib.new(algo)
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download() -> None:
    if not ARCHIVE.exists():
        DATA.mkdir(parents=True, exist_ok=True)
        part = ARCHIVE.with_suffix(".part")
        for url in URLS:
            try:
                print(f"downloading {url}")
                with urllib.request.urlopen(url, timeout=60) as r, part.open("wb") as f:
                    shutil.copyfileobj(r, f, 1 << 20)
                break
            except OSError as e:
                print(f"  failed: {e}")
        else:
            raise SystemExit("no download source reachable")
        part.rename(ARCHIVE)
    for algo, want in (("md5", MD5), ("sha256", SHA256)):
        got = _digest(ARCHIVE, algo)
        if got != want:
            raise SystemExit(f"{ARCHIVE}: {algo} {got} != {want}; delete it and retry")
    print(f"{ARCHIVE.name}: md5 and sha256 verified")


def extract() -> list[Path]:
    if not IMAGES.exists():
        with zipfile.ZipFile(ARCHIVE) as z:
            z.extractall(DATA)
    files = sorted(IMAGES.glob("*.jpg"))
    if len(files) != N_IMAGES:
        raise SystemExit(f"expected {N_IMAGES} images in {IMAGES}, found {len(files)}")
    return files


def workload4_params(width: np.ndarray, height: np.ndarray, seed: int) -> dict:
    """A crop box inside each image (50-100% of each side) and a target size."""
    rng = np.random.default_rng(seed)
    n = len(width)
    crop_h = (height * rng.uniform(0.5, 1.0, n)).astype(np.int64).clip(1)
    crop_w = (width * rng.uniform(0.5, 1.0, n)).astype(np.int64).clip(1)
    top = (rng.uniform(0, 1, n) * (height - crop_h + 1)).astype(np.int64)
    left = (rng.uniform(0, 1, n) * (width - crop_w + 1)).astype(np.int64)
    return {
        "crop_top": top,
        "crop_left": left,
        "crop_h": crop_h,
        "crop_w": crop_w,
        "target_h": rng.integers(64, 321, n),
        "target_w": rng.integers(64, 321, n),
    }


def manifest(files: list[Path]) -> pl.DataFrame:
    dims = []
    for f in files:
        with Image.open(f) as im:
            dims.append((im.width, im.height, len(im.getbands())))
    w, h, c = (np.array(x) for x in zip(*dims, strict=True))
    return pl.DataFrame(
        {
            "path": [str(f) for f in files],
            "width": w,
            "height": h,
            "channels": c,
            **workload4_params(w, h, SEED),
        }
    ).with_row_index("id")


def scaled(base: pl.DataFrame, n: int) -> pl.DataFrame:
    """``n`` rows cycling over ``base``, each a hard link under a new name."""
    out = DATA / f"val2017-x{n}"
    out.mkdir(exist_ok=True)
    reps = -(-n // base.height)
    rows = pl.concat([base] * reps).head(n).drop("id").with_row_index("id")
    paths = []
    for i, src in zip(rows["id"], rows["path"], strict=True):
        dst = out / f"{i:07d}.jpg"
        if not dst.exists():
            dst.hardlink_to(src)
        paths.append(str(dst))
    return rows.with_columns(path=pl.Series(paths))


def images_parquet(m: pl.DataFrame) -> Path:
    """The manifest's encoded images as one Parquet file, in manifest order.

    Written once per distinct manifest (untimed); the file name is a digest of
    the manifest's ids and paths.
    """
    key = hashlib.sha256(
        "\n".join(f"{i}\t{p}" for i, p in m.select("id", "path").iter_rows()).encode()
    ).hexdigest()[:16]
    out = PARQUET / f"{m.height}-{key}.parquet"
    if not out.exists():
        PARQUET.mkdir(parents=True, exist_ok=True)
        images = [Path(p).read_bytes() for p in m["path"]]
        part = out.with_suffix(".part")
        pl.DataFrame(
            {"id": m["id"], "image": images},
            schema={"id": pl.UInt32, "image": pl.Binary},
        ).write_parquet(part, row_group_size=ROW_GROUP, statistics=False)
        part.rename(out)
    return out


def curate_set(base: pl.DataFrame) -> pl.DataFrame:
    """The 5k images (``dup_of`` null) plus ``N_DUPES`` near-duplicates.

    Each near-duplicate is a distinct original re-encoded at JPEG quality 70,
    halved in size, or cropped by 5% on every side (and saved at quality 90),
    cycling through ``DUPE_KINDS``. Its id is above every original's, so the
    "drop the higher id" rule drops the copy, and ``dup_of`` names the
    original: the ground truth duplicate detection is scored against.
    """
    rng = np.random.default_rng(SEED + 1)
    picks = np.sort(rng.choice(base.height, N_DUPES, replace=False))
    CURATE.mkdir(parents=True, exist_ok=True)
    rows = base.sort("id").select("id", "path")
    paths, dup_of = [], []
    for j, i in enumerate(picks):
        orig_id, orig = rows.row(int(i))
        kind = DUPE_KINDS[j % len(DUPE_KINDS)]
        out = CURATE / f"{j:04d}-{kind}.jpg"
        if not out.exists():
            with Image.open(orig) as im:
                w, h = im.size
                quality = 90
                if kind == "jpeg-q70":
                    quality = 70
                elif kind == "half-size":
                    im = im.resize((w // 2, h // 2), Image.Resampling.BILINEAR)
                else:
                    dx, dy = w // 20, h // 20
                    im = im.crop((dx, dy, w - dx, h - dy))
                im.save(out, format="JPEG", quality=quality)
        paths.append(str(out))
        dup_of.append(orig_id)
    originals = rows.with_columns(dup_of=pl.lit(None, pl.Int64))
    copies = pl.DataFrame(
        {
            "id": range(rows.height, rows.height + N_DUPES),
            "path": paths,
            "dup_of": dup_of,
        },
        schema={"id": pl.UInt32, "path": pl.String, "dup_of": pl.Int64},
    )
    return pl.concat([originals, copies])


def download_annotations() -> None:
    if not ANNOTATIONS.exists():
        part = ANNOTATIONS.with_suffix(".part")
        print(f"downloading {ANNOTATIONS_URL}")
        with (
            urllib.request.urlopen(ANNOTATIONS_URL, timeout=60) as r,
            part.open("wb") as f,
        ):
            shutil.copyfileobj(r, f, 1 << 20)
        part.rename(ANNOTATIONS)
    for algo, want in (("md5", ANNOTATIONS_MD5), ("sha256", ANNOTATIONS_SHA256)):
        got = _digest(ANNOTATIONS, algo)
        if got != want:
            raise SystemExit(
                f"{ANNOTATIONS}: {algo} {got} != {want}; delete it and retry"
            )
    print(f"{ANNOTATIONS.name}: md5 and sha256 verified")


def crops_set(base: pl.DataFrame) -> pl.DataFrame:
    """One row per object to crop, in annotation-id order.

    Objects that are crowd regions or smaller than ``MIN_BOX`` on a side are
    left out. Each box gains ``CONTEXT`` of its size on every side, then is
    rounded outwards to whole pixels and clamped to the image, so every
    library crops exactly the same pixels.
    """
    import json

    with zipfile.ZipFile(ANNOTATIONS) as z:
        coco = json.loads(z.read(ANNOTATIONS_MEMBER))
    by_file = {Path(p).name: i for i, p in base.select("id", "path").iter_rows()}
    images = {
        im["id"]: (by_file[im["file_name"]], im["width"], im["height"])
        for im in coco["images"]
    }
    paths = dict(base.select("id", "path").iter_rows())
    rows = []
    for a in sorted(coco["annotations"], key=lambda a: a["id"]):
        x, y, w, h = a["bbox"]
        if a["iscrowd"] or w < MIN_BOX or h < MIN_BOX:
            continue
        image_id, width, height = images[a["image_id"]]
        x0 = max(0, int(np.floor(x - CONTEXT * w)))
        y0 = max(0, int(np.floor(y - CONTEXT * h)))
        x1 = min(width, int(np.ceil(x + (1 + CONTEXT) * w)))
        y1 = min(height, int(np.ceil(y + (1 + CONTEXT) * h)))
        rows.append(
            (a["id"], image_id, paths[image_id], a["category_id"], x0, y0, x1, y1)
        )
    return pl.DataFrame(
        rows,
        schema={
            "ann_id": pl.Int64,
            "image_id": pl.UInt32,
            "path": pl.String,
            "category_id": pl.Int64,
            "x0": pl.Int64,
            "y0": pl.Int64,
            "x1": pl.Int64,
            "y1": pl.Int64,
        },
        orient="row",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--scale", type=int, default=0, help="also build an n-image set"
    )
    args = parser.parse_args()
    download()
    base_path = DATA / "coco-5k.parquet"
    if base_path.exists():
        base = pl.read_parquet(base_path)
    else:
        base = manifest(extract())
        base.write_parquet(base_path)
    print(f"{base_path.name}: {base.height} images")
    pq = images_parquet(base)
    print(f"{pq.name}: {pq.stat().st_size / 2**20:.0f} MiB")
    if not CURATE_MANIFEST.exists():
        curate_set(base).write_parquet(CURATE_MANIFEST)
    print(f"{CURATE_MANIFEST.name}: {pl.read_parquet(CURATE_MANIFEST).height} images")
    download_annotations()
    if not CROPS_MANIFEST.exists():
        crops_set(base).write_parquet(CROPS_MANIFEST)
    print(f"{CROPS_MANIFEST.name}: {pl.read_parquet(CROPS_MANIFEST).height} objects")
    if args.scale:
        big = scaled(base, args.scale)
        big_path = DATA / f"coco-{args.scale // 1000}k.parquet"
        big.write_parquet(big_path)
        print(f"{big_path.name}: {big.height} images")


if __name__ == "__main__":
    main()
