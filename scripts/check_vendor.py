#!/usr/bin/env python3
"""Check that each vendored crate is its upstream release plus one patch.

`vendor/<crate>` must equal the crates.io tarball named in
`vendor/patches/manifest.json` (version and SHA-256), with the files listed
under `excluded` removed and `vendor/patches/<patch>` applied. So the local
changes are exactly the committed patch, and moving to a new upstream release
is: bump the manifest, re-apply the patch, commit what it produces.

Each lockfile must also resolve the crate to that copy alone. Cargo keeps a
locked registry version beside a newly patched one without a word, and the
dependents that name neither go on using the registry's.

    scripts/check_vendor.py            # verify every crate (needs network)
    scripts/check_vendor.py --latest   # also report a newer upstream release

cargo-deny's advisory check skips a crate with no registry source, so a
vendored crate is never checked against RustSec: `--latest` is how a new
upstream release (and any fix in it) is noticed.
"""

from __future__ import annotations

import argparse
import filecmp
import hashlib
import json
import shutil
import subprocess
import sys
import tarfile
import tempfile
import tomllib
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VENDOR = ROOT / "vendor"
MANIFEST = VENDOR / "patches" / "manifest.json"
LOCKFILES = [ROOT / "Cargo.lock", ROOT / "view-buffer" / "fuzz" / "Cargo.lock"]
AGENT = "polars-cv-vendor-check"


def fetch(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": AGENT})
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read()


def differences(left: Path, right: Path, prefix: str = "") -> list[str]:
    """Every path that differs between two trees, `target/` aside."""
    cmp = filecmp.dircmp(left, right, ignore=["target"])
    out = [f"only upstream+patch: {prefix}{n}" for n in cmp.left_only]
    out += [f"only vendor: {prefix}{n}" for n in cmp.right_only]
    _, mismatch, errors = filecmp.cmpfiles(
        left, right, cmp.common_files, shallow=False
    )
    out += [f"differs: {prefix}{n}" for n in mismatch + errors]
    for name in cmp.common_dirs:
        out += differences(left / name, right / name, f"{prefix}{name}/")
    return out


def check(name: str, entry: dict, work: Path) -> list[str]:
    version = entry["version"]
    crate = fetch(f"https://static.crates.io/crates/{name}/{name}-{version}.crate")
    digest = hashlib.sha256(crate).hexdigest()
    if digest != entry["sha256"]:
        return [f"tarball SHA-256 is {digest}, the manifest says {entry['sha256']}"]
    archive = work / f"{name}.crate"
    archive.write_bytes(crate)
    with tarfile.open(archive) as tar:
        tar.extractall(work, filter="data")
    tree = work / f"{name}-{version}"
    for excluded in entry["excluded"]:
        path = tree / excluded
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink(missing_ok=True)
    patch = VENDOR / "patches" / entry["patch"]
    applied = subprocess.run(
        ["patch", "-p1", "-s", "-i", str(patch)],
        cwd=tree,
        capture_output=True,
        text=True,
        check=False,
    )
    if applied.returncode != 0:
        return [f"{patch.name} does not apply: {applied.stdout}{applied.stderr}"]
    return differences(tree, VENDOR / name)


def lock_problems(lock: Path, manifest: dict) -> list[str]:
    """Every vendored crate that ``lock`` resolves to anything but its copy
    under ``vendor/``, which is the only kind of entry without a ``source``."""
    packages = tomllib.loads(lock.read_text())["package"]
    out = []
    for name, entry in sorted(manifest.items()):
        locked = [p for p in packages if p["name"] == name]
        if [(p["version"], "source" in p) for p in locked] != [
            (entry["version"], False)
        ]:
            found = [f"{p['version']} ({p.get('source', 'path')})" for p in locked]
            out.append(f"{name}: vendored {entry['version']}, locked {found}")
    return out


def latest(name: str) -> str:
    meta = json.loads(fetch(f"https://crates.io/api/v1/crates/{name}"))
    return meta["crate"]["max_stable_version"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--latest", action="store_true")
    args = parser.parse_args()
    manifest = json.loads(MANIFEST.read_text())
    vendored = sorted(p.name for p in VENDOR.iterdir() if (p / "Cargo.toml").exists())
    failed = False
    if vendored != sorted(manifest):
        print(f"FAIL manifest names {sorted(manifest)}, vendor/ holds {vendored}")
        failed = True
    for lock in LOCKFILES:
        for problem in lock_problems(lock, manifest):
            print(f"FAIL {lock.relative_to(ROOT)}: {problem}")
            failed = True
    for name, entry in sorted(manifest.items()):
        with tempfile.TemporaryDirectory() as work:
            problems = check(name, entry, Path(work))
        if problems:
            failed = True
            print(f"FAIL {name} {entry['version']}: not upstream + {entry['patch']}")
            for problem in problems:
                print(f"  {problem}")
        else:
            print(f"ok   {name} {entry['version']} = upstream + {entry['patch']}")
        if args.latest and (newest := latest(name)) != entry["version"]:
            print(f"note {name}: upstream has released {newest}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
