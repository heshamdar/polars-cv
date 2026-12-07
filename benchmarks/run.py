"""Run benchmark cells and write one results JSON.

    uv run python run.py                                  # everything, coco-5k
    uv run python run.py --workload w1 --library polars-cv-eager,pil-mp --threads 4
    uv run python run.py --dataset coco-50k --source path --threads max

Each cell (workload x library x threads x source) runs in a fresh interpreter
with every thread-count variable pinned (``harness.THREAD_ENV``). Cells a
library cannot run are recorded as ``n/a`` with the reason, so a results file
lists every combination that was asked for.
"""

from __future__ import annotations

import argparse
import contextlib
import itertools
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import psutil

from bench import harness
from bench.workloads import LIBRARIES, SOURCES, WORKLOADS, cpu_count

ROOT = Path(__file__).resolve().parent
TMP = ROOT / "data" / "tmp"


def _list(value: str, choices: tuple[str, ...]) -> list[str]:
    if value == "all":
        return list(choices)
    items = value.split(",")
    unknown = [x for x in items if x not in choices]
    if unknown:
        raise SystemExit(f"unknown {unknown}; choose from {choices}")
    return items


def _threads(value: str) -> list[int]:
    return [cpu_count() if t == "max" else int(t) for t in value.split(",")]


def _kill_tree(proc: psutil.Process) -> None:
    for p in [*proc.children(recursive=True), proc]:
        with contextlib.suppress(psutil.Error):
            p.kill()


#: How often a running cell's memory is checked.
POLL_S = 0.25


def memory_breach(
    tree: psutil.Process, mem_limit: float | None, min_free: float
) -> str | None:
    """Why the cell must be stopped now, or ``None``.

    Two limits: the cell's own process tree past ``mem_limit`` bytes (PSS on
    Linux, physical footprint on macOS; see ``harness``), and the machine's
    free memory below ``min_free``, whatever is using it. The second is what
    keeps the machine up when something else (a VM, a browser) already holds
    much of it.
    """
    if mem_limit is not None:
        used = harness.tree_pss_bytes(tree)
        if used > mem_limit:
            return f"process tree memory passed {mem_limit / 2**30:.1f} GiB"
    free = harness.system_free_fraction()
    if free < min_free:
        return f"system free memory fell to {free:.0%} (floor {min_free:.0%})"
    return None


def run_cell(
    cfg: dict, timeout: float, mem_limit: float | None = None, min_free: float = 0.2
) -> dict:
    """Run one cell in a fresh interpreter.

    Every ``POLL_S`` seconds, the cell's whole process tree is killed and the
    cell recorded as ``memory-limit`` if ``memory_breach`` says so: a cell that
    would exhaust the machine fails alone, before the kernel starts killing
    other processes or hangs.
    """
    env = harness.pinned_env(cfg["threads"])
    cmd = [sys.executable, "-m", "bench.cell", json.dumps(cfg)]
    with tempfile.TemporaryFile("w+") as out, tempfile.TemporaryFile("w+") as err:
        child = subprocess.Popen(
            cmd, cwd=ROOT, env=env, stdout=out, stderr=err, text=True
        )
        tree = psutil.Process(child.pid)
        start = time.monotonic()
        while child.poll() is None:
            if time.monotonic() - start > timeout:
                _kill_tree(tree)
                child.wait()
                return dict(cfg, status="timeout", reason=f"exceeded {timeout:.0f}s")
            breach = memory_breach(tree, mem_limit, min_free)
            if breach is not None:
                _kill_tree(tree)
                child.wait()
                return dict(cfg, status="memory-limit", reason=breach)
            time.sleep(POLL_S)
        out.seek(0)
        err.seek(0)
        proc = subprocess.CompletedProcess(
            cmd, child.returncode, out.read(), err.read()
        )
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("{")]
    if proc.returncode != 0 or not lines:
        tail = (proc.stderr or proc.stdout).strip().splitlines()[-5:]
        return dict(
            cfg, status="error", returncode=proc.returncode, reason="\n".join(tail)
        )
    return json.loads(lines[-1])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--workload", default="all")
    p.add_argument("--library", default="all")
    p.add_argument(
        "--threads", default="max", help="comma list, e.g. 1,max; 'max' = all cores"
    )
    p.add_argument("--source", default="bytes,path,parquet")
    p.add_argument("--dataset", default="coco-5k")
    p.add_argument("--runs", type=int, default=5)
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--timeout", type=float, default=3600)
    p.add_argument(
        "--mem-limit-gib",
        type=float,
        default=None,
        help="kill a cell whose process tree memory passes this (recorded as memory-limit)",
    )
    p.add_argument(
        "--min-free-pct",
        type=float,
        default=20,
        help="kill a cell when the machine's free memory falls below this percentage",
    )
    p.add_argument(
        "--start-free-pct",
        type=float,
        default=50,
        help="stop the run rather than start a cell with less free memory than this",
    )
    p.add_argument("--out", type=Path, default=None, help="results JSON path")
    args = p.parse_args()

    cells = [
        {
            "workload": w,
            "library": lib,
            "threads": t,
            "source": src,
            "dataset": args.dataset,
            "runs": args.runs,
            "warmup": args.warmup,
        }
        for w, lib, t, src in itertools.product(
            _list(args.workload, WORKLOADS),
            _list(args.library, LIBRARIES),
            sorted(set(_threads(args.threads))),
            _list(args.source, ("bytes", "path", "parquet")),
        )
        if src in SOURCES[w]
    ]
    out = (
        args.out
        or ROOT / "results" / f"{args.dataset}-{time.strftime('%Y%m%dT%H%M%S')}.json"
    )
    data = {
        "environment": harness.environment(),
        "args": vars(args) | {"out": str(out)},
        "cells": [],
    }
    for i, cfg in enumerate(cells, 1):
        free = harness.system_free_fraction()
        if free < args.start_free_pct / 100:
            raise SystemExit(
                f"stopping before cell {i}/{len(cells)}: the machine has {free:.0%} "
                f"of its memory free, under --start-free-pct {args.start_free_pct:g}; "
                f"{len(data['cells'])} cells are in {out}"
            )
        limit = args.mem_limit_gib * 2**30 if args.mem_limit_gib else None
        res = run_cell(cfg, args.timeout, limit, args.min_free_pct / 100)
        # A cell killed at the memory limit or the timeout cannot clean up
        # its own temporary files (the HF dataset copy is ~8 GB at 50k).
        for leftover in TMP.glob("*"):
            shutil.rmtree(leftover, ignore_errors=True)
        data["cells"].append(res)
        harness.dump(out, data)  # after every cell, so a long run is never lost
        tag = f"{cfg['workload']} {cfg['library']:<20} t={cfg['threads']} {cfg['source']:<5}"
        if res["status"] == "ok":
            msg = f"{res['images_per_s']:8.1f} img/s  median {res['median_s']:.2f}s  IQR {res['iqr_s']:.2f}s  +{res['added_pss_bytes'] / 2**20:.0f} MiB"
        else:
            msg = f"{res['status']}: {res.get('reason', '')[:100]}"
        print(f"[{i}/{len(cells)}] {tag} {msg}", flush=True)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
