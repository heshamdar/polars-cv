#!/usr/bin/env bash
#
# Run every check CI runs on a push or PR, report each one's exit code and
# duration, and exit non-zero if any failed. `--slow` adds CI's weekly lane.
#
# This exists because reading a *filtered view* of a check's output has
# repeatedly produced false "all green" reports on this repo: a `grep | head`
# that cut off the failing suite below the fold, and a `maturin ... | tail`
# whose reported exit code was tail's, not maturin's. Both looked like
# success. Every command below has its own exit code captured directly and
# printed, and the summary is computed from those codes rather than from
# anything a human or an agent read off the screen.
#
# Usage:
#   scripts/verify.sh                  # what CI runs on every push and PR
#   scripts/verify.sh --slow           # also the slow lane (CI's weekly job)
#   scripts/verify.sh --slow --rerun   # ... with Miri and fuzz run regardless
#
# The slow lane is opt-in because it is CI's weekly search, not a per-change
# check. Run it before a release and after changing the engine.
#
# Miri and fuzz are most of it (2026-12-11, 14 cores: 1,042 s and 88 s of a
# 1,390 s run, and fuzz 1,200 s when it rebuilt; now about 300 s and, on a
# rebuild, about 240 s), and both test view-buffer alone. So two things keep them from being paid for on every run:
#
#   - They start first and run beside everything else, each with its own
#     log and exit code, and are collected at the end.
#   - Each is skipped when what it tests has not changed since it last
#     passed here: view-buffer, the vendored crates, Cargo.lock, the nightly
#     toolchain and its own script (a hash, kept under target/). A skip is
#     its own line in the summary, `skip`, never `ok`, and the last line says
#     how many there were. `--rerun` runs them regardless; use it for a
#     release. CI's weekly jobs never skip (they call the scripts directly).
#
# Run from anywhere; paths are resolved relative to the repo root.

set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

# No toolchain is pinned here on purpose. `rust-toolchain.toml` at the repo
# root is the single authority and rustup honours it automatically; CI uses
# `dtolnay/rust-toolchain@stable`, which resolves to the same channel. Naming a
# version here made this a third declaration that could disagree with both --
# and it did: it pinned 1.96 while the manifest says `stable`, so a local run
# silently checked a different compiler than CI, downloading it to do so.

# Every cargo step below runs under the PyO3 environment `maturin develop` sets.
# Without it, cargo and maturin invalidate each other's builds (pyo3's build
# script reruns on those variables), so an unchanged tree paid ~2 minutes of
# rebuilds per run: clippy rebuilt after the last maturin, then maturin rebuilt
# after clippy. With it, an up-to-date tree compiles nothing. The derivation and
# the reason live in the script; the `pyo3 env` check below proves it still
# matches maturin.
if ! source "$REPO_ROOT/scripts/with-pyo3-env.sh"; then
    echo "FAIL — could not set up the PyO3 build environment (see above)"
    exit 1
fi

SLOW=0
RERUN=0
for arg in "$@"; do
    case "$arg" in
        --slow) SLOW=1 ;;
        --rerun) RERUN=1 ;;
        --fast)
            echo "verify.sh: --fast is gone; skipping the slow lane is now the default (add --slow to run it)" >&2
            exit 2 ;;
        *)
            echo "verify.sh: unknown argument '$arg' (usage: scripts/verify.sh [--slow [--rerun]])" >&2
            exit 2 ;;
    esac
done

if [[ $RERUN -eq 1 && $SLOW -eq 0 ]]; then
    echo "verify.sh: --rerun is about the slow lane's Miri and fuzz; add --slow" >&2
    exit 2
fi

FAILED=0
SKIPPED=0
declare -a RESULTS

run_check() {
    local label="$1"; shift
    local log
    log="$(mktemp)"
    local start=$SECONDS
    "$@" >"$log" 2>&1
    local code=$?
    local took
    took="$(printf '%4ds' $((SECONDS - start)))"
    if [[ $code -eq 0 ]]; then
        RESULTS+=("  ok    (exit 0)   $took  $label")
    else
        RESULTS+=("  FAIL  (exit $code)   $took  $label")
        FAILED=1
        echo "===== FAILED: $label (exit $code) ====="
        tail -40 "$log"
        echo "===== end $label ====="
    fi
    rm -f "$log"
}

# A check that runs beside the others: `start_check` launches it, and
# `collect_check` waits for it and records it as `run_check` would. Unless
# `--rerun`, it is skipped while the hash of what it tests (`engine_inputs`)
# is the one it last passed with.
STAMPS="$REPO_ROOT/target/verify-stamps"
ENGINE_HASH=""
declare -a BG_LABELS BG_NAMES BG_PIDS BG_LOGS BG_STARTS
# A run that is interrupted takes the checks it started with it, and what
# they started: nothing is left of one that was collected.
kill_tree() {
    local child
    for child in $(pgrep -P "$1"); do kill_tree "$child"; done
    kill "$1" 2>/dev/null
}
stop_checks() {
    local pid
    [[ ${#BG_PIDS[@]} -eq 0 ]] && return
    for pid in "${BG_PIDS[@]}"; do kill_tree "$pid"; done
}
trap stop_checks EXIT
trap 'exit 130' INT TERM

# What Miri and fuzz test: every file of view-buffer, the derive macros it
# is built with and the vendored crates that git tracks or would track (so
# an uncommitted edit counts; not its Markdown, which neither builds), the
# workspace manifest, lock file and cargo config they build under, both
# scripts, and the nightly compiler they run under.
engine_inputs() {
    {
        git ls-files -co --exclude-standard -z -- \
            view-buffer polars-cv-macros vendor Cargo.toml Cargo.lock .cargo \
            rust-toolchain.toml scripts/miri.sh scripts/fuzz.sh ':!*.md' \
            | LC_ALL=C sort -z | xargs -0 shasum -a 256 2>&1
        rustc +nightly --version 2>&1
        echo "MIRIFLAGS=${MIRIFLAGS-}"
    } | shasum -a 256 | cut -d' ' -f1
}

start_check() {
    local name="$1" label="$2"; shift 2
    if [[ $RERUN -eq 0 && -f "$STAMPS/$name" && "$(cat "$STAMPS/$name")" == "$ENGINE_HASH" ]]; then
        RESULTS+=("  skip  (unchanged)    -  $label: its inputs are as they last passed (--rerun to run it)")
        SKIPPED=$((SKIPPED + 1))
        return
    fi
    local log
    log="$(mktemp)"
    "$@" >"$log" 2>&1 &
    BG_PIDS+=($!); BG_NAMES+=("$name"); BG_LABELS+=("$label"); BG_LOGS+=("$log"); BG_STARTS+=($SECONDS)
}

collect_checks() {
    local i code took
    # (bash 3.2, which macOS ships, treats an empty array as unset.)
    [[ ${#BG_PIDS[@]} -eq 0 ]] && return
    for i in "${!BG_PIDS[@]}"; do
        wait "${BG_PIDS[$i]}"
        code=$?
        # From its start to when it was collected: an upper bound on its own
        # time when it finished before the checks it ran beside.
        took="$(printf '%4ds' $((SECONDS - BG_STARTS[$i])))"
        if [[ $code -eq 0 ]]; then
            RESULTS+=("  ok    (exit 0)   $took  ${BG_LABELS[$i]}")
            mkdir -p "$STAMPS"
            echo "$ENGINE_HASH" >"$STAMPS/${BG_NAMES[$i]}"
        else
            RESULTS+=("  FAIL  (exit $code)   $took  ${BG_LABELS[$i]}")
            FAILED=1
            echo "===== FAILED: ${BG_LABELS[$i]} (exit $code) ====="
            tail -40 "${BG_LOGS[$i]}"
            echo "===== end ${BG_LABELS[$i]} ====="
        fi
        rm -f "${BG_LOGS[$i]}"
    done
    BG_PIDS=()
}

echo "Verifying at $(git rev-parse --short HEAD 2>/dev/null || echo 'unknown') ..."

if [[ $SLOW -eq 1 ]]; then
    # CI's weekly `miri` and `fuzz` jobs, started now and collected after the
    # other checks. Each builds under the nightly toolchain into a directory
    # of its own (target/miri, view-buffer/fuzz/target), so neither waits on
    # the builds below nor makes them wait. Both need a nightly toolchain
    # (Miri also its `miri` component and cargo-nextest, fuzz also `cargo
    # install cargo-fuzz`); a missing one FAILs here like any absent tool.
    # Fuzz runs for 20 s a target here against CI's 300 s: it checks that the
    # targets build and survive their seeds, a longer search is
    # `scripts/fuzz.sh 600`.
    ENGINE_HASH="$(engine_inputs)"
    start_check miri "miri (view-buffer unsafe core)" scripts/miri.sh
    start_check fuzz "fuzz (view-buffer parsers, 20 s each)" scripts/fuzz.sh 20
fi

run_check "cargo fmt --check"        cargo fmt --all -- --check
run_check "cargo clippy -D warnings" cargo clippy --workspace --all-targets --all-features -- -D warnings
run_check "cargo test view-buffer"   cargo test -p view-buffer --all-features
# view-buffer is otherwise only built with --all-features or polars-cv's
# feature set, so code outside its feature's gate went unnoticed (the blur
# body did). Mirrors ci.yml's "Build view-buffer without its optional features".
run_check "cargo check view-buffer (no default features)" \
    cargo check -p view-buffer --no-default-features
run_check "cargo check view-buffer (default features)" cargo check -p view-buffer
run_check "cargo test polars-cv"     cargo test -p polars-cv

# Supply-chain / license gate over the whole dependency tree (cloud transports
# pull in a large graph). `deny.toml` lives at the repo root. cargo-deny is a
# one-time `cargo install cargo-deny` (or the CI action) — a missing binary
# shows here as a clear FAIL, consistent with this script's no-false-green rule.
run_check "cargo deny"               cargo deny check
# cargo-deny cannot see the vendored crates (no registry source): each must be
# its upstream tarball plus the one patch committed for it. Needs the network.
run_check "vendor = upstream + patch" python3 scripts/check_vendor.py --latest

# The Python lanes need the compiled extension to match the working tree. The
# install is editable, so Python sources are always current while the .so stays
# at its last build -- a stale .so silently turns plugin tests into skips.
run_check "maturin develop (debug)"  uv run --no-sync --directory polars-cv maturin develop

# Right after `maturin develop`, cargo under this script's PyO3 environment must
# find maturin's build fresh. If maturin's spelling of that environment ever
# drifts from `with-pyo3-env.sh`'s derivation, this fails rather than the
# per-run rebuild quietly coming back.
run_check "pyo3 env matches maturin (no rebuild)" "$REPO_ROOT/scripts/with-pyo3-env.sh" --check

# `maturin develop` just built the extension, so from here a *missing* `_lib`
# is a real failure, not a not-yet-built skip. This flag makes
# `test_plugin_is_present_when_required` assert the extension is importable so
# the whole @plugin_required structural sweep cannot silently skip (e.g. if the
# build above failed but an old .so is gone). Mirrors ci.yml's Build-and-Test.
export POLARS_CV_REQUIRE_PLUGIN=1

# The structural lane runs first and on its own: it is what pre-commit runs,
# so when it fails the local hook would have caught this before the push, and
# saying so up front beats finding it under the full suite's output. It is a
# subset of the streaming fast lane below, which still runs it -- the point is
# the separate exit code, not skipping it later (and the coverage gate counts
# it). On every core like the lanes below: 18 s serial, 11 s with `-n auto`.
run_check "pytest (structural lane)" \
    uv run --no-sync --directory polars-cv pytest tests/ -q -n auto -m "structural and not slow"

# The lanes below run on every core (`-n auto`, pytest-xdist): each was
# single-threaded and they were 89% of this script's time (2026-10-08, 4 cores:
# fast lanes 4.8 + 3.4 min -> 1.7 + 1.1, slow lane 25 -> ~8). The tests are
# independent processes' work (each worker imports its own polars and plugin),
# and pytest-cov combines the workers' coverage before the gate. The slow
# lane's floor is its longest single test (`test_every_execution_axis_agrees_deep`,
# ~6 min), which no worker count splits.
#
# The primary behavioural lane runs under the default engine (streaming; the
# tests' conftest sets POLARS_ENGINE_AFFINITY via setdefault) and carries the
# coverage gate (`--cov`; the 95% floor is `fail_under` in pyproject).
run_check "pytest (fast lane, streaming + coverage)" \
    uv run --no-sync --directory polars-cv pytest tests/ -q -n auto -m "not network and not slow" --cov=polars_cv

# The dual-path guarantee: the same lane under the in-memory engine. The two
# engines chunk a plugin's inputs differently, so a chunk-boundary bug that
# passes under one fails under the other. No coverage here (same tests), and
# no structural guards: they read the source tree, not an engine's output, and
# both lanes above already ran them.
run_check "pytest (fast lane, in-memory)" \
    env POLARS_ENGINE_AFFINITY=in-memory \
    uv run --no-sync --directory polars-cv pytest tests/ -q -n auto -m "not network and not slow and not structural"

if [[ $SLOW -eq 1 ]]; then
    run_check "pytest (slow lane)" \
        uv run --no-sync --directory polars-cv pytest tests/ -q -n auto -m "slow and not network"
fi

run_check "ruff check"  uvx ruff check polars-cv/python polars-cv/tests polars-cv/benchmarks
run_check "ruff format" uvx ruff format --check polars-cv/python polars-cv/tests polars-cv/benchmarks

# Static type check of the shipped package (config in polars-cv/pyproject.toml
# under [tool.ty]). Reads the source and the committed .pyi stubs; needs the dev
# deps synced so polars/numpy imports resolve, but no compiled extension.
run_check "ty check" uvx ty@0.0.100 check --project polars-cv

# `--strict` matches the `docs` job in ci.yml: a warning fails the build instead
# of scrolling past.
#
# `--no-sync`, like the pytest lanes above, and for a sharper reason than
# consistency: letting `uv run` sync makes it rebuild the extension through the
# PEP 517 backend, which maturin runs at `--profile release`. That is a
# multi-minute re-optimisation of the whole polars stack on every verification,
# for a documentation build that does not use the extension at all.
#
# The docs dependencies are a separate group, so a checkout that has not run
# `uv sync --group docs` fails this check with a missing-module error. That is
# the same contract the pytest lanes already have with `--group dev`.
run_check "mkdocs build --strict" \
    uv run --no-sync --directory polars-cv mkdocs build --strict

# Miri and fuzz, started at the top.
collect_checks

echo
echo "Summary:"
printf '%s\n' "${RESULTS[@]}"
echo

if [[ $FAILED -eq 0 && $SKIPPED -gt 0 ]]; then
    echo "PASS ($SKIPPED skipped as unchanged; --rerun runs them)"
elif [[ $FAILED -eq 0 ]]; then
    echo "PASS"
else
    echo "FAIL — at least one check above exited non-zero"
fi
exit $FAILED
