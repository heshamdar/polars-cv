#!/usr/bin/env bash
#
# Run every view-buffer fuzz target for SECONDS each (default 60). CI's `fuzz`
# job and `scripts/verify.sh --slow` both run this, with different budgets.
#
# Needs `cargo install cargo-fuzz` and a nightly toolchain; a missing one is a
# FAIL, not a skip. The first crashing target fails the run, and its input is
# left under view-buffer/fuzz/artifacts/<target>/ (`cargo +nightly fuzz tmin`
# shrinks it).
#
# `-rss_limit_mb` / `-malloc_limit_mb`: an image decode is held to `image`'s
# 512 MiB budget, so a single allocation above 1 GiB is a missing budget check,
# and the process as a whole stays under 3 GiB.
#
# Usage: scripts/fuzz.sh [SECONDS]

set -euo pipefail

SECONDS_PER_TARGET="${1:-60}"
cd "$(dirname "${BASH_SOURCE[0]}")/../view-buffer"

for target in parse_blob image_decode png_rows jpeg_scaled; do
    echo "== fuzz: $target (${SECONDS_PER_TARGET}s)"
    # fuzz/corpus/ is the (ignored) working set the fuzzer grows; fuzz/seeds/
    # holds the committed seeds and is only read. Paths are relative to
    # view-buffer/, where cargo-fuzz starts the target.
    mkdir -p "fuzz/corpus/$target"
    cargo +nightly fuzz run "$target" "fuzz/corpus/$target" "fuzz/seeds/$target" -- \
        "-max_total_time=${SECONDS_PER_TARGET}" \
        -rss_limit_mb=3072 -malloc_limit_mb=1024
done
