#!/usr/bin/env bash
#
# Run view-buffer's memory-safety selection under Miri. CI's `miri` job and
# `scripts/verify.sh --slow` both run this, so the selection is written once.
#
# Needs a nightly toolchain with the `miri` component
# (`rustup toolchain install nightly --component miri`) and cargo-nextest
# (`cargo install cargo-nextest --locked`); a missing one is a FAIL, not a
# skip. Miri interprets ~100x slower than a native run, so this is a
# selection, not the suite: the unit tests of the unsafe core, and the
# integration modules about soundness. polars-cv (a PyO3 cdylib) cannot run
# under Miri. What is left out, and why, is in view-buffer/AGENTS.md
# ("Robustness testing"); tests Miri cannot run carry `cfg_attr(miri, ignore)`
# with their reason.
#
# Under nextest, which runs each test in its own Miri process, several at a
# time: `cargo miri test` runs them one after another on one core. Each test
# then has its own interpreter, so a data race between two tests that share
# state is not seen; nothing here shares any. MIRI_JOBS sets how many run at
# once (default: the cores, at most 8; a Miri process is memory-hungry).
#
# `-Zmiri-strict-provenance`: a pointer made from an integer is an error, not a
# guess. Isolation stays on (no test here reads the clock or a file).

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

export MIRIFLAGS="${MIRIFLAGS:--Zmiri-strict-provenance}"

cores="$(getconf _NPROCESSORS_ONLN)"
jobs="${MIRI_JOBS:-$(( cores > 8 ? 8 : cores ))}"

# Unit tests: the strided walk and copies, the SIMD-dispatch map, the buffer's
# owned/borrowed storage and its constructors, dtype conversion, the layout.
unit='kind(lib) & test(/^core::(strided|units|map|buffer|convert|bytes|dispatch|layout|cut|dtype)::/)'
# Integration tests (one binary, `tests/it`): the allocator contract, blob
# parse/write, strides, zero-copy views, and the Polars buffer constructors.
integration='binary(it) & test(/^(alignment_soundness|blob_write|stride_contract_fixes|zero_copy|tensor_view|polars_interop)::/)'
# The convolution's result, which is not cleared before it is written.
convolve='binary(it) & test(=convolve_ref::every_element_of_the_result_is_written)'

# A selection that matches nothing fails the run (nextest's default).
cargo +nightly miri nextest run -p view-buffer --all-features --lib --test it \
    -j "$jobs" --no-fail-fast -E "$unit" -E "$integration" -E "$convolve"
