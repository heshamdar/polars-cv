#!/usr/bin/env bash
#
# Run view-buffer's memory-safety selection under Miri. CI's `miri` job and
# `scripts/verify.sh --slow` both run this, so the selection is written once.
#
# Needs a nightly toolchain with the `miri` component
# (`rustup toolchain install nightly --component miri`); a missing one is a
# FAIL, not a skip. Miri interprets ~100x slower than a native run, so this is
# a selection, not the suite: the unit tests of the unsafe core, and the
# integration modules about soundness. polars-cv (a PyO3 cdylib) cannot run
# under Miri. What is left out, and why, is in view-buffer/AGENTS.md
# ("Robustness testing"); tests Miri cannot run carry `cfg_attr(miri, ignore)`
# with their reason.
#
# `-Zmiri-strict-provenance`: a pointer made from an integer is an error, not a
# guess. Isolation stays on (no test here reads the clock or a file).

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

export MIRIFLAGS="${MIRIFLAGS:--Zmiri-strict-provenance}"

# Unit tests: the strided walk and copies, the SIMD-dispatch map, the buffer's
# owned/borrowed storage and its constructors, dtype conversion, the layout.
cargo +nightly miri test -p view-buffer --all-features --lib -- \
    core::strided core::map core::buffer core::convert core::bytes \
    core::dispatch core::layout core::cut core::dtype

# Integration tests (one binary, `tests/it`): the allocator contract, blob
# parse/write, strides, zero-copy views, and the Polars buffer constructors.
cargo +nightly miri test -p view-buffer --all-features --test it -- \
    alignment_soundness:: blob_write:: stride_contract_fixes:: zero_copy:: \
    tensor_view:: polars_interop::
