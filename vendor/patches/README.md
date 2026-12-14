# Vendored crates: upstream release + one patch

Each directory under `vendor/` is a crates.io release with a small local
patch (the crate's own `VENDORED.md` says what the patch does and why).
`manifest.json` names the release (version and tarball SHA-256), the files
of the tarball that are not vendored, and the patch. `scripts/check_vendor.py`
re-derives each crate from those and fails on any difference, so the local
changes are exactly the committed patch.

To move a crate to a new upstream release: extract the new tarball, delete
the `excluded` files, apply the patch (`patch -p1`), fix any rejects, copy the
result over `vendor/<crate>`, regenerate the patch with `diff -ruN` against
the pristine extraction, and update `manifest.json`. Then re-run the engine's
resize and JPEG tests: output must stay bit-identical.

To edit vendored code: edit `vendor/<crate>`, then regenerate its patch the
same way. `scripts/check_vendor.py --latest` also reports a newer upstream
release; cargo-deny does not check a vendored crate against RustSec.

## When zune-jpeg 0.5.16 is released

Upstream merged scaled decode (etemesi254/zune-image#498,
`DecoderOptions::jpeg_set_scale`), which is what most of the zune-jpeg patch
adds. When 0.5.16 ships:

- Drop `vendor/zune-jpeg` and its `[patch.crates-io]` entry, and move
  `decode_jpeg_planned` (`polars-cv/src/execute.rs`) to upstream's scaler.
- At the same time, retire the second scaled JPEG decoder: `source(
  decode_max_size=)` goes through the `jpeg-decoder` crate
  (`decode_jpeg_long_side`, same file). One decoder should serve both.
- Upstream's scaled pixels are not known to match the local ones: re-run
  `view-buffer/tests/it/jpeg_scaled.rs` and the JPEG decode evals, and expect
  to re-bless goldens. That is a deliberate output change and needs a
  CHANGELOG entry.
- The local skip of unread progressive AC scans at 1/8 scale has no upstream
  equivalent; it is lost unless upstreamed first.
- zune-core: check whether the release carrying etemesi254/zune-image#543
  restores 0.5.0 decode speed; if so its vendored copy can go too.
