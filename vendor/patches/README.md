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
resize, JPEG, PNG, WebP and TIFF tests: output must stay bit-identical.

To edit vendored code: edit `vendor/<crate>`, then regenerate its patch the
same way. `scripts/check_vendor.py --latest` also reports a newer upstream
release; cargo-deny does not check a vendored crate against RustSec.
