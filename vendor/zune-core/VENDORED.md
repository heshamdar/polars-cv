# Vendored `zune-core` 0.5.4

Source: crates.io `zune-core` 0.5.4 (MIT OR Apache-2.0 OR Zlib, all three
licence files kept), wired in by the workspace's `[patch.crates-io]`. It is
the byte reader every 0.5.x zune decoder reads through: the vendored
zune-jpeg, so every JPEG `image` decodes, and zune-png.

Only `src/`, the licences, README and CHANGELOG are vendored, with the
published (normalised) manifest.

## Local changes

The in-memory reader, `ZCursor`, is fast again under the `std` feature.
Since 0.5.1 it implemented `std::io::BufRead`, so under `std` it read through
the generic `BufRead + Seek` implementation: a `read` call, a copy loop and an
error path for every byte, and for every 4-byte refill of a JPEG scan's bit
buffer. That made a full JPEG decode about 13% slower than with 0.5.0 (Apple
M4, COCO val2017: 710 against 820 images/s on one thread, 7,900 against 9,200
on 14).

- `ZCursor` has its own `std` implementation of `ZByteReaderTrait`
  (`src/bytestream/reader/zcursor_std.rs`, new): direct slice access for the
  common case of each read, and otherwise exactly what the generic
  implementation runs, so every result, position and error is unchanged.
  To let it apply, `ZCursor` is no longer `std::io::BufRead` (it is still
  `Read` and `Seek`); nothing in this workspace reads it as one.
- `ZByteReaderTrait` has `read_const_bytes` and `read_const_bytes_no_error`
  again (removed in 0.5.1), now as provided methods whose defaults are what
  0.5.4 does, and `ZReader`'s fixed-size reads (`read_fixed_bytes_or_error`,
  `read_fixed_bytes_or_zero`, `read_u8_err`, the `get_*` integer reads) call
  them as in 0.5.0.
- The manifest declares an empty `[workspace]`, so the crate is its own
  workspace root wherever the checkout sits (see the comment there).

Checked byte for byte: one program decoding 1,000 COCO images under 12
truncations and corruptions each, the other 4,000 whole, and the
`view-buffer/tests/it/jpeg_scaled/` files, through `image` and zune-jpeg's
full, scaled and luma decodes, produces the same pixels and the same errors
(97,548 outcomes, 624 of them errors) with stock 0.5.4 and with this copy.
Guarded by `view-buffer/tests/it/zune_core_reader.rs`.

Drop this directory and the patch once upstream ships an equivalent.
