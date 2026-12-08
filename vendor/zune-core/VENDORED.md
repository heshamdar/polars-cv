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
  (`src/bytestream/reader/zcursor_std.rs`, new): zune-core 0.5.0's own
  `ZCursor` reader, line for line, the one polars-cv 0.42.0 shipped. To let
  it apply, `ZCursor` is no longer `std::io::BufRead` (it is still `Read`
  and `Seek`); nothing in this workspace reads it as one.

  Within the data it gives every result and position the generic
  implementation gives. Past the end it is 0.5.0's: a fixed-size read that
  does not fit is `Generic("Cannot satisfy read")` rather than
  `NotEnoughBytes`, `read_u8` past the end moves the position on, a rewind
  before the start is a `SeekError`. A first version of this file kept
  0.5.4's behaviour there too; it was as fast as this one in a standalone
  decode but about 11% slower inside polars-cv's own build, where the JPEG
  scan loop compiles differently (several equivalent rewrites of the reader
  moved that loop by up to 10% either way). This one decodes at 0.42.0's
  speed in polars-cv.
- `ZByteReaderTrait` has `read_const_bytes` and `read_const_bytes_no_error`
  again (removed in 0.5.1), now as provided methods whose defaults are what
  0.5.4 does, and `ZReader`'s fixed-size reads (`read_fixed_bytes_or_error`,
  `read_fixed_bytes_or_zero`, `read_u8_err`, the `get_*` integer reads) call
  them as in 0.5.0.
- The manifest declares an empty `[workspace]`, so the crate is its own
  workspace root wherever the checkout sits (see the comment there).

Checked against the first version (0.5.4's behaviour past the end): 5,000
COCO images whole, and 1,000 of them each cut short at 12 points, with a byte
flipped at 4 and an end-of-image marker written at 4, through `image`'s
decode and orientation read and zune-jpeg's full, 1/2, 1/4 and 1/8 decodes
with and without luma: the same pixels and the same success or failure in
every one of 170,357 outcomes. 12,546 errors, all on files cut short before
their scan data, read `Generic I/O error: Cannot satisfy read` where they
read `Not enough bytes, expected 1 but found 0`: 0.42.0's messages.
Guarded by `view-buffer/tests/it/zune_core_reader.rs`.

Drop this directory and the patch once upstream ships an equivalent.
