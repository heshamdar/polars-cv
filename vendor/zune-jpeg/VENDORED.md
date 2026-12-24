# Vendored `zune-jpeg` 0.5.19

Source: crates.io `zune-jpeg` 0.5.19 (MIT OR Apache-2.0 OR Zlib, all three
licence files kept), wired in by the workspace's `[patch.crates-io]`. It
replaces the 0.5.x zune-jpeg `image` decodes JPEGs with as well as the one
polars-cv calls directly.

Only `src/`, the licences, README and Changelog are vendored. The manifest
drops the example and the (empty) dev-dependencies. Every feature `src` names
in `cfg`s is kept.

## Local changes

None changes a pixel of a valid file: the release's output is
libjpeg-turbo's, at full size and at every scale, and stays so. Guarded by
`view-buffer/tests/it/jpeg_scaled.rs`.

- **AC symbols two at a time** (new module `src/ac_pairs.rs`, one table a
  baseline AC Huffman table, read by `decode_mcu_block_fast`): one lookup of
  the 10-bit lookahead gives every whole symbol in it, up to two coefficients
  or a coefficient and the end of block, for one shift and one branch. About
  11% off a photo's whole decode (3.99 to 3.55 ns/px, Apple M4 Max, 100 COCO
  photos). Costs 8 KiB and about 2.5 us a table, so an image under 128x128
  pixels does without. Damaged data can come out differently: 5 of 94,500 decodes of
  cut, flipped and marker-injected files did, all of one file whose scan held
  a stray marker, where the release's own result hangs on how far its reader
  is ahead.
- **Unread progressive scans** (`scan_is_unread` in `src/mcu_prog.rs`): an AC
  scan of a component the output leaves out (chroma, for luma output), or
  that scaled output takes from its DC alone (1/8), is passed over, not
  Huffman-decoded: 4.5 to 1.0 ns/px for a progressive file at 1/8. Damage in
  such a scan, or a file cut inside one, no longer shows in the output. A
  strict decode reads every scan.
- **Luma of a 4:4:0 file** (`src/mcu.rs`, `src/mcu_prog.rs`): the release
  counts such a file's MCU rows twice over when only its luma is asked for.
  It reads past the image, so a strict decode fails with "Exhausted data in
  the image" and a scaled one with "scaled block outside component"; the
  full-size lenient decode is right, but slower. The count is left alone
  here. Not reported upstream when this was written (2026-12-24).
- **`first_component_is_full_size`** (`src/decoder.rs`): asks whether luma is
  the largest component. The release's luma-only output of a file whose luma is
  subsampled reads past its short rows: wrong pixels where the image is one MCU
  row high, "Missing samples" elsewhere. Such a file is decoded in full here.
  Not reported upstream when this was written (2026-12-24).
- **Huffman tables built faster** (`make_derived_table` in
  `src/huffman.rs`, `parse_huffman` in `src/headers.rs`): the AC table is
  filled a run of entries at a time, and a finished table is moved once, not
  four times. Parsing the headers takes 4.2 us, not 7.5: all of a metadata
  read, a sixth of a 64x64 decode.
- The manifest declares an empty `[workspace]`, so the crate is its own
  workspace root wherever the checkout sits (see the comment there).

Each is separate: drop one when upstream ships an equivalent, and the
directory with the last.
