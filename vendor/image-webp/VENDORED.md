# Vendored `image-webp` 0.2.5

Source: crates.io `image-webp` 0.2.5 (MIT OR Apache-2.0, both licence files
kept), wired in by the workspace's `[patch.crates-io]`: it is the WebP codec
`image` calls. view-buffer names it by path only so that the sdist ships it.

## Local changes

All in the lossy (VP8) decoder, all without `unsafe`, which the crate forbids.
None changes a pixel, or which files are refused: 49,000 decodes of intact,
cut and bit-flipped files (every filter, segment and quality setting `cwebp`
has) equal the release's. Guarded by `polars-cv/tests/test_webp_decode.py`,
which holds the decode to libwebp's.

A lossy photo decodes in 10.5 ns/px, not 16.9 (libwebp: 8.2; Apple M4 Max, one
thread, 20 COCO photos at quality 80). By part:

- **Loop filter** (`src/lossy/loop_filter.rs`, and its calls in `mod.rs`): an
  edge of 16 or 8 samples at a time in saturating 8-bit loops that compile to
  vector instructions, not sample by sample in 32 bits.
- **Coefficients** (`read_coefficients` in `src/lossy/arithmetic_decoder.rs`):
  a block is read in one span with its branches written out, not one call a
  token through a generic tree walk. The token-by-token reader still reads the
  last bytes of a partition.
- **Inverse DCT** (`src/lossy/transform.rs`): in 32 bits when the block's
  values allow it, and a fill when only its DC is set.
- **Colour conversion** (`src/lossy/yuv.rs`): a row's chroma is upsampled
  first, then 16 pixels at a time are converted, in 16 bits.

The manifest drops the dev-dependencies and declares an empty `[workspace]`.
