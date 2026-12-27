# Vendored `image-webp` 0.2.5

Source: crates.io `image-webp` 0.2.5 (MIT OR Apache-2.0, both licence files
kept), wired in by the workspace's `[patch.crates-io]`: it is the WebP codec
`image` calls. view-buffer names it by path only so that the sdist ships it.

## Local changes

All in decoding lossy (VP8) images, all without `unsafe`, which the crate forbids.
None changes a pixel, or which files are refused. These equal the decodes of the
copy before the latest changes, whose 49,000 equalled the release's: 2,660 of
intact files (every filter, segment and quality setting `cwebp` has, 1 to 8
partitions, alpha), 200,000 of files with bytes changed or cut off, and over a
million of frames written at random with extremes in every field (still, with
alpha and animated, most of them damaged). Guarded by
`polars-cv/tests/test_webp_decode.py`, which holds the decode to libwebp's.

A lossy photo decodes in about 8.8 ns/px, not 16.9 (libwebp 1.6: 8.4; Apple M4
Max, one thread, 20 COCO photos at quality 80). By part:

- **Loop filter** (`src/lossy/loop_filter.rs`, and its calls in `mod.rs`): an
  edge of 16 samples at a time (of the two chroma planes, 8 of each) in
  saturating 8-bit loops that compile to vector instructions, not sample by
  sample in 32 bits.
- **Boolean decoder** (`src/lossy/arithmetic_decoder.rs`): the range stays where
  its bits stand in the value instead of being normalised after each bit, which
  shortens the chain of steps from one bit to the next, and up to 6 bytes are
  loaded at once. The modes and the coefficients of a macroblock are each read in
  one span with the branches of their trees written out. What may have met the
  end of the data is read again by the same code with a check at each bit. So is
  a partition that begins with the byte 255, which no encoder writes: what the
  release makes of it depends on where it loads its data.
- **Inverse DCT** (`src/lossy/transform.rs`): in 32 bits when the block's
  values allow it, and a fill when only its DC is set. A block without any
  coefficients is not added to the prediction.
- **Colour conversion** (`src/lossy/yuv.rs`): a row's chroma is upsampled
  first, then 16 pixels at a time are converted, in 16 bits.
- **Alpha** (`fill_alpha` in `src/extended.rs`): the filter of a still image's
  alpha is undone a row at a time.

The manifest drops the dev-dependencies and declares an empty `[workspace]`.

## One fix that no release has

This one does change which files are refused. An animation gives the size of each of
its frames, and a frame gives it again in its own header. The release refuses a frame
where the two differ, but not a lossy one with alpha: it panics for most of those and
draws the others wrong. `read_frame` in `src/decoder.rs` refuses them all here.
libwebp goes by the frame's own size and draws any that fits on the canvas. Upstream
knows (its issues 182 and 215), and has five fixes that do the same, none merged on
2026-12-27: drop this when a release has one.
