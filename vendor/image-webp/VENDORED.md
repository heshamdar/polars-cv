# Vendored `image-webp` 0.2.5

Source: crates.io `image-webp` 0.2.5 (MIT OR Apache-2.0, both licence files
kept), wired in by the workspace's `[patch.crates-io]`: it is the WebP codec
`image` calls. view-buffer names it by path only so that the sdist ships it.

## Local changes

All in decoding lossy (VP8) images, and all but the last without `unsafe`, which
the crate forbids elsewhere. None changes a pixel, or which files are refused.
These but the last equal the decodes of the copy before them, whose 49,000 equalled
the release's: 2,660 of intact files (every filter, segment and quality setting
`cwebp` has, 1 to 8 partitions, alpha), 200,000 of files with bytes changed or cut
off, and over a million of frames written at random with extremes in every field
(still, with alpha and animated, most of them damaged). Guarded by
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
- **x86-64 processors with AVX2** (`src/lossy/avx2/`; its `is_supported` asks the
  processor at run time, and any other one has the code above): the same steps once
  more, in 11.7 ns/px, not 22.9 (libwebp 1.5: 15.5; one core of a Xeon Gold 6240, 60
  COCO photos at quality 80). Its `unsafe` enters the functions that are compiled
  for these processors, and loads and stores arrays. Four parts:
  - *Coefficients*: half of the time went to wrong guesses of what a bit is. So no
    bit is branched on: conditional moves pick its part of the range and the next
    node of a table, made from the image's token probabilities, that has the token
    tree of each coefficient with the levels up to 10. An image of fewer than 16
    macroblocks, for which that table does not pay, coefficients near the end of
    the data and very large ones are left to the reader above.
  - *Inverse DCT and prediction*: four blocks at a time, in 16 bits. A 4x4 block is
    predicted by the same byte shuffles in any mode, without a branch either.
  - *Loop filter*: all edges of a macroblock while it is in registers, each row of
    macroblocks as soon as it is decoded.
  - *Colour conversion*: 32 pixels at a time.

  With the path and with it switched off, 771,000 files gave the pixels, or the
  error, that they gave before it: 30,800 written by libwebp with every setting,
  219,100 such ones damaged or cut short, 455,300 random frames and 66,200
  animations. A debug build does every frame both ways and compares them, and
  `view-buffer/tests/it/webp_lossy.rs` holds random frames to checksums of what
  they decoded to before.

The manifest drops the dev-dependencies and declares an empty `[workspace]`.

## Fixes that no release has

Beside those changes for speed, these mend faults, as of 2026-12-27. Drop each when a
release has it. The first two change which files are refused.

- **Frames given two sizes** (`read_frame` in `src/decoder.rs`): an animation gives the
  size of each of its frames, and a frame gives it again in its own header. The release
  refuses a frame where the two differ, but not a lossy one with alpha: it panics for
  most of those and draws the others wrong. All are refused here. libwebp goes by the
  frame's own size and draws any that fits on the canvas. Upstream's issues 182 and 215,
  and five open fixes that do the same.
- **Back references of 57 and 58 bits** (`decode_image_data` in
  `src/lossless/decoder/mod.rs`): the release has at least 56 bits at hand when a symbol
  begins, and refuses a file as corrupt where one needs more. Here the reader is filled
  again before the distance, as in upstream's open pull request 224.
- **A chunk's claimed size** (`read_chunk` in `src/decoder.rs`): the release makes room
  for all that an EXIF chunk claims, up to 4 GiB, before it reads any of it. Here room is
  made for what is there. Pull request 3135 of `image`, open, describes it, and would hold
  the claim to the caller's limit, 512 MiB.
- **An EXIF chunk that the header does not name** (`exif_metadata` in `src/decoder.rs`):
  the release gives it if it has read that far, which it does only for a file that is
  all there. Here there is none, as for libwebp. Not reported upstream.
- **An assertion** (`blend_channel_nonpremult` in `src/alpha_blending.rs`) that is false
  for an alpha of 1 over one of 0 with a channel of 255, where the result is right. It
  stopped builds with debug assertions. Not reported upstream.
