# Vendored `fdeflate` 0.3.7

Source: crates.io `fdeflate` 0.3.7 (MIT OR Apache-2.0, both licence files kept),
wired in by the workspace's `[patch.crates-io]`: it inflates the PNGs that `png`
reads and the zlib strips and tiles of TIFFs (`view-buffer/src/interop/tiff.rs`).
The compressor, which the TIFF encode uses too, is unchanged. Tests and
dev-dependencies are not vendored.

## Local changes

All in `src/decompress.rs` and the new `src/lanes.rs`, without `unsafe`, which the
crate forbids. None changes what a stream inflates to or whether it is refused.

- **A block decoded in eight places at once** (`src/lanes.rs`; where `IN_LANES`
  says so, which is on Apple silicon, the only cores it was measured on):
  decoding a photo's block is one chain of table lookups, and a core spends most
  of the time waiting for the next. Eight lanes run in one loop, all but the first
  started at a guess: a decoder of a Huffman code falls into step with the right
  one soon after (Klein and Wiseman, "Parallel Huffman Decoding with Applications
  to JPEG Files", 2003), here after some 20 symbols. The matches are copied
  afterwards, in order. The lanes stop before anything unusual, which is then the
  release's loops to decode, or to refuse. They are not asked for blocks with
  fixed codes, with codes nearly all of one length (noise), or with more than six
  bytes to a bit (flat images and masks): there they are no faster. Where most of
  them do not fall into step, or blocks are too short to build tables for, they
  leave the next ones alone, for longer each time.
- **An error is returned once the output before it has been**, not in its place:
  a caller that inflates 64 KiB at a time still gets all that is whole, and one
  that stops when it has enough does not hear of an error after that. A wrong
  checksum still comes at once. `read` can return before it is at the end of its
  input or its output.
- **The main loop** keeps its state in locals and takes up to four table entries
  from the bits it has; runs and short matches are written by the loop itself,
  without a call to `memset` or `memcpy`.

One core of an Apple M4 Max, us to inflate a 640x480 photo, with 0.3.7 as released
and now: written by Pillow 1030 and 540, by OpenCV 1120 and 510, 16-bit gray 630
and 310. Of 1,914 streams of 78 kinds, from photos to masks and from one block to
one every 100 bytes, all take 0.7 of the release's time or less together, 38 are
over 5% slower, and a mask of 8 KB is the slowest at 1.3 times.

When these were written, 60,000 streams of random codes, whole and in pieces of
any size, and over two million damaged ones came out as from the release, a third
with overflow checks on. Guarded by `view-buffer/tests/it/inflate.rs` and the PNG
tests of `view-buffer` and `polars-cv`.
