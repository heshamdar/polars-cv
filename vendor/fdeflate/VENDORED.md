# Vendored `fdeflate` 0.3.7

Source: crates.io `fdeflate` 0.3.7 (MIT OR Apache-2.0, both licence files kept),
wired in by the workspace's `[patch.crates-io]`: it inflates the PNGs that `png`
reads. The compressor, which the TIFF encode uses too, is unchanged. Tests and
dev-dependencies are not vendored.

## Local changes

All in `src/decompress.rs`, without `unsafe`, which the crate forbids. None changes
what a stream inflates to or whether it is refused.

- **The main loop** keeps its state in locals and takes up to four table entries
  from the bits it has; runs and short matches are written by the loop itself,
  without a call to `memset` or `memcpy`.
- **A second cursor** (ARM only): in a block without matches but runs of one byte,
  which is what OpenCV writes by default, decoding is one chain of table lookups.
  A second cursor starts at a guess further on in the block. What it decodes
  counts from where the first one arrives at a place it has been, as two decoders
  of a Huffman code fall into step (Klein and Wiseman, 2003), so that it is exact.
  Blocks of less than a bit a byte do without.

An OpenCV photo inflates 1.35 times as fast, a Pillow one 1.07 (Apple M4 Max). When
these were written, 58,000 whole and damaged streams in pieces of random size and
13,500 of random codes came out as from the release. Guarded by the PNG tests of
`view-buffer` and `polars-cv`.
