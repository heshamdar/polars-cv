# Vendored `fdeflate` 0.3.7

Source: crates.io `fdeflate` 0.3.7 (MIT OR Apache-2.0, both licence files kept),
wired in by the workspace's `[patch.crates-io]`: it inflates the PNGs that `png`
reads and the zlib strips and tiles of TIFFs (`view-buffer/src/interop/tiff.rs`).
Its compressor writes the PNG and TIFF sinks' files. Tests and dev-dependencies
are not vendored.

## Local changes

In `src/decompress.rs`, the new `src/lanes.rs` and `src/lanes_x86_64.rs`, and
`src/compress.rs`. None changes what a stream inflates to, whether it is refused,
or a byte of what is compressed.

- **A block decoded in eight places at once** (`src/lanes.rs`; where `IN_LANES`
  says so, which is on Apple silicon, the only ARM cores it was measured on):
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
- **The same in three places on x86-64** (`src/lanes_x86_64.rs`, in the place of
  `lanes.rs`), on CPUs with BMI2, which it asks for at run time. Without it the
  release's loops decode all blocks. An x86-64 core has few registers and cannot
  reverse the bits of a word, so tables are looked up with the first bit lowest,
  each lane notes where it is after every lookup and nothing about matches, and
  these are found in the notes. Tables are filled in the order of the codes, a
  symbol's entries side by side, and then brought to that of the lookups. What the
  lanes cannot take is decoded one symbol after another from the same tables.
- `forbid(unsafe_code)` is `deny`, with a few allowed blocks in `lanes_x86_64.rs`:
  the call into functions that need BMI2, the table lookup (its check took a tenth
  of the time) and copies in steps of 16 and 32 bytes that are known to have room.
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

One core of a Xeon Gold 6240, the same: by Pillow 2177 and 1669, by OpenCV 2251 and
1807, a synthetic image of 256x256 509 and 355. Of 63 kinds of streams none takes over
6% longer than without the lanes, and most take 10 to 25% less.

- **The compressor without its two unpredictable branches** (`src/compress.rs`).
  It wrote a word whenever 64 bits were full; it now stores 8 bytes each time it
  has four codes, and moves on by the whole ones. And it coded a chunk of 8 bytes
  one by one if it ended in a zero, in case a run started there; up to five
  zeros are coded alike either way, so only a longer run is looked for. The
  output is collected in 4 KiB and not handed on 8 bytes at a time.

The residuals of a 640x480 photo take 425 us, not 780. 2.4 million random streams,
in calls of any length, came out as from the release. Guarded by `view-buffer/tests/it/png_encode.rs`,
which has the checksums of the release's files.

When these were written, 60,000 streams of random codes, whole and in pieces of
any size, and over two million damaged ones came out as from the release, a third
with overflow checks on. On x86-64 it was 195,000 streams of random codes, of real
files and of what other compressors make, half of them damaged or cut short, each
passed on in several ways, with BMI2 and without. Guarded by `view-buffer/tests/it/inflate.rs` and the PNG
tests of `view-buffer` and `polars-cv`.
