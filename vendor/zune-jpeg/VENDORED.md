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

- **`JpegDecoder::decode_sound`** (new module `src/sound.rs` with all in
  `src/sound/`, for 64-bit ARM and for x86-64 with AVX2, BMI1, BMI2 and LZCNT, and the
  trait in `src/team.rs`): a second decode beside the release's, for
  undamaged files, baseline in one scan or progressive, with 4:4:4, 4:2:2, 4:4:0
  or 4:2:0 chroma or none: most photos. It gives `decode`'s pixels, or `None`
  and leaves the decoder as it was, so a file it gives up on is the release's to
  decode, damage and all. Two to three times as fast (one core of an Apple M4
  Max, us a file: COCO photos 931 to 424, 4:2:0 ones of the same size 550 to
  278, at half the size 508 to 211, progressive ones 1560 to 500, 11 megapixels
  17,600 to 9,000). Asked for a window of the image, it gives the pixels in that
  alone, in less time still (random resized crops of COCO photos, 42% of the image
  on average: 448 to 330). Six parts:
  - *The scan* is decoded by five lanes (three on x86-64) in one loop on one core,
    each in its own part, which fill each other's waits. A lane that starts in the
    middle guesses where a block starts and is believed from where the lane before it
    meets it (Klein and Wiseman, "Parallel Huffman Decoding with Applications to
    JPEG Files", 2003); restart intervals need no guess. No unsafe code but
    x86-64's.
  - *The inverse DCT* runs over a row of MCUs at a time, sorted by how many
    coefficients the blocks have, columns first from the file's own order: 42
    cycles a block where the kernels for one block take about 85. It has kernels
    for 8x8, 4x4, 2x2 and 1x1 samples a block, for the full size and a half, a
    quarter and an eighth of it.
  - *Upsampling and colour* are the release's, a row of MCUs at a time. On x86-64
    4:2:0 and 4:2:2 have kernels of their own that do both at once, as on ARM. The
    output is cleared by the row too, just before it is written: cleared as a whole it
    goes out to memory and comes back, which counts where all cores wait for the memory.
  - *Progressive files*: the scans go on together, 128 blocks at a time, each
    after those it refines, so that the blocks stay in the cache. Up to three of
    them run in one loop on one core. For a refinement it is counted beforehand
    how many coefficients come before each zero of a block, so that a symbol
    takes a lookup and no branch.
  - *A baseline file of a megapixel or more* is shared between the caller's
    threads (`Team`), if it has any idle: each decodes a stretch of the scan
    from a guess, the stretches are joined, and bands of rows are rendered. 11
    megapixels take 2.1 ms on 14 cores. A scan with restart markers is cut by its
    bytes too, and a stretch has the intervals that start in it. That holds the
    image's coefficients: as much memory as its pixels, or twice that where chroma
    is not subsampled. An image is not shared where they would take over 256 MB,
    nor for an output of reduced size.
  - *A window* takes the scan down to the last row of MCUs it needs, as near as the
    bytes of the rows so far tell where that ends, and transforms, upsamples and
    converts only the MCUs it shows; the DC values of the others are added up. The
    pixels are those of `decode` even if the file is damaged below the window:
    `decode` goes from top to bottom through a baseline scan, and changes nothing
    above the damage. Of a progressive file it leaves out all scans after a damaged
    one, for the whole image, so there all scans but the last are read to their
    ends, and only that one stops at the window.

  On **x86-64** the same loops run with other kernels, chosen when the program runs. What
  differs, for a core with 16 registers and 32 KB of first-level cache: three lanes, not five,
  with half as many blocks each, as two threads may share the second-level cache;
  a table entry whose fields are bytes, each loaded by itself (`Found` in
  `src/sound/lanes.rs`); and an inverse DCT that takes two blocks at a time, one to each half
  of a register (`src/sound/idct/avx2.rs`), at full size and at a half and a quarter. One
  core of a Xeon Gold 6240, us a file, 60 COCO photos of 640x480: 2440 to 1510, the same at
  4:2:0 and quality 90 1440 to 1000, at half the size 1560 to 740, progressive 3800 to 2010.
  Images of 96x96 pixels and more gain, smaller ones take as long as before.

  Left to `decode`, as they gain nothing: gray images up to 64x64 pixels, 4:2:0
  ones up to 80x80, or 112x112 if they have other tables than the last one, and
  restart intervals of under four blocks. Where most lanes do not fall into step, as
  in a repeating pattern, the first goes on alone for a while.

  Guarded by `view-buffer/tests/it/jpeg_sound.rs` and `jpeg_progressive.rs`:
  random files, extreme values and damaged files held to `decode`, at every size
  and shared or not, each as a whole and in a few windows. When they were written,
  a million damaged files gave no other pixel either, and nor did 1.7 million when
  windows came, 300,000 of these being of files that are not sound.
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
- **Huffman tables built faster, and once** (`make_derived_table` and `shared`
  in `src/huffman.rs`, `parse_huffman` in `src/headers.rs`): the AC table is
  filled a run of entries at a time, a finished table is moved once, not four
  times, and a file whose tables are those of the last ones on the thread, as
  most files' are (libjpeg's defaults), builds none. Parsing the headers takes
  0.8 us, or 4.2 with tables of the file's own, not 7.5: all of a metadata
  read, and up to a third of a 64x64 decode.
- **ARM colour conversion** (`src/color_convert/neon64.rs`, `post_process` in
  `src/mcu.rs`): 1.3 to 1.5 times as fast by fewer operations a pixel, in safe
  functions. The fused 4:2:0 kernel takes every width, not only multiples of
  16, and 4:2:2 has one too.
- The manifest declares an empty `[workspace]`, so the crate is its own
  workspace root wherever the checkout sits (see the comment there).

Each is separate: drop one when upstream ships an equivalent, and the
directory with the last.
