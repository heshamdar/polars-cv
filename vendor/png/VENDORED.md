# Vendored `png` 0.18.1

Source: crates.io `png` 0.18.1 (MIT OR Apache-2.0, both licence files kept),
wired in by the workspace's `[patch.crates-io]`: the PNG codec `image` calls, and
`ImageAdapter::decode_png_rows` directly. Its inflater is the vendored `fdeflate`
(`vendor/fdeflate/VENDORED.md`). Benches, examples and dev-dependencies are not
vendored.

## Local changes

None changes a pixel of a sound file. Of a damaged one

- an indexed image whose palette ends within a colour is refused, where the release
  panics;
- a colour profile of over 16 MiB is left out, as one over the limits is;
- what is wrong after the last pixel is not reported: the inflater gives the
  pixels first, and the release looks no further than the chunk they end in;
- as many rows come out before the error, or more, but for a few files in 100,000
  that lose up to 33 KiB of them;
- one in 100,000 that is cut short inside its last symbols, in chunks of a few
  bytes, is refused, which the release decodes.

With the inflater's changes a whole photo decodes 2 to 2.4 times as fast on one
core of an Apple M4 Max, 11 megapixels 2.2 to 2.8 times.

- **Chunks joined** (`src/decoder/stream.rs`): most encoders put 8 KiB of data in
  an `IDAT` chunk, and the inflater is the faster the more it has at once. Where the
  reader's buffer has several chunks whole, and their checksums are right, their
  data goes to it in one piece, 256 KiB at most. Not if it is to look at the
  Adler-32 checksum, which `image` and polars-cv leave alone.
- **64 KiB inflated at a time**, not 8 (`src/decoder/unfiltering_buffer.rs`). Both
  on Apple silicon, for its inflater.
- **Four rows at a time**, 3 to 4 times as fast (new `src/filter/neon.rs`, called from
  `src/decoder/unfiltering_buffer.rs`; ARM only): a pixel of the Paeth or Avg
  filter needs the one before it, so a row is one long chain of steps. Four rows,
  each three pixels behind the row above, are four chains, one pixel of each to a
  register: 2.7 cycles a pixel, not 11.8, for Paeth on RGB. Rows of other filters
  can be among them. Two rows at 6 and 8 bytes a pixel. Rows under 64 pixels, and
  batches with little Paeth or Avg in them, go one at a time as before.
- **Sub**, one row as a running sum in a register (`sub` in `src/filter/neon.rs`,
  called from `src/filter/mod.rs`; ARM only).
- **Reading ahead** (`src/decoder/mod.rs`): `next_frame` inflates up to four rows
  before it undoes their filters. An error met on the way is held back until the
  row that needs the data, so that every row before it comes out as it did.
- **The encoder's adaptive filter in one pass** (`least_sum_filter` in
  `src/filter/mod.rs`, for `sum_buffer`): it wrote a row by each of the four
  filters, added up each result in a pass of its own and often filtered once
  more. All four need the same four bytes. The choice is the same, so the file
  is too. With the compressor's change (`vendor/fdeflate/VENDORED.md`) a 640x480
  photo encodes in 585 us, not 1,155.
- `filter_paeth_stbi` allows itself to be unused, as it is on ARM: cargo shows the
  warnings of a path dependency.
- `forbid(unsafe_code)` is `deny`, with four allowed blocks in `neon.rs`: a load
  from and a store to an array of 16 bytes, and two calls into functions that
  need NEON, which the module is only compiled with. All access to rows is
  through checked slices.

When these were written, 36,000 files of every colour type and depth and 65,000
damaged ones gave the release's pixels, by `next_frame`, by `next_row` and by mixes
of both, and 1.2 million random images encoded to its files. Guarded by
`view-buffer/tests/it/png_rows.rs`, `png_encode.rs` and the PNG tests of
`polars-cv/tests`.

Two more changes are for damaged files, both in `src/decoder/stream.rs` and guarded by
`view-buffer/tests/it/png_chunks.rs`:

- **A palette that ends within a colour** (`parse_plte`): `create_rgba_palette` took
  three bytes where one or two were left, a panic. In an image that is not indexed
  nothing reads the palette, so such a one still decodes, as by libpng. Fixed upstream
  for images of any kind (image-rs/image-png#682), but not released (#721).
- **A colour profile** is inflated to 16 MiB at most (`parse_iccp_raw`), whatever the
  limits. `image` 0.25 opens the PNG in an icon without any (image-rs/image#3078, fixed
  but not released), and 4 MB can inflate to 4 GB. Nothing here reads the profile.

Drop them when a release of `png` undoes filters several rows at a time; the check of
the palette with its next release, and the limit on the profile with `image`'s.
