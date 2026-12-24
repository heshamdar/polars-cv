# Vendored `png` 0.18.1

Source: crates.io `png` 0.18.1 (MIT OR Apache-2.0, both licence files kept),
wired in by the workspace's `[patch.crates-io]`: the PNG codec `image` calls, and
`ImageAdapter::decode_png_rows` directly. Its inflater is the vendored `fdeflate`
(`vendor/fdeflate/VENDORED.md`). Benches, examples and dev-dependencies are not
vendored.

## Local changes

None changes a pixel, an error, or which files are refused. All are in undoing
the filters, which on ARM is 3 to 4 times as fast (Apple M4 Max; with the
inflater's changes a whole photo decodes 1.4 to 1.5 times as fast, 6 megapixels
2.2 times).

- **Four rows at a time** (new `src/filter/neon.rs`, called from
  `src/decoder/unfiltering_buffer.rs`; ARM only): a pixel of the Paeth or Avg
  filter needs the one before it, so a row is one long chain of steps. Four rows,
  each three pixels behind the row above, are four chains, one pixel of each to a
  register: 2.7 cycles a pixel, not 11.8, for Paeth on RGB. Rows of other filters
  can be among them. Two rows at 6 and 8 bytes a pixel. Rows under 64 pixels, and
  batches with little Paeth or Avg in them, go one at a time as before.
- **Reading ahead** (`src/decoder/mod.rs`): `next_frame` inflates up to four rows
  before it undoes their filters. An error met on the way is held back until the
  row that needs the data, so that every row before it comes out as it did.
- `filter_paeth_stbi` allows itself to be unused, as it is on ARM: cargo shows the
  warnings of a path dependency.
- `forbid(unsafe_code)` is `deny`, with four allowed blocks in `neon.rs`: a load
  from and a store to an array of 16 bytes, and two calls into functions that
  need NEON, which the module is only compiled with. All access to rows is
  through checked slices.

When these were written, 36,000 files of every colour type and depth, intact and
damaged, gave the release's pixels and errors, by `next_frame`, by `next_row` and
by mixes of both. Guarded by `view-buffer/tests/it/png_rows.rs` and the PNG tests
of `polars-cv/tests`.

Drop them when a release of `png` undoes filters several rows at a time.
