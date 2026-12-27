# Vendored `fast_image_resize` 6.2.0

Source: crates.io `fast_image_resize` 6.2.0 (MIT OR Apache-2.0, licence files
kept), wired in as a path dependency of `view-buffer` (not a
`[patch]`, so the sdist ships it).

Only `src/`, the licences, README and CHANGELOG are vendored. The manifest
drops tests, benches, dev-dependencies, profiles and the `for_testing`
feature's test dependencies (the feature is kept, empty, because `src` names
it in `cfg`s).

## Local changes

- `Resizer` caches convolution coefficients (`src/resizer.rs`:
  `CoefficientsKey`, `CoefficientsCache`), keyed by one axis's source size,
  crop (exact bits), destination size, filter and kernel adaptivity; eight
  most-recently-used entries. They were recomputed on every call: about 10%
  of a decode → resize(224, lanczos3) → normalize pipeline's wall time. A hit
  returns a copy of what was computed, so results are bit-identical.
  `FilterType::Custom` bypasses the cache: its equality ignores the function.
  Nor are more than 2^20 weights kept: an axis of 40 million pixels made short
  has 2 GB of them. Guarded by `view-buffer/tests/it/resize_coefficient_cache.rs`
  and `copy_counts.rs`.
- On ARM CPUs with the dot product instructions, the u8 convolutions run in
  `src/convolution/neon_dot.rs` instead of the `neon.rs` files, which remain
  for other CPUs and where laying the pixels out for them does not pay (small
  and very narrow images, windows under four weights). Same integer sums, so
  the same bytes: a 640x480 to 224x224 Lanczos3 resize takes 0.21 ms instead of
  0.59 (RGB, M4 Max). Guarded by `view-buffer/tests/it/resize_simd.rs`, which
  holds every CPU extension to the portable kernels.
- `src/convolution/u8x3/neon.rs`: the last one to three weights of a window are
  applied to four pixels read from the rows themselves, where they were copied
  out first with a call to `memcpy` for each. A bilinear resize of an RGB image
  by less than half, whose windows are all that short, takes under half the
  time. Guarded by the same test.
- `ResizeOptions::vertical_first` says which pass of a convolution comes first,
  where the crate takes the one that is faster for the pixels. An image of
  1 x 45 million pixels made 224 x 224 takes 120 GB between the passes in one
  order and a few kilobytes in the other. Guarded by
  `view-buffer/tests/it/copy_counts.rs`.
- The manifest declares an empty `[workspace]`, so the crate is its own
  workspace root wherever the checkout sits (see the comment there).

Drop this directory and the path dependency once upstream ships an equivalent.
