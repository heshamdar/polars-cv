//! Histogram equalization: each u8 channel mapped through its normalised
//! cumulative histogram, as one 256-entry table per channel.

use crate::core::buffer::ViewBuffer;
use crate::kernels::elementwise;

// ============================================================
// Histogram Equalization
// ============================================================

/// Histogram equalization for contrast enhancement.
///
/// Computes each channel's histogram and cumulative distribution, then maps
/// each pixel through its channel's normalized CDF. Input must be U8
/// (enforced by `working_dtype`). Output is U8.
///
/// The CDF's map is a 256-entry table per channel, so the rounding runs once
/// per value rather than once per element, and every channel is mapped in one
/// pass through the element-wise engine's table read: in place when the
/// packed rows are their data's only owner (a decoded image, or the packed
/// copy of a layout without packed rows, which so costs nothing extra), else
/// into a new buffer reading the rows where they lie.
pub(crate) fn apply_histogram_equalize(buf: ViewBuffer) -> ViewBuffer {
    // Read in place, at the view's own row stride (a crop, a vertical flip).
    let rows_buf = buf.to_dense_rows();
    // So the packed rows are their data's only owner, written in place.
    drop(buf);
    let shape = rows_buf.shape();
    let h = shape[0];
    let w = shape[1];
    let c = shape.get(2).copied().unwrap_or(1);
    if rows_buf.layout.num_elements() == 0 {
        // Nothing to count or map (and no channel to map by when `c` is 0).
        return ViewBuffer::from_vec_with_shape(Vec::<u8>::new(), shape.to_vec());
    }

    let histograms = channel_histograms(
        &rows_buf
            .dense_rows::<u8>()
            .expect("a rank-2 or rank-3 buffer has packed rows after to_dense_rows"),
        c,
    );
    let mut tables = Vec::with_capacity(c * 256);
    for hist in &histograms {
        tables.extend(equalized_values(hist, h * w));
    }
    elementwise::apply_channel_tables_u8(rows_buf, tables, c)
}

/// The equalized value of each u8 in a channel with histogram `hist` over
/// `total_pixels` pixels: its CDF less the smallest non-zero CDF value, scaled
/// to `[0, 255]` over the rest of the pixels and rounded (`f64::round`).
fn equalized_values(hist: &[u32; 256], total_pixels: usize) -> [u8; 256] {
    let mut cdf = [0u32; 256];
    cdf[0] = hist[0];
    for i in 1..256 {
        cdf[i] = cdf[i - 1] + hist[i];
    }

    // Find minimum non-zero CDF value
    let cdf_min = cdf.iter().copied().find(|&v| v > 0).unwrap_or(0);

    let denominator = (total_pixels as f64 - cdf_min as f64).max(1.0);
    cdf.map(|v| ((v as f64 - cdf_min as f64) / denominator * 255.0).round() as u8)
}

/// The histogram of each of the `c` channels interleaved in `rows`.
fn channel_histograms(rows: &[&[u8]], c: usize) -> Vec<[u32; 256]> {
    match c {
        1 => split_histograms::<4>(rows, 1),
        2 => split_histograms::<8>(rows, 2),
        3 => split_histograms::<12>(rows, 3),
        4 => split_histograms::<16>(rows, 4),
        _ => {
            let mut hists = vec![[0u32; 256]; c];
            for row in rows {
                for px in row.chunks_exact(c) {
                    for (hist, &v) in hists.iter_mut().zip(px) {
                        hist[v as usize] += 1;
                    }
                }
            }
            hists
        }
    }
}

/// [`channel_histograms`] for `K / c` sub-histograms per channel: element `j`
/// of each run of `K` (a whole number of pixels) counts into sub-histogram
/// `j`, of channel `j % c`. Equal neighbouring values (a flat region) then
/// increment different counters, where one histogram has each increment wait
/// on the store of the one before.
fn split_histograms<const K: usize>(rows: &[&[u8]], c: usize) -> Vec<[u32; 256]> {
    debug_assert_eq!(K % c, 0);
    let mut sub = [[0u32; 256]; K];
    for row in rows {
        // A row is whole pixels, so its tail starts on a pixel's first channel.
        let (runs, tail) = row.as_chunks::<K>();
        for run in runs {
            for j in 0..K {
                sub[j][run[j] as usize] += 1;
            }
        }
        for (j, &v) in tail.iter().enumerate() {
            sub[j][v as usize] += 1;
        }
    }
    let mut hists = vec![[0u32; 256]; c];
    for (j, counts) in sub.iter().enumerate() {
        for (total, &n) in hists[j % c].iter_mut().zip(counts) {
            *total += n;
        }
    }
    hists
}

#[cfg(test)]
mod tests {
    //! The kernel against the one it replaced, kept here as its oracle: a
    //! division and a rounding per element, a pass per channel. Every case
    //! must match it byte for byte, through both writes (in place, and into
    //! a new buffer while the input is shared).

    use super::apply_histogram_equalize;
    use crate::core::buffer::ViewBuffer;
    use crate::core::dtype::DType;
    use crate::kernels::pixel::convert_to_u8_for_image;
    use crate::ops::image::{apply_image_inner, ImageOp, ImageOpKind};

    /// The kernel before the per-channel tables, verbatim.
    fn oracle(buf: ViewBuffer) -> ViewBuffer {
        let rows_buf = buf.to_dense_rows();
        let shape = rows_buf.shape();
        let h = shape[0];
        let w = shape[1];
        let c = shape.get(2).copied().unwrap_or(1);
        let count = rows_buf.layout.num_elements();
        let rows = rows_buf
            .dense_rows::<u8>()
            .expect("a rank-2 or rank-3 buffer has packed rows after to_dense_rows");

        let total_pixels = h * w;
        let mut output = vec![0u8; count];

        for ch in 0..c {
            let mut hist = [0u32; 256];
            for row in &rows {
                for x in 0..w {
                    hist[row[x * c + ch] as usize] += 1;
                }
            }

            let mut cdf = [0u32; 256];
            cdf[0] = hist[0];
            for i in 1..256 {
                cdf[i] = cdf[i - 1] + hist[i];
            }

            let cdf_min = cdf.iter().copied().find(|&v| v > 0).unwrap_or(0);

            let denominator = (total_pixels as f64 - cdf_min as f64).max(1.0);
            for (y, row) in rows.iter().enumerate() {
                for x in 0..w {
                    let idx = (y * w + x) * c + ch;
                    let val = row[x * c + ch] as usize;
                    let equalized =
                        ((cdf[val] as f64 - cdf_min as f64) / denominator * 255.0).round() as u8;
                    output[idx] = equalized;
                }
            }
        }

        if c == 1 && shape.len() == 2 {
            ViewBuffer::from_vec_with_shape(output, vec![h, w])
        } else {
            ViewBuffer::from_vec_with_shape(output, vec![h, w, c])
        }
    }

    fn assert_same(got: &ViewBuffer, want: &ViewBuffer, case: &str) {
        assert_eq!(got.dtype(), DType::U8, "{case}");
        assert_eq!(got.shape(), want.shape(), "{case}");
        assert_eq!(
            got.to_contiguous().as_slice::<u8>(),
            want.as_slice::<u8>(),
            "{case}"
        );
    }

    /// `make()`'s equalization by the kernel, solely owned (written in
    /// place when packed) and shared (into a new buffer), against the oracle.
    fn check(make: impl Fn() -> ViewBuffer, case: &str) {
        let want = oracle(make());
        let owned = apply_histogram_equalize(make());
        assert_same(&owned, &want, &format!("{case}, owned"));
        let shared = make();
        let copied = apply_histogram_equalize(shared.clone());
        assert_same(&copied, &want, &format!("{case}, shared"));
        drop(shared);
    }

    fn u8_image(data: Vec<u8>, shape: &[usize]) -> ViewBuffer {
        ViewBuffer::from_vec_with_shape(data, shape.to_vec())
    }

    /// `n` pseudo-random values, `spread` wide from `lo` (wrapping).
    fn noise(n: usize, seed: u64, lo: u8, spread: u32) -> Vec<u8> {
        let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        (0..n)
            .map(|_| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                lo.wrapping_add(((state >> 33) as u32 % spread) as u8)
            })
            .collect()
    }

    /// Every pair of u8 values as an image's minimum and the rest: each
    /// value is every CDF position, the flat image (`lo == hi`, the
    /// denominator's floor) included.
    #[test]
    fn every_pair_of_values_matches_the_oracle() {
        for lo in 0..=255u8 {
            for hi in lo..=255u8 {
                let make = || u8_image(vec![hi, lo, hi], &[1, 3]);
                let want = oracle(make());
                let got = apply_histogram_equalize(make());
                assert_same(&got, &want, &format!("lo {lo}, hi {hi}"));
            }
        }
    }

    /// Every value at once, in a scattered order, each count from 1 to 3.
    #[test]
    fn every_value_matches_the_oracle() {
        let data: Vec<u8> = (0..768usize).map(|i| ((i * 97) % 256) as u8).collect();
        check(|| u8_image(data.clone(), &[24, 32]), "[24, 32]");
        check(|| u8_image(data.clone(), &[24, 32, 1]), "[24, 32, 1]");
        check(|| u8_image(data.clone(), &[16, 16, 3]), "[16, 16, 3]");
        check(|| u8_image(data[..256].to_vec(), &[256, 1]), "[256, 1]");
    }

    /// Every channel count the split histograms specialise and the general
    /// one, at widths that leave every tail length of a run, over full,
    /// narrow and clipped value ranges.
    #[test]
    fn channel_counts_and_widths_match_the_oracle() {
        for c in 1..=6 {
            for w in 1..=9 {
                for h in [1, 2, 5] {
                    for (lo, spread) in [(0u8, 256u32), (100, 7), (250, 6), (0, 2)] {
                        let n = h * w * c;
                        let seed = (c * 1000 + w * 10 + h) as u64 + u64::from(lo);
                        let data = noise(n, seed, lo, spread);
                        check(
                            || u8_image(data.clone(), &[h, w, c]),
                            &format!("[{h}, {w}, {c}] from {lo}"),
                        );
                        if c == 1 {
                            check(
                                || u8_image(data.clone(), &[h, w]),
                                &format!("[{h}, {w}] from {lo}"),
                            );
                        }
                    }
                }
            }
        }
        let big = noise(97 * 131 * 3, 7, 0, 256);
        check(|| u8_image(big.clone(), &[97, 131, 3]), "[97, 131, 3]");
    }

    #[test]
    fn empty_images_match_the_oracle() {
        for shape in [&[0, 5][..], &[5, 0], &[0, 4, 3], &[3, 0, 3], &[3, 4, 0]] {
            check(|| u8_image(Vec::new(), shape), &format!("{shape:?}"));
        }
    }

    /// The layouts the kernel reads where they lie (a crop, a vertical flip)
    /// and the ones it packs (a horizontal flip, a transpose).
    #[test]
    fn views_match_the_oracle() {
        for c in [1, 3, 4] {
            let (h, w) = (29, 23);
            let base = u8_image(noise(h * w * c, c as u64, 0, 256), &[h, w, c]);
            let views = [
                ("crop", base.slice(&[3, 2, 0], &[h - 2, w - 3, c])),
                ("vflip", base.flip(&[0])),
                (
                    "crop of vflip",
                    base.flip(&[0]).slice(&[1, 4, 0], &[h - 5, w - 1, c]),
                ),
                ("hflip", base.flip(&[1])),
                ("transpose", base.permute(&[1, 0, 2])),
            ];
            for (layout, view) in views {
                check(|| view.clone(), &format!("{layout}, {c} channels"));
            }
        }
    }

    /// Through the op's entry: any other dtype converted to u8 (straight from
    /// a view), then equalized.
    #[test]
    fn other_dtypes_match_the_oracle_of_their_u8_conversion() {
        let op = ImageOp {
            kind: ImageOpKind::HistogramEqualize,
        };
        let (h, w, c) = (13, 11, 3);
        let n = h * w * c;
        let ramp = |i: usize| i as f64 * 1.37 - 40.0;
        let bases = [
            ViewBuffer::from_vec_with_shape(
                (0..n).map(|i| ramp(i) as i8).collect::<Vec<_>>(),
                vec![h, w, c],
            ),
            ViewBuffer::from_vec_with_shape(
                (0..n).map(|i| (i * 157) as u16).collect::<Vec<_>>(),
                vec![h, w, c],
            ),
            ViewBuffer::from_vec_with_shape(
                (0..n).map(|i| ramp(i) as i16).collect::<Vec<_>>(),
                vec![h, w, c],
            ),
            ViewBuffer::from_vec_with_shape(
                (0..n).map(|i| ramp(i) as i32).collect::<Vec<_>>(),
                vec![h, w, c],
            ),
            ViewBuffer::from_vec_with_shape(
                (0..n).map(|i| ramp(i) as u32).collect::<Vec<_>>(),
                vec![h, w, c],
            ),
            ViewBuffer::from_vec_with_shape(
                (0..n).map(|i| ramp(i) as i64).collect::<Vec<_>>(),
                vec![h, w, c],
            ),
            ViewBuffer::from_vec_with_shape(
                (0..n).map(|i| (ramp(i) / 400.0) as f32).collect::<Vec<_>>(),
                vec![h, w, c],
            ),
            ViewBuffer::from_vec_with_shape(
                (0..n).map(|i| ramp(i) / 400.0).collect::<Vec<_>>(),
                vec![h, w, c],
            ),
        ];
        for base in bases {
            for (layout, view) in [
                ("packed", base.clone()),
                ("crop", base.slice(&[1, 2, 0], &[h - 1, w - 1, c])),
                ("hflip", base.flip(&[1])),
                ("transpose", base.permute(&[1, 0, 2])),
            ] {
                let case = format!("{:?} {layout}", base.dtype());
                let want = oracle(convert_to_u8_for_image(view.clone()));
                assert_same(&apply_image_inner(view, op.clone()), &want, &case);
            }
        }
    }
}
