//! Means of whole square boxes of pixels, rounded half up: a u8 image reduced
//! to exactly a half or a quarter.
//!
//! `area` at those scales is this mean by definition, and so is `linear` at a
//! half, whose two taps on each axis weigh a half each. The boxes of gray
//! pixels are summed in loops the compiler vectorises. It does not find the
//! shuffles that bring a channel of neighbouring RGB pixels together, so those
//! are named, for aarch64 and AVX2: 5 times as fast.

use crate::core::buffer::ViewBuffer;
use crate::core::dispatch::{dispatch, has_intrinsics, IntrinsicKernel};
use crate::core::dtype::DType;

/// RGB pixels made at a time by the shuffles, and the pixels past a run that
/// they may touch: AVX2 loads and stores whole registers.
const RUN: usize = 8;
const PAST: usize = if cfg!(target_arch = "aarch64") { 0 } else { 2 };

/// The side of the boxes whose means are `buf` resized to `width` x `height`
/// by [`resize`]: u8 with 1 or 3 channels, both axes at a half or a quarter.
pub(crate) fn side(buf: &ViewBuffer, width: usize, height: usize) -> Option<usize> {
    let shape = buf.shape();
    if buf.dtype() != DType::U8 || !matches!(shape.get(2).copied().unwrap_or(1), 1 | 3) {
        return None;
    }
    let is_side = |side: &usize| shape[..2] == [side * height, side * width];
    [2, 4]
        .into_iter()
        .find(is_side)
        .filter(|_| width * height > 0)
}

/// The means of `buf`'s boxes of `side` pixels a side, as [`side`] gives it.
pub(crate) fn resize(buf: &ViewBuffer, side: usize) -> ViewBuffer {
    let mut shape = buf.shape().to_vec();
    (shape[0], shape[1]) = (shape[0] / side, shape[1] / side);
    let src = buf.to_dense_rows();
    let rows = &src.dense_rows::<u8>().expect("to_dense_rows packs rows");
    let out = match (shape.get(2).copied().unwrap_or(1), side) {
        (1, 2) => dispatch(BoxMean::<1, 2> { rows }),
        (1, 4) => dispatch(BoxMean::<1, 4> { rows }),
        (3, 2) => dispatch(BoxMean::<3, 2> { rows }),
        (3, 4) => dispatch(BoxMean::<3, 4> { rows }),
        (channels, side) => unreachable!("`side` gave {side} for {channels} channels"),
    };
    ViewBuffer::from_vec_with_shape(out, shape)
}

/// Means of boxes of `N` x `N` pixels of `C` channels.
#[derive(Clone)]
struct BoxMean<'a, const C: usize, const N: usize> {
    rows: &'a [&'a [u8]],
}

impl<const C: usize, const N: usize> IntrinsicKernel for BoxMean<'_, C, N> {
    type Output = Vec<u8>;

    #[inline(always)]
    unsafe fn run_build<const AVX2: bool>(self) -> Vec<u8> {
        let width = self.rows[0].len() / N;
        let mut out = vec![0u8; self.rows.len() / N * width];
        let lines = self.rows.as_chunks::<N>().0;
        for (rows, out) in lines.iter().zip(out.chunks_exact_mut(width)) {
            let mut x = 0;
            while C == 3 && has_intrinsics(AVX2) && x + (RUN + PAST) * C <= width {
                let mut from = [std::ptr::null(); N];
                for (from, row) in from.iter_mut().zip(rows) {
                    *from = row[N * x..][..N * (RUN + PAST) * C].as_ptr();
                }
                let to = out[x..][..(RUN + PAST) * C].as_mut_ptr();
                // SAFETY: the pixels of the run and `PAST` more, in each row
                // and the output; with `AVX2` the caller's CPU has it.
                unsafe {
                    #[cfg(target_arch = "aarch64")]
                    neon::rgb_means(from, to);
                    #[cfg(target_arch = "x86_64")]
                    avx2::rgb_means(from, to);
                }
                x += RUN * C;
            }
            let (runs, rest) = out[x..].as_chunks_mut::<C>().0.as_chunks_mut::<16>();
            for out in runs {
                *out = means(rows.map(|row| &row[N * x..]));
                x += 16 * C;
            }
            for out in rest {
                [*out] = means(rows.map(|row| &row[N * x..]));
                x += C;
            }
        }
        out
    }
}

/// The means of the first `K` boxes of `rows`.
#[inline(always)]
fn means<const C: usize, const N: usize, const K: usize>(rows: [&[u8]; N]) -> [[u8; C]; K] {
    let mut sums = [[0u16; K]; C];
    for row in rows {
        let boxes = row.as_chunks::<C>().0.as_chunks::<N>().0;
        let boxes: &[[[u8; C]; N]; K] = boxes.first_chunk().expect("K boxes");
        for (k, pixels) in boxes.iter().enumerate() {
            for pixel in pixels {
                for c in 0..C {
                    sums[c][k] += u16::from(pixel[c]);
                }
            }
        }
    }
    let mut out = [[0; C]; K];
    for k in 0..K {
        for c in 0..C {
            out[k][c] = ((sums[c][k] + (N * N / 2) as u16) >> (N * N).ilog2()) as u8;
        }
    }
    out
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use std::arch::aarch64::*;

    /// Write the means of [`RUN`](super::RUN) boxes of `N` x `N` RGB pixels.
    ///
    /// # Safety
    /// The boxes' pixels must be readable at `rows`, and the means writable at
    /// `out`.
    #[inline(always)]
    pub(super) unsafe fn rgb_means<const N: usize>(rows: [*const u8; N], out: *mut u8) {
        const { assert!(N == 2 || N == 4) };
        // SAFETY: NEON is part of the aarch64 baseline; `N / 2` loads of 16
        // pixels are a row's pixels of 8 boxes.
        unsafe {
            // Of each channel, the sums of pairs across.
            let mut sums = [[vdupq_n_u16(0); 3]; 2];
            for row in rows {
                for (half, [red, green, blue]) in sums.iter_mut().enumerate().take(N / 2) {
                    let uint8x16x3_t(r, g, b) = vld3q_u8(row.add(half * 48));
                    *red = vpadalq_u8(*red, r);
                    *green = vpadalq_u8(*green, g);
                    *blue = vpadalq_u8(*blue, b);
                }
            }
            let mean = |c: usize| {
                if N == 2 {
                    vrshrn_n_u16::<2>(sums[0][c])
                } else {
                    vrshrn_n_u16::<4>(vpaddq_u16(sums[0][c], sums[1][c]))
                }
            };
            vst3_u8(out, uint8x8x3_t(mean(0), mean(1), mean(2)));
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use std::arch::x86_64::*;

    /// Write the means of [`RUN`](super::RUN) boxes of `N` x `N` RGB pixels.
    ///
    /// # Safety
    /// The CPU must support AVX2. The boxes' pixels and 4 bytes after them
    /// must be readable at `rows`, and the means and 4 bytes after them
    /// writable at `out`.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn rgb_means<const N: usize>(rows: [*const u8; N], out: *mut u8) {
        const { assert!(N == 2 || N == 4) };
        let both = |lane: __m128i| _mm256_broadcastsi128_si256(lane);
        // Four pixels, a channel after another.
        let by_channel = both(_mm_setr_epi8(
            0, 3, 6, 9, 1, 4, 7, 10, 2, 5, 8, 11, -1, -1, -1, -1,
        ));
        let mut sums = [_mm256_setzero_si256(); 4];
        for row in rows {
            for (at, sums) in sums.iter_mut().enumerate().take(N) {
                // Four pixels to a lane, the high one those that come `N`
                // groups of four later: the packs below work lane by lane.
                // SAFETY: the caller's contract: 16 bytes from group `at + N`,
                // the last being `2 * N - 1`, end 4 past the boxes.
                let pixels = unsafe {
                    let low = _mm_loadu_si128(row.add(at * 12).cast());
                    let high = _mm_loadu_si128(row.add((at + N) * 12).cast());
                    _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(low), high)
                };
                let pairs = _mm256_shuffle_epi8(pixels, by_channel);
                let pairs = _mm256_maddubs_epi16(pairs, _mm256_set1_epi8(1));
                *sums = _mm256_add_epi16(*sums, pairs);
            }
        }
        // The means of four pixels to a lane, and where each byte of them is.
        let (means, order) = if N == 2 {
            let mean = |sums| _mm256_srli_epi16::<2>(_mm256_add_epi16(sums, _mm256_set1_epi16(2)));
            (
                _mm256_packus_epi16(mean(sums[0]), mean(sums[1])),
                _mm_setr_epi8(0, 2, 4, 1, 3, 5, 8, 10, 12, 9, 11, 13, -1, -1, -1, -1),
            )
        } else {
            let mean = |sums| {
                let sums = _mm256_madd_epi16(sums, _mm256_set1_epi16(1));
                _mm256_srli_epi32::<4>(_mm256_add_epi32(sums, _mm256_set1_epi32(8)))
            };
            (
                _mm256_packus_epi16(
                    _mm256_packus_epi32(mean(sums[0]), mean(sums[1])),
                    _mm256_packus_epi32(mean(sums[2]), mean(sums[3])),
                ),
                _mm_setr_epi8(0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, -1, -1, -1, -1),
            )
        };
        let means = _mm256_shuffle_epi8(means, both(order));
        // SAFETY: the caller's contract: 16 bytes at 0 and at 12.
        unsafe {
            _mm_storeu_si128(out.cast(), _mm256_castsi256_si128(means));
            _mm_storeu_si128(out.add(12).cast(), _mm256_extracti128_si256::<1>(means));
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::core::buffer::ViewBuffer;
    use crate::kernels::{area, bilinear, resample::resample, resize::resize_strided};
    use crate::ops::FilterType;

    fn noise(i: usize) -> u8 {
        let x = (i as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        ((x ^ (x >> 29)).wrapping_mul(0xBF58_476D_1CE4_E5B9) >> 56) as u8
    }

    fn image(shape: Vec<usize>, at: impl Fn(usize) -> u8) -> ViewBuffer {
        ViewBuffer::from_vec_with_shape((0..shape.iter().product()).map(at).collect(), shape)
    }

    /// `src` reduced `side` times as a resize does it, against the kernels of
    /// `area` and `linear` that know nothing of boxes.
    #[track_caller]
    fn assert_same(src: &ViewBuffer, side: usize, what: &str) {
        let (th, tw) = (src.shape()[0] / side, src.shape()[1] / side);
        let what = format!("{:?} by {side}, {what}", src.shape());
        let resized = |filter| resize_strided(src.clone(), tw as u32, th as u32, filter);
        let same = |got: &ViewBuffer, want: ViewBuffer, filter: &str| {
            assert_eq!(got.shape(), want.shape(), "{filter} {what}");
            let bytes = ViewBuffer::as_slice::<u8>;
            assert!(bytes(got) == bytes(&want), "{filter} {what}");
        };
        let got = resized(FilterType::Area);
        same(&got, resample(src, tw, th, FilterType::Area), "area in f64");
        same(&got, area::resize(src, tw, th), "area");
        let got = resized(FilterType::Linear);
        same(&got, bilinear::resize(src, tw, th), "linear");
    }

    /// Every remainder of a run, and values whose means are mostly ties.
    #[test]
    fn a_half_and_a_quarter_are_the_general_kernels() {
        for side in [2, 4] {
            for c in [1, 3] {
                for tw in 1..=40 {
                    for th in [1, 2, 5] {
                        let shape = vec![side * th, side * tw, c];
                        assert_same(&image(shape.clone(), noise), side, "noise");
                        assert_same(&image(shape.clone(), |i| noise(i) & 1), side, "bits");
                        assert_same(&image(shape, |_| 255), side, "white");
                    }
                }
                assert_same(&image(vec![480, 640, c], noise), side, "noise");
            }
        }
    }

    #[test]
    fn views_are_read_where_they_lie() {
        for c in [1, 3] {
            let full = image(vec![60, 100, c], noise);
            for view in [
                full.slice(&[3, 5, 0], &[55, 97, c]),
                full.flip(&[0]),
                full.flip(&[1]),
                full.permute(&[1, 0, 2]),
            ] {
                let whole = view.slice(&[0, 0, 0], &[52, 60, c]);
                assert_same(&whole, 2, "view");
                assert_same(&whole, 4, "view");
            }
        }
        assert_same(&image(vec![40, 32], noise), 2, "rank 2");
    }

    /// Only both axes at one scale are boxes, and only of whole pixels.
    #[test]
    fn other_scales_are_not_boxes() {
        let side = |h, w, th, tw| super::side(&image(vec![h, w, 3], noise), tw, th);
        assert_eq!((side(8, 12, 4, 6), side(8, 12, 2, 3)), (Some(2), Some(4)));
        for (h, w, th, tw) in [(8, 12, 4, 3), (9, 12, 4, 6), (8, 13, 4, 6), (6, 9, 2, 3)] {
            assert_eq!(side(h, w, th, tw), None, "{h}x{w} -> {th}x{tw}");
        }
        let two = image(vec![8, 12, 2], noise);
        assert_eq!(super::side(&two, 6, 4), None, "alpha is premultiplied");
    }
}
