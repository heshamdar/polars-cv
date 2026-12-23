//! Area resampling (OpenCV's `INTER_AREA`) of u8 images that shrink.
//!
//! What a pixel's value is, `kernels::resample` says: the overlap weights
//! summed in f64, across and then down, and rounded once. This gives the same
//! bytes in a fraction of the time. The weights along an axis are equal but
//! for the first and the last, so the rows in between are added as integers,
//! and the pixels in between summed before their one multiplication, in f32.
//!
//! Rounding is what makes that safe. All terms are positive, so the f32 sum
//! is within a known distance of the f64 one ([`Kernel::margin`]) and rounds
//! to the same integer, unless a rounding boundary lies between them. A value
//! that close to a boundary (a tie, mostly) is summed again as `resample`
//! does it. Weights that are powers of two (halving, quartering) make both
//! sums exact, and nothing is summed twice.
//!
//! Only 1- and 3-channel images: `resample` premultiplies alpha for 2 and 4.

use super::resample::{area_coefficients, Taps};
use crate::core::buffer::ViewBuffer;
use crate::core::convert::CastFrom;
use crate::core::dispatch::{dispatch, SimdKernel};
use crate::core::dtype::DType;

/// Most input pixels an output pixel may cover along an axis: a u16 holds the
/// sum of this many u8 rows.
const MAX_COVER: usize = 256;

/// [`Taps`] as a run of equal weights and the ends that differ.
#[derive(Clone)]
struct Cover {
    run: std::ops::Range<usize>,
    weight: f32,
    /// Positions beside the run and their weights; a weight of zero where the
    /// end is part of the run.
    ends: [(usize, f32); 2],
}

impl Cover {
    fn new(taps: &Taps) -> Self {
        let (first, last) = (taps.start, taps.start + taps.weights.len() - 1);
        let weight = taps.weights[usize::from(taps.weights.len() > 2)];
        let at = |i: usize| taps.weights[i - first];
        let end = |i: usize| (i, if at(i) == weight { 0.0 } else { at(i) as f32 });
        let ends = [end(first), end(last)];
        let run = first + usize::from(ends[0].1 != 0.0)..last + usize::from(ends[1].1 == 0.0);
        debug_assert!(run.clone().all(|i| at(i) == weight));
        Self {
            run,
            weight: weight as f32,
            ends,
        }
    }

    fn is_exact(&self) -> bool {
        self.ends.iter().all(|end| end.1 == 0.0) && self.weight.log2().fract() == 0.0
    }
}

/// Whether [`resize`] computes this resize of `buf`: u8 with 1 or 3 channels,
/// neither axis growing, neither shrinking more than [`MAX_COVER`] - 1 times.
pub(crate) fn serves(buf: &ViewBuffer, width: usize, height: usize) -> bool {
    let shape = buf.shape();
    let shrinks = |from: usize, to: usize| (to..to * (MAX_COVER - 1)).contains(&from);
    buf.dtype() == DType::U8
        && matches!(shape.get(2).copied().unwrap_or(1), 1 | 3)
        && shrinks(shape[0], height)
        && shrinks(shape[1], width)
}

/// Resize `buf` to `width` x `height`, where [`serves`] says so.
pub(crate) fn resize(buf: &ViewBuffer, width: usize, height: usize) -> ViewBuffer {
    let src = buf.to_dense_rows();
    let rows = &src.dense_rows::<u8>().expect("to_dense_rows packs rows");
    let mut shape = buf.shape().to_vec();
    let taps = [area_taps(shape[0], height), area_taps(shape[1], width)];
    (shape[0], shape[1]) = (height, width);
    let taps = &taps;
    let out = match shape.get(2).copied().unwrap_or(1) {
        1 => dispatch(Kernel::<1> { rows, taps }),
        3 => dispatch(Kernel::<3> { rows, taps }),
        c => unreachable!("`serves` admits 1 or 3 channels, not {c}"),
    };
    ViewBuffer::from_vec_with_shape(out, shape)
}

/// `resample`'s weights, which it has none of for an axis that keeps its size.
fn area_taps(from: usize, to: usize) -> Vec<Taps> {
    if from == to {
        let one = |start| Taps {
            start,
            weights: vec![1.0],
        };
        return (0..to).map(one).collect();
    }
    area_coefficients(from, to)
}

#[derive(Clone)]
struct Kernel<'a, const C: usize> {
    rows: &'a [&'a [u8]],
    /// Of each output row, then of each output column.
    taps: &'a [Vec<Taps>; 2],
}

impl<const C: usize> Kernel<'_, C> {
    /// How far the f32 sum of an output value, plus a half, may be from the
    /// f64 one.
    ///
    /// Each operation is off by at most 2^-24 of its result, and with only
    /// positive terms those errors do not grow: a value goes through one per
    /// pixel of the run, a weight's rounding, a product and two sums on each
    /// axis, and the half; the values are under 256. What the f64 sum is off
    /// by is far below the slack in that count.
    fn margin(covers: &[Vec<Cover>; 2]) -> f32 {
        if covers.iter().flatten().all(Cover::is_exact) {
            return 0.0;
        }
        let longest = covers[1].iter().map(|c| c.run.len()).max().unwrap_or(0);
        256.0 * (longest + 10) as f32 * 2f32.powi(-24)
    }

    /// An output value, summed as `resample` sums it.
    #[inline(always)]
    fn in_f64(&self, y: usize, x: usize, ch: usize) -> u8 {
        let [ys, xs] = [&self.taps[0][y], &self.taps[1][x]];
        let covered = xs.start * C..(xs.start + xs.weights.len()) * C;
        let mut value = 0.0;
        for (wy, row) in ys.weights.iter().zip(&self.rows[ys.start..]) {
            let mut across = 0.0;
            let pixels = row[covered.clone()].as_chunks::<C>().0;
            for (wx, px) in xs.weights.iter().zip(pixels) {
                across += wx * f64::from(px[ch]);
            }
            value += wy * across;
        }
        u8::cast_from(value)
    }
}

/// Each output pixel's sum across, plus a half to round it by truncating.
#[inline(always)]
fn sum_across<const C: usize>(column: &[f32], covers: &[Cover], values: &mut [[f32; C]]) {
    let pixels = column.as_chunks::<C>().0;
    for (value, cover) in values.iter_mut().zip(covers) {
        let mut sum = [0f32; C];
        for px in &pixels[cover.run.clone()] {
            for ch in 0..C {
                sum[ch] += px[ch];
            }
        }
        let [(a, wa), (b, wb)] = cover.ends;
        let (a, b) = (&pixels[a], &pixels[b]);
        for ch in 0..C {
            value[ch] = sum[ch] * cover.weight + a[ch] * wa + b[ch] * wb + 0.5;
        }
    }
}

/// [`sum_across`] where every output pixel covers `N` whole pixels, which a
/// loop of known length sums 2 to 10 times faster.
#[inline(always)]
fn sum_whole<const C: usize, const N: usize>(column: &[f32], weight: f32, values: &mut [[f32; C]]) {
    let covered = column.as_chunks::<C>().0.as_chunks::<N>().0;
    for (value, pixels) in values.iter_mut().zip(covered) {
        for ch in 0..C {
            let sum = pixels.iter().fold(0.0, |sum, px| sum + px[ch]);
            value[ch] = sum * weight + 0.5;
        }
    }
}

impl<const C: usize> SimdKernel for Kernel<'_, C> {
    type Output = Vec<u8>;

    #[inline(always)]
    fn run(self) -> Vec<u8> {
        let covers = &self
            .taps
            .each_ref()
            .map(|axis| axis.iter().map(Cover::new).collect::<Vec<_>>());
        let margin = Self::margin(covers);
        let [down, across] = covers;
        let width = self.rows[0].len();
        let mut sums = vec![0u16; width];
        let mut column = vec![0f32; width];
        let mut values = vec![[0f32; C]; across.len()];
        let mut out = vec![0u8; down.len() * across.len() * C];
        for (y, (cover, out)) in down
            .iter()
            .zip(out.chunks_exact_mut(across.len() * C))
            .enumerate()
        {
            sums.fill(0);
            for row in &self.rows[cover.run.clone()] {
                for (sum, &v) in sums.iter_mut().zip(*row) {
                    *sum += u16::from(v);
                }
            }
            for (value, &sum) in column.iter_mut().zip(&sums) {
                *value = f32::from(sum) * cover.weight;
            }
            for (at, weight) in cover.ends.into_iter().filter(|end| end.1 != 0.0) {
                for (value, &v) in column.iter_mut().zip(self.rows[at]) {
                    *value += f32::from(v) * weight;
                }
            }

            match (width / C / across.len(), width / C % across.len()) {
                (2, 0) => sum_whole::<C, 2>(&column, across[0].weight, &mut values),
                (3, 0) => sum_whole::<C, 3>(&column, across[0].weight, &mut values),
                (4, 0) => sum_whole::<C, 4>(&column, across[0].weight, &mut values),
                _ => sum_across(&column, across, &mut values),
            }

            let mut near = false;
            for (out, &v) in out.iter_mut().zip(values.as_flattened()) {
                *out = v as u8;
                near |= is_near(v, margin);
            }
            if near {
                for (i, &v) in values.as_flattened().iter().enumerate() {
                    if is_near(v, margin) {
                        out[i] = self.in_f64(y, i / C, i % C);
                    }
                }
            }
        }
        out
    }
}

/// Whether an integer lies within `margin` of `v`.
#[inline(always)]
fn is_near(v: f32, margin: f32) -> bool {
    let fraction = v - f32::from(v as u8);
    fraction < margin || fraction > 1.0 - margin
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::resample::resample;
    use crate::ops::FilterType;

    fn assert_same(src: &ViewBuffer, width: usize, height: usize, what: &str) {
        assert!(serves(src, width, height), "{what}");
        let want = resample(src, width, height, FilterType::Area);
        let got = resize(src, width, height);
        assert_eq!(got.shape(), want.shape());
        assert!(
            got.as_slice::<u8>() == want.as_slice::<u8>(),
            "{what}: {:?} -> {height}x{width}",
            src.shape()
        );
    }

    fn image(shape: Vec<usize>, at: impl Fn(usize) -> u8) -> ViewBuffer {
        ViewBuffer::from_vec_with_shape((0..shape.iter().product()).map(at).collect(), shape)
    }

    fn noise(i: usize) -> u8 {
        let x = (i as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        ((x ^ (x >> 29)).wrapping_mul(0xBF58_476D_1CE4_E5B9) >> 56) as u8
    }

    /// Every pair of sizes to 24, on noise and on values that make ties.
    #[test]
    fn every_small_shrink_is_the_f64_one() {
        for from in 1..=24 {
            for to in 1..=from {
                for c in [1, 3] {
                    let shape = vec![from, 25 - from.min(24), c];
                    let across = to.min(shape[1]);
                    assert_same(&image(shape.clone(), noise), across, to, "noise");
                    let two = |i| noise(i) & 1;
                    assert_same(&image(shape, two), across, to, "zeros and ones");
                    let shape = vec![from, from, c];
                    assert_same(&image(shape.clone(), two), to, to, "zeros and ones");
                    assert_same(&image(shape, |_| 255), to, to, "white");
                }
            }
        }
    }

    /// Photograph-sized shrinks, one or both axes, to the largest cover.
    #[test]
    fn large_shrinks_are_the_f64_one() {
        for (h, w) in [(480, 640), (427, 640), (1024, 254)] {
            for (th, tw) in [(224, 224), (240, 127), (h, 224), (224, w), (100, 3), (5, 3)] {
                for c in [1, 3] {
                    assert_same(&image(vec![h, w, c], noise), tw, th, "noise");
                }
            }
        }
    }

    #[test]
    fn the_most_an_output_pixel_may_cover() {
        let widest = |c| image(vec![MAX_COVER - 2, MAX_COVER - 2, c], |_| 255);
        assert_same(&widest(1), 1, 1, "white");
        assert_same(&widest(3), 1, 1, "white");
        assert!(!serves(&image(vec![9, MAX_COVER], noise), 1, 9));
    }

    #[test]
    fn views_are_read_where_they_lie() {
        let full = image(vec![60, 50, 3], noise);
        for view in [
            full.slice(&[3, 4, 0], &[55, 47, 3]),
            full.flip(&[0]),
            full.flip(&[1]),
            full.permute(&[1, 0, 2]),
        ] {
            assert_same(&view, 13, 17, "view");
        }
        assert_same(&image(vec![40, 30], noise), 13, 17, "rank 2");
    }
}
