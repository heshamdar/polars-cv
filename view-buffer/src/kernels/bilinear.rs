//! Two-tap bilinear resampling of u8 images, in fixed point.
//!
//! It serves the resizes whose kernel has two taps on both axes:
//! `filter="linear"` at any scale, and `"bilinear"` when neither axis
//! shrinks (the triangle kernel then keeps its 1-pixel radius; this rounds
//! up to 1 level differently from fast_image_resize there, whose convolution
//! has no kernel for two taps). Output pixel `j` samples
//! `(j + 1/2) * in / out - 1/2`, clamped to the image, from the two pixels
//! around it. Weights are Q11 (sum 2048) on each axis and the result is
//! rounded once, so it is within 1 of the exact value. Only 1- and 3-channel
//! images: fir premultiplies alpha for 2 and 4.
//!
//! Each output row blends the sums across ([`super::pairs`]) of its two source
//! rows. Where the output has fewer rows than the source, few of them share a
//! source row, whose sums never leave the registers ([`Shrink`]); else the last
//! two rows of sums are kept ([`Enlarge`]).
//!
//! The blends take 30 bits, so 32-bit integers. An enlargement by a small power
//! of two has weights with zeros at their ends: without those the same blends
//! fit 16 bits, twice as many to a register ([`Job::enlarge_in_16_bits`]).

use super::pairs::{Block, PairSum, Tap, BITS, REGISTER};
use crate::core::buffer::ViewBuffer;
use crate::core::dispatch::{dispatch, has_intrinsics, IntrinsicKernel};
use crate::core::dtype::DType;
use crate::ops::FilterType;

/// A pair's weights together.
const ONE: u16 = 1 << BITS;

/// The two pixels each of `to` output positions samples along an axis of
/// `from`. (An axis of one pixel has a second in name only, of weight 0.)
fn taps(from: usize, to: usize) -> Vec<Tap> {
    let scale = from as f64 / to as f64;
    (0..to)
        .map(|j| {
            let x = ((j as f64 + 0.5) * scale - 0.5).clamp(0.0, (from - 1) as f64);
            let first = (x as usize).min(from.saturating_sub(2));
            let second = ((x - first as f64) * f64::from(ONE)).round() as u16;
            Tap {
                first,
                weights: [ONE - second, second],
            }
        })
        .collect()
}

/// Whether [`resize`] computes this resize of `buf`: u8 with 1 or 3
/// channels, and a kernel of two taps on both axes.
pub(crate) fn serves(buf: &ViewBuffer, width: u32, height: u32, filter: FilterType) -> bool {
    let shape = buf.shape();
    let channels = shape.get(2).copied().unwrap_or(1);
    let two_taps = match filter {
        FilterType::Linear => true,
        FilterType::Triangle => width as usize >= shape[1] && height as usize >= shape[0],
        _ => false,
    };
    buf.dtype() == DType::U8 && matches!(channels, 1 | 3) && two_taps
}

/// Resize `buf` (u8, `[H, W]` or `[H, W, C]` with C 1 or 3) to `width` x
/// `height` with two-tap bilinear interpolation (module docs).
pub(crate) fn resize(buf: &ViewBuffer, width: usize, height: usize) -> ViewBuffer {
    let mut shape = buf.shape().to_vec();
    let (h, w) = (shape[0], shape[1]);
    let channels = shape.get(2).copied().unwrap_or(1);
    (shape[0], shape[1]) = (height, width);
    if shape.contains(&0) || h == 0 || w == 0 {
        return ViewBuffer::from_vec_with_shape(vec![0u8; shape.iter().product()], shape);
    }
    let src = buf.to_dense_rows();
    let mut rows = src.dense_rows::<u8>().expect("to_dense_rows packs rows");
    let mut wider = Vec::new();
    if w * channels < REGISTER {
        for row in &rows {
            wider.extend_from_slice(row);
            wider.resize(wider.len().next_multiple_of(REGISTER), 0);
        }
        rows = wider.chunks_exact(REGISTER).collect();
    }
    let job = Job {
        rows: &rows,
        across: &taps(w, width),
        down: &taps(h, height),
        channels,
    };
    let out = if height < h {
        job.shrink::<1>()
            .or_else(|| job.shrink::<2>())
            .or_else(|| job.shrink::<4>())
    } else {
        job.enlarge_in_16_bits()
            .or_else(|| job.enlarge::<u32, 8, 1>())
            .or_else(|| job.enlarge::<u32, 8, 2>())
            .or_else(|| job.enlarge::<u32, 8, 4>())
    };
    let out = out.expect("half a register holds two RGB pixels, a quarter two gray ones");
    ViewBuffer::from_vec_with_shape(out, shape)
}

/// Rows of one length, [`REGISTER`] at least, and what is sampled of them. The
/// methods are `None` where `N` windows do not hold the pixels of a register
/// ([`Block::row`]).
#[derive(Clone, Copy)]
struct Job<'a> {
    rows: &'a [&'a [u8]],
    across: &'a [Tap],
    down: &'a [Tap],
    channels: usize,
}

impl Job<'_> {
    fn shrink<const N: usize>(self) -> Option<Vec<u8>> {
        let blocks = &self.blocks::<u32, 8, N>()?;
        Some(dispatch(Shrink { job: self, blocks }))
    }

    fn enlarge<S: PairSum<L>, const L: usize, const N: usize>(self) -> Option<Vec<u8>> {
        let blocks = &self.blocks::<S, L, N>()?;
        Some(dispatch(Enlarge { job: self, blocks }))
    }

    /// The blocks of an output row, for any of `rows`.
    fn blocks<S: PairSum<L>, const L: usize, const N: usize>(self) -> Option<Vec<Block<S, L, N>>> {
        let row = self.rows[0].len();
        assert!(self.rows.iter().all(|other| other.len() == row));
        Block::row(self.across, self.channels, row)
    }

    /// [`enlarge`](Self::enlarge) with sums of 16 bits, where all weights have
    /// zeros enough at their ends: 14 of the `2 * BITS` fractional bits.
    fn enlarge_in_16_bits(self) -> Option<Vec<u8>> {
        const DROPPED: u32 = 2 * BITS - <u16 as PairSum<16>>::FRACTION;
        let zeros = |taps: &[Tap]| {
            let weights = taps.iter().flat_map(|tap| tap.weights);
            weights.fold(0, |all, weight| all | weight).trailing_zeros()
        };
        let without = |taps: &[Tap], bits: u32| -> Vec<Tap> {
            let short = |tap: &Tap| Tap {
                weights: tap.weights.map(|weight| weight >> bits),
                ..*tap
            };
            taps.iter().map(short).collect()
        };
        let dropped = zeros(self.across);
        // Weights across of at most 64 fit a `PairSum::Weight`.
        if dropped < BITS - 6 || DROPPED - dropped > zeros(self.down) {
            return None;
        }
        let short = Job {
            across: &without(self.across, dropped),
            down: &without(self.down, DROPPED - dropped),
            ..self
        };
        short.enlarge::<u16, 16, 1>()
    }

    /// Elements of an output row.
    #[inline(always)]
    fn width(&self) -> usize {
        self.across.len() * self.channels
    }
}

/// An output of no fewer rows than the source: rows of sums are kept, for the
/// next output row mostly has the same two, or one of them.
#[derive(Clone)]
struct Enlarge<'a, S: PairSum<L>, const L: usize, const N: usize> {
    job: Job<'a>,
    /// Of `job`.
    blocks: &'a [Block<S, L, N>],
}

impl<S: PairSum<L>, const L: usize, const N: usize> IntrinsicKernel for Enlarge<'_, S, L, N> {
    type Output = Vec<u8>;

    #[inline(always)]
    unsafe fn run_build<const AVX2: bool>(self) -> Vec<u8> {
        let Job { rows, down, .. } = self.job;
        let mut out = vec![0u8; down.len() * self.job.width()];
        let fill = |sums: &mut Vec<[S; L]>, row: usize| {
            let row = rows[row.min(rows.len() - 1)];
            for (sums, block) in sums.iter_mut().zip(self.blocks) {
                // SAFETY: the blocks were made for these rows; the caller's CPU
                // has AVX2 with `AVX2`.
                *sums = unsafe { block.sums::<AVX2>(row) };
            }
        };
        // The sums across source rows `held` and `held + 1`.
        let mut held = 0;
        let mut top = vec![[S::default(); L]; self.blocks.len()];
        let mut bottom = top.clone();
        fill(&mut top, 0);
        fill(&mut bottom, 1);
        for (&tap, out) in down.iter().zip(out.chunks_exact_mut(self.job.width())) {
            while held < tap.first {
                held += 1;
                std::mem::swap(&mut top, &mut bottom);
                fill(&mut bottom, held + 1);
            }
            let sums = top.as_flattened().iter().zip(bottom.as_flattened());
            for (out, (&a, &b)) in out.iter_mut().zip(sums) {
                *out = S::blend([a, b], tap.weights);
            }
        }
        out
    }
}

/// An output of fewer rows than the source: few share a source row, whose sums
/// then need not leave the registers.
#[derive(Clone)]
struct Shrink<'a, const N: usize> {
    job: Job<'a>,
    /// Of `job`.
    blocks: &'a [Block<u32, 8, N>],
}

impl<const N: usize> IntrinsicKernel for Shrink<'_, N> {
    type Output = Vec<u8>;

    #[inline(always)]
    unsafe fn run_build<const AVX2: bool>(self) -> Vec<u8> {
        let (job, width) = (self.job, self.job.width());
        let mut out = vec![0u8; job.down.len() * width];
        let mut sums = vec![0u32; job.rows[0].len()];
        for (tap, out) in job.down.iter().zip(out.chunks_exact_mut(width)) {
            let last = job.rows.len() - 1;
            let (top, bottom) = (job.rows[tap.first], job.rows[last.min(tap.first + 1)]);
            #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
            if has_intrinsics(AVX2) {
                let (whole, rest) = out.as_chunks_mut();
                for (block, out) in self.blocks.iter().zip(whole) {
                    // SAFETY: the blocks were made for these rows; the caller's
                    // CPU has the build's instructions.
                    *out = unsafe { block.blend(top, bottom, tap.weights) };
                }
                if let (false, [.., block]) = (rest.is_empty(), self.blocks) {
                    // SAFETY: as above.
                    let pixels = unsafe { block.blend(top, bottom, tap.weights) };
                    rest.copy_from_slice(&pixels[..rest.len()]);
                }
                continue;
            }
            // The sums down, which vectorise, before those across.
            let weights = tap.weights.map(u32::from);
            for ((sum, &a), &b) in sums.iter_mut().zip(top).zip(bottom) {
                *sum = u32::from(a) * weights[0] + u32::from(b) * weights[1];
            }
            match job.channels {
                1 => blend_across::<1>(&sums, job.across, out),
                3 => blend_across::<3>(&sums, job.across, out),
                c => unreachable!("`serves` admits 1 or 3 channels, not {c}"),
            }
        }
        out
    }
}

/// Blend the two pixels of `C` sums at each of `taps`.
#[inline(always)]
fn blend_across<const C: usize>(sums: &[u32], taps: &[Tap], out: &mut [u8]) {
    let pixels = sums.as_chunks::<C>().0;
    for (tap, out) in taps.iter().zip(out.as_chunks_mut::<C>().0) {
        let [a, b] = pixels[tap.first..].first_chunk().expect("two pixels");
        for c in 0..C {
            out[c] = u32::blend([a[c], b[c]], tap.weights);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The kernel this one replaced, one element at a time.
    mod scalar {
        const BITS: u32 = 11;
        const ONE: i32 = 1 << BITS;
        const ROUND: i32 = 1 << (2 * BITS - 1);

        struct Tap {
            i0: usize,
            i1: usize,
            w0: i32,
            w1: i32,
        }

        fn taps(in_size: usize, out_size: usize) -> Vec<Tap> {
            let scale = in_size as f64 / out_size as f64;
            let last = in_size - 1;
            (0..out_size)
                .map(|j| {
                    let x = (j as f64 + 0.5) * scale - 0.5;
                    let (i0, i1, w1) = if x <= 0.0 {
                        (0, 0, 0)
                    } else if x >= last as f64 {
                        (last, last, 0)
                    } else {
                        let i = x.floor() as usize;
                        let w1 = ((x - i as f64) * f64::from(ONE)).round() as i32;
                        (i, i + 1, w1)
                    };
                    let w0 = ONE - w1;
                    Tap { i0, i1, w0, w1 }
                })
                .collect()
        }

        /// Blend each output row's two source rows, then sample the blend.
        pub fn resize(
            rows: &[&[u8]],
            (h, w, c): (usize, usize, usize),
            th: usize,
            tw: usize,
        ) -> Vec<u8> {
            let xs = taps(w, tw);
            let mut out = Vec::with_capacity(th * tw * c);
            for y in taps(h, th) {
                let blend: Vec<i32> = std::iter::zip(rows[y.i0], rows[y.i1])
                    .map(|(&p0, &p1)| y.w0 * i32::from(p0) + y.w1 * i32::from(p1))
                    .collect();
                for x in &xs {
                    for ch in 0..c {
                        let (a, b) = (blend[x.i0 * c + ch], blend[x.i1 * c + ch]);
                        out.push(((x.w0 * a + x.w1 * b + ROUND) >> (2 * BITS)) as u8);
                    }
                }
            }
            out
        }
    }

    fn noise(i: usize) -> u8 {
        let x = (i as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        ((x ^ (x >> 29)).wrapping_mul(0xBF58_476D_1CE4_E5B9) >> 56) as u8
    }

    /// Noise with runs of black and white, whose sums are the least and the
    /// most there are.
    fn image(h: usize, w: usize, c: usize) -> ViewBuffer {
        let at = |i: usize| match noise(i / 7) % 4 {
            0 => 0,
            1 => 255,
            _ => noise(i),
        };
        ViewBuffer::from_vec_with_shape((0..h * w * c).map(at).collect(), vec![h, w, c])
    }

    #[track_caller]
    fn assert_same(src: &ViewBuffer, th: usize, tw: usize) {
        let (h, w) = (src.shape()[0], src.shape()[1]);
        let c = src.shape().get(2).copied().unwrap_or(1);
        let packed = src.to_contiguous();
        let rows: Vec<&[u8]> = packed.as_slice::<u8>().chunks_exact(w * c).collect();
        let want = scalar::resize(&rows, (h, w, c), th, tw);
        let got = resize(src, tw, th);
        let first = std::iter::zip(got.as_slice::<u8>(), &want).position(|(a, b)| a != b);
        assert_eq!(first, None, "{:?} -> {th}x{tw}", src.shape());
        assert_eq!(got.shape()[..2], [th, tw]);
        assert_eq!(got.shape()[2..], src.shape()[2..]);
    }

    /// Every pair of sizes to 40 along each axis: rows shorter than a
    /// register, every remainder of a block, enlargements to 40 times and
    /// shrinks past the reach of one, two and four windows.
    #[test]
    fn every_small_pair_is_the_scalar_kernel() {
        for c in [1, 3] {
            for from in 1..=40 {
                for to in 1..=40 {
                    let (h, th) = (from * 7 % 11 + 1, to * 5 % 13 + 1);
                    assert_same(&image(h, from, c), th, to);
                    assert_same(&image(from, h, c), to, th);
                }
            }
        }
    }

    #[test]
    fn images_are_the_scalar_kernels() {
        let sizes = [(480, 640), (301, 203), (64, 1000), (224, 224)];
        for c in [1, 3] {
            for (h, w) in sizes {
                for (th, tw) in [
                    (224, 224),
                    (128, 448),
                    (150, 101),
                    (h / 2, w / 2),
                    (600, 30),
                ] {
                    assert_same(&image(h, w, c), th, tw);
                }
            }
            for scale in [2, 3, 4, 8, 16] {
                assert_same(&image(37, 61, c), 37 * scale, 61 * scale);
                assert_same(&image(37, 61, c), 37, 61 * scale);
                assert_same(&image(37, 61, c), 37 * scale, 61);
                assert_same(&image(24 * scale, 32 * scale, c), 24, 32);
            }
        }
    }

    /// Sums of 16 bits serve the enlargements by 2, 4 and 8, whose weights
    /// have the zeros, and of one axis alone by as much as 32.
    #[test]
    fn enlarging_by_a_small_power_of_two_sums_in_16_bits() {
        let img = image(20, 30, 3);
        let rows = img.dense_rows::<u8>().expect("packed");
        let short = |th, tw| {
            let job = Job {
                rows: &rows,
                across: &taps(30, tw),
                down: &taps(20, th),
                channels: 3,
            };
            job.enlarge_in_16_bits().is_some()
        };
        assert!(short(40, 60) && short(80, 120) && short(160, 240) && short(40, 120));
        assert!(!short(320, 480) && !short(41, 60) && !short(40, 61) && !short(13, 17));
        // Heights kept: only the weights across say what fits.
        for scale in [16, 32, 64, 128] {
            assert_eq!(short(20, scale * 30), scale <= 32, "{scale}");
            assert_same(&img, 20, scale * 30);
        }
    }

    #[test]
    fn views_are_the_scalar_kernels() {
        for c in [1, 3] {
            let full = image(60, 50, c);
            for view in [
                full.slice(&[3, 4, 0], &[55, 47, c]),
                full.flip(&[0]),
                full.flip(&[1]),
                full.permute(&[1, 0, 2]),
                full.slice(&[7, 9, 0], &[31, 12, c]),
            ] {
                assert_same(&view, 13, 17);
                assert_same(&view, 90, 130);
                assert_same(&view, 2 * view.shape()[0], 2 * view.shape()[1]);
            }
        }
        let flat = ViewBuffer::from_vec_with_shape((0..40 * 30).map(noise).collect(), vec![40, 30]);
        assert_same(&flat, 13, 17);
    }

    /// The exact value of two-tap bilinear at every output element.
    fn exact(src: &[u8], (h, w, c): (usize, usize, usize), th: usize, tw: usize) -> Vec<f64> {
        let at = |n: usize, m: usize, j: usize| -> (usize, usize, f64) {
            let x = ((j as f64 + 0.5) * n as f64 / m as f64 - 0.5).clamp(0.0, (n - 1) as f64);
            let i = x.floor() as usize;
            (i, (i + 1).min(n - 1), x - i as f64)
        };
        let mut out = Vec::with_capacity(th * tw * c);
        for y in 0..th {
            let (y0, y1, fy) = at(h, th, y);
            for x in 0..tw {
                let (x0, x1, fx) = at(w, tw, x);
                for ch in 0..c {
                    let p = |yy: usize, xx: usize| f64::from(src[(yy * w + xx) * c + ch]);
                    let top = p(y0, x0) * (1.0 - fx) + p(y0, x1) * fx;
                    let bottom = p(y1, x0) * (1.0 - fx) + p(y1, x1) * fx;
                    out.push(top * (1.0 - fy) + bottom * fy);
                }
            }
        }
        out
    }

    /// Within 1 of the exact value, shrinking, enlarging and mixed, on noise
    /// (the worst case for rounding), through a crop's strided rows too.
    #[test]
    fn within_one_of_the_exact_value() {
        let sizes = [(1, 1), (2, 3), (7, 5), (37, 53), (64, 48)];
        for c in [1, 3] {
            for (h, w) in sizes {
                let src: Vec<u8> = (0..h * w * c)
                    .map(|i| ((i * 151 + 7) % 256) as u8)
                    .collect();
                let shape = if c == 1 { vec![h, w] } else { vec![h, w, c] };
                let buf = ViewBuffer::from_vec_with_shape(src.clone(), shape);
                for (th, tw) in [(1, 1), (3, 2), (5, 13), (17, 9), (40, 70), (129, 61)] {
                    let got = resize(&buf, tw, th);
                    let want = exact(&src, (h, w, c), th, tw);
                    for (i, (&g, &e)) in got.as_slice::<u8>().iter().zip(&want).enumerate() {
                        assert!(
                            (f64::from(g) - e).abs() <= 1.0,
                            "{h}x{w}x{c} -> {th}x{tw} at {i}: {g} vs {e}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn a_strided_view_reads_where_it_lies() {
        let src: Vec<u8> = (0..20 * 30 * 3).map(|i| (i % 251) as u8).collect();
        let full = ViewBuffer::from_vec_with_shape(src, vec![20, 30, 3]);
        let crop = full.slice(&[3, 4, 0], &[15, 22, 3]);
        let packed = crop.to_contiguous();
        assert_eq!(
            resize(&crop, 9, 7).as_slice::<u8>(),
            resize(&packed, 9, 7).as_slice::<u8>()
        );
    }
}
