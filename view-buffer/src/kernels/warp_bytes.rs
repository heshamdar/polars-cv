//! Bilinear samples of a u8 image along a line, in whole numbers: the warp's
//! inner loop (`kernels::warp`) for the pixels whose samples all lie inside.
//!
//! The warp is defined in `f64`, where a pixel costs a dozen conversions and
//! two lanes to a register. Here a coordinate is a 64-bit fixed-point number,
//! stepped by addition; its fraction gives the four samples' weights, in
//! 2^-24ths; and a pixel is one shuffle and one multiply-add per sample, four
//! channels at a time.
//!
//! **The bytes are the `f64` kernel's, always.** A fixed-point blend is within
//! [`SLACK`] of the exact one, which can round differently only if it lies
//! within that of a half. Every blend is tested for it, and [`Bytes::block`]
//! reports the pixels it cannot vouch for, about one in a thousand on a turned
//! photograph, for the caller to compute in `f64`.
//!
//! By intrinsics alone, for aarch64 and AVX2. A build without them has no
//! [`Bytes`], and its warp is `f64` throughout: the same steps in portable code
//! are slower than that.

use std::mem::MaybeUninit;

use crate::core::dispatch::has_intrinsics;

/// Pixels sampled together.
pub(super) const BLOCK: usize = 32;

/// Fractional bits of a weight.
const FRACTION: u32 = 24;
const ONE: u32 = 1 << FRACTION;

/// More than the furthest a blend is from its exact value, in units of
/// `1 / ONE`.
///
/// A coordinate is off by 2^-26 at most: its `f64` rounds three times below
/// 2^22, and the fixed-point start and step are each cut at 2^-32, the step up
/// to [`BLOCK`] times. Cut at 2^-24 its fraction is off by less than 1.25
/// units, which moves a blend of bytes by 255 times that, along each axis. The
/// product of the fractions, cut too, is off by another unit, and its
/// coefficient is at most 510. In all, below 1148.
const SLACK: u32 = 1 << 11;

/// How far inside the image a coordinate must lie, for its fixed-point value to
/// lie inside as well.
pub(super) const MARGIN: f64 = 1.0 / (1 << 20) as f64;

/// Bytes gathered for one `blend`.
const GATHERED: usize = 16;
/// The index of no byte: the shuffles give a zero for it.
const NONE: u8 = 0x80;

/// Values blended for a pixel of `channels`, 1 to 4: a third channel takes a
/// fourth along, as a register holds four.
const fn lanes(channels: usize) -> usize {
    match channels {
        1 | 2 => channels,
        _ => 4,
    }
}

/// Bytes read from each of a pixel's two rows, starting at its first sample.
const fn window(channels: usize) -> usize {
    2 * lanes(channels)
}

/// Rows the image must have below a pixel's lower one: a [`window`] of three
/// channels runs on past its two samples, at the row's end into the next.
pub(super) const fn rows_after(channels: usize) -> usize {
    (window(channels) > 2 * channels) as usize
}

/// Where the gathered bytes hold each value's four samples: a pixel's upper
/// window, then its lower, pixel after pixel.
const fn picks(channels: usize) -> [[u8; GATHERED]; 4] {
    let mut picks = [[NONE; GATHERED]; 4];
    let mut value = 0;
    while value < 4 {
        let (pixel, channel) = (value / lanes(channels), value % lanes(channels));
        if channel < channels {
            let upper = 2 * window(channels) * pixel + channel;
            let lower = upper + window(channels);
            let samples = [upper, upper + channels, lower, lower + channels];
            let mut k = 0;
            while k < 4 {
                picks[k][4 * value] = samples[k] as u8;
                k += 1;
            }
        }
        value += 1;
    }
    picks
}

/// Samples u8 images under one inverse affine map.
#[derive(Clone, Copy)]
pub(super) struct Bytes {
    /// [`SLACK`], or 0 where nothing is rounded.
    slack: u32,
}

impl Bytes {
    /// For the map `[a, b, tx, c, d, ty]` over an output of `size` pixels
    /// across and down. `None` in a build without the instructions, and where a
    /// coordinate's terms are not all below 2^20, NaN included.
    pub(super) fn new<const AVX2: bool>(inverse: [f64; 6], size: [usize; 2]) -> Option<Self> {
        if !has_intrinsics(AVX2) {
            return None;
        }
        let [across, down] = size.map(|n| n as f64);
        let [a, b, tx, c, d, ty] = inverse;
        let small = |term: f64| term.abs() < (1 << 20) as f64;
        if ![a * across, b * down, tx, c * across, d * down, ty]
            .into_iter()
            .all(small)
        {
            return None;
        }
        // Coordinates of 8 fractional bits (a scale by 2, a shift by half a
        // pixel) and their blends are exact, here as in `f64`: so the halves
        // they often land on need no second look.
        let exact = inverse.iter().all(|v| (v * 256.0).fract() == 0.0);
        Some(Self {
            slack: if exact { 0 } else { SLACK },
        })
    }

    /// Sample [`BLOCK`] pixels of `src`, `width` pixels to a row, at `start`
    /// and on by `step`, both `(column, row)`. Returns which of them may differ
    /// from the `f64` blend, if any.
    ///
    /// # Safety
    /// Every coordinate is at least [`MARGIN`], and that much below the last
    /// column and below the last row less [`rows_after`]; the image has at
    /// least two columns and fewer than 2^32 pixels; `C` is 1 to 4. The CPU has
    /// the instructions of the build this was made in ([`Self::new`]).
    #[inline(always)]
    pub(super) unsafe fn block<const C: usize>(
        self,
        src: &[u8],
        width: usize,
        start: (f64, f64),
        step: (f64, f64),
        out: &mut [[u8; C]; BLOCK],
    ) -> Option<[bool; BLOCK]> {
        let fixed = |x: f64| (x * (1u64 << 32) as f64) as i64;
        let (mut u, mut v) = (fixed(start.0), fixed(start.1));
        let (du, dv) = (fixed(step.0), fixed(step.1));
        let mut at = [0u32; BLOCK];
        let mut weights = [[0u32; BLOCK]; 4];
        for i in 0..BLOCK {
            let (column, row) = ((u >> 32) as u32, (v >> 32) as u32);
            at[i] = row.wrapping_mul(width as u32).wrapping_add(column);
            let (dx, dy) = (u as u32 >> (32 - FRACTION), v as u32 >> (32 - FRACTION));
            let both = ((u64::from(dx) * u64::from(dy)) >> FRACTION) as u32;
            weights[0][i] = ONE + both - dx - dy;
            weights[1][i] = dx - both;
            weights[2][i] = dy - both;
            weights[3][i] = both;
            u += du;
            v += dv;
        }

        // Pixels to a register, and to the four bytes it leaves.
        let pixels = 4 / lanes(C);
        // Room for the fourth byte of the last three.
        let mut bytes = [0u8; 4 * BLOCK + 1];
        let mut least = [u32::MAX; 4];
        // Seldom read, and clearing them first would take a tenth of the time.
        let mut fractions = [const { MaybeUninit::<[u32; 4]>::uninit() }; BLOCK];
        let fractions = &mut fractions[..BLOCK / pixels];
        for (register, fractions) in fractions.iter_mut().enumerate() {
            let first = register * pixels;
            let mut gathered = [0u8; GATHERED];
            for (k, to) in gathered.chunks_exact_mut(window(C)).enumerate() {
                let pixel = at[first + k / 2] as usize + k % 2 * width;
                debug_assert!(pixel * C + window(C) <= src.len());
                // SAFETY: a coordinate's window lies in the image, by the
                // caller's contract, and `to` is as long.
                unsafe {
                    let from = src.as_ptr().add(pixel * C);
                    std::ptr::copy_nonoverlapping(from, to.as_mut_ptr(), window(C));
                }
            }
            let weights = weights
                .each_ref()
                .map(|weights| std::array::from_fn(|value| weights[first + value / lanes(C)]));
            // SAFETY: the CPU has the instructions, by the caller's contract.
            let (whole, fraction) = unsafe {
                isa::blend(
                    gathered,
                    const { &picks(C) },
                    weights,
                    ONE / 2 + self.slack,
                    &mut least,
                )
            };
            bytes[first * C..][..4].copy_from_slice(&whole);
            fractions.write(fraction);
        }
        out.as_flattened_mut().copy_from_slice(&bytes[..BLOCK * C]);

        // A blend rounds as its exact value does unless a whole number lies
        // between the two, each plus a half; and `slack` was added as well.
        let unsure = (2 * self.slack) << (32 - FRACTION);
        if least.into_iter().fold(u32::MAX, u32::min) >= unsure {
            return None;
        }
        // SAFETY: the loop above wrote each of them.
        let fractions = unsafe { fractions.assume_init_ref() }.as_flattened();
        Some(std::array::from_fn(|i| {
            let values = &fractions[i * lanes(C)..][..lanes(C)];
            values.iter().fold(false, |any, &f| any | (f < unsure))
        }))
    }
}

/// Where a register of four sums holds their whole parts.
const WHOLE: [u8; GATHERED] = {
    let mut pick = [NONE; GATHERED];
    let mut value = 0;
    while value < 4 {
        pick[value] = (4 * value) as u8 + 3;
        value += 1;
    }
    pick
};

#[cfg(target_arch = "aarch64")]
mod isa {
    use super::{FRACTION, GATHERED, WHOLE};
    use std::arch::aarch64::*;
    use std::mem::transmute;

    /// Four weighted sums of the four samples `picks` takes out of `gathered`,
    /// each plus `bias`: their whole parts, and their fractions as the top bits
    /// of a `u32`. `least` keeps the least fraction seen in each place.
    #[inline(always)]
    pub(super) unsafe fn blend(
        gathered: [u8; GATHERED],
        picks: &[[u8; GATHERED]; 4],
        weights: [[u32; 4]; 4],
        bias: u32,
        least: &mut [u32; 4],
    ) -> ([u8; 4], [u32; 4]) {
        const TO_TOP: i32 = 32 - FRACTION as i32;
        // SAFETY: NEON is part of the aarch64 baseline, and arrays and vectors
        // of one size are the same plain bytes.
        unsafe {
            let of = |array: [u32; 4]| transmute::<[u32; 4], uint32x4_t>(array);
            let of_bytes = |array: [u8; 16]| transmute::<[u8; 16], uint8x16_t>(array);
            let gathered = of_bytes(gathered);
            let mut sums = vdupq_n_u32(bias);
            for (pick, weights) in picks.iter().zip(weights) {
                let samples = vqtbl1q_u8(gathered, of_bytes(*pick));
                sums = vmlaq_u32(sums, vreinterpretq_u32_u8(samples), of(weights));
            }
            let whole = vqtbl1q_u8(vreinterpretq_u8_u32(sums), of_bytes(WHOLE));
            let whole = vgetq_lane_u32::<0>(vreinterpretq_u32_u8(whole));
            let fractions = vshlq_n_u32::<TO_TOP>(sums);
            let array = |vector| transmute::<uint32x4_t, [u32; 4]>(vector);
            *least = array(vminq_u32(of(*least), fractions));
            (whole.to_ne_bytes(), array(fractions))
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod isa {
    use super::{FRACTION, GATHERED, WHOLE};
    use std::arch::x86_64::*;
    use std::mem::transmute;

    /// As aarch64's.
    ///
    /// # Safety
    /// The CPU must support AVX2.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn blend(
        gathered: [u8; GATHERED],
        picks: &[[u8; GATHERED]; 4],
        weights: [[u32; 4]; 4],
        bias: u32,
        least: &mut [u32; 4],
    ) -> ([u8; 4], [u32; 4]) {
        const TO_TOP: i32 = 32 - FRACTION as i32;
        // SAFETY: arrays and vectors of one size are the same plain bytes.
        let of = |array: [u32; 4]| unsafe { transmute::<[u32; 4], __m128i>(array) };
        // SAFETY: as above.
        let of_bytes = |array: [u8; 16]| unsafe { transmute::<[u8; 16], __m128i>(array) };
        let gathered = of_bytes(gathered);
        let mut sums = _mm_set1_epi32(bias as i32);
        for (pick, weights) in picks.iter().zip(weights) {
            let samples = _mm_shuffle_epi8(gathered, of_bytes(*pick));
            sums = _mm_add_epi32(sums, _mm_mullo_epi32(samples, of(weights)));
        }
        let whole = _mm_cvtsi128_si32(_mm_shuffle_epi8(sums, of_bytes(WHOLE)));
        let fractions = _mm_slli_epi32::<TO_TOP>(sums);
        // SAFETY: as above.
        let array = |vector| unsafe { transmute::<__m128i, [u32; 4]>(vector) };
        *least = array(_mm_min_epu32(of(*least), fractions));
        (whole.to_ne_bytes(), array(fractions))
    }
}

#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
mod isa {
    use super::GATHERED;

    pub(super) unsafe fn blend(
        _: [u8; GATHERED],
        _: &[[u8; GATHERED]; 4],
        _: [[u32; 4]; 4],
        _: u32,
        _: &mut [u32; 4],
    ) -> ([u8; 4], [u32; 4]) {
        unreachable!("no `Bytes` is made without intrinsics")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// [`Bytes::new`] in the build this CPU runs, `None` where that has none.
    fn made(inverse: [f64; 6], size: [usize; 2]) -> Option<Bytes> {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            return Bytes::new::<true>(inverse, size);
        }
        Bytes::new::<false>(inverse, size)
    }

    /// Whether this CPU has the instructions, which every arm64 one does.
    fn supported() -> bool {
        made([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], [1, 1]).is_some()
    }

    /// The share of a noisy 128x128 image's pixels that `inverse` leaves unsure.
    fn unsure<const C: usize>(inverse: [f64; 6]) -> f64 {
        const SIDE: usize = 128;
        let noise = |i: usize| ((i as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 56) as u8;
        let src: Vec<u8> = (0..SIDE * SIDE * C).map(noise).collect();
        let bytes = made(inverse, [BLOCK, SIDE]).unwrap();
        let [a, b, tx, c, d, ty] = inverse;
        let (mut pixels, mut unsure) = (0, 0);
        for y in 0..80 {
            let start = (b * y as f64 + tx, d * y as f64 + ty);
            let mut out = [[0; C]; BLOCK];
            // SAFETY: the maps below keep these pixels well inside the image,
            // and `made` checked the CPU.
            let found = unsafe { bytes.block::<C>(&src, SIDE, start, (a, c), &mut out) };
            pixels += BLOCK;
            unsure += found.map_or(0, |found| found.iter().filter(|unsure| **unsure).count());
        }
        unsure as f64 / pixels as f64
    }

    /// What the second look costs: next to nothing under a rotation, nothing
    /// where the arithmetic is exact, however many halves there are, and a good
    /// share where coordinates land on tenths, whose products land on halves
    /// that no binary fraction holds.
    #[test]
    fn few_pixels_need_a_second_look() {
        if !supported() {
            return;
        }
        let (sin, cos) = 0.4f64.sin_cos();
        let turned = [cos, sin, 3.7, -sin, cos, 15.2];
        assert!(unsure::<1>(turned) < 0.002);
        assert!(unsure::<3>(turned) < 0.005);
        assert_eq!(unsure::<3>([0.5, 0.0, 0.25, 0.0, 0.5, 0.75]), 0.0);
        assert_eq!(unsure::<4>([1.0, 0.0, 0.5, 0.0, 1.0, 0.5]), 0.0);
        assert!(unsure::<3>([0.9, 0.0, 0.3, 0.0, 0.9, 0.7]) > 0.05);
    }

    /// Coordinates too large for the error bound, or none, are refused.
    #[test]
    fn a_map_beyond_the_bound_is_refused() {
        if !supported() {
            return;
        }
        let with = |k: usize, value: f64| {
            let mut inverse = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
            inverse[k] = value;
            made(inverse, [1000, 1000]).is_some()
        };
        for k in 0..6 {
            let limit = if k % 3 == 2 { 1048576.0 } else { 1048.576 };
            assert!(with(k, limit * 0.99) && with(k, -limit * 0.99), "{k}");
            for value in [limit * 1.01, -limit * 1.01, f64::NAN, f64::INFINITY] {
                assert!(!with(k, value), "{k}: {value}");
            }
        }
    }
}
