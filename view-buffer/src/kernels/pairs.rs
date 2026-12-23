//! Weighted sums of pairs of bytes picked out of a row, two registers of them
//! at a time: what two taps across a row are made of (`kernels::bilinear`).
//!
//! The bytes lie wherever the taps point, so a register of them is loaded as
//! one to four windows of the row and put in order by a byte shuffle, whose
//! indices are known before the first row ([`Block`]); a multiply-add then
//! gives a register of sums. By intrinsics, for aarch64 and AVX2: LLVM finds
//! no shuffle by a table in portable code, and splits up sums that pass
//! through arrays between the steps. Each has the portable code beside it.

use crate::core::dispatch::has_intrinsics;

#[cfg(target_arch = "x86_64")]
use avx2 as isa;
#[cfg(target_arch = "aarch64")]
use neon as isa;

/// Bytes in a register.
pub(super) const REGISTER: usize = 16;
/// The index of no byte: the shuffles give a zero for it.
const NONE: u8 = 0x80;

/// An integer that holds the weighted sum of a pair of bytes, `L` of them to
/// two registers.
pub(super) trait PairSum<const L: usize>: Copy + Default + Send + Sync {
    /// Half as wide as the sum. A `u8` weight is at most 127, for x86's
    /// multiply-add reads it signed.
    type Weight: Copy + Default + Send + Sync + TryFrom<u16>;

    /// Fractional bits of two sums weighted and added.
    const FRACTION: u32;

    /// The sums of the pairs that `picks` takes out of each register of
    /// `bytes`, a pair's two bytes and their weights being at [`lane`].
    ///
    /// # Safety
    /// With `AVX2`, the CPU must support AVX2.
    unsafe fn sums<const AVX2: bool>(
        bytes: [[u8; REGISTER]; 2],
        picks: &[[u8; REGISTER]; 2],
        weights: &[[Self::Weight; L]; 2],
    ) -> [Self; L];

    /// Two sums weighted, added and rounded.
    fn blend(sums: [Self; 2], weights: [u16; 2]) -> u8;
}

/// Which of a register's `L` weights belongs to byte `side` of its pair `k`,
/// as the target's multiply-add has it: side by side on x86, in two halves on
/// aarch64.
const fn lane<const L: usize>(k: usize, side: usize) -> usize {
    if cfg!(target_arch = "aarch64") {
        side * (L / 2) + k
    } else {
        2 * k + side
    }
}

/// [`PairSum::sums`] one pair at a time.
#[inline(always)]
fn sums_portable<S: PairSum<L>, const L: usize>(
    bytes: [[u8; REGISTER]; 2],
    picks: &[[u8; REGISTER]; 2],
    weights: &[[S::Weight; L]; 2],
    weigh: impl Fn([u8; 2], [S::Weight; 2]) -> S,
) -> [S; L] {
    std::array::from_fn(|at| {
        let (register, k) = (at / (L / 2), at % (L / 2));
        let lanes = [lane::<L>(k, 0), lane::<L>(k, 1)];
        let byte = |lane: usize| {
            let pick = picks[register][lane * REGISTER / L];
            bytes[register][usize::from(pick) % REGISTER]
        };
        weigh(lanes.map(byte), lanes.map(|lane| weights[register][lane]))
    })
}

impl PairSum<8> for u32 {
    type Weight = u16;
    const FRACTION: u32 = 2 * BITS;

    #[inline(always)]
    unsafe fn sums<const AVX2: bool>(
        bytes: [[u8; REGISTER]; 2],
        picks: &[[u8; REGISTER]; 2],
        weights: &[[u16; 8]; 2],
    ) -> [u32; 8] {
        #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
        if has_intrinsics(AVX2) {
            // SAFETY: the caller's CPU has the build's instructions; arrays and
            // vectors of one size are the same plain bytes.
            return unsafe {
                let sums = isa::sums_32(bytes, picks, weights);
                std::mem::transmute::<isa::Sums32, [Self; 8]>(sums)
            };
        }
        sums_portable(bytes, picks, weights, |[a, b], [wa, wb]| {
            u32::from(a) * u32::from(wa) + u32::from(b) * u32::from(wb)
        })
    }

    #[inline(always)]
    fn blend([a, b]: [u32; 2], [wa, wb]: [u16; 2]) -> u8 {
        let sum = a * u32::from(wa) + b * u32::from(wb);
        ((sum + (1 << (Self::FRACTION - 1))) >> Self::FRACTION) as u8
    }
}

impl PairSum<16> for u16 {
    type Weight = u8;
    const FRACTION: u32 = 8;

    #[inline(always)]
    unsafe fn sums<const AVX2: bool>(
        bytes: [[u8; REGISTER]; 2],
        picks: &[[u8; REGISTER]; 2],
        weights: &[[u8; 16]; 2],
    ) -> [u16; 16] {
        #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
        if has_intrinsics(AVX2) {
            // SAFETY: the caller's CPU has the build's instructions; arrays and
            // vectors of one size are the same plain bytes.
            return unsafe {
                let sums = isa::sums_16(bytes, picks, weights);
                std::mem::transmute::<isa::Sums16, [Self; 16]>(sums)
            };
        }
        sums_portable(bytes, picks, weights, |[a, b], [wa, wb]| {
            u16::from(a) * u16::from(wa) + u16::from(b) * u16::from(wb)
        })
    }

    #[inline(always)]
    fn blend([a, b]: [u16; 2], [wa, wb]: [u16; 2]) -> u8 {
        ((a * wa + b * wb + (1 << (Self::FRACTION - 1))) >> Self::FRACTION) as u8
    }
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use super::{PairSum, REGISTER};
    use std::arch::aarch64::*;
    use std::mem::transmute;

    pub(super) type Sums32 = [uint32x4_t; 2];
    pub(super) type Sums16 = [uint16x8_t; 2];

    /// [`PairSum::sums`] for `u32`.
    #[inline(always)]
    pub(super) fn sums_32(
        bytes: [[u8; REGISTER]; 2],
        picks: &[[u8; REGISTER]; 2],
        weights: &[[u16; 8]; 2],
    ) -> Sums32 {
        // SAFETY: NEON is part of the aarch64 baseline, and arrays and vectors
        // of one size are the same plain bytes.
        unsafe {
            let bytes: [uint8x16_t; 2] = transmute(bytes);
            let picks: [uint8x16_t; 2] = transmute(*picks);
            let weights: [uint16x8_t; 2] = transmute(*weights);
            let sums = |bytes, picks, weights| {
                let bytes = vreinterpretq_u16_u8(vqtbl1q_u8(bytes, picks));
                let first = vmull_u16(vget_low_u16(bytes), vget_low_u16(weights));
                vmlal_high_u16(first, bytes, weights)
            };
            [
                sums(bytes[0], picks[0], weights[0]),
                sums(bytes[1], picks[1], weights[1]),
            ]
        }
    }

    /// [`PairSum::sums`] for `u16`.
    #[inline(always)]
    pub(super) fn sums_16(
        bytes: [[u8; REGISTER]; 2],
        picks: &[[u8; REGISTER]; 2],
        weights: &[[u8; 16]; 2],
    ) -> Sums16 {
        // SAFETY: as in `sums_32`.
        unsafe {
            let bytes: [uint8x16_t; 2] = transmute(bytes);
            let picks: [uint8x16_t; 2] = transmute(*picks);
            let weights: [uint8x16_t; 2] = transmute(*weights);
            let sums = |bytes, picks, weights| {
                let bytes = vqtbl1q_u8(bytes, picks);
                let first = vmull_u8(vget_low_u8(bytes), vget_low_u8(weights));
                vmlal_high_u8(first, bytes, weights)
            };
            [
                sums(bytes[0], picks[0], weights[0]),
                sums(bytes[1], picks[1], weights[1]),
            ]
        }
    }

    /// [`PairSum::blend`] of eight pairs of `u32`.
    #[inline(always)]
    pub(super) fn blend_32(sums: [Sums32; 2], weights: [u16; 2]) -> [u8; 8] {
        let [a, b] = sums;
        let [wa, wb] = weights.map(u32::from);
        // SAFETY: as in `sums_32`.
        unsafe {
            let half = vdupq_n_u32(1 << (<u32 as PairSum<8>>::FRACTION - 1));
            let sum = |a, b| {
                let sum = vmlaq_n_u32(vmlaq_n_u32(half, a, wa), b, wb);
                vreinterpretq_u16_u32(sum)
            };
            // The high half of each sum, then the rest of the fraction off it.
            let high = vuzp2q_u16(sum(a[0], b[0]), sum(a[1], b[1]));
            const REST: i32 = <u32 as PairSum<8>>::FRACTION as i32 - 16;
            transmute(vshrn_n_u16::<REST>(high))
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::{PairSum, REGISTER};
    use std::arch::x86_64::*;

    pub(super) type Sums32 = __m256i;
    pub(super) type Sums16 = __m256i;

    /// The integers of two registers.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn load<T, const L: usize>(from: &[[T; L]; 2]) -> __m256i {
        const { assert!(size_of::<T>() * L == REGISTER) };
        // SAFETY: an unaligned load of the arrays' 32 bytes.
        unsafe { _mm256_loadu_si256(from.as_ptr().cast()) }
    }

    /// [`PairSum::sums`] for `u32`.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub(super) fn sums_32(
        bytes: [[u8; REGISTER]; 2],
        picks: &[[u8; REGISTER]; 2],
        weights: &[[u16; 8]; 2],
    ) -> Sums32 {
        let bytes = _mm256_shuffle_epi8(load(&bytes), load(picks));
        _mm256_madd_epi16(bytes, load(weights))
    }

    /// [`PairSum::sums`] for `u16`.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub(super) fn sums_16(
        bytes: [[u8; REGISTER]; 2],
        picks: &[[u8; REGISTER]; 2],
        weights: &[[u8; 16]; 2],
    ) -> Sums16 {
        let bytes = _mm256_shuffle_epi8(load(&bytes), load(picks));
        _mm256_maddubs_epi16(bytes, load(weights))
    }

    /// [`PairSum::blend`] of eight pairs of `u32`.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub(super) fn blend_32([a, b]: [Sums32; 2], weights: [u16; 2]) -> [u8; 8] {
        const FRACTION: u32 = <u32 as PairSum<8>>::FRACTION;
        let [wa, wb] = weights.map(|weight| _mm256_set1_epi32(weight.into()));
        let sum = _mm256_add_epi32(_mm256_mullo_epi32(a, wa), _mm256_mullo_epi32(b, wb));
        let half = _mm256_set1_epi32(1 << (FRACTION - 1));
        let pixels = _mm256_srli_epi32::<{ FRACTION as i32 }>(_mm256_add_epi32(sum, half));
        let (low, high) = (
            _mm256_castsi256_si128(pixels),
            _mm256_extracti128_si256::<1>(pixels),
        );
        let pixels = _mm_packus_epi32(low, high);
        _mm_cvtsi128_si64(_mm_packus_epi16(pixels, pixels)).to_ne_bytes()
    }
}

/// Fractional bits of a [`Tap`]'s weights.
pub(super) const BITS: u32 = 11;

/// Two neighbouring pixels and their weights.
#[derive(Clone, Copy)]
pub(super) struct Tap {
    pub(super) first: usize,
    pub(super) weights: [u16; 2],
}

/// The pairs of `L` output elements and how to load them: a register is `N`
/// windows of the row, `REGISTER / N` bytes each.
pub(super) struct Block<S: PairSum<L>, const L: usize, const N: usize> {
    windows: [[usize; N]; 2],
    picks: [[u8; REGISTER]; 2],
    weights: [[S::Weight; L]; 2],
}

impl<S: PairSum<L>, const L: usize, const N: usize> Block<S, L, N> {
    /// Bytes in a window.
    const WINDOW: usize = REGISTER / N;

    /// The blocks of an output row whose pixels are `taps` of pixels of
    /// `channels` bytes, in rows of `row` bytes ([`REGISTER`] at least). The
    /// last block repeats the last element. `None` where a register's pairs
    /// lie too far apart for `N` windows.
    pub(super) fn row(taps: &[Tap], channels: usize, row: usize) -> Option<Vec<Self>> {
        // The first byte and the weights of each element's pair.
        let mut pairs = Vec::with_capacity(taps.len() * channels + L);
        for tap in taps {
            pairs.extend((0..channels).map(|c| (tap.first * channels + c, tap.weights)));
        }
        let last = *pairs.last()?;
        pairs.resize(pairs.len().next_multiple_of(L), last);
        let mut blocks = Vec::with_capacity(pairs.len() / L);
        for pairs in pairs.as_chunks().0 {
            blocks.push(Self::new(pairs, channels, row)?);
        }
        Some(blocks)
    }

    fn new(pairs: &[(usize, [u16; 2]); L], channels: usize, row: usize) -> Option<Self> {
        let mut block = Self {
            windows: [[0; N]; 2],
            picks: [[NONE; REGISTER]; 2],
            weights: [[S::Weight::default(); L]; 2],
        };
        for (register, pairs) in pairs.chunks_exact(L / 2).enumerate() {
            let windows = &mut block.windows[register];
            // The window each pair is in, and the bytes the last one spans.
            let mut held = [0; L];
            let mut open = 0;
            let (mut low, mut high) = (usize::MAX, 0);
            for (held, &(first, _)) in held.iter_mut().zip(pairs) {
                let end = first + channels + 1;
                (low, high) = (low.min(first), high.max(end));
                if high - low > Self::WINDOW {
                    open += 1;
                    (low, high) = (first, end);
                }
                *windows.get_mut(open)? = low.min(row - Self::WINDOW);
                *held = open;
            }
            for (k, &(first, weights)) in pairs.iter().enumerate() {
                let pick = held[k] * Self::WINDOW + first - windows[held[k]];
                for side in 0..2 {
                    let lane = lane::<L>(k, side);
                    block.picks[register][lane * REGISTER / L] = (pick + side * channels) as u8;
                    block.weights[register][lane] = S::Weight::try_from(weights[side])
                        .unwrap_or_else(|_| unreachable!("{weights:?} are too large"));
                }
            }
        }
        Some(block)
    }

    /// The block's two registers of `row`.
    ///
    /// # Safety
    /// `row` must have the bytes the block was made for.
    #[inline(always)]
    unsafe fn load(&self, row: &[u8]) -> [[u8; REGISTER]; 2] {
        let mut bytes = [[0; REGISTER]; 2];
        for (register, windows) in bytes.iter_mut().zip(&self.windows) {
            for (to, &from) in register.chunks_exact_mut(Self::WINDOW).zip(windows) {
                debug_assert!(from + Self::WINDOW <= row.len());
                // SAFETY: `new` lays every window inside such a row.
                unsafe {
                    let from = row.as_ptr().add(from);
                    std::ptr::copy_nonoverlapping(from, to.as_mut_ptr(), Self::WINDOW);
                }
            }
        }
        bytes
    }

    /// The sums of the block's pairs in `row`.
    ///
    /// # Safety
    /// `row` must have the bytes the block was made for. With `AVX2`, the CPU
    /// must support AVX2.
    #[inline(always)]
    pub(super) unsafe fn sums<const AVX2: bool>(&self, row: &[u8]) -> [S; L] {
        // SAFETY: the caller's contract, passed on.
        unsafe { S::sums::<AVX2>(self.load(row), &self.picks, &self.weights) }
    }
}

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
impl<const N: usize> Block<u32, 8, N> {
    /// The sums of the block's pairs in `top` and in `bottom`, blended.
    ///
    /// # Safety
    /// Both rows must have the bytes the block was made for, and an x86-64 CPU
    /// must support AVX2.
    #[inline(always)]
    pub(super) unsafe fn blend(&self, top: &[u8], bottom: &[u8], weights: [u16; 2]) -> [u8; 8] {
        // SAFETY: the caller's contract, passed on.
        unsafe {
            let top = isa::sums_32(self.load(top), &self.picks, &self.weights);
            let bottom = isa::sums_32(self.load(bottom), &self.picks, &self.weights);
            isa::blend_32([top, bottom], weights)
        }
    }
}
