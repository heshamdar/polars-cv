//! What the refinements of a progressive file have of ARM's NEON (polars-cv
//! vendoring).

use core::arch::aarch64::*;
use core::cell::Cell;
use core::hint::black_box;

use super::super::idct::kernels::{load, load_bytes};

/// Which coefficients of a block are not 0.
pub(super) struct Maps {
    weights: uint8x16_t,
    inside: uint8x8_t
}

impl Maps {
    /// Of those places alone whose bits `inside` has.
    #[inline]
    #[target_feature(enable = "neon")]
    pub(super) fn new(inside: u64) -> Maps {
        // Hidden from the compiler, which makes much more of the pairwise sums if it
        // knows what they are of.
        let weights = vreinterpretq_u8_u64(vdupq_n_u64(black_box(0x8040_2010_0804_0201)));
        Maps { weights, inside: vcreate_u8(inside) }
    }

    /// A bit for each, and a bit for each byte of these that is not 0.
    #[inline]
    #[target_feature(enable = "neon")]
    pub(super) fn of(&self, block: &[i16; 64]) -> (u64, usize) {
        let two = |at: usize| {
            let (a, b) = (load(block, at), load(block, at + 8));
            let (a, b) = (vtstq_s16(a, a), vtstq_s16(b, b));
            vandq_u8(vuzp1q_u8(vreinterpretq_u8_u16(a), vreinterpretq_u8_u16(b)), self.weights)
        };
        let map = vpaddq_u8(vpaddq_u8(two(0), two(16)), vpaddq_u8(two(32), two(48)));
        let map = vand_u8(vpadd_u8(vget_low_u8(map), vget_high_u8(map)), self.inside);
        let set = vand_u8(vtst_u8(map, map), vget_low_u8(self.weights));
        let set = usize::from(vaddv_u8(set));
        (vget_lane_u64::<0>(vreinterpret_u64_u8(map)), set)
    }
}

/// Write `first` more than each byte of `numbers`.
#[inline]
#[target_feature(enable = "neon")]
pub(super) fn write_numbers(first: u16, numbers: u64, to: &mut [u16; 8]) {
    let numbers = vaddw_u8(vdupq_n_u16(first), vcreate_u8(numbers));
    // SAFETY: eight numbers are written, which `to` has room for.
    unsafe { vst1q_u16(to.as_mut_ptr(), numbers) };
}

/// Move values away from 0 by `bit` where their correction, a byte of 0 or 255, is
/// set. `ranks` says twice for each value which of the corrections that is, if any.
#[inline]
#[target_feature(enable = "neon")]
pub(super) fn correct(values: &mut [i16; 8], corrections: u64, ranks: &[u8; 16], bit: i16) {
    let corrections = vreinterpretq_u8_u64(vdupq_n_u64(corrections));
    // SAFETY: eight values are read, which there are.
    let old = unsafe { vld1q_s16(values.as_ptr()) };
    let hit = vqtbl1q_u8(corrections, load_bytes(ranks));
    let add = vandq_s16(vreinterpretq_s16_u8(hit), vdupq_n_s16(bit));
    let sign = vshrq_n_s16::<15>(old);
    let new = vaddq_s16(old, vsubq_s16(veorq_s16(add, sign), sign));
    // SAFETY: and written.
    unsafe { vst1q_s16(values.as_mut_ptr(), new) };
}

/// Write the first sixteen bits as bytes of 0 or 255.
#[inline]
#[target_feature(enable = "neon")]
pub(super) fn spread(bits: u64, to: &[Cell<u8>; 16]) {
    let bytes = vreinterpretq_u8_u64(vdupq_n_u64(bits));
    let halves = vcombine_u8(vdup_n_u8(7), vdup_n_u8(6));
    let weights = vreinterpretq_u8_u64(vdupq_n_u64(0x0102_0408_1020_4080));
    let bytes = vtstq_u8(vqtbl1q_u8(bytes, halves), weights);
    // SAFETY: sixteen bytes, which a `Cell` lets be written.
    unsafe { vst1q_u8(to.as_ptr().cast::<u8>().cast_mut(), bytes) };
}
