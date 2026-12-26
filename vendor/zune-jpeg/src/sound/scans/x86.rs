//! What the refinements of a progressive file have of x86-64's vector instructions
//! (polars-cv vendoring).

use core::arch::x86_64::*;
use core::cell::Cell;

/// Which coefficients of a block are not 0.
pub(super) struct Maps {
    inside: u64
}

impl Maps {
    /// Of those places alone whose bits `inside` has.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub(super) fn new(inside: u64) -> Maps {
        Maps { inside }
    }

    /// A bit for each, and a bit for each byte of these that is not 0.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub(super) fn of(&self, block: &[i16; 64]) -> (u64, usize) {
        let map = !zeros(block) & self.inside;
        let bytes = _mm_cmpeq_epi8(_mm_cvtsi64_si128(map as i64), _mm_setzero_si128());
        (map, !_mm_movemask_epi8(bytes) as usize & 0xff)
    }
}

/// A bit for each value: whether it is 0.
#[inline]
#[target_feature(enable = "avx2")]
pub(in super::super) fn zeros(block: &[i16; 64]) -> u64 {
    let load = |at: usize| {
        let values = &block[at..at + 16];
        // SAFETY: sixteen values are read, which `values` has.
        unsafe { _mm256_loadu_si256(values.as_ptr().cast()) }
    };
    let zeros = |at: usize| {
        // Packing saturates, so that no other value becomes 0.
        let bytes = _mm256_packs_epi16(load(at), load(at + 16));
        let bytes = _mm256_permute4x64_epi64::<0b11_01_10_00>(bytes);
        _mm256_movemask_epi8(_mm256_cmpeq_epi8(bytes, _mm256_setzero_si256())) as u32
    };
    u64::from(zeros(0)) | u64::from(zeros(32)) << 32
}

/// Write `first` more than each byte of `numbers`.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn write_numbers(first: u16, numbers: u64, to: &mut [u16; 8]) {
    let numbers = _mm_cvtepu8_epi16(_mm_cvtsi64_si128(numbers as i64));
    let numbers = _mm_add_epi16(_mm_set1_epi16(first as i16), numbers);
    // SAFETY: eight numbers are written, which `to` has room for.
    unsafe { _mm_storeu_si128(to.as_mut_ptr().cast(), numbers) };
}

/// Move values away from 0 by `bit` where their correction, a byte of 0 or 255, is
/// set. `ranks` says twice for each value which of the corrections that is, if any.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn correct(values: &mut [i16; 8], corrections: u64, ranks: &[u8; 16], bit: i16) {
    // SAFETY: eight values are read and sixteen bytes, which there are.
    let (old, ranks) = unsafe {
        (_mm_loadu_si128(values.as_ptr().cast()), _mm_loadu_si128(ranks.as_ptr().cast()))
    };
    // A rank of 255 gives 0.
    let hit = _mm_shuffle_epi8(_mm_cvtsi64_si128(corrections as i64), ranks);
    let add = _mm_and_si128(hit, _mm_set1_epi16(bit));
    let sign = _mm_srai_epi16::<15>(old);
    let new = _mm_add_epi16(old, _mm_sub_epi16(_mm_xor_si128(add, sign), sign));
    // SAFETY: and written.
    unsafe { _mm_storeu_si128(values.as_mut_ptr().cast(), new) };
}

/// Write the first sixteen bits as bytes of 0 or 255.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn spread(bits: u64, to: &[Cell<u8>; 16]) {
    let halves = _mm_set_epi64x(0x0606_0606_0606_0606, 0x0707_0707_0707_0707);
    let weights = _mm_set1_epi64x(0x0102_0408_1020_4080);
    let bytes = _mm_shuffle_epi8(_mm_cvtsi64_si128(bits as i64), halves);
    let bytes = _mm_cmpeq_epi8(_mm_and_si128(bytes, weights), weights);
    // SAFETY: sixteen bytes, which a `Cell` lets be written.
    unsafe { _mm_storeu_si128(to.as_ptr().cast::<u8>().cast_mut().cast(), bytes) };
}
