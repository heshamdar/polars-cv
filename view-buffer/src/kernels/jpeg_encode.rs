//! Baseline JPEG encoding of 8-bit images: byte for byte the file `image` writes, or that with 4:2:0 chroma.
//!
//! The format choices are `image` 0.25's `JpegEncoder`'s: 4:4:4, one
//! interleaved scan, the Annex K quantisation tables scaled by libjpeg's
//! quality rule, the Annex K Huffman tables, a JFIF header with a 1:1 pixel
//! aspect ratio. Every integer it computes is computed here too (the colour
//! conversion's rounding, the 13-bit forward DCT's, the quantiser's), so the
//! output does not change; `tests` holds it to the encoder itself.
//!
//! [`ChromaResolution::Half`] (4:2:0) is the one choice `image` does not offer:
//! the same but for the chroma, which is that of the mean colour of each 2x2
//! pixels. `tests` holds it to a plain encoder of one block at a time.
//!
//! What differs is the shape of the work. A tile (one row of MCUs, [`TILE`]
//! pixels wide) is converted, transformed and coded on the stack: colour
//! conversion of the whole tile; DCT and quantisation, eight 16-bit lanes at
//! once, multiplying by a reciprocal instead of dividing; Huffman coding, which
//! visits only the non-zero coefficients; and packing the tile's codes, eight
//! bytes at a time. Each block is transformed while the one before it is coded.
//! How many coefficients a block has is a badly predicted branch, and while the
//! core waits for it, it has the next block's DCT to do. (Coding a block right
//! after its own DCT is slower: the branch then waits for that DCT.)

use crate::core::dispatch::{dispatch, SimdKernel};
use crate::core::units::transpose_8x8;
use crate::interop::image::ChromaResolution;

/// Pixels per side of a block.
const N: usize = 8;
/// Blocks in a tile row; everything a tile needs stays in the L1 cache.
const TILE_BLOCKS: usize = 8;
/// Pixels per tile row.
const TILE: usize = TILE_BLOCKS * N;

/// Natural (row-major) position of each coefficient in zigzag order.
#[rustfmt::skip]
const ZIGZAG: [u8; 64] = [
     0,  1,  8, 16,  9,  2,  3, 10,
    17, 24, 32, 25, 18, 11,  4,  5,
    12, 19, 26, 33, 40, 48, 41, 34,
    27, 20, 13,  6,  7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36,
    29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46,
    53, 60, 61, 54, 47, 55, 62, 63,
];

/// ITU-T T.81 table K.1: luminance quantisation, in natural order.
#[rustfmt::skip]
const LUMA_QUANT: [u8; 64] = [
    16, 11, 10, 16,  24,  40,  51,  61,
    12, 12, 14, 19,  26,  58,  60,  55,
    14, 13, 16, 24,  40,  57,  69,  56,
    14, 17, 22, 29,  51,  87,  80,  62,
    18, 22, 37, 56,  68, 109, 103,  77,
    24, 35, 55, 64,  81, 104, 113,  92,
    49, 64, 78, 87, 103, 121, 120, 101,
    72, 92, 95, 98, 112, 100, 103,  99,
];

/// Table K.2: chrominance quantisation.
#[rustfmt::skip]
const CHROMA_QUANT: [u8; 64] = [
    17, 18, 24, 47, 99, 99, 99, 99,
    18, 21, 26, 66, 99, 99, 99, 99,
    24, 26, 56, 99, 99, 99, 99, 99,
    47, 66, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99,
];

/// A Huffman table as a DHT segment states it: how many codes there are of
/// each length 1 to 16, and the symbols in code order.
struct HuffmanSpec {
    lengths: [u8; 16],
    symbols: &'static [u8],
}

const DC_SYMBOLS: [u8; 12] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];

/// Table K.3.
const LUMA_DC: HuffmanSpec = HuffmanSpec {
    lengths: [0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0],
    symbols: &DC_SYMBOLS,
};

/// Table K.4.
const CHROMA_DC: HuffmanSpec = HuffmanSpec {
    lengths: [0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0],
    symbols: &DC_SYMBOLS,
};

/// Table K.5.
#[rustfmt::skip]
const LUMA_AC: HuffmanSpec = HuffmanSpec {
    lengths: [0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 0x7D],
    symbols: &[
        0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21, 0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07,
        0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xA1, 0x08, 0x23, 0x42, 0xB1, 0xC1, 0x15, 0x52, 0xD1, 0xF0,
        0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0A, 0x16, 0x17, 0x18, 0x19, 0x1A, 0x25, 0x26, 0x27, 0x28,
        0x29, 0x2A, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3A, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49,
        0x4A, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5A, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69,
        0x6A, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7A, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89,
        0x8A, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9A, 0xA2, 0xA3, 0xA4, 0xA5, 0xA6, 0xA7,
        0xA8, 0xA9, 0xAA, 0xB2, 0xB3, 0xB4, 0xB5, 0xB6, 0xB7, 0xB8, 0xB9, 0xBA, 0xC2, 0xC3, 0xC4, 0xC5,
        0xC6, 0xC7, 0xC8, 0xC9, 0xCA, 0xD2, 0xD3, 0xD4, 0xD5, 0xD6, 0xD7, 0xD8, 0xD9, 0xDA, 0xE1, 0xE2,
        0xE3, 0xE4, 0xE5, 0xE6, 0xE7, 0xE8, 0xE9, 0xEA, 0xF1, 0xF2, 0xF3, 0xF4, 0xF5, 0xF6, 0xF7, 0xF8,
        0xF9, 0xFA,
    ],
};

/// Table K.6.
#[rustfmt::skip]
const CHROMA_AC: HuffmanSpec = HuffmanSpec {
    lengths: [0, 2, 1, 2, 4, 4, 3, 4, 7, 5, 4, 4, 0, 1, 2, 0x77],
    symbols: &[
        0x00, 0x01, 0x02, 0x03, 0x11, 0x04, 0x05, 0x21, 0x31, 0x06, 0x12, 0x41, 0x51, 0x07, 0x61, 0x71,
        0x13, 0x22, 0x32, 0x81, 0x08, 0x14, 0x42, 0x91, 0xA1, 0xB1, 0xC1, 0x09, 0x23, 0x33, 0x52, 0xF0,
        0x15, 0x62, 0x72, 0xD1, 0x0A, 0x16, 0x24, 0x34, 0xE1, 0x25, 0xF1, 0x17, 0x18, 0x19, 0x1A, 0x26,
        0x27, 0x28, 0x29, 0x2A, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3A, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48,
        0x49, 0x4A, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5A, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68,
        0x69, 0x6A, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7A, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87,
        0x88, 0x89, 0x8A, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9A, 0xA2, 0xA3, 0xA4, 0xA5,
        0xA6, 0xA7, 0xA8, 0xA9, 0xAA, 0xB2, 0xB3, 0xB4, 0xB5, 0xB6, 0xB7, 0xB8, 0xB9, 0xBA, 0xC2, 0xC3,
        0xC4, 0xC5, 0xC6, 0xC7, 0xC8, 0xC9, 0xCA, 0xD2, 0xD3, 0xD4, 0xD5, 0xD6, 0xD7, 0xD8, 0xD9, 0xDA,
        0xE2, 0xE3, 0xE4, 0xE5, 0xE6, 0xE7, 0xE8, 0xE9, 0xEA, 0xF2, 0xF3, 0xF4, 0xF5, 0xF6, 0xF7, 0xF8,
        0xF9, 0xFA,
    ],
};

/// Up to 27 bits to write, in one word: the bits right-aligned, their count
/// in the top five.
#[derive(Clone, Copy)]
struct Bits(u32);

impl Bits {
    const LEN_SHIFT: u32 = 27;

    const fn new(bits: u32, len: u32) -> Self {
        Self(len << Self::LEN_SHIFT | bits)
    }

    /// The bits and their count.
    #[inline(always)]
    fn parts(self) -> (u64, u32) {
        let len = self.0 >> Self::LEN_SHIFT;
        (u64::from(self.0 & ((1 << Self::LEN_SHIFT) - 1)), len)
    }

    /// This code with `value` in the room it leaves for one.
    #[inline(always)]
    fn with_value(self, value: u32) -> Self {
        Self(self.0 | value)
    }
}

impl HuffmanSpec {
    /// Each symbol's code, with room after it for the value bits the symbol
    /// announces in its low four bits (Annex C: codes of one length are
    /// consecutive, and the next length starts at twice the next code).
    const fn codes(&self) -> [Bits; 256] {
        let mut codes = [Bits(0); 256];
        let (mut next, mut k, mut len) = (0, 0, 1);
        while len <= 16 {
            let end = k + self.lengths[len - 1] as usize;
            while k < end {
                let symbol = self.symbols[k];
                let size = (symbol & 0xF) as u32;
                codes[symbol as usize] = Bits::new(next << size, len as u32 + size);
                next += 1;
                k += 1;
            }
            next <<= 1;
            len += 1;
        }
        codes
    }
}

/// The two Huffman tables a component is coded with.
struct HuffmanCodes {
    dc: [Bits; 256],
    ac: [Bits; 256],
}

static LUMA_CODES: HuffmanCodes = HuffmanCodes {
    dc: LUMA_DC.codes(),
    ac: LUMA_AC.codes(),
};
static CHROMA_CODES: HuffmanCodes = HuffmanCodes {
    dc: CHROMA_DC.codes(),
    ac: CHROMA_AC.codes(),
};

/// The AC symbol for sixteen zeros with a non-zero coefficient still to come.
const ZERO_RUN_16: usize = 0xF0;
/// The AC symbol for a block whose remaining coefficients are all zero.
const END_OF_BLOCK: usize = 0x00;

/// An Annex K table scaled by libjpeg's quality rule.
fn scaled_table(base: &[u8; 64], quality: u8) -> [u8; 64] {
    let quality = u32::from(quality.clamp(1, 100));
    let percent = if quality < 50 {
        5000 / quality
    } else {
        200 - quality * 2
    };
    base.map(|v| ((u32::from(v) * percent + 50) / 100).clamp(1, 255) as u8)
}

/// Division of a DCT output by `8 * q` as two 16-bit multiplications.
///
/// `image` quantises with `((dct / 8) as f32 / q as f32).round()`. With
/// `n = |dct| + 8 * (q / 2)` that is `n / (8 * q)`, rounded down, with the
/// sign of `dct`: the f32 quotient of two integers this small rounds to the
/// nearest integer, halves away from zero, as the exact one does. And
/// `n / (8 * q)` is `(n * ceil(2^(14+s) / q)) >> (17+s)` for the `s` with
/// `2^(s-1) < q <= 2^s` and any `n < 2^14` (it is under 9,300). The shift is
/// split into 15 and `2 + s`, the second as a multiplication by `2^(13-s)` and
/// another shift of 15, because SSE2 has no shift per lane. Of 15, because NEON
/// has one multiply-high of 16 bits, which doubles the product of signed
/// numbers; all factors are under `2^15`.
#[derive(Clone)]
struct Quantizer {
    bias: [i16; 64],
    reciprocal: [i16; 64],
    scale: [i16; 64],
}

impl Quantizer {
    fn new(table: &[u8; 64]) -> Self {
        let q = table.map(u32::from);
        let s = q.map(|q| q.next_power_of_two().trailing_zeros());
        Self {
            bias: q.map(|q| (8 * (q / 2)) as i16),
            reciprocal: std::array::from_fn(|i| (1u32 << (14 + s[i])).div_ceil(q[i]) as i16),
            scale: s.map(|s| 1 << (13 - s)),
        }
    }

    #[cfg(not(target_arch = "aarch64"))]
    #[inline(always)]
    fn apply(&self, dct: &[[i16; N]; N], out: &mut Coefficients) {
        // `2 * a` is a separate step, and both are unsigned, so that this is SSE2's multiply-high.
        let doubled_high =
            |a: i16, b: i16| ((u32::from(2 * a as u16) * u32::from(b as u16)) >> 16) as i16;
        for (i, &d) in dct.as_flattened().iter().enumerate() {
            let high = doubled_high(d.abs() + self.bias[i], self.reciprocal[i]);
            let magnitude = doubled_high(high, self.scale[i]);
            out.magnitude[i] = magnitude as u16;
            out.value[i] = (magnitude ^ (d >> 15)) as u16;
        }
        out.nonzero = nonzero_in_zigzag_order(&out.magnitude);
    }

    /// Intrinsics, because LLVM does not find SQDMULH for the multiplications
    /// nor TBL for the zigzag order: with them the whole encode is 10% faster.
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    fn apply(&self, dct: &[[i16; N]; N], out: &mut Coefficients) {
        use std::arch::aarch64::*;
        // SAFETY: NEON is part of every aarch64 target's baseline, and each
        // load and store is within an array of 64 elements: `at` is at most 56,
        // and `16 * k` at most 48 in the table of 64 bytes. The two types of
        // the `transmute` are 128 bytes that may have any value.
        unsafe {
            let [mut magnitudes, mut nonzero] = [[vdupq_n_u16(0); N]; 2];
            for (row, d) in dct.iter().enumerate() {
                let at = row * N;
                let d = vld1q_s16(d.as_ptr());
                let n = vaddq_s16(vabsq_s16(d), vld1q_s16(self.bias.as_ptr().add(at)));
                let high = vqdmulhq_s16(n, vld1q_s16(self.reciprocal.as_ptr().add(at)));
                let magnitude = vqdmulhq_s16(high, vld1q_s16(self.scale.as_ptr().add(at)));
                let value = veorq_s16(magnitude, vshrq_n_s16::<15>(d));
                vst1q_u16(out.value.as_mut_ptr().add(at), vreinterpretq_u16_s16(value));
                magnitudes[row] = vreinterpretq_u16_s16(magnitude);
                nonzero[row] = vtstq_u16(magnitudes[row], magnitudes[row]);
            }
            out.magnitude = std::mem::transmute::<[uint16x8_t; N], [u16; 64]>(magnitudes);
            // A byte for each coefficient, those bytes in zigzag order, and of
            // each the bit that says which of eight neighbours it is.
            let nonzero = nonzero.map(|v| vreinterpretq_u8_u16(v));
            let flags = uint8x16x4_t(
                vuzp1q_u8(nonzero[0], nonzero[1]),
                vuzp1q_u8(nonzero[2], nonzero[3]),
                vuzp1q_u8(nonzero[4], nonzero[5]),
                vuzp1q_u8(nonzero[6], nonzero[7]),
            );
            let bit = vreinterpretq_u8_u64(vdupq_n_u64(0x8040_2010_0804_0201));
            let [a, b, c, d] = [0, 1, 2, 3].map(|k| {
                let order = vld1q_u8(ZIGZAG.as_ptr().add(16 * k));
                vandq_u8(vqtbl4q_u8(flags, order), bit)
            });
            let sums = vpaddq_u8(vpaddq_u8(a, b), vpaddq_u8(c, d));
            out.nonzero = vgetq_lane_u64::<0>(vreinterpretq_u64_u8(vpaddq_u8(sums, sums)));
        }
    }
}

/// A quantised block, in natural order.
#[derive(Clone, Copy)]
struct Coefficients {
    magnitude: [u16; 64],
    /// What codes each value: its magnitude, inverted if it is negative, of
    /// which the magnitude's significant bits are written.
    value: [u16; 64],
    /// Bit `k` is set when the `k`-th coefficient in zigzag order is not zero.
    nonzero: u64,
}

impl Coefficients {
    const ZERO: Self = Self {
        magnitude: [0; 64],
        value: [0; 64],
        nonzero: 0,
    };

    #[inline(always)]
    fn dc(&self) -> i32 {
        let magnitude = i32::from(self.magnitude[0]);
        if self.value[0] == self.magnitude[0] {
            magnitude
        } else {
            -magnitude
        }
    }
}

/// The zigzag positions of a row's coefficients: by row, half of the row, and
/// which of the half's four columns are set.
#[cfg(any(test, not(target_arch = "aarch64")))]
static ROW_TO_ZIGZAG: [[[u64; 16]; 2]; N] = {
    let mut table = [[[0; 16]; 2]; N];
    let mut k = 0;
    while k < 64 {
        let (row, column) = (ZIGZAG[k] as usize / N, ZIGZAG[k] as usize % N);
        let mut set = 0;
        while set < 16 {
            if set >> (column % 4) & 1 == 1 {
                table[row][column / 4][set] |= 1 << k;
            }
            set += 1;
        }
        k += 1;
    }
    table
};

#[cfg(any(test, not(target_arch = "aarch64")))]
#[inline(always)]
fn nonzero_in_zigzag_order(magnitude: &[u16; 64]) -> u64 {
    let mut flags = [0u8; 64];
    for (flag, &m) in flags.iter_mut().zip(magnitude) {
        *flag = u8::from(m != 0);
    }
    let mut mask = 0;
    for (flags, [low, high]) in flags.as_chunks::<N>().0.iter().zip(&ROW_TO_ZIGZAG) {
        // The product gathers the eight flags in its top byte.
        let set = (u64::from_le_bytes(*flags).wrapping_mul(0x0102_0408_1020_4080) >> 56) as usize;
        mask |= low[set & 15] | high[set >> 4];
    }
    mask
}

/// The scan, most significant bit first, written eight bytes at a time.
struct BitWriter {
    out: Vec<u8>,
    /// The last `64 - free` bits written; the bits above them are stale.
    word: u64,
    /// 1 to 64.
    free: u32,
}

impl BitWriter {
    #[inline(always)]
    fn write(&mut self, codes: &[Bits]) {
        let (mut word, mut free) = (self.word, self.free);
        // Two codes are at most 54 bits, so a pair fills `word` at most once.
        let (pairs, last) = codes.as_chunks::<2>();
        let last = last.first().map(|&code| [Bits(0), code]);
        for &[a, b] in pairs.iter().chain(&last) {
            let ((a, a_len), (b, b_len)) = (a.parts(), b.parts());
            let (bits, len) = (a << b_len | b, a_len + b_len);
            if len < free {
                word = word << len | bits;
                free -= len;
            } else {
                let over = len - free;
                push_stuffed(&mut self.out, word << free | bits >> over);
                word = bits;
                free = 64 - over;
            }
        }
        (self.word, self.free) = (word, free);
    }

    /// Pad the last byte with ones and return everything written.
    fn finish(mut self) -> Vec<u8> {
        let used = 64 - self.free;
        let pad = used.next_multiple_of(8) - used;
        let bytes = (used + pad) as usize / 8;
        if bytes > 0 {
            let word = self.word << pad | ((1 << pad) - 1);
            push_stuffed_bytes(&mut self.out, &word.to_be_bytes()[8 - bytes..]);
        }
        self.out
    }
}

/// Append `word`, big-endian, with a zero after each 0xFF byte so that no
/// marker appears in the scan.
#[inline(always)]
fn push_stuffed(out: &mut Vec<u8>, word: u64) {
    const LOW: u64 = u64::from_ne_bytes([0x01; 8]);
    const HIGH: u64 = u64::from_ne_bytes([0x80; 8]);
    // The test for a zero byte, on the inverse.
    if (!word).wrapping_sub(LOW) & word & HIGH == 0 {
        out.extend_from_slice(&word.to_be_bytes());
    } else {
        push_stuffed_bytes(out, &word.to_be_bytes());
    }
}

#[cold]
#[inline(never)]
fn push_stuffed_bytes(out: &mut Vec<u8>, bytes: &[u8]) {
    for &byte in bytes {
        out.push(byte);
        if byte == 0xFF {
            out.push(0);
        }
    }
}

/// Fractional bits of the DCT's weights.
const WEIGHT_BITS: u32 = 13;
/// Fractional bits the first pass keeps and the second drops.
const PASS1_BITS: u32 = 2;

/// One pass of the forward DCT over eight lanes at once: `v[x][lane]` is
/// sample `x`, and output `[u][lane]` coefficient `u` times `sqrt(8)` (and,
/// between the passes, times `2^PASS1_BITS`).
///
/// The weights are those of the accurate integer DCT of Loeffler, Ligtenberg
/// and Moschytz (libjpeg's `jfdctint`, which `image` uses) with its factored
/// steps multiplied out, hence the odd one that is off by one. All sums are
/// exact until the one rounding shift, so they may be taken in any order.
#[inline(always)]
fn dct_pass<const SECOND: bool>(v: [[i16; N]; N]) -> [[i16; N]; N] {
    let shift = if SECOND {
        WEIGHT_BITS + PASS1_BITS
    } else {
        WEIGHT_BITS - PASS1_BITS
    };
    let half = 1 << (shift - 1);
    // `image` rounds the second pass's odd outputs with the first's constant.
    let odd_half = 1 << (WEIGHT_BITS - PASS1_BITS - 1);
    // Every result fits: clamping changes none, and is one instruction where
    // SSE2 needs three to truncate.
    let narrow = |v: i32| (v >> shift).clamp(i16::MIN.into(), i16::MAX.into()) as i16;

    let mut out = [[0; N]; N];
    for l in 0..N {
        let sum = |x: usize| v[x][l] + v[N - 1 - x][l];
        let difference = |x: usize| i32::from(v[x][l] - v[N - 1 - x][l]);

        let (s0, s1, s2, s3) = (sum(0), sum(1), sum(2), sum(3));
        let (e0, e1) = (s0 + s3, s1 + s2);
        let (e2, e3) = (i32::from(s0 - s3), i32::from(s1 - s2));
        [out[0][l], out[4][l]] = [e0 + e1, e0 - e1].map(|v| {
            if SECOND {
                (v + (1 << (PASS1_BITS - 1))) >> PASS1_BITS
            } else {
                v << PASS1_BITS
            }
        });
        out[2][l] = narrow(e2 * 10703 + e3 * 4433 + half);
        out[6][l] = narrow(e2 * 4433 - e3 * 10704 + half);

        let (d0, d1, d2, d3) = (difference(0), difference(1), difference(2), difference(3));
        out[1][l] = narrow(d0 * 11363 + d1 * 9633 + d2 * 6437 + d3 * 2260 + odd_half);
        out[3][l] = narrow(d0 * 9633 - d1 * 2259 - d2 * 11362 - d3 * 6436 + odd_half);
        out[5][l] = narrow(d0 * 6437 - d1 * 11362 + d2 * 2261 + d3 * 9633 + odd_half);
        out[7][l] = narrow(d0 * 2260 - d1 * 6436 + d2 * 9633 - d3 * 11363 + odd_half);
    }
    out
}

/// The forward DCT of a level-shifted block, times 8.
#[inline(always)]
fn fdct(samples: [[i16; N]; N]) -> [[i16; N]; N] {
    let rows = dct_pass::<false>(transpose_8x8(samples));
    dct_pass::<true>(transpose_8x8(rows))
}

/// Level-shifted samples of one tile, by component, row and column. Chroma
/// fills the first `N` rows, and of those the first `TILE / M` columns.
type Planes<const C: usize> = [[[i16; TILE]; 2 * N]; C];

/// The level-shifted luma of a pixel: BT.601 full range in 16-bit fixed point,
/// with `image`'s weights and rounding, as chroma is.
#[inline(always)]
fn luma([r, g, b]: [i32; 3]) -> i16 {
    const ROUND: i32 = (1 << 15) - 1;
    (((19595 * r + 38469 * g + 7471 * b + ROUND) >> 16) - 128) as i16
}

/// The level-shifted Cb and Cr of the mean of `M * M` pixels, from their sum:
/// the offset of 128 and the level shift cancel.
#[inline(always)]
fn chroma<const M: usize>([r, g, b]: [i32; 3]) -> [i16; 2] {
    let shift = 16 + 2 * M.ilog2();
    let round = (1 << (shift - 1)) - 1;
    let cb = -11059 * r - 21709 * g + (b << 15);
    let cr = (r << 15) - 27439 * g - 5329 * b;
    [cb, cr].map(|c| ((c + round) >> shift) as i16)
}

/// Rows `y` to `y + M` of a tile's luma, and the row of chroma they share, from
/// [`TILE`] pixels of `S` samples each. One or two samples are gray (and
/// alpha), three or four RGB (and alpha); alpha is dropped.
#[inline(always)]
fn convert_rows<const S: usize, const C: usize, const M: usize>(
    rows: [&[[u8; S]; TILE]; M],
    planes: &mut Planes<C>,
    y: usize,
) {
    if C == 1 {
        for (out, px) in planes[0][y].iter_mut().zip(rows[0]) {
            *out = i16::from(px[0]) - 128;
        }
        return;
    }
    let rgb = |px: &[u8; S]| [px[0], px[1], px[2]].map(i32::from);
    if M == 1 {
        // The general case, but each pixel is read once.
        for (x, px) in rows[0].iter().enumerate() {
            let rgb = rgb(px);
            planes[0][y][x] = luma(rgb);
            [planes[1][y][x], planes[2][y][x]] = chroma::<M>(rgb);
        }
        return;
    }
    for (row, pixels) in rows.iter().enumerate() {
        for (x, px) in pixels.iter().enumerate() {
            planes[0][y + row][x] = luma(rgb(px));
        }
    }
    // Rows are added before columns: in one step this loop is not vectorised.
    let mut sums = [[0; TILE]; 3];
    for x in 0..TILE {
        for (c, sums) in sums.iter_mut().enumerate() {
            sums[x] = rows.iter().map(|row| u16::from(row[x][c])).sum();
        }
    }
    for x in 0..TILE / M {
        let sum = |c: usize| (0..M).map(|i| i32::from(sums[c][M * x + i])).sum();
        [planes[1][y / M][x], planes[2][y / M][x]] = chroma::<M>([sum(0), sum(1), sum(2)]);
    }
}

/// What a scan is made from, and the header it follows.
#[derive(Clone)]
struct Image<'a> {
    rows: &'a [&'a [u8]],
    width: usize,
    quantizers: &'a [Quantizer; 2],
    header: Vec<u8>,
}

/// The scan of an image of `S` samples per pixel and `C` components, with `M`
/// rows of `M` luma blocks to each chroma block, appended to its header.
#[derive(Clone)]
struct Scan<'a, const S: usize, const C: usize, const M: usize>(Image<'a>);

impl<const S: usize, const C: usize, const M: usize> Scan<'_, S, C, M> {
    /// Blocks in an MCU: the unit the scan repeats, luma first.
    const IN_MCU: usize = M * M + C - 1;

    /// Of a block of a tile: its component, and its place in that.
    #[inline(always)]
    fn place(at: usize) -> (usize, usize, usize) {
        let (mcu, b) = (at / Self::IN_MCU, at % Self::IN_MCU);
        // Chroma has one block to an MCU, luma `M` rows of `M`.
        match (b + 1).saturating_sub(M * M) {
            0 => (0, b / M, mcu * M + b % M),
            c => (c, 0, mcu),
        }
    }

    /// Transform and quantise the block at a [`place`](Self::place) of a tile.
    /// Not a closure, which would not have AVX2 (`core::dispatch`).
    #[inline(always)]
    fn transform(
        planes: &Planes<C>,
        quantizers: &[Quantizer; 2],
        (c, row, column): (usize, usize, usize),
        out: &mut Coefficients,
    ) {
        let samples = std::array::from_fn(|y| {
            std::array::from_fn(|x| planes[c][row * N + y][column * N + x])
        });
        quantizers[usize::from(c > 0)].apply(&fdct(samples), out);
    }
}

impl<const S: usize, const C: usize, const M: usize> SimdKernel for Scan<'_, S, C, M> {
    type Output = Vec<u8>;

    #[inline(always)]
    fn run(self) -> Vec<u8> {
        let Image {
            rows,
            width,
            quantizers,
            header,
        } = self.0;
        let mut edge = [[[0; S]; TILE]; M];
        let mut planes: Planes<C> = [[[0; TILE]; 2 * N]; C];
        let mut coefficients = [Coefficients::ZERO; TileCodes::BLOCKS];
        let mut codes = TileCodes {
            codes: [Bits(0); TileCodes::MAX],
            len: 0,
        };
        let mut previous_dc = [0; C];
        let mut bits = BitWriter {
            out: header,
            word: 0,
            free: 64,
        };
        let last_row = rows.len() - 1;
        for y0 in (0..rows.len()).step_by(N * M) {
            for x0 in (0..width).step_by(TILE) {
                for y in (0..N * M).step_by(M) {
                    let mut at = y0 + y;
                    // Past an edge the nearest pixel repeats.
                    let pixels = edge.each_mut().map(|edge| {
                        let row = &rows[at.min(last_row)].as_chunks::<S>().0[x0..];
                        at += 1;
                        row.first_chunk::<TILE>().unwrap_or_else(|| {
                            edge.fill(row[row.len() - 1]);
                            edge[..row.len()].copy_from_slice(row);
                            edge
                        })
                    });
                    convert_rows(pixels, &mut planes, y);
                }
                let mcus = (width - x0).min(TILE).div_ceil(N * M);
                let blocks = &mut coefficients[..mcus * Self::IN_MCU];
                // An MCU of several luma blocks may have some past the edge. They
                // are not shown, and get the fewest bits: the DC of the block
                // before and no AC.
                let (right, below) = (width - x0, rows.len() - y0);
                let some_hidden =
                    M > 1 && (right.min(TILE).div_ceil(N) < mcus * M || below <= N * (M - 1));
                codes.len = 0;
                let mut place = Self::place(0);
                for next in 0..=blocks.len() {
                    let (c, row, column) = place;
                    if let Some(block) = blocks.get_mut(next) {
                        place = Self::place(next);
                        Self::transform(&planes, quantizers, place, block);
                    }
                    let Some(at) = next.checked_sub(1) else {
                        continue;
                    };
                    let tables = [&LUMA_CODES, &CHROMA_CODES][usize::from(c > 0)];
                    if some_hidden && c == 0 && (column * N >= right || row * N >= below) {
                        codes.push(tables.dc[0]);
                        codes.push(tables.ac[END_OF_BLOCK]);
                        continue;
                    }
                    codes.push_block(tables, &blocks[at], &mut previous_dc[c]);
                }
                bits.write(&codes.codes[..codes.len]);
            }
        }
        bits.finish()
    }
}

/// The Huffman codes of a tile, in the order the scan has them.
struct TileCodes {
    codes: [Bits; Self::MAX],
    len: usize,
}

impl TileCodes {
    /// The blocks of a tile in colour: 8 MCUs of 3, or 4 of 6.
    const BLOCKS: usize = 3 * TILE_BLOCKS;
    /// A block has at most one code per coefficient.
    const MAX: usize = 64 * Self::BLOCKS;

    #[inline(always)]
    fn push(&mut self, code: Bits) {
        self.codes[self.len] = code;
        self.len += 1;
    }

    /// Code one block: its DC as the difference from the component's previous
    /// one, then each non-zero AC coefficient with the zeros before it.
    #[inline(always)]
    fn push_block(&mut self, tables: &HuffmanCodes, block: &Coefficients, previous_dc: &mut i32) {
        let dc = block.dc();
        let diff = dc - std::mem::replace(previous_dc, dc);
        let size = 32 - diff.unsigned_abs().leading_zeros();
        // A negative value is written as its magnitude inverted.
        let value = (diff + (diff >> 31)) as u32 & ((1 << size) - 1);
        self.push(tables.dc[size as usize].with_value(value));

        let mut left = block.nonzero & !1;
        let mut previous = 0;
        while left != 0 {
            let k = left.trailing_zeros() as usize;
            left &= left - 1;
            let mut zeros = k - previous - 1;
            previous = k;
            while zeros > 15 {
                self.push(tables.ac[ZERO_RUN_16]);
                zeros -= 16;
            }
            let i = usize::from(ZIGZAG[k]);
            let size = 16 - block.magnitude[i].leading_zeros();
            debug_assert!(
                size <= 10,
                "an AC coefficient of 8-bit samples is under 1024"
            );
            let value = u32::from(block.value[i]) & ((1 << size) - 1);
            self.push(tables.ac[zeros << 4 | size as usize].with_value(value));
        }
        if previous != 63 {
            self.push(tables.ac[END_OF_BLOCK]);
        }
    }
}

/// Everything before the scan: `sampling` is the luma blocks to a chroma block,
/// across and down, and `tables` are the luma and chroma quantisation tables in
/// natural order.
fn write_header(
    out: &mut Vec<u8>,
    (width, height): (u16, u16),
    components: u8,
    sampling: u8,
    tables: &[[u8; 64]; 2],
) {
    out.extend_from_slice(&[0xFF, 0xD8]); // start of image
    let mut segment = |marker: u8, parts: &[&[u8]]| {
        let body = parts.concat();
        out.extend_from_slice(&[0xFF, marker]);
        out.extend_from_slice(&(2 + body.len() as u16).to_be_bytes());
        out.extend_from_slice(&body);
    };
    let count = usize::from(components);
    // One of each table for gray, two for colour.
    let ids = count.min(2);
    // JFIF 1.2, a pixel aspect ratio of 1:1, no thumbnail.
    segment(0xE0, &[b"JFIF\0", &[1, 2, 0, 0, 1, 0, 1, 0, 0]]);
    let (h, w) = (height.to_be_bytes(), width.to_be_bytes());
    // Per component: its id, its sampling and its quantisation table.
    let frame = [1, sampling * 0x11, 0, 2, 0x11, 1, 3, 0x11, 1];
    segment(0xC0, &[&[8], &h, &w, &[components], &frame[..3 * count]]);
    for (id, table) in tables.iter().enumerate().take(ids) {
        segment(0xDB, &[&[id as u8], &ZIGZAG.map(|i| table[usize::from(i)])]);
    }
    for (id, (dc, ac)) in [(&LUMA_DC, &LUMA_AC), (&CHROMA_DC, &CHROMA_AC)]
        .iter()
        .enumerate()
        .take(ids)
    {
        segment(0xC4, &[&[id as u8], &dc.lengths, dc.symbols]);
        segment(0xC4, &[&[0x10 | id as u8], &ac.lengths, ac.symbols]);
    }
    // Per component: its id and its DC and AC Huffman tables. Then the
    // spectral range, the whole block, and no successive approximation.
    let scan = [1, 0x00, 2, 0x11, 3, 0x11];
    segment(0xDA, &[&[components], &scan[..2 * count], &[0, 63, 0]]);
}

/// Encode the image of `rows`, whose `size` is `(width, height)`, at `quality`
/// (clamped to 1..=100). Its pixels have `channels` samples: gray, gray and
/// alpha, RGB or RGBA. Alpha is dropped.
///
/// # Panics
/// Panics when the image is empty or `channels` is not 1 to 4.
pub(crate) fn encode(
    rows: &[&[u8]],
    size: (u16, u16),
    channels: usize,
    quality: u8,
    chroma: ChromaResolution,
) -> Vec<u8> {
    let tables = [&LUMA_QUANT, &CHROMA_QUANT].map(|table| scaled_table(table, quality));
    let quantizers = &tables.each_ref().map(Quantizer::new);
    let width = usize::from(size.0);
    let components = if channels < 3 { 1 } else { 3 };
    // Photographs take less than an eighth of their samples at quality 85.
    let mut header = Vec::with_capacity(1024 + rows.len() * width * usize::from(components) / 8);
    // A gray image has no chroma for which there could be more luma.
    let sampling = match chroma {
        ChromaResolution::Half if components > 1 => 2,
        ChromaResolution::Half | ChromaResolution::Full => 1,
    };
    write_header(&mut header, size, components, sampling, &tables);
    let image = Image {
        rows,
        width,
        quantizers,
        header,
    };
    let mut out = match (channels, chroma) {
        (1, _) => dispatch(Scan::<1, 1, 1>(image)),
        (2, _) => dispatch(Scan::<2, 1, 1>(image)),
        (3, ChromaResolution::Full) => dispatch(Scan::<3, 3, 1>(image)),
        (3, ChromaResolution::Half) => dispatch(Scan::<3, 3, 2>(image)),
        (4, ChromaResolution::Full) => dispatch(Scan::<4, 3, 1>(image)),
        (4, ChromaResolution::Half) => dispatch(Scan::<4, 3, 2>(image)),
        (0 | 5.., _) => {
            unreachable!("an image to encode has 1 to 4 channels, not {channels}")
        }
    };
    out.extend_from_slice(&[0xFF, 0xD9]); // end of image
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::codecs::jpeg::JpegEncoder;
    use image::ExtendedColorType;

    /// The file `image`'s own encoder writes for packed `pixels`, less the
    /// alpha it does not take.
    fn oracle(pixels: &[u8], (w, h): (u16, u16), channels: usize, quality: u8) -> Vec<u8> {
        let kept = if channels < 3 { 1 } else { 3 };
        let color = [ExtendedColorType::L8, ExtendedColorType::Rgb8][kept / 3];
        let pixels: Vec<u8> = pixels
            .chunks_exact(channels)
            .flat_map(|px| &px[..kept])
            .copied()
            .collect();
        let mut out = Vec::new();
        JpegEncoder::new_with_quality(&mut out, quality)
            .encode(&pixels, w.into(), h.into(), color)
            .unwrap();
        out
    }

    fn encode_full(rows: &[&[u8]], size: (u16, u16), channels: usize, quality: u8) -> Vec<u8> {
        encode(rows, size, channels, quality, ChromaResolution::Full)
    }

    fn assert_same_file(pixels: &[u8], size: (u16, u16), channels: usize, quality: u8, what: &str) {
        let rows: Vec<&[u8]> = pixels
            .chunks_exact(usize::from(size.0) * channels)
            .collect();
        assert!(
            encode_full(&rows, size, channels, quality) == oracle(pixels, size, channels, quality),
            "{what}, {size:?} x{channels} at quality {quality}"
        );
    }

    /// Sample `c` of pixel `(x, y)`, from `(x, y, c)`.
    type Sample = fn(usize, usize, usize) -> u8;

    /// The contents the sweeps draw.
    const CONTENT: [(&str, Sample); 7] = [
        ("noise", |x, y, c| noise(x, y, c)),
        ("flat", |_, _, c| [200, 30, 90, 7][c]),
        ("gradient", |x, y, c| (x * (c + 2) + y * 3) as u8),
        // Black and white pixels at random: the largest coefficients.
        ("saturated", |x, y, c| (noise(x, y, c) >> 7) * 255),
        // Black and white 8x8 blocks: the largest DC differences.
        ("blocks", |x, y, c| (noise(x / 8, y / 8, c) >> 7) * 255),
        // Smooth shading and an edge under a little noise, as in a photograph.
        ("photograph", |x, y, c| {
            let (fx, fy) = (x as f32, y as f32);
            let shade = 120.0 + 70.0 * (fx / 23.0 + c as f32).sin() * (fy / 17.0).cos();
            let edge = if x > y + 9 { 45.0 } else { 0.0 };
            (shade + edge + f32::from(noise(x, y, c) >> 5)) as u8
        }),
        // Thin lines on flat ground: long runs of zeros in a block.
        (
            "lines",
            |x, y, _| if x % 11 == 0 || y % 13 == 0 { 20 } else { 235 },
        ),
    ];

    fn noise(x: usize, y: usize, c: usize) -> u8 {
        let mut z = ((x << 40) ^ (y << 20) ^ c) as u64;
        z = (z ^ (z >> 30)).wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = z.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        (z >> 56) as u8
    }

    fn draw(at: Sample, (w, h): (u16, u16), channels: usize) -> Vec<u8> {
        let mut pixels = Vec::new();
        for y in 0..usize::from(h) {
            for x in 0..usize::from(w) {
                pixels.extend((0..channels).map(|c| at(x, y, c)));
            }
        }
        pixels
    }

    #[test]
    fn every_small_size_encodes_to_the_same_file() {
        for w in 1..=40u16 {
            for h in 1..=40u16 {
                for channels in 1..=4 {
                    // Every size meets a content and a quality; together the
                    // sizes meet all of them.
                    let i = usize::from(w) * 41 + usize::from(h) * 7 + channels;
                    let (what, at) = CONTENT[i % CONTENT.len()];
                    let quality = (i % 100 + 1) as u8;
                    let pixels = draw(at, (w, h), channels);
                    assert_same_file(&pixels, (w, h), channels, quality, what);
                }
            }
        }
    }

    #[test]
    fn every_quality_encodes_to_the_same_file() {
        for (what, at) in CONTENT {
            for channels in [1, 3] {
                let pixels = draw(at, (43, 29), channels);
                // 0 and over 100 are clamped, as `image` does.
                for quality in 0..=101 {
                    assert_same_file(&pixels, (43, 29), channels, quality, what);
                }
            }
        }
    }

    #[test]
    fn widths_around_a_tile_and_a_real_size_encode_to_the_same_file() {
        let around = [1, 2].map(|tiles| tiles * TILE as u16);
        let sizes = around
            .into_iter()
            .flat_map(|w| [w - 8, w - 1, w, w + 1, w + 8].map(|w| (w, 17)))
            .chain([(500, 375)]);
        for size in sizes {
            for (what, at) in CONTENT {
                for channels in 1..=4 {
                    let pixels = draw(at, size, channels);
                    assert_same_file(&pixels, size, channels, 85, what);
                }
            }
        }
    }

    /// Each block is white where one DCT basis function is positive and black
    /// elsewhere, or the reverse, which makes that coefficient as large as it
    /// gets. In a debug build this also shows that no 16-bit sum overflows.
    #[test]
    fn the_largest_coefficients_encode_to_the_same_file() {
        let at = |x: usize, y: usize, _: usize| {
            let (u, v, negated) = (x / 8 % 8, y / 8, x / 64 == 1);
            let wave = |i: usize, f: usize| {
                ((2 * (i % 8) + 1) as f64 * f as f64 * std::f64::consts::PI / 16.0).cos()
            };
            u8::from((wave(x, u) * wave(y, v) > 0.0) != negated) * 255
        };
        for channels in [1, 3] {
            let pixels = draw(at, (128, 64), channels);
            for quality in [1, 50, 85, 100] {
                assert_same_file(&pixels, (128, 64), channels, quality, "basis functions");
            }
        }
    }

    /// Flat blocks at quality 100, where a DC coefficient is the block's Y, Cb
    /// or Cr exactly: 16 levels of each of red, green and blue.
    #[test]
    fn every_colour_converts_as_image_does() {
        let at = |x: usize, y: usize, c: usize| {
            let index = y / 8 * 64 + x / 8;
            (index >> (4 * c) & 15) as u8 * 17
        };
        assert_same_file(&draw(at, (512, 512), 3), (512, 512), 3, 100, "colours");
    }

    /// A plain encoder of 4:2:0 files, one block, coefficient and bit at a time.
    fn plain_half(pixels: &[u8], size: (u16, u16), channels: usize, quality: u8) -> Vec<u8> {
        let tables = [&LUMA_QUANT, &CHROMA_QUANT].map(|table| scaled_table(table, quality));
        let mut out = Vec::new();
        write_header(&mut out, size, 3, 2, &tables);
        let (w, h) = (usize::from(size.0), usize::from(size.1));
        let pixel = |x: usize, y: usize| {
            let at = (y.min(h - 1) * w + x.min(w - 1)) * channels;
            [0, 1, 2].map(|c| i32::from(pixels[at + c]))
        };
        let weigh = |rgb: [i32; 3], by: [i32; 3]| (0..3).map(|c| rgb[c] * by[c]).sum::<i32>();
        // Sample `(x, y)` of a component, less 128.
        let sample = |c: usize, x: usize, y: usize| match c {
            0 => {
                (weigh(pixel(x, y), [19595, 38469, 7471]) + (1 << 15) - 1).div_euclid(1 << 16) - 128
            }
            _ => {
                let by = [[-11059, -21709, 32768], [32768, -27439, -5329]][c - 1];
                let square = [(0, 0), (1, 0), (0, 1), (1, 1)];
                let sum: i32 = square
                    .map(|(i, j)| weigh(pixel(2 * x + i, 2 * y + j), by))
                    .iter()
                    .sum();
                (sum + (1 << 17) - 1).div_euclid(1 << 18)
            }
        };
        let mut bits: Vec<bool> = Vec::new();
        let mut put = |code: Bits, value: i32| {
            // A negative value is written as its magnitude inverted.
            let size = 32 - value.unsigned_abs().leading_zeros();
            let value = (value - i32::from(value < 0)) as u32 & ((1 << size) - 1);
            let (code, len) = code.with_value(value).parts();
            bits.extend((0..len).rev().map(|at| code >> at & 1 == 1));
        };
        let mut previous = [0; 3];
        for y0 in (0..h).step_by(16) {
            for x0 in (0..w).step_by(16) {
                for (c, x0, y0) in [
                    (0, x0, y0),
                    (0, x0 + 8, y0),
                    (0, x0, y0 + 8),
                    (0, x0 + 8, y0 + 8),
                    (1, x0 / 2, y0 / 2),
                    (2, x0 / 2, y0 / 2),
                ] {
                    let samples = std::array::from_fn(|y| {
                        std::array::from_fn(|x| sample(c, x0 + x, y0 + y) as i16)
                    });
                    let dct = fdct(samples);
                    let zigzag = ZIGZAG.map(|i| {
                        let i = usize::from(i);
                        let q = f32::from(tables[c.min(1)][i]);
                        ((i32::from(dct[i / 8][i % 8]) / 8) as f32 / q).round() as i32
                    });
                    let codes = [&LUMA_CODES, &CHROMA_CODES][c.min(1)];
                    // A block past the edge is not shown: no difference, no AC.
                    if c == 0 && (x0 >= w || y0 >= h) {
                        put(codes.dc[0], 0);
                        put(codes.ac[END_OF_BLOCK], 0);
                        continue;
                    }
                    let size = |v: i32| (32 - v.unsigned_abs().leading_zeros()) as usize;
                    let difference = zigzag[0] - previous[c];
                    previous[c] = zigzag[0];
                    put(codes.dc[size(difference)], difference);
                    let mut zeros = 0;
                    for k in 1..64 {
                        if zigzag[k..].iter().all(|&v| v == 0) {
                            put(codes.ac[END_OF_BLOCK], 0);
                            break;
                        }
                        if zigzag[k] == 0 {
                            zeros += 1;
                            continue;
                        }
                        for _ in 0..zeros / 16 {
                            put(codes.ac[ZERO_RUN_16], 0);
                        }
                        put(codes.ac[(zeros % 16) << 4 | size(zigzag[k])], zigzag[k]);
                        zeros = 0;
                    }
                }
            }
        }
        while !bits.len().is_multiple_of(8) {
            bits.push(true);
        }
        for byte in bits.as_chunks::<8>().0 {
            let byte = byte.iter().fold(0, |byte, &bit| byte << 1 | u8::from(bit));
            out.push(byte);
            if byte == 0xFF {
                out.push(0);
            }
        }
        out.extend([0xFF, 0xD9]);
        out
    }

    fn assert_half(at: Sample, size: (u16, u16), channels: usize, quality: u8, what: &str) {
        let pixels = draw(at, size, channels);
        let rows: Vec<&[u8]> = pixels
            .chunks_exact(usize::from(size.0) * channels)
            .collect();
        assert!(
            encode(&rows, size, channels, quality, ChromaResolution::Half)
                == plain_half(&pixels, size, channels, quality),
            "{what}, {size:?} x{channels} at quality {quality}"
        );
    }

    #[test]
    fn half_chroma_is_the_plain_encoders_file_at_every_small_size() {
        for w in 1..=40u16 {
            for h in 1..=40u16 {
                let i = usize::from(w) * 41 + usize::from(h) * 7;
                let (what, at) = CONTENT[i % CONTENT.len()];
                assert_half(at, (w, h), 3 + i % 2, (i % 100 + 1) as u8, what);
            }
        }
    }

    #[test]
    fn half_chroma_is_the_plain_encoders_file_around_a_tile_and_at_a_real_size() {
        let around = [1, 2].map(|tiles| tiles * TILE as u16);
        let sizes = around
            .into_iter()
            .flat_map(|w| [w - 16, w - 1, w, w + 1, w + 16].map(|w| (w, 33)))
            .chain([(500, 375)]);
        for size in sizes {
            for (what, at) in CONTENT {
                for (channels, quality) in [(3, 85), (4, 100)] {
                    assert_half(at, size, channels, quality, what);
                }
            }
        }
    }

    #[test]
    fn a_gray_image_has_no_chroma_to_halve() {
        for channels in [1, 2] {
            let pixels = draw(CONTENT[0].1, (43, 29), channels);
            let rows: Vec<&[u8]> = pixels.chunks_exact(43 * channels).collect();
            assert_eq!(
                encode(&rows, (43, 29), channels, 85, ChromaResolution::Half),
                encode_full(&rows, (43, 29), channels, 85),
            );
        }
    }

    /// The quantiser against `image`'s expression, for every table entry and
    /// every DCT output (at most 8 * 1024 in magnitude) and well past it.
    #[test]
    fn the_quantiser_rounds_as_image_does() {
        for q in 1..=255u8 {
            let quantizer = Quantizer::new(&[q; 64]);
            let dcts: Vec<i16> = (-15_360..15_360).collect();
            for dct in dcts.as_chunks::<64>().0 {
                let block = std::array::from_fn(|r| std::array::from_fn(|c| dct[r * N + c]));
                let mut out = Coefficients::ZERO;
                quantizer.apply(&block, &mut out);
                assert_eq!(out.nonzero, nonzero_in_zigzag_order(&out.magnitude));
                for (i, &d) in dct.iter().enumerate() {
                    let expected = ((i32::from(d) / 8) as f32 / f32::from(q)).round() as i32;
                    let magnitude = i32::from(out.magnitude[i]);
                    let value = out.value[i] as i16;
                    // `value` is the magnitude, or its inverse.
                    let got = if value < 0 { -magnitude } else { magnitude };
                    assert_eq!(got, expected, "{d} / (8 * {q})");
                    assert_eq!(value ^ (value >> 15), magnitude as i16);
                }
            }
        }
    }

    #[test]
    fn a_nonzero_mask_is_in_zigzag_order() {
        for (k, &i) in ZIGZAG.iter().enumerate() {
            let mut magnitude = [0; 64];
            magnitude[usize::from(i)] = 256;
            assert_eq!(nonzero_in_zigzag_order(&magnitude), 1 << k);
        }
        assert_eq!(nonzero_in_zigzag_order(&[1; 64]), u64::MAX);
    }
}
