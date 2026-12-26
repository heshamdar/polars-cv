//! The inverse DCT of a macroblock, and its prediction, to which that is added.
//!
//! Blocks of 4x4 pixels stay in a register each, rows one after another, until four of them beside each
//! other are written to the image.
use core::arch::x86_64::*;
use std::io::Read;

use super::super::common::*;
use super::super::{MacroBlock, Vp8Decoder};
use super::tokens::Levels;
use super::{load, load4, load8, store, store8, Z};

/// What the coefficients of a macroblock change its pixels by, for each of its 24 blocks: what to add
/// and what to subtract, both limited to 255. One of the two is 0 for every pixel, so that bytes will
/// do for adding them to a prediction.
pub(super) struct Residue {
    add: [[u8; 16]; 24],
    subtract: [[u8; 16]; 24],
}

impl Residue {
    pub(super) const NONE: Self = Self {
        add: [[0; 16]; 24],
        subtract: [[0; 16]; 24],
    };

    /// The inverse DCT of `transform::idct4x4`, in 16 bits and four blocks at a time, of `levels` times
    /// the quantizers of luma and of chroma: that of a block's first coefficient and that of the
    /// others. These products must lie in -2048..2048. The first pass sums at most 3.85 of them, and
    /// the second one as much of its results, which stays below 2^15.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub(super) fn set(&mut self, levels: &Levels, quantizers: [[i16; 2]; 2]) {
        for four in 0..6 {
            let [dc, ac] = quantizers[usize::from(four >= 4)];
            let first_rows = _mm_setr_epi16(dc, ac, ac, ac, ac, ac, ac, ac);
            let quantizers = [
                _mm256_broadcastsi128_si256(first_rows),
                _mm256_set1_epi16(ac),
            ];
            // A register has the same row of all four, of the first two in its lower lane.
            let two_rows = |half: usize| {
                let of_block = |i: usize| {
                    let rows: &[[i16; 8]; 2] =
                        levels[4 * four + i].as_chunks().0.try_into().unwrap();
                    load(&rows[half])
                };
                let product = |lower, upper| {
                    let levels = _mm256_set_m128i(of_block(upper), of_block(lower));
                    _mm256_mullo_epi16(levels, quantizers[half])
                };
                let (a, b) = (product(0, 2), product(1, 3));
                [_mm256_unpacklo_epi64(a, b), _mm256_unpackhi_epi64(a, b)]
            };
            let ([r0, r1], [r2, r3]) = (two_rows(0), two_rows(1));

            let [a, b, c, d] = transpose(idct_pass([r0, r1, r2, r3]));
            let bias = _mm256_set1_epi16(4);
            let rows = transpose(idct_pass([
                _mm256_add_epi16(_mm256_unpacklo_epi64(a, c), bias),
                _mm256_unpackhi_epi64(a, c),
                _mm256_unpacklo_epi64(b, d),
                _mm256_unpackhi_epi64(b, d),
            ]))
            .map(|v| _mm256_srai_epi16::<3>(v));

            for (i, [upper, lower]) in [[rows[0], rows[1]], [rows[2], rows[3]]]
                .into_iter()
                .enumerate()
            {
                let minus = |v| _mm256_sub_epi16(_mm256_setzero_si256(), v);
                let add = _mm256_packus_epi16(upper, lower);
                let subtract = _mm256_packus_epi16(minus(upper), minus(lower));
                let at = 4 * four + i;
                store(&mut self.add[at], _mm256_castsi256_si128(add));
                store(&mut self.add[at + 2], _mm256_extracti128_si256::<1>(add));
                store(&mut self.subtract[at], _mm256_castsi256_si128(subtract));
                store(
                    &mut self.subtract[at + 2],
                    _mm256_extracti128_si256::<1>(subtract),
                );
            }
        }
    }

    /// The same of coefficients, or false if one of them does not lie in that range.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub(super) fn set_from(&mut self, coefficients: &[i32; 384]) -> bool {
        let (mut levels, mut fit) = ([[0; 16]; 25], true);
        for (level, coefficient) in levels.as_flattened_mut().iter_mut().zip(coefficients) {
            *level = *coefficient as i16;
            fit &= (-2048..2048).contains(coefficient);
        }
        if fit {
            self.set(&levels, [[1; 2]; 2]);
        }
        fit
    }

    /// Changes the prediction of a block.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn apply(&self, block: usize, prediction: __m128i) -> __m128i {
        let sum = _mm_adds_epu8(prediction, load(&self.add[block]));
        _mm_subs_epu8(sum, load(&self.subtract[block]))
    }
}

/// One pass over columns, given and returned as the rows of the blocks.
#[inline]
#[target_feature(enable = "avx2")]
fn idct_pass([v0, v1, v2, v3]: [__m256i; 4]) -> [__m256i; 4] {
    // The upper halves of the products with 2^16 times 1.31 and 0.54, as in the portable module. As an
    // i16 the one constant lacks its whole part and the other one is negative: both by 2^16, so that
    // the value has to be added once.
    let scaled = |v, by| _mm256_add_epi16(v, _mm256_mulhi_epi16(v, _mm256_set1_epi16(by)));
    let scaled1 = |v| scaled(v, 20091);
    let scaled2 = |v| scaled(v, 35468_u16 as i16);
    let a = _mm256_add_epi16(v0, v2);
    let b = _mm256_sub_epi16(v0, v2);
    let c = _mm256_sub_epi16(scaled2(v1), scaled1(v3));
    let d = _mm256_add_epi16(scaled1(v1), scaled2(v3));
    [
        _mm256_add_epi16(a, d),
        _mm256_add_epi16(b, c),
        _mm256_sub_epi16(b, c),
        _mm256_sub_epi16(a, d),
    ]
}

/// Transposes the two blocks in each lane: gives rows 0 and 1, and then 2 and 3, of the first, and the
/// same of the second.
#[inline]
#[target_feature(enable = "avx2")]
fn transpose([v0, v1, v2, v3]: [__m256i; 4]) -> [__m256i; 4] {
    let (a, b) = (_mm256_unpacklo_epi16(v0, v1), _mm256_unpacklo_epi16(v2, v3));
    let (c, d) = (_mm256_unpackhi_epi16(v0, v1), _mm256_unpackhi_epi16(v2, v3));
    [
        _mm256_unpacklo_epi32(a, b),
        _mm256_unpackhi_epi32(a, b),
        _mm256_unpacklo_epi32(c, d),
        _mm256_unpackhi_epi32(c, d),
    ]
}

/// Predicts a block in any mode by the same instructions, as the mode can hardly be guessed. `edge` has
/// the pixels around it: from byte 1 on the four on the left upwards, the corner and the eight above.
/// Bytes 0 and 14 repeat the ones beside them.
#[inline]
#[target_feature(enable = "avx2")]
fn predict_subblock(edge: __m128i, mode: IntraMode) -> __m128i {
    let from = &MODES[mode as usize];
    let pick = |v, by: &[i8; 16]| _mm_shuffle_epi8(v, load(by));

    // The means of two neighbours and of three, (a + 2 * b + c + 2) / 4. For the latter the mean of `a`
    // and `c` has to be rounded down.
    let (b, c) = (_mm_srli_si128::<1>(edge), _mm_srli_si128::<2>(edge));
    let two = _mm_avg_epu8(edge, b);
    let odd = _mm_and_si128(_mm_xor_si128(edge, c), _mm_set1_epi8(1));
    let three = _mm_avg_epu8(_mm_sub_epi8(_mm_avg_epu8(edge, c), odd), b);

    let sum = _mm_sad_epu8(pick(edge, &from.averaged), _mm_setzero_si128());
    let mean = _mm_srli_epi16::<3>(_mm_add_epi16(sum, _mm_set1_epi16(4)));

    let gradient = gradient(
        pick(edge, &from.above),
        pick(edge, &from.left),
        pick(edge, &from.corner),
    );
    // Of these, all but the one of the mode are zero.
    let directional = _mm_or_si128(pick(three, &from.three), pick(two, &from.two));
    _mm_or_si128(
        directional,
        _mm_or_si128(_mm_broadcastb_epi8(mean), gradient),
    )
}

/// `above + left - corner`, limited to a byte.
#[inline]
#[target_feature(enable = "avx2")]
fn gradient(above: __m128i, left: __m128i, corner: __m128i) -> __m128i {
    let up = _mm_adds_epu8(above, _mm_subs_epu8(left, corner));
    _mm_subs_epu8(up, _mm_subs_epu8(corner, left))
}

/// What each pixel of a block is made of in a mode, as numbers of bytes in the edge or [`Z`] for nothing.
struct Mode {
    /// The mean of the three from this one on.
    three: [i8; 16],
    /// The mean of the two from this one on.
    two: [i8; 16],
    /// The pixels that the whole block is the mean of.
    averaged: [i8; 16],
    /// The terms of [`gradient`].
    above: [i8; 16],
    left: [i8; 16],
    corner: [i8; 16],
}

/// The formulas of section 12.3, in the order of [`IntraMode`].
#[rustfmt::skip]
static MODES: [Mode; 10] = {
    const NONE: Mode = Mode {
        three: [Z; 16], two: [Z; 16], averaged: [Z; 16], above: [Z; 16], left: [Z; 16], corner: [Z; 16],
    };
    /// Below this, a mean of three; from it on, of two.
    const M: i8 = 16;
    const fn directional(means: [i8; 16]) -> Mode {
        let mut block = NONE;
        let mut i = 0;
        while i < 16 {
            if means[i] < M {
                block.three[i] = means[i];
            } else {
                block.two[i] = means[i] - M;
            }
            i += 1;
        }
        block
    }
    [
        // DC
        Mode { averaged: [1, 2, 3, 4, 6, 7, 8, 9, Z, Z, Z, Z, Z, Z, Z, Z], ..NONE },
        // TM
        Mode {
            above: [6, 7, 8, 9, 6, 7, 8, 9, 6, 7, 8, 9, 6, 7, 8, 9],
            left: [4, 4, 4, 4, 3, 3, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1],
            corner: [5; 16],
            ..NONE
        },
        // VE, HE
        directional([5, 6, 7, 8,  5, 6, 7, 8,  5, 6, 7, 8,  5, 6, 7, 8]),
        directional([3, 3, 3, 3,  2, 2, 2, 2,  1, 1, 1, 1,  0, 0, 0, 0]),
        // LD, RD
        directional([6, 7, 8, 9,  7, 8, 9, 10,  8, 9, 10, 11,  9, 10, 11, 12]),
        directional([4, 5, 6, 7,  3, 4, 5, 6,  2, 3, 4, 5,  1, 2, 3, 4]),
        // VR, VL
        directional([M + 5, M + 6, M + 7, M + 8,  4, 5, 6, 7,  3, M + 5, M + 6, M + 7,  2, 4, 5, 6]),
        directional([M + 6, M + 7, M + 8, M + 9,  6, 7, 8, 9,  M + 7, M + 8, M + 9, 10,  7, 8, 9, 11]),
        // HD, HU
        directional([M + 4, 4, 5, 6,  M + 3, 3, M + 4, 4,  M + 2, 2, M + 3, 3,  M + 1, 1, M + 2, 2]),
        directional([M + 3, 2, M + 2, 1,  M + 2, 1, M + 1, 0,  M + 1, 0, M, M,  M, M, M, M]),
    ]
};

/// A block of a macroblock that is predicted as a whole, from the pixels of its edge that lie above
/// and left of this block. Chroma has the first four of these modes.
#[inline]
#[target_feature(enable = "avx2")]
fn predict_part(
    mode: LumaMode,
    above: __m128i,
    left: __m128i,
    corner: __m128i,
    mean: __m128i,
) -> __m128i {
    match mode {
        LumaMode::V => above,
        LumaMode::H => left,
        LumaMode::TM => gradient(above, left, corner),
        LumaMode::DC | LumaMode::B => mean,
    }
}

/// The mean of the sides that lie inside the image, of 1 << `log2` pixels each.
#[inline]
#[target_feature(enable = "avx2")]
fn mean(sides: [Option<__m128i>; 2], log2: i32) -> __m128i {
    let (mut sum, mut count) = (_mm_setzero_si128(), 0);
    for side in sides.into_iter().flatten() {
        let halves = _mm_sad_epu8(side, _mm_setzero_si128());
        sum = _mm_add_epi32(
            sum,
            _mm_add_epi32(halves, _mm_unpackhi_epi64(halves, halves)),
        );
        count += 1;
    }
    let sum = _mm_cvtsi128_si32(sum);
    _mm_set1_epi8(match count {
        0 => 128_u8 as i8,
        _ => {
            let shift = log2 + count - 1;
            ((sum + (1 << shift >> 1)) >> shift) as i8
        }
    })
}

/// Four blocks beside each other as four rows of pixels.
#[inline]
#[target_feature(enable = "avx2")]
fn rows_of([a, b, c, d]: [__m128i; 4]) -> [__m128i; 4] {
    let (ab, cd) = (_mm_unpacklo_epi32(a, b), _mm_unpacklo_epi32(c, d));
    let (ab_below, cd_below) = (_mm_unpackhi_epi32(a, b), _mm_unpackhi_epi32(c, d));
    [
        _mm_unpacklo_epi64(ab, cd),
        _mm_unpackhi_epi64(ab, cd),
        _mm_unpacklo_epi64(ab_below, cd_below),
        _mm_unpackhi_epi64(ab_below, cd_below),
    ]
}

/// The last column of a block.
#[inline]
#[target_feature(enable = "avx2")]
fn last_column(block: __m128i) -> [u8; 4] {
    let last = _mm_setr_epi8(3, 7, 11, 15, Z, Z, Z, Z, Z, Z, Z, Z, Z, Z, Z, Z);
    _mm_cvtsi128_si32(_mm_shuffle_epi8(block, last)).to_le_bytes()
}

impl<R: Read> Vp8Decoder<R> {
    /// `intra_predict_luma` and `intra_predict_chroma`, with the residue of a macroblock.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub(super) fn reconstruct(
        &mut self,
        mbx: usize,
        mby: usize,
        mb: &MacroBlock,
        residue: &Residue,
    ) {
        self.reconstruct_luma(mbx, mby, mb, residue);
        self.reconstruct_chroma(mbx, mby, mb, residue);
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn reconstruct_luma(&mut self, mbx: usize, mby: usize, mb: &MacroBlock, residue: &Residue) {
        let (x, stride) = (16 * mbx, 16 * usize::from(self.mbwidth));
        let (top, after) = self.top_border_y[x..].split_at_mut(16);
        let top: &mut [u8; 16] = top.try_into().unwrap();
        let right = if x + 16 == stride {
            [top[15]; 4]
        } else {
            after[..4].try_into().unwrap()
        };

        // The corner and the pixels below it, and what is loaded with the last of them.
        let mut left = [0; 24];
        left[..17].copy_from_slice(&self.left_border_y);
        left[0] = corner(mbx, mby, left[0]);
        self.left_border_y[0] = top[15];

        let whole = load(top);
        let corner = _mm_set1_epi8(left[0] as i8);
        let mean = if mb.luma_mode == LumaMode::DC {
            let beside = load::<u8, 16>(left[1..17].try_into().unwrap());
            mean([(mby > 0).then_some(whole), (mbx > 0).then_some(beside)], 4)
        } else {
            _mm_setzero_si128()
        };
        let parts = [
            _mm_shuffle_epi32::<0x00>(whole),
            _mm_shuffle_epi32::<0x55>(whole),
            _mm_shuffle_epi32::<0xaa>(whole),
            _mm_shuffle_epi32::<0xff>(whole),
        ];
        // The last of the pixels above and to the right end the edge of the last subblock of each row.
        let right = _mm_shuffle_epi8(
            _mm_cvtsi32_si128(i32::from_le_bytes(right)),
            _mm_setr_epi8(Z, Z, Z, Z, Z, Z, Z, Z, Z, Z, 0, 1, 2, 3, 3, Z),
        );

        let mut above = whole;
        let mut out = self.frame.ybuf[16 * mby * stride..][..16 * stride].chunks_exact_mut(stride);
        assert!(x + 16 <= stride);
        for y in 0..4 {
            let k = 4 * y;
            let beside = load8(&left[k..]);
            let blocks = if mb.luma_mode == LumaMode::B {
                // The edges, from the subblock before and from the row above.
                let first = _mm_setr_epi8(4, 4, 3, 2, 1, 0, Z, Z, Z, Z, Z, Z, Z, Z, Z, Z);
                let next = _mm_setr_epi8(15, 15, 11, 7, 3, Z, Z, Z, Z, Z, Z, Z, Z, Z, Z, Z);
                let from_above = [
                    _mm_setr_epi8(Z, Z, Z, Z, Z, Z, 0, 1, 2, 3, 4, 5, 6, 7, 7, Z),
                    _mm_setr_epi8(Z, Z, Z, Z, Z, 3, 4, 5, 6, 7, 8, 9, 10, 11, 11, Z),
                    _mm_setr_epi8(Z, Z, Z, Z, Z, 7, 8, 9, 10, 11, 12, 13, 14, 15, 15, Z),
                    _mm_setr_epi8(Z, Z, Z, Z, Z, 11, 12, 13, 14, 15, Z, Z, Z, Z, Z, Z),
                ];
                let mut before = _mm_shuffle_epi8(beside, first);
                [0, 1, 2, 3].map(|x| {
                    let mut edge = _mm_or_si128(before, _mm_shuffle_epi8(above, from_above[x]));
                    if x == 3 {
                        edge = _mm_or_si128(edge, right);
                    }
                    let block = residue.apply(k + x, predict_subblock(edge, mb.bpred[k + x]));
                    before = _mm_shuffle_epi8(block, next);
                    block
                })
            } else {
                let rows = _mm_setr_epi8(1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4);
                let beside = _mm_shuffle_epi8(beside, rows);
                [0, 1, 2, 3].map(|x| {
                    let part = predict_part(mb.luma_mode, parts[x], beside, corner, mean);
                    residue.apply(k + x, part)
                })
            };
            let rows = rows_of(blocks);
            for (row, out) in rows.into_iter().zip(&mut out) {
                store((&mut out[x..x + 16]).try_into().unwrap(), row);
            }
            above = rows[3];
            self.left_border_y[1 + k..][..4].copy_from_slice(&last_column(blocks[3]));
        }
        store(top, above);
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn reconstruct_chroma(&mut self, mbx: usize, mby: usize, mb: &MacroBlock, residue: &Residue) {
        let (x, stride) = (8 * mbx, 8 * usize::from(self.mbwidth));
        let mode = match mb.chroma_mode {
            ChromaMode::DC => LumaMode::DC,
            ChromaMode::V => LumaMode::V,
            ChromaMode::H => LumaMode::H,
            ChromaMode::TM => LumaMode::TM,
        };
        let tops = [&mut self.top_border_u, &mut self.top_border_v].map(|top| &mut top[x..x + 8]);
        let lefts = [&mut self.left_border_u, &mut self.left_border_v];

        // Two blocks beside each other of the one plane, and two of the other.
        let zero = _mm_setzero_si128();
        let (mut parts, mut corners, mut means) = ([zero; 4], [zero; 2], [zero; 2]);
        let mut sides = [[0; 8]; 2];
        for p in 0..2 {
            let above = load8(tops[p]);
            parts[2 * p] = _mm_shuffle_epi32::<0x00>(above);
            parts[2 * p + 1] = _mm_shuffle_epi32::<0x55>(above);
            corners[p] = _mm_set1_epi8(corner(mbx, mby, lefts[p][0]) as i8);
            sides[p].copy_from_slice(&lefts[p][1..9]);
            if mode == LumaMode::DC {
                let beside = load8(&sides[p]);
                means[p] = mean([(mby > 0).then_some(above), (mbx > 0).then_some(beside)], 3);
            }
            lefts[p][0] = tops[p][7];
        }

        let start = 8 * mby * stride;
        let mut out = [&mut self.frame.ubuf, &mut self.frame.vbuf]
            .map(|plane| plane[start..][..8 * stride].chunks_exact_mut(stride));
        assert!(x + 8 <= stride);
        for y in 0..2 {
            let rows = _mm_setr_epi8(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);
            let besides = [0, 1]
                .map(|p| _mm_shuffle_epi8(_mm_cvtsi32_si128(load4(&sides[p][4 * y..])), rows));
            let blocks = [0, 1, 2, 3].map(|i| {
                let p = i / 2;
                let part = predict_part(mode, parts[i], besides[p], corners[p], means[p]);
                residue.apply(16 + 4 * p + 2 * y + i % 2, part)
            });
            let rows = rows_of(blocks);
            let [out_u, out_v] = &mut out;
            for ((row, u), v) in rows.into_iter().zip(out_u).zip(out_v) {
                store8(&mut u[x..x + 8], row);
                store8(&mut v[x..x + 8], _mm_unpackhi_epi64(row, row));
            }
            for p in 0..2 {
                lefts[p][1 + 4 * y..][..4].copy_from_slice(&last_column(blocks[2 * p + 1]));
            }
            if y == 1 {
                store8(tops[0], rows[3]);
                store8(tops[1], _mm_unpackhi_epi64(rows[3], rows[3]));
            }
        }
    }
}

/// The pixel above and to the left of a macroblock, which is `inside` unless it lies outside the image.
#[inline]
fn corner(mbx: usize, mby: usize, inside: u8) -> u8 {
    match (mbx, mby) {
        (_, 0) => 127,
        (0, _) => 129,
        _ => inside,
    }
}
