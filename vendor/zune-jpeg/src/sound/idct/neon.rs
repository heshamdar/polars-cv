//! The kernels for ARM's NEON (polars-cv vendoring), those of the reduced sizes being
//! in [`idct_reduced`](super::super::idct_reduced).
//!
//! **The columns come first, from coefficients in the file's order.** Each is one lane
//! of a register, multiplied by its weights in four lines of its column at once. That
//! needs no reordering and no transpose. The other four lines are the even part less
//! the odd part.

use core::arch::aarch64::*;
use core::hint::black_box;

use super::super::idct_reduced::{half, Products};
use super::{fit_as_few, transform_one, Lists, Place, Quantization, Work, MOST_DC};
use crate::idct::neon::idct_neon_nonzero;
use crate::misc::UN_ZIGZAG;

/// What a component's coefficients are multiplied by, for what a block becomes.
pub(in super::super) enum Factors {
    Full(Quantization),
    /// The quantizers in the file's order.
    Half([i16; 64]),
    Quarter(Products)
}

impl Factors {
    /// For blocks that become `side` by `side` samples. `None` for a quantizer over
    /// 32,767 at half the size, for which there is no kernel.
    pub(super) fn new(side: usize, quantization: &[i32; 64]) -> Option<Factors> {
        Some(match side {
            8 => Factors::Full(Quantization::new(quantization, 5)),
            4 => {
                let mut quantizers = [0; 64];
                for (quantizer, &from) in quantizers.iter_mut().zip(&UN_ZIGZAG) {
                    *quantizer = i16::try_from(quantization[from]).ok()?;
                }
                Factors::Half(quantizers)
            }
            _ => Factors::Quarter(Products::new(quantization))
        })
    }
}

/// The release's kernel for one block.
pub(super) fn one<const SIDE: usize>(coefficients: &mut [i32; 64], samples: &mut [i16; 64]) {
    assert!(SIDE == 8, "the kernels for fewer samples are right for any block");
    // SAFETY: NEON is part of every target this is built for, and `samples` has
    // the eight lines of eight that are written.
    unsafe { idct_neon_nonzero(coefficients, samples, 8) };
}

/// Transform the blocks of one kind, listed with their DC values, to `SIDE` by
/// `SIDE` samples each, 8 or 4.
///
/// # Safety
/// As for [`run`] and [`half`].
#[inline(always)]
pub(super) unsafe fn transform<const SIDE: usize, const REACH: usize, const COLUMNS: usize>(
    list: impl Iterator<Item = (Place, i32)>, work: &mut Work
) {
    // SAFETY: the caller's.
    unsafe {
        match SIDE {
            8 => run::<REACH>(list, work),
            _ => half::<REACH, COLUMNS>(list, work)
        }
    }
}

/// Transform blocks to 2x2 samples.
///
/// # Safety
/// As for [`quarter`](super::super::idct_reduced::quarter).
pub(super) unsafe fn quarter(places: &[Place], work: &mut Work, _: &mut Lists) {
    // SAFETY: the caller's.
    unsafe { super::super::idct_reduced::quarter(places, work) }
}

/// The place in the file's order of each position in a block.
const PLACE: [usize; 64] = {
    let mut place = [0; 64];
    let mut at = 0;
    while at < 64 {
        place[UN_ZIGZAG[at]] = at;
        at += 1;
    }
    place
};

/// Eight values from `at` on.
#[inline]
pub(in super::super) fn load(values: &[i16; 64], at: usize) -> int16x8_t {
    let values = &values[at..at + 8];
    // SAFETY: eight values are read, which `values` has.
    unsafe { vld1q_s16(values.as_ptr()) }
}

#[inline]
fn load_words(values: &[i16; 8]) -> int16x8_t {
    // SAFETY: eight values are read, which `values` has.
    unsafe { vld1q_s16(values.as_ptr()) }
}

#[inline]
pub(in super::super) fn load_bytes(values: &[u8; 16]) -> uint8x16_t {
    // SAFETY: sixteen bytes are read, which `values` has.
    unsafe { vld1q_u8(values.as_ptr()) }
}

/// How far a block's AC values reach, as an index into [`REACHES`].
#[inline]
#[target_feature(enable = "neon")]
pub(super) fn kind(block: &[i16; 64]) -> usize {
    // Eight places or more from each bound on. They may run into those of the
    // next kind: the highest one found is what counts.
    let or = |a, b| vorrq_s16(a, b);
    let from = |at| load(block, at);
    let from_28 = or(from(28), from(35));
    let from_43 = or(or(from(43), from(51)), from(56));
    let pair = |a, b| vpmaxq_u16(vreinterpretq_u16_s16(a), vreinterpretq_u16_s16(b));
    let low = vpmaxq_u16(pair(from(1), from(3)), pair(from(10), from(15)));
    let high = vpmaxq_u16(pair(from(21), from_28), pair(from_43, vdupq_n_s16(0)));
    let any = vpmaxq_u16(low, high);
    let any = vmovn_u16(vtstq_u16(any, any));
    let any = vget_lane_u64::<0>(vreinterpret_u64_u8(any));
    (64 - any.leading_zeros() as usize) / 8
}

/// The weights of a column's coefficients in its lines 0 to 3, with 13 bits of
/// fraction: rows 0 and 4, 2 and 6, 1 and 3, 5 and 7. Lines 7 to 4 have the odd
/// rows' negated.
static WEIGHTS: [[i16; 8]; 4] = [
    [8192, 8192, 8192, 8192, 8192, -8192, -8192, 8192],
    [10703, 4433, -4433, -10703, 4433, -10704, 10704, -4433],
    [11363, 9633, 6437, 2260, 9633, -2259, -11362, -6436],
    [6437, -11362, 2261, 9633, 2260, -6436, 9633, -11363]
];
/// libjpeg's factors for the second pass, taken by lane.
static FACTORS: [[i16; 8]; 2] = [
    [8192, 4433, 10703, -10704, 4177, 0, 0, 0],
    [-6436, 9633, 6437, -4927, -7373, 4926, -4176, -20995]
];
/// 128 at the scale of the second pass's sums, as 32-bit values.
static BIAS: [i16; 8] = [0, 512, 0, 512, 0, 512, 0, 512];

/// The tables in registers. They go through `black_box`: knowing them, the
/// compiler builds some anew for every block.
struct Constants {
    weights: [int16x8_t; 4],
    factors: [int16x8_t; 2],
    bias: int32x4_t,
    eighth: int16x8_t
}

impl Constants {
    #[inline]
    #[target_feature(enable = "neon")]
    fn new() -> Constants {
        let load = |values: &'static [i16; 8]| load_words(black_box(values));
        let [a, b, c, d] = &WEIGHTS;
        let [e, f] = &FACTORS;
        Constants {
            weights: [load(a), load(b), load(c), load(d)],
            factors: [load(e), load(f)],
            bias: vreinterpretq_s32_s16(load(&BIAS)),
            eighth: black_box(vdupq_n_s16(1 << 12))
        }
    }
}

/// `sum + weights * value`, for the value in a lane of `values`.
#[inline]
#[target_feature(enable = "neon")]
fn add_product<const LANE: i32>(
    sum: Option<int32x4_t>, weights: int16x4_t, values: int16x8_t
) -> int32x4_t {
    match sum {
        None => vmull_laneq_s16::<LANE>(weights, values),
        Some(sum) => vmlal_laneq_s16::<LANE>(sum, weights, values)
    }
}

/// The first pass. `values` are the coefficients, times 32, in the file's order;
/// register `c` of the result is column `c`, lines 0 1 2 3 7 6 5 4.
///
/// Each copy has one caller, [`run`] with the same `REACH`: so the compiler puts it
/// there, and the registers stay registers. The same goes for [`rows`].
#[inline]
#[target_feature(enable = "neon")]
fn columns<const REACH: usize>(
    values: &[int16x8_t; 8], dc: i32, constants: &Constants
) -> [int16x8_t; 8] {
    let [w04, w26, w13, w57] = constants.weights;
    /// Add the coefficient in a row and a column, if it can be there.
    macro_rules! add {
        ($sum:ident, $weights:expr, $row:literal, $column:literal) => {
            if PLACE[$row * 8 + $column] < REACH {
                const AT: usize = PLACE[$row * 8 + $column];
                $sum = Some(add_product::<{ (AT % 8) as i32 }>($sum, $weights, values[AT / 8]));
            }
        };
    }
    macro_rules! column {
        ($column:literal) => {
            if PLACE[$column] >= REACH {
                vdupq_n_s16(0)
            } else if PLACE[8 + $column] >= REACH {
                // Row 0 alone: four times its coefficient in every line.
                const AT: usize = PLACE[$column];
                vqdmulhq_laneq_s16::<{ (AT % 8) as i32 }>(constants.eighth, values[AT / 8])
            } else {
                let (mut even, mut odd) = (None, None);
                if $column == 0 {
                    even = Some(vdupq_n_s32(dc.wrapping_shl(18)));
                } else {
                    add!(even, vget_low_s16(w04), 0, $column);
                }
                add!(even, vget_low_s16(w26), 2, $column);
                add!(even, vget_high_s16(w04), 4, $column);
                add!(even, vget_high_s16(w26), 6, $column);
                add!(odd, vget_low_s16(w13), 1, $column);
                add!(odd, vget_high_s16(w13), 3, $column);
                add!(odd, vget_low_s16(w57), 5, $column);
                add!(odd, vget_high_s16(w57), 7, $column);
                let (Some(even), Some(odd)) = (even, odd) else {
                    unreachable!("rows 0 and 1 are in reach")
                };
                vrsubhn_high_s32(vraddhn_s32(even, odd), even, odd)
            }
        };
    }
    [column!(0), column!(1), column!(2), column!(3), column!(4), column!(5), column!(6), column!(7)]
}

/// Eight 32-bit sums.
type Sums = (int32x4_t, int32x4_t);

#[inline]
#[target_feature(enable = "neon")]
fn mul<const LANE: i32>(a: int16x8_t, factors: int16x8_t) -> Sums {
    let low = vmull_laneq_s16::<LANE>(vget_low_s16(a), factors);
    (low, vmull_high_laneq_s16::<LANE>(a, factors))
}

#[inline]
#[target_feature(enable = "neon")]
fn mla<const LANE: i32>(sums: Sums, a: int16x8_t, factors: int16x8_t) -> Sums {
    let low = vmlal_laneq_s16::<LANE>(sums.0, vget_low_s16(a), factors);
    (low, vmlal_high_laneq_s16::<LANE>(sums.1, a, factors))
}

#[inline]
#[target_feature(enable = "neon")]
fn mls<const LANE: i32>(sums: Sums, a: int16x8_t, factors: int16x8_t) -> Sums {
    let low = vmlsl_laneq_s16::<LANE>(sums.0, vget_low_s16(a), factors);
    (low, vmlsl_high_laneq_s16::<LANE>(sums.1, a, factors))
}

#[inline]
#[target_feature(enable = "neon")]
fn add(a: Sums, b: Sums) -> Sums {
    (vaddq_s32(a.0, b.0), vaddq_s32(a.1, b.1))
}

#[inline]
#[target_feature(enable = "neon")]
fn sub(a: Sums, b: Sums) -> Sums {
    (vsubq_s32(a.0, b.0), vsubq_s32(a.1, b.1))
}

/// The second pass, on eight lines at once, one to a lane. `q` are the first
/// pass's columns: the compiler leaves out the terms of those that `REACH` makes
/// zero. The result is clamped to 0..=255, two columns of samples to a register,
/// in the lines' order. The names are those of libjpeg.
#[inline]
#[target_feature(enable = "neon")]
fn rows<const REACH: usize>(q: &[int16x8_t; 8], constants: &Constants) -> [uint8x16_t; 4] {
    let [f0, f1] = constants.factors;
    let first = mla::<0>((constants.bias, constants.bias), q[0], f0);
    let (tmp0, tmp1) = (mla::<0>(first, q[4], f0), mls::<0>(first, q[4], f0));
    let tmp2 = mla::<3>(mul::<1>(q[2], f0), q[6], f0);
    let tmp3 = mla::<1>(mul::<2>(q[2], f0), q[6], f0);
    let even = [add(tmp0, tmp3), add(tmp1, tmp2), sub(tmp1, tmp2), sub(tmp0, tmp3)];

    let (z3, z4) = (vaddq_s16(q[7], q[3]), vaddq_s16(q[5], q[1]));
    let a = mla::<1>(mul::<0>(z3, f1), z4, f1);
    let b = mla::<2>(mul::<1>(z3, f1), z4, f1);
    let tmp0 = mla::<3>(mla::<4>(a, q[1], f1), q[7], f1);
    let tmp1 = mla::<7>(mla::<6>(b, q[5], f1), q[3], f1);
    let tmp2 = mla::<4>(mla::<7>(a, q[5], f1), q[3], f0);
    let tmp3 = mla::<4>(mla::<5>(b, q[1], f1), q[7], f1);
    let odd = [tmp3, tmp2, tmp1, tmp0];

    // The high halves are a shift right by 16 of the 18 there are to do.
    let left = |c: usize| {
        vaddhn_high_s32(vaddhn_s32(even[c].0, odd[c].0), even[c].1, odd[c].1)
    };
    let right = |c: usize| {
        vsubhn_high_s32(vsubhn_s32(even[c].0, odd[c].0), even[c].1, odd[c].1)
    };
    let clamp = |a, b| vqrshrun_high_n_s16::<2>(vqrshrun_n_s16::<2>(a), b);
    [
        clamp(left(0), left(1)),
        clamp(left(2), left(3)),
        clamp(right(3), right(2)),
        clamp(right(1), right(0))
    ]
}

/// Four columns of samples, two to a register, as four samples of each line:
/// lines 0 to 3, then 4 to 7.
static TURN: [[u8; 16]; 2] = {
    let mut turn = [[0; 16]; 2];
    let mut at = 0;
    while at < 16 {
        let (line, column) = (at / 4, at % 4);
        turn[0][at] = (line + column * 8) as u8;
        turn[1][at] = (7 - line + column * 8) as u8;
        at += 1;
    }
    turn
};
/// Line 0 to 3 of its left and its right half, with a zero after each sample.
static WIDEN: [[u8; 16]; 4] = {
    let mut widen = [[255; 16]; 4];
    let mut at = 0;
    while at < 32 {
        let (line, x) = (at / 8, at % 8);
        widen[line][x * 2] = (line * 4 + x % 4 + x / 4 * 16) as u8;
        at += 1;
    }
    widen
};

/// Transform the blocks of one kind, listed with their DC values.
///
/// **Why 16 bits are enough.** The weights of a column's rows 1 to 7 in a line
/// come to at most 53022 / 8192 together, and to 1 more with row 0. So with
/// `|AC| <= 540` and `|DC| <= 4096` the first pass gives at most
/// `4 * 4096 + 13981 = 30365` in column 0 and 16141 in the others. The only sums
/// of the second pass that are held to 16 bits, those of columns 7 and 3 and of
/// 5 and 1, are at most 32282. Its 32-bit sums stay under 1.14e9.
///
/// # Safety
/// For every block listed, eight lines of eight samples from its place on, a
/// stride apart, have to lie inside its component's samples.
#[inline(never)]
#[target_feature(enable = "neon")]
unsafe fn run<const REACH: usize>(
    list: impl Iterator<Item = (Place, i32)>, work: &mut Work
) {
    let constants = Constants::new();
    for (place, dc) in list {
        let (block, start, component) =
            (work.block(place), place.start as usize, place.component as usize);
        let (stride, plane) = (work.strides[component], &mut work.planes[component]);
        let Factors::Full(quantization) = plane.factors.kernel() else {
            unreachable!("a plane is made for what its blocks become")
        };
        // SAFETY: inside the samples, says the caller.
        let out = unsafe { plane.samples.as_mut_ptr().add(start) };
        let store = |line: usize, samples: uint16x8_t| {
            // SAFETY: line 0 to 7 of the block, eight samples: the caller's again.
            unsafe { vst1q_u16(out.add(line * stride).cast(), samples) };
        };
        if REACH == 1 {
            let sample = (dc.wrapping_add(128 * 8 + 4) >> 3).clamp(0, 255) as u16;
            (0..8).for_each(|line| store(line, vdupq_n_u16(sample)));
            continue;
        }

        // The coefficients times 32, and whether one is over the limit.
        let mut values = [vdupq_n_s16(0); 8];
        let mut over = vdupq_n_s16(0);
        for (at, value) in values.iter_mut().enumerate().take(REACH.div_ceil(8)) {
            let coefficients = load(block, at * 8);
            let limits = load(&quantization.limits, at * 8);
            over = vorrq_s16(over, vqrdmulhq_s16(coefficients, limits));
            *value = vmulq_s16(coefficients, load(&quantization.scaled, at * 8));
        }
        let over = vmaxvq_u16(vreinterpretq_u16_s16(over)) != 0
            || dc.wrapping_add(MOST_DC) as u32 > 2 * MOST_DC as u32;
        if over && !fit_as_few(block, dc, quantization) {
            transform_one::<8>(block, dc, quantization, &mut plane.samples[start..], stride);
            continue;
        }
        let columns = columns::<REACH>(&values, dc, &constants);
        let [a, b, c, d] = rows::<REACH>(&columns, &constants);
        let (left, right) = (uint8x16x2_t(a, b), uint8x16x2_t(c, d));
        for (half, turn) in TURN.iter().enumerate() {
            let turn = load_bytes(turn);
            let lines = uint8x16x2_t(vqtbl2q_u8(left, turn), vqtbl2q_u8(right, turn));
            for (line, widen) in WIDEN.iter().enumerate() {
                let samples = vqtbl2q_u8(lines, load_bytes(widen));
                store(half * 4 + line, vreinterpretq_u16_u8(samples));
            }
        }
    }
}
