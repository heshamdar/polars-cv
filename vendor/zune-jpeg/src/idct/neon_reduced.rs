//! The inverse DCT to 4x4, 2x2 and 1x1 samples a block (polars-cv vendoring).
//!
//! What [`idct_scaled_4x4`](super::scalar::idct_scaled_4x4) and its like give,
//! to the bit, for the blocks [`neon_rows`](super::neon_rows) hands out. As there
//! the columns come first, from coefficients in the file's order.
//!
//! The sums are the scalar functions' own, in 32 bits that wrap around. So no
//! value is out of range, and there is nothing to test for. It costs nothing: a
//! 4x4 block has as many lines as a register has lanes of 32 bits.

use core::arch::aarch64::*;
use core::hint::black_box;

use super::neon_rows::{load, load_bytes, Factors, Place, Work};
use super::scalar::{HALF_WEIGHTS, QUARTER_WEIGHTS};
use crate::misc::UN_ZIGZAG;

#[inline]
fn load_four(values: &[i32; 4]) -> int32x4_t {
    // SAFETY: four values are read, which `values` has.
    unsafe { vld1q_s32(values.as_ptr()) }
}

/// The weights of a column's coefficients in its four lines, by row.
static LINES: [[i32; 4]; 8] = {
    let [outer, inner] = HALF_WEIGHTS;
    let mut lines = [[0; 4]; 8];
    let mut row = 0;
    while row < 8 {
        let sign = if row % 2 == 0 { 1 } else { -1 };
        lines[row] = [outer[row], inner[row], sign * inner[row], sign * outer[row]];
        row += 1;
    }
    lines
};
/// The weights in the second pass, taken by lane: of columns 2 and 6, then of 1,
/// 3, 5 and 7 in the outer two samples of a line and in the inner two.
static FACTORS: [[i32; 4]; 3] = {
    let [outer, inner] = HALF_WEIGHTS;
    [
        [outer[2], outer[6], 0, 0],
        [outer[1], outer[3], outer[5], outer[7]],
        [inner[1], inner[3], inner[5], inner[7]]
    ]
};
/// Four columns of four samples as four lines.
static TURN: [u8; 16] = [0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15];

/// Transform blocks of one kind, listed with their DC values, to 4x4 samples.
/// None has a value from place `REACH` or from column `COLUMNS` on.
///
/// # Safety
/// For every block listed, four lines of four samples from its place on, a
/// stride apart, have to lie inside its component's samples.
#[inline(never)]
#[target_feature(enable = "neon")]
pub(super) unsafe fn half<const REACH: usize, const COLUMNS: usize>(
    list: impl Iterator<Item = (Place, i32)>, work: &mut Work
) {
    // Through `black_box`: knowing them, the compiler builds some anew for every
    // block.
    let lines = black_box(&LINES).each_ref().map(load_four);
    let [f0, f1, f2] = black_box(&FACTORS).each_ref().map(load_four);
    let turn = load_bytes(black_box(&TURN));
    let round = black_box(vdupq_n_s32(1 << 11));
    let middle = black_box(vdupq_n_s8(-128));
    for (place, dc) in list {
        let (block, component) = (work.block(place), place.component as usize);
        let (stride, plane) = (work.strides[component], &mut work.planes[component]);
        let Factors::Half(quantizers) = &plane.factors else {
            unreachable!("a plane is made for what its blocks become")
        };

        let mut values = [round; 16];
        for (at, values) in values.as_chunks_mut().0.iter_mut().enumerate() {
            if at * 8 < REACH {
                let (block, quantizers) = (load(block, at * 8), load(quantizers, at * 8));
                let low = vmull_s16(vget_low_s16(block), vget_low_s16(quantizers));
                *values = [low, vmull_high_s16(block, quantizers)];
            }
        }
        // The columns. The second pass multiplies the first of them by 2^14: 16
        // more in it is that pass's rounding.
        let mut sums = [round; 8];
        sums[0] = vdupq_n_s32(dc.wrapping_shl(14).wrapping_add((1 << 11) + (16 << 12)));
        macro_rules! add {
            ($($at:literal)+) => {$(
                let (row, column) = (UN_ZIGZAG[$at] / 8, UN_ZIGZAG[$at] % 8);
                // Row 4 and column 4 weigh nothing.
                if $at < REACH && row != 4 && column != 4 {
                    let value = values[$at / 4];
                    sums[column] = vmlaq_laneq_s32::<{ $at % 4 }>(sums[column], lines[row], value);
                }
            )+};
        }
        add!(1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31);
        add!(32 33 34 35 36 37 38 39 40 41 42 43 44 45 46 47 48 49 50 51 52 53 54 55 56 57 58 59);
        add!(60 61 62 63);
        let q = sums.map(|sum| vshrq_n_s32::<12>(sum));

        // The lines, four at once, one to a lane.
        let first = vshlq_n_s32::<14>(q[0]);
        let mut even = vmulq_laneq_s32::<0>(q[2], f0);
        let mut odd_outer = vmlaq_laneq_s32::<1>(vmulq_laneq_s32::<0>(q[1], f1), q[3], f1);
        let mut odd_inner = vmlaq_laneq_s32::<1>(vmulq_laneq_s32::<0>(q[1], f2), q[3], f2);
        if COLUMNS > 5 {
            odd_outer = vmlaq_laneq_s32::<2>(odd_outer, q[5], f1);
            odd_inner = vmlaq_laneq_s32::<2>(odd_inner, q[5], f2);
        }
        if COLUMNS > 6 {
            even = vmlaq_laneq_s32::<1>(even, q[6], f0);
        }
        if COLUMNS > 7 {
            odd_outer = vmlaq_laneq_s32::<3>(odd_outer, q[7], f1);
            odd_inner = vmlaq_laneq_s32::<3>(odd_inner, q[7], f2);
        }
        let (outer, inner) = (vaddq_s32(first, even), vsubq_s32(first, even));
        // The high halves are a shift right by 16 of the 19 there are to do.
        let left = vaddhn_high_s32(vaddhn_s32(outer, odd_outer), inner, odd_inner);
        let right = vsubhn_high_s32(vsubhn_s32(inner, odd_inner), outer, odd_outer);
        let samples = vqtbl1q_s8(vqshrn_high_n_s16::<3>(vqshrn_n_s16::<3>(left), right), turn);
        let upper = vsubl_s8(vget_low_s8(samples), vget_low_s8(middle));
        let lower = vsubl_high_s8(samples, middle);
        // SAFETY: four lines of four samples from the block's place on, which the
        // caller says are there.
        unsafe {
            let out = plane.samples.as_mut_ptr().add(place.start as usize);
            vst1_s16(out, vget_low_s16(upper));
            vst1_s16(out.add(stride), vget_high_s16(upper));
            vst1_s16(out.add(2 * stride), vget_low_s16(lower));
            vst1_s16(out.add(3 * stride), vget_high_s16(lower));
        }
    }
}

/// The places in the file's order of the coefficients that 2x2 samples take, those
/// of rows and columns 0, 1, 3, 5 and 7, as [`quarter`] has them in registers:
/// - In the low halves the odd rows of columns 0, 1, 3 and 5, a lane to a column.
///   Which row is in which register makes no difference.
/// - In the high half of the first, row 0 of these columns but for the DC value.
/// - Of column 7, row 0 in the high half of the third, and the odd rows in that of
///   the last.
const LANES: [[usize; 8]; 5] = [
    [2, 4, 13, 58, NONE, 1, 6, 15],
    [9, 11, 49, 51, NONE, NONE, NONE, NONE],
    [20, 22, 24, 26, 28, NONE, NONE, NONE],
    [35, 36, 38, 40, NONE, NONE, NONE, NONE],
    [NONE, NONE, NONE, NONE, 42, 53, 60, 63]
];
const NONE: usize = 64;
/// The eights of coefficients that each register is gathered from: as few as can
/// be. Place 58 is in none of its own, and put in after that.
const SOURCES: [&[usize]; 5] = [&[0, 1], &[1, 6], &[2, 3], &[4, 5], &[5, 6, 7]];

/// Lookups that gather [`LANES`] from [`SOURCES`].
static GATHER: [[u8; 16]; 5] = {
    let mut gather = [[255; 16]; 5];
    let mut at = 0;
    while at < 5 * 8 * 3 {
        let (register, lane, source) = (at / 24, at / 3 % 8, at % 3);
        let place = LANES[register][lane];
        if source < SOURCES[register].len() && place / 8 == SOURCES[register][source] {
            let byte = (source * 16 + place % 8 * 2) as u8;
            gather[register][lane * 2] = byte;
            gather[register][lane * 2 + 1] = byte + 1;
        }
        at += 1;
    }
    gather
};

/// A component's quantizers times the weights of the first pass, wrapping around,
/// for the low and the high half of each register of [`LANES`].
pub(super) struct Products([[[i32; 4]; 2]; 5]);

impl Products {
    /// `quantization` is in natural order.
    pub(super) fn new(quantization: &[i32; 64]) -> Products {
        let product = |place: usize| match UN_ZIGZAG[..64].get(place) {
            Some(&at) => quantization[at].wrapping_mul(QUARTER_WEIGHTS[at / 8]),
            None => 0
        };
        Products(LANES.map(|lanes| {
            let [a, b, c, d, e, f, g, h] = lanes.map(product);
            [[a, b, c, d], [e, f, g, h]]
        }))
    }
}

/// The weights in the second pass of columns 0, 1, 3 and 5 in the left sample of
/// a line and in the right one, then of column 7 in both, for either line.
static WEIGHTS: [[i32; 4]; 3] = {
    let [zero, one, _, three, _, five, _, seven] = QUARTER_WEIGHTS;
    [[zero, one, three, five], [zero, -one, -three, -five], [seven, -seven, seven, -seven]]
};

/// Transform blocks to 2x2 samples.
///
/// They are not sorted: the kernel for all the coefficients there may be takes
/// about as long as sorting and a smaller one do.
///
/// # Safety
/// For every place, two lines of two samples from there on, a stride apart, have
/// to lie inside the component's samples.
#[inline(never)]
#[target_feature(enable = "neon")]
pub(super) unsafe fn quarter(places: &[Place], work: &mut Work) {
    // Through `black_box` as in `half`.
    let gather = black_box(&GATHER).each_ref().map(load_bytes);
    let [left, right, last] = black_box(&WEIGHTS).each_ref().map(load_four);
    let signs = load_four(black_box(&[1, 1, -1, -1]));
    let round = black_box(vdupq_n_s32(1 << 12));
    let middle = black_box(vdup_n_s8(-128));
    for &place in places {
        let (block, component) = (work.block(place), place.component as usize);
        let (stride, plane) = (work.strides[component], &mut work.planes[component]);
        let dc = plane.next_dc(block[0]);
        let Factors::Quarter(Products(products)) = &plane.factors else {
            unreachable!("a plane is made for what its blocks become")
        };

        let r = |at: usize| vreinterpretq_u8_s16(load(block, at * 8));
        let mut lanes = [
            vqtbl2q_u8(uint8x16x2_t(r(0), r(1)), gather[0]),
            vqtbl2q_u8(uint8x16x2_t(r(1), r(6)), gather[1]),
            vqtbl2q_u8(uint8x16x2_t(r(2), r(3)), gather[2]),
            vqtbl2q_u8(uint8x16x2_t(r(4), r(5)), gather[3]),
            vqtbl3q_u8(uint8x16x3_t(r(5), r(6), r(7)), gather[4])
        ]
        .map(|lanes| vreinterpretq_s16_u8(lanes));
        lanes[0] = vcopyq_laneq_s16::<3, 2>(lanes[0], load(block, 56));
        let low = |at: usize| (vmovl_s16(vget_low_s16(lanes[at])), load_four(&products[at][0]));
        let high = |at: usize| (vmovl_high_s16(lanes[at]), load_four(&products[at][1]));
        let add = |sum, (values, products)| vmlaq_s32(sum, values, products);

        // The columns. A sample of the upper line is row 0 and the odd rows added
        // up, one of the lower line row 0 less the odd rows.
        let (values, factors) = low(0);
        let odd = add(add(add(vmulq_s32(values, factors), low(1)), low(2)), low(3));
        let even = add(round, high(0));
        let upper = vshrq_n_s32::<13>(vaddq_s32(even, odd));
        let lower = vshrq_n_s32::<13>(vsubq_s32(even, odd));
        // Column 7, for which there is no lane: its upper sample twice, then its
        // lower one twice.
        let (values, factors) = high(4);
        let odd = vaddvq_s32(vmulq_s32(values, factors));
        let even = vmlaq_laneq_s32::<0>(round, vdupq_n_s32(products[2][1][0]), high(2).0);
        let seven = vshrq_n_s32::<13>(vmlaq_n_s32(even, signs, odd));

        // The lines. Of the DC value both passes make 2^17 times as much, in all
        // the samples. With it comes the rounding.
        let line = |line| vpaddq_s32(vmulq_s32(line, left), vmulq_s32(line, right));
        let sums = vpaddq_s32(line(upper), line(lower));
        let dc = vdupq_n_s32(dc.wrapping_shl(17).wrapping_add((1 << 19) - (1 << 15)));
        // The high halves are a shift right by 16 of the 20 there are to do. They
        // are rounded, which is taken off above: a plain addition the compiler
        // would mix up with those before it, and have more of them to do.
        let samples = vraddhn_s32(sums, vmlaq_s32(dc, seven, last));
        let samples = vqshrn_n_s16::<4>(vcombine_s16(samples, vdup_n_s16(0)));
        let samples = vreinterpretq_s32_s16(vsubl_s8(samples, middle));
        // SAFETY: two lines of two samples from the block's place on, which the
        // caller says are there.
        unsafe {
            let out = plane.samples.as_mut_ptr().add(place.start as usize);
            out.cast::<i32>().write_unaligned(vgetq_lane_s32::<0>(samples));
            out.add(stride).cast::<i32>().write_unaligned(vgetq_lane_s32::<1>(samples));
        }
    }
}

/// Transform blocks of one component to a sample: their mean, which is the DC
/// value.
pub(super) fn average(places: &[Place], work: &mut Work) {
    let Some(first) = places.first() else { return };
    let plane = &mut work.planes[first.component as usize];
    let Factors::Eighth(repeat) = plane.factors else { return };
    // In locals, or they are read from memory for every block.
    let (samples, mut prediction) = (plane.samples.as_mut_slice(), plane.prediction);
    for &place in places {
        let difference = work.blocks[place.block as usize - work.first][0];
        prediction = prediction.wrapping_add(i32::from(difference));
        let sample = (prediction.wrapping_mul(plane.quantizer).wrapping_add(4) >> 3) + 128;
        let start = place.start as usize;
        for at in [start, start + repeat] {
            samples[at] = sample.clamp(0, 255) as i16;
        }
    }
    plane.prediction = prediction;
}
