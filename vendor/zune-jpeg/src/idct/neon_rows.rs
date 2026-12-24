//! The inverse DCT of the blocks of a row of MCUs (polars-cv vendoring).
//!
//! What [`idct_int`](super::scalar::idct_int) gives, to the bit, in half the
//! time of the kernels for a block at a time:
//!
//! - **No branch depends on a block.** Blocks are sorted by how far they reach
//!   in the file's (zigzag) order, then the kernel for each of [`REACHES`] runs
//!   over its own list. It leaves out what its reach says is zero.
//! - **The columns come first, from coefficients in the file's order.** Each is
//!   one lane of a register, multiplied by its weights in four lines of its
//!   column at once. That needs no reordering and no transpose. The other four
//!   lines are the even part less the odd part.
//! - **16 bits are enough** for coefficients up to [`MOST`], and a DC value up to
//!   [`MOST_DC`]: see [`run`]. Any other block goes to the kernel for one.

use alloc::vec::Vec;
use core::arch::aarch64::*;
use core::hint::black_box;

use super::neon::idct_neon_nonzero;
use crate::misc::UN_ZIGZAG;

/// How many places of the file's order the blocks of each kind may use.
const REACHES: [usize; 8] = [1, 3, 10, 15, 21, 28, 43, 64];
/// The largest dequantized AC value, and DC value, that 16 bits do for.
const MOST: u32 = 540;
const MOST_DC: i32 = 4096;
/// Blocks sorted at a time, so that a count of them fits a byte.
const SORTED: usize = 255;
/// Components of a frame.
const COMPONENTS: usize = 4;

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

/// A component's quantization table, as the kernels want it.
#[repr(C, align(64))]
struct Quantization {
    /// In the file's order, times 32: the high half of a sum of the first pass
    /// is then what the pass gives, a sum shifted right by 11.
    scaled: [i16; 64],
    /// In the file's order: `(c * limit + (1 << 14)) >> 15` is not 0 exactly
    /// for the coefficients `c` that dequantize to more than [`MOST`].
    limits: [i16; 64],
    natural: [i32; 64]
}

impl Quantization {
    fn new(natural: &[i32; 64]) -> Quantization {
        let (mut scaled, mut limits) = ([0; 64], [0; 64]);
        for at in 1..64 {
            let value = natural[UN_ZIGZAG[at]];
            scaled[at] = value.wrapping_mul(32) as i16;
            if value != 0 {
                let first_over = MOST / value.unsigned_abs() + 1;
                limits[at] = ((1 << 14) / first_over + 1) as i16;
            }
        }
        Quantization { scaled, limits, natural: *natural }
    }
}

/// The samples of a component, and what its blocks become them with.
pub(crate) struct Plane {
    pub(crate) samples: Vec<i16>,
    quantization: Quantization,
    /// The DC value of the last block, before quantization.
    prediction: i32
}

impl Plane {
    /// `quantization` is in natural order. A plane without samples takes none
    /// of its blocks: its component is not needed.
    pub(crate) fn new(samples: Vec<i16>, quantization: &[i32; 64]) -> Plane {
        Plane { samples, quantization: Quantization::new(quantization), prediction: 0 }
    }

    /// The next block's DC value is not the difference to the last one's.
    pub(crate) fn restart(&mut self) {
        self.prediction = 0;
    }
}

/// Where a block of each MCU of a row goes: a component, where in its samples
/// the first MCU's starts, and how far on the next MCU's.
#[derive(Clone, Copy)]
pub(crate) struct Spot {
    pub(crate) component: usize,
    pub(crate) start: usize,
    pub(crate) step: usize
}

/// Where all the blocks of a row of MCUs go. Rows are alike, so that this is
/// worked out, and [checked](Layout::transform), once.
pub(crate) struct Layout {
    /// For each block, the first of its samples and its component.
    places: Vec<(u32, u32)>,
    /// Samples from one line of a component to the next.
    strides: [usize; COMPONENTS],
    /// How many samples of each component the blocks reach into.
    ends: [usize; COMPONENTS]
}

impl Layout {
    /// `None` if the samples are too many to count.
    pub(crate) fn new(
        mcu: &[Spot], mcus: usize, strides: [usize; COMPONENTS]
    ) -> Option<Layout> {
        let mut places = Vec::with_capacity(mcu.len() * mcus);
        let mut ends = [0; COMPONENTS];
        for at in 0..mcus {
            for spot in mcu {
                let start = at.checked_mul(spot.step)?.checked_add(spot.start)?;
                let last_line = strides.get(spot.component)?.checked_mul(7)?;
                let end = start.checked_add(last_line)?.checked_add(8)?;
                ends[spot.component] = end.max(ends[spot.component]);
                places.push((u32::try_from(start).ok()?, spot.component as u32));
            }
        }
        Some(Layout { places, strides, ends })
    }

    /// Turn blocks of a row of MCUs, from its `first`th on, into samples. Their
    /// coefficients are in the file's order, the DC value less the last one's.
    ///
    /// `false` if a DC value is out of all reason. The kernels for one block
    /// then differ in how they overflow, and which of them the release takes
    /// depends on how the block is coded: such a file is the release's.
    #[must_use]
    pub(crate) fn transform(
        &self, blocks: &[[i16; 64]], first: usize, planes: &mut [Plane]
    ) -> bool {
        let places = &self.places[first..][..blocks.len()];
        let mut state = [(0, 0, 0); COMPONENTS];
        for ((plane, state), &end) in planes.iter().zip(&mut state).zip(&self.ends) {
            let needed = !plane.samples.is_empty();
            assert!(!needed || end <= plane.samples.len(), "blocks outside their plane");
            let dc = if needed { plane.quantization.natural[0] } else { 0 };
            *state = (plane.prediction, dc, u64::from(needed));
        }
        let mut reasonable = true;
        let mut lists = [[0; SORTED + 1]; REACHES.len()];
        let mut dc = [0; SORTED + 1];
        for (blocks, places) in blocks.chunks(SORTED).zip(places.chunks(SORTED)) {
            // How many blocks of each kind there are, eight bits apiece in one
            // register: counters in memory would tie each block to the last.
            let mut counts = 0_u64;
            for (at, (block, place)) in blocks.iter().zip(places).enumerate() {
                let (prediction, table, needed) = &mut state[place.1 as usize % COMPONENTS];
                *prediction = prediction.wrapping_add(i32::from(block[0]));
                dc[at & SORTED] = prediction.wrapping_mul(*table);
                // SAFETY: NEON is part of every target this is built for.
                let kind = unsafe { kind(block) } % REACHES.len();
                lists[kind][(counts >> (8 * kind)) as u8 as usize] = at as u8;
                counts += *needed << (8 * kind);
            }
            reasonable &= dc[..blocks.len()].iter().fold(true, |all, dc| {
                all & (-65536..=64507).contains(dc)
            });
            let mut work = Work { blocks, places, dc: &dc, strides: &self.strides, planes };
            macro_rules! run {
                ($($kind:literal: $reach:literal, $columns:literal;)+) => {$(
                    const { assert!(REACHES[$kind] == $reach) };
                    let list = &lists[$kind][..(counts >> (8 * $kind)) as u8 as usize];
                    // SAFETY: NEON as above. A needed plane was found to hold
                    // all that the layout's blocks reach into, and the lists
                    // have the blocks of needed planes only.
                    unsafe { run::<$kind, $reach, $columns>(list, &mut work) };
                )+};
            }
            run! {
                0: 1, 1; 1: 3, 2; 2: 10, 4; 3: 15, 5; 4: 21, 6; 5: 28, 7; 6: 43, 8; 7: 64, 8;
            }
        }
        for (plane, state) in planes.iter_mut().zip(state) {
            plane.prediction = state.0;
        }
        reasonable
    }
}

/// Eight values from `at` on.
#[inline]
fn load(values: &[i16; 64], at: usize) -> int16x8_t {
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
fn load_bytes(values: &[u8; 16]) -> uint8x16_t {
    // SAFETY: sixteen bytes are read, which `values` has.
    unsafe { vld1q_u8(values.as_ptr()) }
}

/// How far a block's AC values reach, as an index into [`REACHES`].
#[inline]
#[target_feature(enable = "neon")]
fn kind(block: &[i16; 64]) -> usize {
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
static FACTORS: [[i16; 8]; 3] = [
    [8192, 4433, 0, 0, 10703, -10704, 0, 0],
    [-6436, 9633, 6437, -4927, -7373, 4926, -4176, -20995],
    [4177, 11363, 9633, -2259, 6437, -11362, 2260, -6436]
];
/// 128 at the scale of the second pass's sums, as 32-bit values.
static BIAS: [i16; 8] = [0, 512, 0, 512, 0, 512, 0, 512];
/// The weights of row 1's, or column 1's, coefficient in all eight lines.
static LINE: [i16; 8] = [11363, 9633, 6437, 2260, -2260, -6437, -9633, -11363];

/// The tables in registers. They go through `black_box`: knowing them, the
/// compiler builds some anew for every block.
struct Constants {
    weights: [int16x8_t; 4],
    factors: [int16x8_t; 3],
    bias: int32x4_t,
    line: int16x8_t,
    eighth: int16x8_t
}

impl Constants {
    #[inline]
    #[target_feature(enable = "neon")]
    fn new() -> Constants {
        let load = |values: &'static [i16; 8]| load_words(black_box(values));
        let [a, b, c, d] = &WEIGHTS;
        let [e, f, g] = &FACTORS;
        Constants {
            weights: [load(a), load(b), load(c), load(d)],
            factors: [load(e), load(f), load(g)],
            bias: vreinterpretq_s32_s16(load(&BIAS)),
            line: load(&LINE),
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
/// `KIND` and `COLUMNS` make each copy have one caller, [`run`]'s, so that the
/// compiler puts it there and the registers stay registers. The same for [`rows`].
#[inline]
#[target_feature(enable = "neon")]
fn columns<const KIND: usize, const REACH: usize, const COLUMNS: usize>(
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
/// pass's columns, zero from `COLUMNS` on. The result is clamped to 0..=255: two
/// columns of samples to a register, in the lines' order.
#[inline]
#[target_feature(enable = "neon")]
fn rows<const KIND: usize, const REACH: usize, const COLUMNS: usize>(
    q: &[int16x8_t; 8], constants: &Constants
) -> [uint8x16_t; 4] {
    let [f0, f1, f2] = constants.factors;
    let first = mla::<0>((constants.bias, constants.bias), q[0], f0);
    let (sum, difference) = match COLUMNS {
        0..=4 => (first, first),
        _ => (mla::<0>(first, q[4], f0), mls::<0>(first, q[4], f0))
    };
    let even = if COLUMNS <= 6 {
        [
            mla::<4>(sum, q[2], f0),
            mla::<1>(difference, q[2], f0),
            mls::<1>(difference, q[2], f0),
            mls::<4>(sum, q[2], f0)
        ]
    } else {
        let outer = mla::<1>(mul::<4>(q[2], f0), q[6], f0);
        let inner = mla::<5>(mul::<1>(q[2], f0), q[6], f0);
        [add(sum, outer), add(difference, inner), sub(difference, inner), sub(sum, outer)]
    };
    let odd = if COLUMNS <= 5 {
        [
            mla::<2>(mul::<1>(q[1], f2), q[3], f2),
            mla::<3>(mul::<2>(q[1], f2), q[3], f2),
            mla::<5>(mul::<4>(q[1], f2), q[3], f2),
            mla::<7>(mul::<6>(q[1], f2), q[3], f2)
        ]
    } else {
        // libjpeg's odd part, whose names these are.
        let z3 = if COLUMNS == 8 { vaddq_s16(q[7], q[3]) } else { q[3] };
        let z4 = vaddq_s16(q[5], q[1]);
        let a = mla::<1>(mul::<0>(z3, f1), z4, f1);
        let b = mla::<2>(mul::<1>(z3, f1), z4, f1);
        let (mut tmp0, mut tmp3) = (mla::<4>(a, q[1], f1), mla::<5>(b, q[1], f1));
        if COLUMNS == 8 {
            tmp0 = mla::<3>(tmp0, q[7], f1);
            tmp3 = mla::<4>(tmp3, q[7], f1);
        }
        let tmp2 = mla::<0>(mla::<7>(a, q[5], f1), q[3], f2);
        let tmp1 = mla::<7>(mla::<6>(b, q[5], f1), q[3], f1);
        [tmp3, tmp2, tmp1, tmp0]
    };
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

/// The blocks a list is of, and where their samples go.
struct Work<'a> {
    blocks: &'a [[i16; 64]],
    places: &'a [(u32, u32)],
    dc: &'a [i32; SORTED + 1],
    strides: &'a [usize; COMPONENTS],
    planes: &'a mut [Plane]
}

/// Transform the blocks of one kind.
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
unsafe fn run<const KIND: usize, const REACH: usize, const COLUMNS: usize>(
    list: &[u8], work: &mut Work
) {
    let constants = Constants::new();
    for &at in list {
        let (block, (start, component)) =
            (&work.blocks[at as usize], work.places[at as usize]);
        let (start, component, dc) = (start as usize, component as usize, work.dc[at as usize]);
        let (stride, plane) = (work.strides[component], &mut work.planes[component]);
        // SAFETY: inside the samples, says the caller.
        let out = unsafe { plane.samples.as_mut_ptr().add(start) };
        let store = |line: usize, samples: uint16x8_t| {
            // SAFETY: line 0 to 7 of the block, eight samples: the caller's again.
            unsafe { vst1q_u16(out.add(line * stride).cast(), samples) };
        };
        if KIND == 0 {
            let sample = (dc.wrapping_add(128 * 8 + 4) >> 3).clamp(0, 255) as u16;
            (0..8).for_each(|line| store(line, vdupq_n_u16(sample)));
            continue;
        }

        // The coefficients times 32, and whether one is over the limit.
        let mut values = [vdupq_n_s16(0); 8];
        let mut over = vdupq_n_s16(0);
        for (at, value) in values.iter_mut().enumerate().take(REACH.div_ceil(8)) {
            let coefficients = load(block, at * 8);
            let limits = load(&plane.quantization.limits, at * 8);
            over = vorrq_s16(over, vqrdmulhq_s16(coefficients, limits));
            *value = vmulq_s16(coefficients, load(&plane.quantization.scaled, at * 8));
        }
        let over = vmaxvq_u16(vreinterpretq_u16_s16(over)) != 0;
        if over || dc.wrapping_add(MOST_DC) as u32 > 2 * MOST_DC as u32 {
            transform_one(block, dc, plane, start, stride);
            continue;
        }
        if KIND == 1 {
            // A step across and a step down. A sample is their parts and the
            // DC's added up, 32 times too large.
            let values = vshrq_n_s16::<1>(values[0]);
            let across = vqdmulhq_laneq_s16::<1>(constants.line, values);
            let down = vqrdmulhq_laneq_s16::<2>(constants.line, values);
            let down = vaddq_s16(down, vdupq_n_s16((dc * 4 + 128 * 32) as i16));
            macro_rules! lines {
                ($($line:literal)+) => {$(
                    let sum = vaddq_s16(across, vdupq_laneq_s16::<$line>(down));
                    store($line, vmovl_u8(vqrshrun_n_s16::<5>(sum)));
                )+};
            }
            lines!(0 1 2 3 4 5 6 7);
            continue;
        }
        let columns = columns::<KIND, REACH, COLUMNS>(&values, dc, &constants);
        let [a, b, c, d] = rows::<KIND, REACH, COLUMNS>(&columns, &constants);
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

/// Transform a block with values out of the ordinary, in 32 bits.
#[cold]
#[inline(never)]
fn transform_one(block: &[i16; 64], dc: i32, plane: &mut Plane, start: usize, stride: usize) {
    let mut coefficients = [0; 64];
    for (&value, &to) in block.iter().zip(&UN_ZIGZAG) {
        coefficients[to] = i32::from(value).wrapping_mul(plane.quantization.natural[to]);
    }
    coefficients[0] = dc;
    let mut samples = [0; 64];
    // SAFETY: NEON is part of every target this is built for, and `samples` has
    // the eight lines of eight that are written.
    unsafe { idct_neon_nonzero(&mut coefficients, &mut samples, 8) };
    for (line, samples) in samples.chunks_exact(8).enumerate() {
        plane.samples[start + line * stride..][..8].copy_from_slice(samples);
    }
}
