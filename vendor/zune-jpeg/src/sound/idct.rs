//! The inverse DCT of the blocks of a row of MCUs (polars-cv vendoring).
//!
//! What [`idct_int`](crate::idct::scalar::idct_int) gives, to the bit, in half the
//! time of the kernels for a block at a time:
//!
//! - **No branch depends on a block.** Blocks are sorted by how far they reach
//!   in the file's (zigzag) order, then the kernel for each of [`REACHES`] runs
//!   over its own list. It leaves out what its reach says is zero.
//! - **The columns come first, from coefficients in the file's order.** Each is
//!   one lane of a register, multiplied by its weights in four lines of its
//!   column at once. That needs no reordering and no transpose. The other four
//!   lines are the even part less the odd part.
//! - **16 bits are enough** for coefficients up to [`MOST`] and a DC value up to
//!   [`MOST_DC`] (see [`run`]), and for larger ones while they are few (see
//!   [`fit_as_few`]): the hard edges of text and drawings. Any other block goes to
//!   the kernel for one.
//!
//! At a reduced size a block becomes fewer samples, for which the kernels are in
//! [`idct_reduced`](super::idct_reduced).

use alloc::vec::Vec;
use core::arch::aarch64::*;
use core::hint::black_box;
use core::ops::Range;

use super::idct_reduced::{average, half, quarter, Products};
use crate::idct::neon::idct_neon_nonzero;
use crate::misc::UN_ZIGZAG;

/// How many places of the file's order the blocks of each kind may use.
const REACHES: [usize; 8] = [1, 3, 10, 15, 21, 28, 43, 64];
/// The largest dequantized AC value, and DC value, that 16 bits do for.
const MOST: u32 = 540;
const MOST_DC: i32 = 4096;
/// Blocks sorted at a time, so that a count of them fits a byte.
const SORTED: usize = 255;
/// The most components of a frame.
pub(crate) const COMPONENTS: usize = 4;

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

/// A component's quantization table, as the 8x8 kernels want it.
#[repr(C, align(64))]
pub(super) struct Quantization {
    /// In the file's order, times 32: the high half of a sum of the first pass
    /// is then what the pass gives, a sum shifted right by 11.
    scaled: [i16; 64],
    /// In the file's order: `(c * limit + (1 << 14)) >> 15` is not 0 for any
    /// coefficient `c` that dequantizes to more than [`MOST`].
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

/// What a component's coefficients are multiplied by, for what a block becomes.
pub(super) enum Factors {
    Full(Quantization),
    /// The quantizers in the file's order.
    Half([i16; 64]),
    Quarter(Products),
    /// A block is a single sample, which is repeated this far on.
    Eighth(usize)
}

/// The samples of a component, and what its blocks become them with.
pub(crate) struct Plane {
    pub(crate) samples: Vec<i16>,
    pub(super) factors: Factors,
    /// The quantizer of the DC values.
    pub(super) quantizer: i32,
    /// The DC value of the last block, before quantization.
    pub(crate) prediction: i32
}

impl Plane {
    /// `quantization` is in natural order, `stride` how many samples there are to
    /// a line, and `prediction` the DC value of the block before the first. `None`
    /// for a quantizer over 32,767 at half the size, for which there is no kernel.
    pub(crate) fn new(
        samples: Vec<i16>, stride: usize, size: Size, quantization: &[i32; 64], prediction: i32
    ) -> Option<Plane> {
        let factors = match size {
            (8, 8) => Factors::Full(Quantization::new(quantization)),
            (4, 4) => {
                let mut quantizers = [0; 64];
                for (quantizer, &from) in quantizers.iter_mut().zip(&UN_ZIGZAG) {
                    *quantizer = i16::try_from(quantization[from]).ok()?;
                }
                Factors::Half(quantizers)
            }
            (2, 2) => Factors::Quarter(Products::new(quantization)),
            (across, down) => Factors::Eighth(across - 1 + (down - 1) * stride)
        };
        Some(Plane { samples, factors, quantizer: quantization[0], prediction })
    }

    /// The DC value of the component's next block, given what the file has: its
    /// difference to the last one's.
    #[inline(always)]
    pub(super) fn next_dc(&mut self, difference: i16) -> i32 {
        self.prediction = self.prediction.wrapping_add(i32::from(difference));
        self.prediction.wrapping_mul(self.quantizer)
    }
}

/// How many samples a block becomes, across and down: (8, 8), (4, 4), (2, 2) or
/// (1, 1), or, where its one sample is repeated, (2, 1) or (1, 2).
pub(crate) type Size = (usize, usize);

/// Whether a block of this size is only its mean, the DC value.
pub(crate) fn is_mean(size: Size) -> bool {
    size.0.min(size.1) == 1
}

/// Where the blocks go that come over and over in a [`Strip`]: a component, where in
/// its samples the first one wanted starts, and how far on the next one does.
#[derive(Clone, Copy)]
pub(crate) struct Spot {
    pub(crate) component: usize,
    pub(crate) size: Size,
    pub(crate) start: usize,
    pub(crate) step: usize
}

/// Blocks that follow one another in a row of MCUs: the same few, over and over.
pub(crate) struct Strip<T> {
    pub(crate) blocks: Vec<T>,
    /// How many times they come, and which of these times are wanted.
    pub(crate) count: usize,
    pub(crate) wanted: Range<usize>
}

/// Where a block goes: its number in the row of MCUs, the first of its samples
/// and its component.
#[derive(Clone, Copy)]
pub(super) struct Place {
    pub(super) block: u32,
    pub(super) start: u32,
    pub(super) component: u32
}

/// Where all the blocks of a row of MCUs go. Rows are alike, so that this is
/// worked out once.
pub(crate) struct Layout {
    /// How many blocks there are.
    blocks: usize,
    /// What a kernel takes together: the size of the blocks and their places, in
    /// order. A block that is not wanted, or not needed, is in none.
    groups: Vec<(Size, Vec<Place>)>,
    /// All the blocks, in order.
    parts: Vec<Part>,
    /// Samples from one line of a component to the next.
    strides: [usize; COMPONENTS],
    /// How many samples of each component the blocks reach into.
    ends: [usize; COMPONENTS]
}

/// Blocks that follow one another, up to one of a row of MCUs.
struct Part {
    end: usize,
    /// Those that have no place, but whose DC values the ones after them build
    /// on: every `every`th block from this one on, and its component.
    passed: Vec<(usize, usize)>,
    every: usize,
    /// Whether others have a place.
    has_places: bool
}

impl Layout {
    /// The blocks of `strips`, one after another. `None` in them is one of a
    /// component that is not needed. Those of component `without` are not wanted.
    ///
    /// `None` if the samples are too many to count.
    pub(crate) fn new(
        strips: &[Strip<Option<Spot>>], strides: [usize; COMPONENTS], without: Option<usize>
    ) -> Option<Layout> {
        let (mut groups, mut parts, mut ends) = (Vec::new(), Vec::<Part>::new(), [0; COMPONENTS]);
        let mut blocks = 0_usize;
        for Strip { blocks: spots, count, wanted } in strips {
            let (first, every) = (blocks, spots.len());
            let has_place = |spot: &Spot| Some(spot.component) != without;
            // A group is of one size, and of one component if that is a sample.
            let group = |spot: &Option<Spot>| {
                let Spot { component, size, .. } = spot.filter(has_place)?;
                let kind = (size, is_mean(size).then_some(component));
                Some(groups.iter().position(|(other, _)| *other == kind).unwrap_or_else(|| {
                    groups.push((kind, Vec::new()));
                    groups.len() - 1
                }))
            };
            let into: Vec<_> = spots.iter().map(group).collect();
            for (turn, at) in wanted.clone().enumerate() {
                let own = first.checked_add(at.checked_mul(every)?)?;
                for ((block, spot), into) in (own..).zip(spots).zip(&into) {
                    let (Some(spot), Some(into)) = (spot, *into) else { continue };
                    let Spot { component, size, start, step } = *spot;
                    let start = turn.checked_mul(step)?.checked_add(start)?;
                    let last_line = strides.get(component)?.checked_mul(size.1 - 1)?;
                    let end = start.checked_add(last_line)?.checked_add(size.0)?;
                    ends[component] = end.max(ends[component]);
                    let (block, start) = (u32::try_from(block).ok()?, u32::try_from(start).ok()?);
                    groups[into].1.push(Place { block, start, component: component as u32 });
                }
            }

            let turns = [(wanted.start, false), (wanted.end, true), (*count, false)];
            for (turn, is_wanted) in turns {
                let end = first.checked_add(turn.checked_mul(every)?)?;
                if end <= blocks {
                    continue;
                }
                let is_passed = |spot: &Spot| !(is_wanted && has_place(spot));
                let passed = (first..).zip(spots).filter_map(|(block, spot)| {
                    let spot = spot.filter(is_passed)?;
                    Some((block % every, spot.component))
                });
                let passed: Vec<_> = passed.collect();
                let has_places = is_wanted && into.iter().any(Option::is_some);
                match parts.last_mut() {
                    // With as many blocks as can be a kernel is at its best.
                    Some(last) if last.passed.is_empty() && passed.is_empty() => {
                        last.end = end;
                        last.has_places |= has_places;
                    }
                    _ => parts.push(Part { end, passed, every, has_places })
                }
                blocks = end;
            }
        }
        let groups = groups.into_iter().map(|((size, _), places)| (size, places)).collect();
        Some(Layout { blocks, groups, parts, strides, ends })
    }

    /// How many blocks there are to a row.
    pub(crate) fn blocks(&self) -> usize {
        self.blocks
    }

    /// Turn blocks of a row of MCUs, from its `first`th on, into samples. Their
    /// coefficients are in the file's order, the DC value less the last one's.
    ///
    /// `false` if a DC value is out of all reason. The 8x8 kernels for one block
    /// then differ in how they overflow, and which of them the release takes
    /// depends on how the block is coded: such a file is the release's.
    #[must_use]
    pub(crate) fn transform(
        &self, blocks: &[[i16; 64]], first: usize, planes: &mut [Plane], lists: &mut Lists
    ) -> bool {
        let (mut from, mut reasonable) = (first, true);
        for &Part { end, ref passed, every, has_places } in &self.parts {
            let to = end.min(first + blocks.len());
            if to <= from {
                continue;
            }
            let blocks = &blocks[from - first..to - first];
            for &(block, component) in passed {
                let next = (block + every - from % every) % every;
                let differences = blocks.iter().skip(next).step_by(every);
                let plane = &mut planes[component];
                plane.prediction = differences.fold(plane.prediction, |sum, block| {
                    sum.wrapping_add(i32::from(block[0]))
                });
            }
            if has_places {
                reasonable &= self.transform_part(blocks, from, planes, lists);
            }
            from = to;
        }
        reasonable
    }

    /// The same for blocks of one part.
    fn transform_part(
        &self, blocks: &[[i16; 64]], first: usize, planes: &mut [Plane], lists: &mut Lists
    ) -> bool {
        for (plane, &end) in planes.iter().zip(&self.ends) {
            assert!(end <= plane.samples.len(), "blocks outside their plane");
        }
        // Of each group the places of these blocks, which most often are a row's.
        let before = |places: &[Place], block: usize| match block {
            0 => 0,
            _ if block == self.blocks => places.len(),
            _ => places.partition_point(|place| (place.block as usize) < block)
        };
        let mut work = Work { blocks, first, strides: &self.strides, planes };
        let mut reasonable = true;
        for (size, places) in &self.groups {
            let places = &places[before(places, first)..before(places, first + blocks.len())];
            match size {
                (8, 8) => reasonable &= work.sorted::<8>(places, lists),
                (4, 4) => _ = work.sorted::<4>(places, lists),
                // SAFETY: NEON is part of every target this is built for. The
                // planes were found to hold all that the places reach into.
                (2, 2) => unsafe { quarter(places, &mut work) },
                _ => average(places, &mut work)
            }
        }
        reasonable
    }
}

/// The blocks to transform, and where their samples go.
pub(super) struct Work<'a> {
    pub(super) blocks: &'a [[i16; 64]],
    /// The number in its row of the first of them.
    pub(super) first: usize,
    pub(super) strides: &'a [usize; COMPONENTS],
    pub(super) planes: &'a mut [Plane]
}

impl<'a> Work<'a> {
    #[inline(always)]
    pub(super) fn block(&self, place: Place) -> &'a [i16; 64] {
        &self.blocks[place.block as usize - self.first]
    }

    /// Transform blocks that become `SIDE` by `SIDE` samples, 8 or 4, sorted by
    /// their kind. `false` as [`Layout::transform`] has it.
    fn sorted<const SIDE: usize>(&mut self, places: &[Place], lists: &mut Lists) -> bool {
        let Work { blocks, first, .. } = *self;
        // Blocks that are all of this size are taken as they come.
        let all = places.len() == blocks.len();
        let mut reasonable = true;
        for (at, places) in places.chunks(SORTED).enumerate() {
            let counts = if all {
                lists.sort(blocks[at * SORTED..].iter().zip(places), self.planes)
            } else {
                let block = |place: &Place| &blocks[place.block as usize - first];
                lists.sort(places.iter().map(block).zip(places), self.planes)
            };
            let Lists { kinds, dc } = &*lists;
            // The 4x4 kernels are right for any.
            reasonable &= SIDE == 4 || dc[..places.len()].iter().fold(true, |all, dc| {
                all & (-65536..=64507).contains(dc)
            });
            macro_rules! run {
                ($($kind:literal: $reach:literal, $columns:literal;)+) => {$(
                    const { assert!(REACHES[$kind] == $reach) };
                    let list = &kinds[$kind][..(counts >> (8 * $kind)) as u8 as usize];
                    let list = list.iter().map(|&at| (places[at as usize], dc[at as usize]));
                    // SAFETY: NEON as in `Layout::transform_part`, which also found the
                    // planes to hold what the places reach into.
                    unsafe {
                        match SIDE {
                            8 => run::<$reach>(list, self),
                            _ => half::<$reach, $columns>(list, self)
                        }
                    };
                )+};
            }
            run! {
                0: 1, 1; 1: 3, 2; 2: 10, 4; 3: 15, 5; 4: 21, 6; 5: 28, 7; 6: 43, 8; 7: 64, 8;
            }
        }
        reasonable
    }
}

/// Room to list blocks by their kind, and for their DC values.
pub(crate) struct Lists {
    kinds: [[u8; SORTED + 1]; REACHES.len()],
    dc: [i32; SORTED + 1]
}

impl Lists {
    pub(crate) fn new() -> Lists {
        Lists { kinds: [[0; SORTED + 1]; REACHES.len()], dc: [0; SORTED + 1] }
    }

    /// List blocks by their kind, no more than [`SORTED`] of them, and work out
    /// their DC values. How many there are of each kind is eight bits of what
    /// this gives.
    #[inline(always)]
    fn sort<'a>(
        &mut self, blocks: impl Iterator<Item = (&'a [i16; 64], &'a Place)>,
        planes: &mut [Plane]
    ) -> u64 {
        // In one register: counters in memory would tie each block to the last.
        let mut counts = 0_u64;
        for (at, (block, place)) in blocks.enumerate() {
            self.dc[at & SORTED] = planes[place.component as usize].next_dc(block[0]);
            // SAFETY: NEON is part of every target this is built for.
            let kind = unsafe { kind(block) } % REACHES.len();
            self.kinds[kind][(counts >> (8 * kind)) as u8 as usize] = at as u8;
            counts += 1 << (8 * kind);
        }
        counts
    }
}

/// Eight values from `at` on.
#[inline]
pub(crate) fn load(values: &[i16; 64], at: usize) -> int16x8_t {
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
pub(crate) fn load_bytes(values: &[u8; 16]) -> uint8x16_t {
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
        let Factors::Full(quantization) = &plane.factors else {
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
            transform_one(block, dc, quantization, &mut plane.samples[start..], stride);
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

/// Whether a block with larger values fits 16 bits all the same: each does once
/// it is multiplied by 32, and there are too few to add up to more.
///
/// No weight is over 11363 / 8192, and the DC value's is 1. So with this sum the
/// first pass gives at most 32766, columns 7 and 3 together, or 5 and 1, at most
/// 32767, and the 32-bit sums of the second pass stay under 2^30.
#[cold]
#[inline(never)]
fn fit_as_few(block: &[i16; 64], dc: i32, quantization: &Quantization) -> bool {
    let (mut sum, mut most) = (0, 0);
    for (&value, &to) in block.iter().zip(&UN_ZIGZAG).skip(1) {
        let value = i32::from(value).wrapping_mul(quantization.natural[to]).unsigned_abs();
        (sum, most) = (sum + u64::from(value), value.max(most));
    }
    most <= 1023 && u64::from(dc.unsigned_abs()) * 8192 + sum * 11363 <= 32766 * 2048
}

/// Transform a block with values out of the ordinary, in 32 bits.
#[cold]
#[inline(never)]
fn transform_one(
    block: &[i16; 64], dc: i32, quantization: &Quantization, out: &mut [i16], stride: usize
) {
    let mut coefficients = [0; 64];
    for (&value, &to) in block.iter().zip(&UN_ZIGZAG) {
        coefficients[to] = i32::from(value).wrapping_mul(quantization.natural[to]);
    }
    coefficients[0] = dc;
    let mut samples = [0; 64];
    // SAFETY: NEON is part of every target this is built for, and `samples` has
    // the eight lines of eight that are written.
    unsafe { idct_neon_nonzero(&mut coefficients, &mut samples, 8) };
    for (line, samples) in samples.chunks_exact(8).enumerate() {
        out[line * stride..][..8].copy_from_slice(samples);
    }
}
