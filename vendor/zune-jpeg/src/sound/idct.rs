//! The inverse DCT of the blocks of a row of MCUs (polars-cv vendoring).
//!
//! What [`idct_int`](crate::idct::scalar::idct_int) gives, to the bit, in half the
//! time of the kernels for a block at a time:
//!
//! - **No branch depends on a block.** Blocks are sorted by how far they reach
//!   in the file's (zigzag) order, then the kernel for each of [`REACHES`] runs
//!   over its own list. It leaves out what its reach says is zero.
//! - **16 bits are enough** for coefficients up to [`MOST`] and a DC value up to
//!   [`MOST_DC`] (see `run` in `idct/neon.rs`), and for larger ones while they are
//!   few (see [`fit_as_few`]): the hard edges of text and drawings. Any other block
//!   goes to the kernel for one.
//!
//! The kernels are in `idct/neon.rs`, with `idct_reduced.rs` for the reduced sizes,
//! where a block becomes fewer samples, and in `idct/avx2.rs`.

use alloc::vec::Vec;
use core::ops::Range;

use crate::misc::UN_ZIGZAG;

#[cfg(target_arch = "x86_64")]
#[path = "idct/avx2.rs"]
mod kernels;
#[cfg(target_arch = "aarch64")]
#[path = "idct/neon.rs"]
pub(super) mod kernels;

/// How many places of the file's order the blocks of each kind may use.
const REACHES: [usize; 8] = [1, 3, 10, 15, 21, 28, 43, 64];
/// The largest dequantized AC value, and DC value, that 16 bits do for.
const MOST: u32 = 540;
const MOST_DC: i32 = 4096;
/// Blocks sorted at a time, so that a count of them fits a byte.
const SORTED: usize = 255;
/// The most components of a frame.
pub(crate) const COMPONENTS: usize = 4;

/// A component's quantization table, as the 8x8 kernels want it.
#[repr(C, align(64))]
pub(super) struct Quantization {
    /// In the file's order, times 32 for 8x8 samples: the high half of a sum of the
    /// first pass is then what the pass gives, a sum shifted right by 11.
    scaled: [i16; 64],
    /// In the file's order: `(c * limit + (1 << 14)) >> 15` is not 0 for any
    /// coefficient `c` that dequantizes to more than [`MOST`].
    limits: [i16; 64],
    natural: [i32; 64]
}

impl Quantization {
    /// `bits` are those that the first pass's sums are to be shifted by less than 16.
    fn new(natural: &[i32; 64], bits: u32) -> Quantization {
        let (mut scaled, mut limits) = ([0; 64], [0; 64]);
        for at in 1..64 {
            let value = natural[UN_ZIGZAG[at]];
            scaled[at] = value.wrapping_shl(bits) as i16;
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
    Kernel(kernels::Factors),
    /// A block is a single sample, which is repeated this far on.
    Eighth(usize)
}

#[cfg(target_arch = "aarch64")]
impl Factors {
    #[inline(always)]
    pub(super) fn kernel(&self) -> &kernels::Factors {
        match self {
            Factors::Kernel(factors) => factors,
            Factors::Eighth(_) => unreachable!("a plane is made for what its blocks become")
        }
    }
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
            (8, 8) | (4, 4) | (2, 2) => {
                Factors::Kernel(kernels::Factors::new(size.0, quantization)?)
            }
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
                // SAFETY: the processor has what the kernels are built for, or
                // `decode_sound` would not go on. The planes were found to hold all
                // that the places reach into. The same for the other two.
                (8, 8) => reasonable &= unsafe { work.sorted::<8>(places, lists) },
                // SAFETY: see above.
                (4, 4) => _ = unsafe { work.sorted::<4>(places, lists) },
                // SAFETY: see above.
                (2, 2) => unsafe { kernels::quarter(places, &mut work, lists) },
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
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    pub(super) fn block(&self, place: Place) -> &'a [i16; 64] {
        &self.blocks[place.block as usize - self.first]
    }

    /// Transform blocks that become `SIDE` by `SIDE` samples, sorted by their kind.
    /// `false` as [`Layout::transform`] has it.
    ///
    /// # Safety
    /// All that the places reach into has to be inside the planes.
    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,bmi1,bmi2,lzcnt"))]
    unsafe fn sorted<const SIDE: usize>(&mut self, places: &[Place], lists: &mut Lists) -> bool {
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
            // The kernels for fewer samples are right for any.
            reasonable &= SIDE < 8 || dc[..places.len()].iter().fold(true, |all, dc| {
                all & (-65536..=64507).contains(dc)
            });
            macro_rules! run {
                ($($kind:literal: $reach:literal, $columns:literal;)+) => {$(
                    const { assert!(REACHES[$kind] == $reach) };
                    let list = &kinds[$kind][..(counts >> (8 * $kind)) as u8 as usize];
                    let list = list.iter().map(|&at| (places[at as usize], dc[at as usize]));
                    // SAFETY: the processor as in `Layout::transform_part`, which also
                    // found the planes to hold what the places reach into.
                    unsafe { kernels::transform::<SIDE, $reach, $columns>(list, self) };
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
            // SAFETY: the processor has what the kernels are built for.
            let kind = unsafe { kernels::kind(block) } % REACHES.len();
            self.kinds[kind][(counts >> (8 * kind)) as u8 as usize] = at as u8;
            counts += 1 << (8 * kind);
        }
        counts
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

/// Transform a block with values out of the ordinary to `SIDE` by `SIDE` samples, in
/// 32 bits: with the release's kernel for that size.
#[cold]
#[inline(never)]
fn transform_one<const SIDE: usize>(
    block: &[i16; 64], dc: i32, quantization: &Quantization, out: &mut [i16], stride: usize
) {
    let mut coefficients = [0; 64];
    for (&value, &to) in block.iter().zip(&UN_ZIGZAG) {
        coefficients[to] = i32::from(value).wrapping_mul(quantization.natural[to]);
    }
    coefficients[0] = dc;
    let mut samples = [0; 64];
    kernels::one::<SIDE>(&mut coefficients, &mut samples);
    for (line, samples) in samples.chunks_exact(8).enumerate().take(SIDE) {
        out[line * stride..][..SIDE].copy_from_slice(&samples[..SIDE]);
    }
}

/// Transform blocks of one component to a sample: their mean, which is the DC
/// value.
fn average(places: &[Place], work: &mut Work) {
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
