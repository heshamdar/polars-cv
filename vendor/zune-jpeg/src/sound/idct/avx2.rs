//! The kernels for x86-64 with AVX2 (polars-cv vendoring).
//!
//! Two blocks at a time, one to each 128-bit half of a register, so that nothing
//! crosses from one half to the other. A pass takes its input as **pairs**: rows (or
//! columns) 0 and 4 in one register, 1 and 5, 2 and 6, 3 and 7 in the others, the two
//! values that belong to one column next to each other. That is what the 16-bit
//! multiply-add instruction takes, it leaves every sum in 32 bits, and between the
//! passes only 32-bit pairs need to be transposed.
//!
//! The coefficients go from the file's order into such pairs directly
//! ([`gather`]). Where a kind's reach says that a register of them has none that
//! count, its lookups are left out.
//!
//! The same passes give blocks of 8x8, 4x4 and 2x2 samples: the last two have fewer
//! lines and other weights.

use core::arch::x86_64::*;
use core::ptr;

use super::super::scans::zeros;
use super::{
    fit_as_few, transform_one, Lists, Place, Quantization, Work, COMPONENTS, MOST_DC, REACHES
};
use crate::idct::avx2::idct_avx2_nonzero;
use crate::idct::scalar::{idct_scaled_2x2, idct_scaled_4x4};
use crate::misc::UN_ZIGZAG;

/// What a component's coefficients are multiplied by.
pub(in super::super) struct Factors(Quantization);

impl Factors {
    /// For blocks that become `side` by `side` samples.
    pub(super) fn new(side: usize, quantization: &[i32; 64]) -> Option<Factors> {
        // A first pass's sums have 11 bits of fraction to lose, 12 or 13.
        let bits = match side {
            8 => 16 - 11,
            4 => 16 - 12,
            _ => 16 - 13
        };
        Some(Factors(Quantization::new(quantization, bits)))
    }
}

/// The release's kernel for one block.
pub(super) fn one<const SIDE: usize>(coefficients: &mut [i32; 64], samples: &mut [i16; 64]) {
    match SIDE {
        // SAFETY: the processor has AVX2, or `decode_sound` would not go on, and
        // `samples` has the eight lines of eight that are written.
        8 => unsafe { idct_avx2_nonzero(coefficients, samples, 8) },
        4 => idct_scaled_4x4(coefficients, samples, 8),
        _ => idct_scaled_2x2(coefficients, samples, 8)
    }
}

/// The kind of a block by the last place of it that is not 0.
static KINDS: [u8; 64] = {
    let mut kinds = [0; 64];
    let (mut place, mut kind) = (0, 0);
    while place < 64 {
        if place >= REACHES[kind] {
            kind += 1;
        }
        kinds[place] = kind as u8;
        place += 1;
    }
    kinds
};

/// How far a block's AC values reach, as an index into [`REACHES`].
#[inline]
#[target_feature(enable = "avx2,lzcnt")]
pub(super) fn kind(block: &[i16; 64]) -> usize {
    // The DC value's bit is set, whatever that is: it is kind 0's one place.
    let last = 63 - (!zeros(block) | 1).leading_zeros();
    usize::from(KINDS[last as usize & 63])
}

/// A pair of weights as [`_mm256_madd_epi16`] takes them.
#[inline]
#[target_feature(enable = "avx2")]
fn weights(first: i16, second: i16) -> __m256i {
    _mm256_set1_epi32(i32::from(second) << 16 | i32::from(first) & 0xffff)
}

/// `first` of each pair's first value and `second` of its second.
#[inline]
#[target_feature(enable = "avx2")]
fn weigh(pairs: __m256i, first: i16, second: i16) -> __m256i {
    _mm256_madd_epi16(pairs, weights(first, second))
}

/// Values 0 and 4, 1 and 5, 2 and 6, 3 and 7 of four lines in either half.
type Pairs = [__m256i; 4];

/// The sums of a pass that gives eight values, with 13 bits of fraction. `start` is
/// added to each.
#[inline]
#[target_feature(enable = "avx2")]
fn eight([p04, p15, p26, p37]: Pairs, start: __m256i) -> [__m256i; 8] {
    let add = |a, b| _mm256_add_epi32(a, b);
    let sub = |a, b| _mm256_sub_epi32(a, b);
    let (sum, difference) =
        (add(weigh(p04, 8192, 8192), start), add(weigh(p04, 8192, -8192), start));
    let (outer, inner) = (weigh(p26, 10703, 4433), weigh(p26, 4433, -10704));
    let even = [add(sum, outer), add(difference, inner), sub(difference, inner), sub(sum, outer)];
    let odd = [
        add(weigh(p15, 11363, 6437), weigh(p37, 9633, 2260)),
        add(weigh(p15, 9633, -11362), weigh(p37, -2259, -6436)),
        add(weigh(p15, 6437, 2261), weigh(p37, -11362, 9633)),
        add(weigh(p15, 2260, 9633), weigh(p37, -6436, -11363))
    ];
    [
        add(even[0], odd[0]),
        add(even[1], odd[1]),
        add(even[2], odd[2]),
        add(even[3], odd[3]),
        sub(even[3], odd[3]),
        sub(even[2], odd[2]),
        sub(even[1], odd[1]),
        sub(even[0], odd[0])
    ]
}

/// The same for four values, with 14 bits of fraction: the weights are
/// [`HALF_WEIGHTS`](crate::idct::scalar::HALF_WEIGHTS).
#[inline]
#[target_feature(enable = "avx2")]
fn four([p04, p15, p26, p37]: Pairs, start: __m256i) -> [__m256i; 4] {
    let add = |a, b| _mm256_add_epi32(a, b);
    let sub = |a, b| _mm256_sub_epi32(a, b);
    let (first, second) = (add(weigh(p04, 16384, 0), start), weigh(p26, 15137, -6270));
    let (outer, inner) = (add(first, second), sub(first, second));
    let odd_outer = add(weigh(p15, 20995, -4926), weigh(p37, 7373, -4176));
    let odd_inner = add(weigh(p15, 8697, 11893), weigh(p37, -17799, -1730));
    [add(outer, odd_outer), add(inner, odd_inner), sub(inner, odd_inner), sub(outer, odd_outer)]
}

/// The same for two values, with 15 bits of fraction: the weights are
/// [`QUARTER_WEIGHTS`](crate::idct::scalar::QUARTER_WEIGHTS).
#[inline]
#[target_feature(enable = "avx2")]
fn two([p04, p15, _, p37]: Pairs, start: __m256i) -> [__m256i; 2] {
    // The first value times 2^15, which is one more than a weight can be.
    let first = _mm256_srai_epi32::<1>(_mm256_slli_epi32::<16>(p04));
    let even = _mm256_add_epi32(first, start);
    let odd = _mm256_add_epi32(weigh(p15, 29692, 6967), weigh(p37, -10426, -5906));
    [_mm256_add_epi32(even, odd), _mm256_sub_epi32(even, odd)]
}

/// The high halves of the sums of columns 0 to 3 and 4 to 7 of a line, as the pairs
/// 0 and 4, 1 and 5, 2 and 6, 3 and 7.
#[inline]
#[target_feature(enable = "avx2")]
fn high(low: __m256i, high: __m256i) -> __m256i {
    _mm256_blend_epi16::<0b1010_1010>(_mm256_srli_epi32::<16>(low), high)
}

/// Four lines of pairs as the [`Pairs`] of the pass across them.
#[inline]
#[target_feature(enable = "avx2")]
fn turn([a, b, c, d]: [__m256i; 4]) -> Pairs {
    let (ab, cd) = (_mm256_unpacklo_epi32(a, b), _mm256_unpacklo_epi32(c, d));
    let (ab_high, cd_high) = (_mm256_unpackhi_epi32(a, b), _mm256_unpackhi_epi32(c, d));
    [
        _mm256_unpacklo_epi64(ab, cd),
        _mm256_unpackhi_epi64(ab, cd),
        _mm256_unpacklo_epi64(ab_high, cd_high),
        _mm256_unpackhi_epi64(ab_high, cd_high)
    ]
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

/// The place of value `at` of register `register` of [`gather`]: of rows `register /
/// 2` and four more, in columns 0 to 3 or, in an odd register, 4 to 7.
const fn place(register: usize, at: usize) -> usize {
    PLACE[(register / 2 + at % 2 * 4) * 8 + register % 2 * 4 + at / 2]
}

/// The lookups that take a register's values from each eight places of the file's
/// order, in both halves alike.
static GATHER: [[[u8; 32]; 8]; 8] = {
    let mut gather = [[[0x80; 32]; 8]; 8];
    let mut at = 0;
    while at < 8 * 8 * 2 {
        let (register, value, half) = (at / 16, at / 2 % 8, at % 2);
        let place = place(register, value);
        let to = half * 16 + value * 2;
        gather[register][place / 8][to] = (place % 8 * 2) as u8;
        gather[register][place / 8][to + 1] = (place % 8 * 2 + 1) as u8;
        at += 1;
    }
    gather
};

/// Whether a register has a value of the eight places from `8 * source` on that is
/// in reach. The DC value is not one: it comes another way.
const fn takes(register: usize, source: usize, reach: usize) -> bool {
    let mut at = 0;
    while at < 8 {
        let place = place(register, at);
        if place / 8 == source && place < reach && place > 0 {
            return true;
        }
        at += 1;
    }
    false
}

/// The coefficients, in the file's order, as the [`Pairs`] of columns 0 to 3 and of
/// columns 4 to 7.
#[inline]
#[target_feature(enable = "avx2")]
fn gather<const REACH: usize>(values: &[__m256i; 8]) -> [Pairs; 2] {
    macro_rules! register {
        ($register:literal) => {{
            let mut all = _mm256_setzero_si256();
            macro_rules! add {
                ($source:literal) => {
                    if const { takes($register, $source, REACH) } {
                        // SAFETY: a table of 32 bytes is read.
                        let table = unsafe {
                            _mm256_loadu_si256(GATHER[$register][$source].as_ptr().cast())
                        };
                        let own = _mm256_shuffle_epi8(values[$source], table);
                        all = _mm256_or_si256(all, own);
                    }
                };
            }
            add!(0);
            add!(1);
            add!(2);
            add!(3);
            add!(4);
            add!(5);
            add!(6);
            add!(7);
            all
        }};
    }
    [
        [register!(0), register!(2), register!(4), register!(6)],
        [register!(1), register!(3), register!(5), register!(7)]
    ]
}

/// A block to transform: its coefficients, its DC value and where its samples go.
#[derive(Clone, Copy)]
struct Task<'a> {
    block: &'a [i16; 64],
    dc: i32,
    quantization: *const Quantization,
    out: *mut i16,
    stride: usize
}

/// Eight values of one block and of another.
#[inline]
#[target_feature(enable = "avx2")]
fn load([one, other]: [&[i16; 64]; 2], at: usize) -> __m256i {
    let (one, other) = (&one[at..at + 8], &other[at..at + 8]);
    // SAFETY: eight values are read of each, which it has.
    unsafe {
        let one = _mm256_castsi128_si256(_mm_loadu_si128(one.as_ptr().cast()));
        _mm256_inserti128_si256::<1>(one, _mm_loadu_si128(other.as_ptr().cast()))
    }
}

/// Transform two blocks of a kind to `SIDE` by `SIDE` samples: 8, 4 or 2. `false`,
/// and nothing done, if `CHECKED` and a value of either is too large for 16 bits.
///
/// Those that are not fit, as `run` of the ARM kernels explains: with `|AC| <= 540`
/// and `|DC| <= 4096` no value between the passes is over 30365. The weights of
/// smaller blocks come to less: 14.4 together for rows 1 to 7 with four lines, 6.5
/// with two, and 4 for the DC value, so that it is at most 24146 there.
///
/// # Safety
/// For either block `SIDE` lines of as many samples from `out` on, a stride apart,
/// have to be there to be written, and its quantization to be read.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn pair<const SIDE: usize, const REACH: usize, const CHECKED: bool>(
    tasks: [Task; 2]
) -> bool {
    let blocks = tasks.map(|task| task.block);
    // SAFETY: the caller says that they are there.
    let quantization = tasks.map(|task| unsafe { &*task.quantization });

    // The coefficients with the bits of fraction that make the first pass's result
    // the high half of a sum, and whether one is over the limit.
    let mut values = [_mm256_setzero_si256(); 8];
    let mut over = _mm256_setzero_si256();
    for (at, value) in values.iter_mut().enumerate().take(REACH.div_ceil(8)) {
        let coefficients = load(blocks, at * 8);
        if CHECKED {
            let limits = load(quantization.map(|quantization| &quantization.limits), at * 8);
            over = _mm256_or_si256(over, _mm256_mulhrs_epi16(coefficients, limits));
        }
        let scaled = load(quantization.map(|quantization| &quantization.scaled), at * 8);
        *value = _mm256_mullo_epi16(coefficients, scaled);
    }
    if CHECKED {
        let is_large = |dc: i32| dc.wrapping_add(MOST_DC) as u32 > 2 * MOST_DC as u32;
        if _mm256_testz_si256(over, over) == 0 || is_large(tasks[0].dc) || is_large(tasks[1].dc) {
            return false;
        }
    }

    let [left, right] = gather::<REACH>(&values);
    let round = _mm256_set1_epi32(1 << 15);
    let dc = |task: Task| _mm_cvtsi32_si128(task.dc.wrapping_shl(18));
    let dc =
        _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(dc(tasks[0])), dc(tasks[1]));
    let with_dc = _mm256_add_epi32(round, dc);
    // 128, and the rounding of all the bits of fraction there are in the end.
    let last = SHIFT[SIDE.ilog2() as usize];
    let start = _mm256_set1_epi32((128 << (16 + last)) + (1 << (15 + last)));

    let store = |line: usize, samples: __m256i| {
        let (one, other) =
            (_mm256_castsi256_si128(samples), _mm256_extracti128_si256::<1>(samples));
        // SAFETY: a line of either block, says the caller.
        unsafe {
            let [one_out, other_out] = tasks.map(|task| task.out.add(line * task.stride));
            match SIDE {
                8 => {
                    _mm_storeu_si128(one_out.cast(), one);
                    _mm_storeu_si128(other_out.cast(), other);
                }
                4 => {
                    _mm_storel_epi64(one_out.cast(), one);
                    _mm_storel_epi64(other_out.cast(), other);
                }
                _ => {
                    one_out.cast::<i32>().write_unaligned(_mm_cvtsi128_si32(one));
                    other_out.cast::<i32>().write_unaligned(_mm_cvtsi128_si32(other));
                }
            }
        }
    };
    let clamp = |values| {
        let values = _mm256_max_epi16(values, _mm256_setzero_si256());
        _mm256_min_epi16(values, _mm256_set1_epi16(255))
    };
    match SIDE {
        8 => {
            let (left, right) = (eight(left, with_dc), eight(right, round));
            let line = |line: usize| high(left[line], right[line]);
            let upper = eight(turn([line(0), line(1), line(2), line(3)]), start);
            let lower = eight(turn([line(4), line(5), line(6), line(7)]), start);
            // Column by column, lines 0 4 1 5 2 6 3 7, and two of them to a register
            // as bytes.
            let column = |at: usize| _mm256_srai_epi16::<2>(high(upper[at], lower[at]));
            let columns = |a, b| _mm256_packus_epi16(column(a), column(b));
            let (c04, c15, c26, c37) = (columns(0, 4), columns(1, 5), columns(2, 6), columns(3, 7));
            let (c01, c45) = (_mm256_unpacklo_epi8(c04, c15), _mm256_unpackhi_epi8(c04, c15));
            let (c23, c67) = (_mm256_unpacklo_epi8(c26, c37), _mm256_unpackhi_epi8(c26, c37));
            let (c0123, c0123_on) =
                (_mm256_unpacklo_epi16(c01, c23), _mm256_unpackhi_epi16(c01, c23));
            let (c4567, c4567_on) =
                (_mm256_unpacklo_epi16(c45, c67), _mm256_unpackhi_epi16(c45, c67));
            let lines = [
                _mm256_unpacklo_epi32(c0123, c4567),
                _mm256_unpackhi_epi32(c0123, c4567),
                _mm256_unpacklo_epi32(c0123_on, c4567_on),
                _mm256_unpackhi_epi32(c0123_on, c4567_on)
            ];
            let zero = _mm256_setzero_si256();
            for (line, samples) in lines.into_iter().enumerate() {
                store(line, _mm256_unpacklo_epi8(samples, zero));
                store(line + 4, _mm256_unpackhi_epi8(samples, zero));
            }
        }
        4 => {
            let (left, right) = (four(left, with_dc), four(right, round));
            let line = |line: usize| high(left[line], right[line]);
            let [a, b, c, d] = four(turn([line(0), line(1), line(2), line(3)]), start);
            let (ab, cd) = (high(a, b), high(c, d));
            for (at, two) in
                [_mm256_unpacklo_epi32(ab, cd), _mm256_unpackhi_epi32(ab, cd)].into_iter().enumerate()
            {
                let samples = clamp(_mm256_srai_epi16::<3>(two));
                store(at * 2, samples);
                store(at * 2 + 1, _mm256_unpackhi_epi64(samples, samples));
            }
        }
        _ => {
            let (left, right) = (two(left, with_dc), two(right, round));
            let line = |line: usize| high(left[line], right[line]);
            let [a, b] = two(turn([line(0), line(1), line(0), line(1)]), start);
            let samples = clamp(_mm256_srai_epi16::<4>(high(a, b)));
            store(0, samples);
            store(1, _mm256_srli_si256::<4>(samples));
        }
    }
    true
}

/// How far the high halves of the second pass's sums are still to be shifted, for
/// blocks of 1, 2, 4 and 8 samples to a side.
const SHIFT: [u32; 4] = [0, 4, 3, 2];

/// Transform a block with the release's kernel.
///
/// # Safety
/// As for [`pair`].
unsafe fn alone<const SIDE: usize>(Task { block, dc, quantization, out, stride }: Task) {
    // SAFETY: the caller says that both are there.
    unsafe {
        let out = core::slice::from_raw_parts_mut(out, (SIDE - 1) * stride + SIDE);
        transform_one::<SIDE>(block, dc, &*quantization, out, stride);
    }
}

/// Transform the blocks of one kind, listed with their DC values, to `SIDE` by
/// `SIDE` samples each.
///
/// # Safety
/// For every block listed, `SIDE` lines of as many samples from its place on, a
/// stride apart, have to lie inside its component's samples.
#[inline(never)]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn transform<const SIDE: usize, const REACH: usize, const COLUMNS: usize>(
    mut list: impl Iterator<Item = (Place, i32)>, work: &mut Work
) {
    // Where each component's samples are and what it is multiplied by: once, so that no
    // plane is borrowed anew while a block's pointers into it are in use.
    let mut components = [(ptr::null_mut(), ptr::null(), 0); COMPONENTS];
    for (component, (plane, &stride)) in
        components.iter_mut().zip(work.planes.iter_mut().zip(work.strides))
    {
        let samples = plane.samples.as_mut_ptr();
        if let super::Factors::Kernel(Factors(quantization)) = &plane.factors {
            *component = (samples, ptr::from_ref(quantization), stride);
        }
    }
    let (blocks, first) = (work.blocks, work.first);
    let mut task = |(place, dc): (Place, i32)| {
        let (samples, quantization, stride) = components[place.component as usize];
        assert!(!quantization.is_null(), "a plane is made for what its blocks become");
        let block = &blocks[place.block as usize - first];
        // SAFETY: inside the samples, says the caller.
        let out = unsafe { samples.add(place.start as usize) };
        Task { block, dc, quantization, out, stride }
    };
    while let Some(one) = list.next().map(&mut task) {
        if REACH == 1 {
            // Beyond these the sums of the release's two passes, which are `dc << 15`
            // for a side of 8 and twice that for half the side, wrap around.
            let side = SIDE as i32;
            if !(-8192 * side..=8192 * side - 1029).contains(&one.dc) {
                // SAFETY: as below.
                unsafe { alone::<SIDE>(one) };
                continue;
            }
            let sample = (one.dc.wrapping_add(128 * 8 + 4) >> 3).clamp(0, 255) as i16;
            for line in 0..SIDE {
                // SAFETY: a line of the block, says the caller.
                unsafe {
                    let out = one.out.add(line * one.stride);
                    core::slice::from_raw_parts_mut(out, SIDE).fill(sample);
                }
            }
            continue;
        }
        // The last one of an odd number is done twice.
        let tasks = [one, list.next().map_or(one, &mut task)];
        // SAFETY: the caller's again. The quantizations are the planes', which are
        // not changed here.
        unsafe {
            if pair::<SIDE, REACH, true>(tasks) {
                continue;
            }
            for task in tasks {
                if fit_as_few(task.block, task.dc, &*task.quantization) {
                    pair::<SIDE, REACH, false>([task; 2]);
                } else {
                    alone::<SIDE>(task);
                }
            }
        }
    }
}

/// Transform blocks to 2x2 samples.
///
/// # Safety
/// As for [`transform`].
pub(super) unsafe fn quarter(places: &[Place], work: &mut Work, lists: &mut Lists) {
    // SAFETY: the caller's. The kernels for so few samples are right for any DC value.
    _ = unsafe { work.sorted::<2>(places, lists) };
}
