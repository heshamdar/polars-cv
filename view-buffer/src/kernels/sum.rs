//! Sums in f64, vectorised with the bits of adding one element after
//! another: what every mean and standard deviation starts from.
//!
//! A float sum depends on its order, and the order the engine promises is
//! the elements' own. One addition waiting on the one before is also the
//! slowest way to add, so a sum is taken a block at a time in integers, which
//! add in any order, wherever that can be *proved* to be the in-order sum,
//! and one by one everywhere else:
//!
//! - integers of at most 32 bits add exactly while no partial sum passes
//!   2^53 ([`exact_sum`]), so their order does not matter;
//! - other terms are rounded as the in-order sum rounds them, after which
//!   they too are integers ([`unit_sum`]), an 8-bit type's once per value
//!   ([`counted_sum`]).

use crate::core::convert::CastFrom;
use crate::core::dispatch::{dispatch, SimdKernel};
use crate::core::dtype::{DType, ViewType};
use crate::core::order::Ranked;
use crate::core::strided::RunSink;
use crate::kernels::counts::Counts;

/// What a sum over nothing holds: `f64`'s `Sum` identity, so a sum carried
/// from run to run adds exactly what one `sum()` over the elements would.
pub(crate) const SUM_START: f64 = -0.0;

/// What a sum adds for each element.
pub(crate) trait Term<T>: Copy + Send {
    /// No term is below zero, so a block's sum also bounds its partial sums.
    const NON_NEGATIVE: bool;
    /// The term of `x`. `#[inline(always)]`: it is compiled into each
    /// dispatched build.
    fn of(self, x: T) -> f64;
}

/// The element itself.
#[derive(Clone, Copy)]
pub(crate) struct Value;

/// The square of the element's distance from a mean.
#[derive(Clone, Copy)]
pub(crate) struct SquaredFrom(pub(crate) f64);

/// A term of the element read as f32, as the element-wise engine reads it.
#[derive(Clone, Copy)]
pub(crate) struct AsF32<M>(pub(crate) M);

impl<T> Term<T> for Value
where
    f64: CastFrom<T>,
{
    const NON_NEGATIVE: bool = false;
    #[inline(always)]
    fn of(self, x: T) -> f64 {
        f64::cast_from(x)
    }
}

impl<T> Term<T> for SquaredFrom
where
    f64: CastFrom<T>,
{
    const NON_NEGATIVE: bool = true;
    #[inline(always)]
    fn of(self, x: T) -> f64 {
        let d = f64::cast_from(x) - self.0;
        d * d
    }
}

impl<T, M: Term<f32>> Term<T> for AsF32<M>
where
    f32: CastFrom<T>,
{
    const NON_NEGATIVE: bool = M::NON_NEGATIVE;
    #[inline(always)]
    fn of(self, x: T) -> f64 {
        self.0.of(f32::cast_from(x))
    }
}

/// `start` with each of `values` added to it in turn.
pub(crate) fn sum<T: ViewType>(start: f64, values: &[T]) -> f64
where
    f64: CastFrom<T>,
    i64: CastFrom<T>,
{
    let [sum] = dispatch(Values { start, values });
    sum
}

/// `start` with `term` of each of `values` added to it in turn.
pub(crate) fn sum_terms<T: Ranked, M: Term<T>>(start: f64, values: &[T], term: M) -> f64 {
    let [sum] = dispatch(Terms {
        start,
        values,
        term,
    });
    sum
}

/// [`sum`], compiled into the caller: for a kernel that is dispatched itself.
#[inline(always)]
pub(crate) fn sum_inline<T: ViewType>(start: f64, values: &[T]) -> f64
where
    f64: CastFrom<T>,
    i64: CastFrom<T>,
{
    if largest(T::DTYPE).is_none() {
        return one_nan(in_order(start, values, Value));
    }
    let mut sum = start;
    for chunk in values.chunks(NARROW_CHUNK) {
        sum = match exact_sum(sum, chunk) {
            Some(sum) => sum,
            None => in_order(sum, chunk, Value),
        };
    }
    one_nan(sum)
}

/// [`sum_terms`], compiled into the caller: for a kernel that is dispatched
/// itself.
#[inline(always)]
pub(crate) fn sum_terms_inline<T: Ranked, M: Term<T>>(start: f64, values: &[T], term: M) -> f64 {
    if T::DOMAIN != 256 {
        return one_nan(in_order(start, values, term));
    }
    let mut sum = start;
    for (i, chunk) in values.chunks(COUNTED).enumerate() {
        // Counting is for a sum that stays in its power of two (`unit_sum`):
        // where the chunk, adding twice what each before it did, would take
        // it out, it is not tried. The first has nothing to go by.
        let next = sum + 2.0 * (sum - start) / i as f64;
        let counted = if power_of_two(next) == power_of_two(sum) {
            counted_sum(sum, chunk, term)
        } else {
            None
        };
        sum = counted.unwrap_or_else(|| in_order(sum, chunk, term));
    }
    one_nan(sum)
}

#[derive(Clone)]
struct Values<'a, T> {
    start: f64,
    values: &'a [T],
}

impl<T: ViewType> SimdKernel for Values<'_, T>
where
    f64: CastFrom<T>,
    i64: CastFrom<T>,
{
    type Output = [f64; 1];

    #[inline(always)]
    fn run(self) -> [f64; 1] {
        [sum_inline(self.start, self.values)]
    }
}

#[derive(Clone)]
struct Terms<'a, T, M> {
    start: f64,
    values: &'a [T],
    term: M,
}

impl<T: Ranked, M: Term<T>> SimdKernel for Terms<'_, T, M> {
    type Output = [f64; 1];

    #[inline(always)]
    fn run(self) -> [f64; 1] {
        [sum_terms_inline(self.start, self.values, self.term)]
    }
}

/// `total`, any NaN as `f64::NAN`: which of two NaNs an addition keeps is
/// the order the compiler gave the operands, which differs between builds.
#[inline(always)]
pub(crate) fn one_nan(total: f64) -> f64 {
    if total.is_nan() {
        f64::NAN
    } else {
        total
    }
}

/// Whether `dtype` is an integer of 8 or 16 bits, [`NARROW_CHUNK`] of which
/// add up in an i32.
pub(crate) const fn is_narrow(dtype: DType) -> bool {
    matches!(dtype, DType::U8 | DType::I8 | DType::U16 | DType::I16)
}

/// The most 8/16-bit integers an i32 adds up without overflow:
/// `2^15 · 65535 < 2^31`.
pub(crate) const NARROW_CHUNK: usize = 1 << 15;

/// What no value of an integer `dtype` of at most 32 bits passes in size;
/// `None` for the others, whose sums are not [`exact_sum`]'s.
const fn largest(dtype: DType) -> Option<f64> {
    match dtype {
        DType::U8 | DType::I8 | DType::U16 | DType::I16 => Some(65_536.0),
        DType::U32 | DType::I32 => Some(4_294_967_296.0),
        DType::U64 | DType::I64 | DType::F32 | DType::F64 => None,
    }
}

/// `start` plus the sum of `chunk` (at most [`NARROW_CHUNK`] integers of at
/// most 32 bits, `start` an integer), when every partial sum is an integer
/// of at most 2^53: f64 holds each exactly, so no addition rounds and the
/// order is of no account. `None` when that cannot be told, or for another
/// dtype.
#[inline(always)]
fn exact_sum<T: ViewType>(start: f64, chunk: &[T]) -> Option<f64>
where
    i64: CastFrom<T>,
{
    const EXACT: f64 = 9_007_199_254_740_992.0; // 2^53
    if start.abs() + chunk.len() as f64 * largest(T::DTYPE)? > EXACT {
        return None;
    }
    let mut total = 0i64;
    if is_narrow(T::DTYPE) {
        let mut narrow = 0i32;
        for &x in chunk {
            narrow += i64::cast_from(x) as i32;
        }
        total += i64::from(narrow);
    } else {
        for &x in chunk {
            total += i64::cast_from(x);
        }
    }
    Some(start + total as f64)
}

/// Terms counted in units at a time ([`unit_sum`]).
const BLOCK: usize = 256;

/// The blocks a fresh sum adds in order before it tries [`unit_sum`], which
/// needs a sum much larger than its terms. A short line is over before then.
const HEAD: usize = 4;

/// The most blocks added in order between two tries.
const MAX_WAIT: usize = 64;

/// `start` with `term` of each value added to it in turn.
///
/// A block [`unit_sum`] refuses is added in order, and the next try waits
/// twice as long as the one before it: the sum of an image's values passes a
/// power of two in a block or two, but values around zero (a normalized
/// image) keep the sum near it, where every try is wasted.
#[inline(always)]
fn in_order<T: Copy, M: Term<T>>(start: f64, values: &[T], term: M) -> f64 {
    let one_by_one = |sum, values: &[T]| values.iter().fold(sum, |sum, &x| sum + term.of(x));
    let (blocks, rest) = values.as_chunks::<BLOCK>();
    let mut sum = start;
    let (mut wait, mut next_wait) = (if start == 0.0 { HEAD } else { 0 }, 1);
    for block in blocks {
        if wait == 0 {
            if let Some(added) = unit_sum(sum, block.iter().map(|&x| (x, 1)), BLOCK, term) {
                (sum, next_wait) = (added, 1);
                continue;
            }
            (wait, next_wait) = (next_wait, (next_wait * 2).min(MAX_WAIT));
        } else {
            wait -= 1;
        }
        sum = one_by_one(sum, block);
    }
    one_by_one(sum, rest)
}

/// The 8-bit elements whose terms are counted by value at a time.
const COUNTED: usize = 1 << 12;

/// The power of two at or below `|x|`: 0 below the least normal one, and
/// infinite for an infinity or a NaN.
#[inline(always)]
fn power_of_two(x: f64) -> f64 {
    f64::from_bits(x.to_bits() & 0x7FF0_0000_0000_0000)
}

/// [`unit_sum`] of an 8-bit type's `chunk`, each value's term taken once and
/// as many times as the value occurs.
#[inline(always)]
fn counted_sum<T: Ranked, M: Term<T>>(start: f64, chunk: &[T], term: M) -> Option<f64> {
    if start == 0.0 || chunk.len() < COUNTED / 4 {
        return None; // Refused anyway, or fewer than pay for the counters.
    }
    let mut counts = Counts::<T>::new(1);
    counts.take(chunk);
    let of_value = counts.per_channel().swap_remove(0);
    let counted = of_value.iter().enumerate().filter(|&(_, &n)| n > 0);
    let terms = counted.map(|(rank, &n)| (T::of_rank(rank), i64::from(n)));
    unit_sum(start, terms, chunk.len(), term)
}

/// `start` with `term` of `count` values added to it in turn, counted in
/// integers; `None` when the two cannot be shown to be the same bits. The
/// values come with how many times each occurs, in any order.
///
/// Say `|start|` is in `[2^k, 2^(k+1))`, where f64s are one unit,
/// `2^(k-52)`, apart. While the running sum stays inside that range it is a
/// whole number of units, and adding a term rounds the term to a whole
/// number of units: the same number whatever the running sum is, unless the
/// term lies halfway between two (then the even *sum* wins). So the sum is
/// `start` plus the terms' units, and integers add up in any order.
///
/// A term's units are read off the bits of `term + 1.5 · 2^k`, which rounds
/// it the same way (consecutive f64s are consecutive integers). That holds
/// for a term below `2^(k-1)`; any other, an infinity and a NaN included,
/// reads as `2^51` units or more. The sum is refused when a term is
/// halfway, when a term has `limit` units (below it no sum here overflows),
/// and when the terms' magnitudes together (`size`) could take the running
/// sum out of its range. Under a `start` of zero, or too small to have a
/// unit, every term reads as halfway.
#[inline(always)]
fn unit_sum<T, M: Term<T>>(
    start: f64,
    values: impl Iterator<Item = (T, i64)>,
    count: usize,
    term: M,
) -> Option<f64> {
    let limit = (1 << 51) / count as u64;
    let floor = power_of_two(start); // 2^k
    let unit = floor * f64::EPSILON;
    let (anchor, half) = (1.5 * floor, 0.5 * unit);
    let (mut sum, mut size, mut magnitudes, mut halfway) = (0i64, 0u64, 0u64, false);
    for (x, times) in values {
        let t = term.of(x);
        let anchored = t + anchor;
        let units = (anchored.to_bits() as i64).wrapping_sub(anchor.to_bits() as i64);
        halfway |= (t - (anchored - anchor)).abs() == half;
        sum = sum.wrapping_add(units.wrapping_mul(times));
        if M::NON_NEGATIVE {
            magnitudes |= units as u64;
        } else {
            magnitudes |= units.unsigned_abs();
            size = size.wrapping_add(units.unsigned_abs().wrapping_mul(times as u64));
        }
    }
    if M::NON_NEGATIVE {
        size = sum as u64;
    }
    let from = (start.abs() / unit) as u64;
    let proved = !halfway && magnitudes < limit && from > (1 << 52) + size && from + size < 1 << 53;
    proved.then_some(start + sum as f64 * unit)
}

/// `(Σx, Σx²)` of 8/16-bit integers, exactly.
pub(crate) fn exact_moments<T: ViewType>(values: &[T]) -> (i128, i128)
where
    i64: CastFrom<T>,
{
    // As many squares below 2^32 as an i64 adds up.
    const CHUNK: usize = 1 << 30;
    let (mut sum, mut squares) = (0i128, 0i128);
    for values in values.chunks(CHUNK) {
        let [s, q] = dispatch(Moments { values });
        sum += i128::from(s);
        squares += i128::from(q);
    }
    (sum, squares)
}

#[derive(Clone)]
struct Moments<'a, T> {
    values: &'a [T],
}

impl<T: ViewType> SimdKernel for Moments<'_, T>
where
    i64: CastFrom<T>,
{
    type Output = [i64; 2];

    #[inline(always)]
    fn run(self) -> [i64; 2] {
        debug_assert!(is_narrow(T::DTYPE));
        let (mut sum, mut squares) = (0i64, 0i64);
        for chunk in self.values.chunks(NARROW_CHUNK) {
            let mut narrow = 0i32;
            for &x in chunk {
                let x = i64::cast_from(x) as i32;
                narrow += x;
                // Below 2^32: at most 65535².
                let x = x.unsigned_abs();
                squares += i64::from(x * x);
            }
            sum += i64::from(narrow);
        }
        [sum, squares]
    }
}

#[cfg(test)]
mod tests {
    //! Every sum against one addition after another, bit for bit.

    use super::*;
    use crate::core::dtype::with_dtype;

    /// The oracle: `f64`'s own `Sum`, element by element.
    fn one_by_one<T: Copy, M: Term<T>>(start: f64, values: &[T], term: M) -> f64 {
        values.iter().fold(start, |sum, &x| sum + term.of(x))
    }

    /// [`unit_sum`] of a block, as [`in_order`] asks for it.
    fn of_block(start: f64, block: &[f64; BLOCK], term: impl Term<f64>) -> Option<f64> {
        unit_sum(start, block.iter().map(|&x| (x, 1)), BLOCK, term)
    }

    /// The same bits, or both NaN (which of several NaNs an addition keeps
    /// is the processor's choice).
    fn assert_same(got: f64, want: f64, case: &str) {
        assert!(
            got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan()),
            "{case}: {got:e} ({:x}) is not {want:e} ({:x})",
            got.to_bits(),
            want.to_bits()
        );
    }

    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            self.0 >> 20
        }
        /// In `[0, 1)`, 24 bits.
        fn unit(&mut self) -> f64 {
            (self.next() & 0xFF_FFFF) as f64 / 16_777_216.0
        }
    }

    /// Value sets by name: what images hold (levels, noise, values around
    /// zero, large offsets), and what a proof could get wrong (halfway
    /// terms, huge and tiny ranges, specials).
    fn sets(n: usize, seed: u64) -> Vec<(&'static str, Vec<f64>)> {
        let mut rng = Rng(seed | 1);
        let mut make = |f: &mut dyn FnMut(&mut Rng, usize) -> f64| -> Vec<f64> {
            (0..n).map(|i| f(&mut rng, i)).collect()
        };
        let mut special = make(&mut |r, _| r.unit());
        for (i, v) in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY]
            .into_iter()
            .enumerate()
        {
            if n > 3 {
                special[(i * 7 + n / 2) % n] = v;
            }
        }
        vec![
            ("levels", make(&mut |r, _| (r.next() % 256) as f64)),
            (
                "unit levels",
                make(&mut |r, _| (r.next() % 256) as f64 / 255.0),
            ),
            ("noise", make(&mut |r, _| r.unit() * 255.0)),
            ("around zero", make(&mut |r, _| r.unit() * 2.0 - 1.0)),
            // A full mantissa each, so that every addition rounds.
            ("thirds", make(&mut |r, _| (r.unit() * 2.0 - 1.0) / 3.0)),
            ("negative", make(&mut |r, _| -1000.0 + r.unit() * 30.0)),
            ("offset", make(&mut |r, _| 1e6 + r.unit())),
            // Multiples of 1/2^30 and halves of large units: ties are common.
            (
                "halfway",
                make(&mut |r, i| {
                    if i < 40 {
                        2f64.powi(47)
                    } else {
                        (r.next() % 64) as f64 / 64.0
                    }
                }),
            ),
            (
                "powers",
                make(&mut |r, _| 2f64.powi((r.next() % 90) as i32 - 45)),
            ),
            (
                "zeros",
                make(&mut |r, _| {
                    if r.next().is_multiple_of(2) {
                        0.0
                    } else {
                        -0.0
                    }
                }),
            ),
            ("specials", special),
        ]
    }

    const LENGTHS: [usize; 14] = [
        0, 1, 2, 3, 15, 16, 17, 70, 255, 256, 257, 1000, 4096, 70_001,
    ];

    #[test]
    fn a_sum_is_one_addition_after_another() {
        assert_eq!(
            SUM_START.to_bits(),
            std::iter::empty::<f64>().sum::<f64>().to_bits()
        );
        for n in LENGTHS {
            for (name, set) in sets(n, n as u64 + 7) {
                for &dtype in DType::ALL {
                    with_dtype!(dtype, T => {
                        let values: Vec<T> = crate::core::convert::convert_slice(&set);
                        let case = format!("{n} {name} {dtype:?}");
                        let total = one_by_one(SUM_START, &values, Value);
                        assert_same(sum(SUM_START, &values), total, &case);
                        let mean = total / n as f64;
                        for term in [SquaredFrom(mean), SquaredFrom(mean.round())] {
                            assert_same(
                                sum_terms(SUM_START, &values, term),
                                one_by_one(SUM_START, &values, term),
                                &format!("{case} from {}", term.0),
                            );
                        }
                        let read = AsF32(SquaredFrom(mean));
                        assert_same(
                            sum_terms(SUM_START, &values, read),
                            one_by_one(SUM_START, &values, read),
                            &format!("{case} as f32"),
                        );
                    });
                }
            }
        }
    }

    /// A sum carried on from any start is the sum over both.
    #[test]
    fn a_sum_goes_on_from_any_start() {
        for (name, set) in sets(3000, 5) {
            for start in [
                0.0,
                -0.0,
                1.0,
                -3.5,
                1024.3,
                -1024.3,
                2f64.powi(53),
                -(2f64.powi(60)),
                1e300,
                5e-324,
            ] {
                let case = format!("{name} from {start:e}");
                assert_same(sum(start, &set), one_by_one(start, &set, Value), &case);
                let levels: Vec<u16> = crate::core::convert::convert_slice(&set);
                let want = one_by_one(start, &levels, Value);
                assert_same(sum(start, &levels), want, &format!("{case}, u16"));
            }
        }
    }

    /// Terms that take the sum below its power of two, where f64s are finer,
    /// are added one by one.
    #[test]
    fn a_sum_that_leaves_its_power_of_two_is_refused() {
        let block: [f64; BLOCK] = std::array::from_fn(|i| -0.001 / (i + 3) as f64 - 0.0015);
        for (start, block) in [(1.1, block), (-1.1, block.map(|x| -x))] {
            assert_eq!(of_block(start, &block, Value), None);
            assert_same(
                sum(start, &block),
                one_by_one(start, &block, Value),
                "below 1",
            );
            // From the middle of it the same terms stay inside.
            assert!(of_block(1.5f64.copysign(start), &block, Value).is_some());
        }
    }

    /// [`unit_sum`] is not merely never wrong: over an image's values it
    /// takes nearly every block, and one with a halfway term is left to the
    /// in-order sum.
    #[test]
    fn units_take_an_images_blocks_and_refuse_a_halfway_term() {
        fn taken(values: &[f64], term: impl Term<f64>) -> usize {
            let (mut sum, mut taken) = (SUM_START, 0);
            for block in values.as_chunks::<BLOCK>().0 {
                taken += usize::from(of_block(sum, block, term).is_some());
                sum = one_by_one(sum, block, term);
            }
            taken
        }
        let (name, image) = sets(256 * 1024, 3).swap_remove(2);
        assert_eq!(name, "noise");
        assert!(taken(&image, Value) > 950);
        assert!(taken(&image, SquaredFrom(127.3)) > 950);

        // 2^52 + 1 is a multiple of its unit, 1; half of that is halfway.
        let start = 2f64.powi(52) + 1.0;
        let mut block = [0.0; BLOCK];
        assert_eq!(of_block(start, &block, Value), Some(start));
        block[9] = 0.5;
        assert_eq!(of_block(start, &block, Value), None);
        // The even neighbour, up from an odd sum and down from an even one.
        assert_eq!(sum(start, &block), start + 1.0);
        assert_eq!(sum(start + 1.0, &block), start + 1.0);
    }

    /// Counting by value takes nearly every chunk of an 8-bit image too, where
    /// the sum is not near a power of two, and refuses a halfway term.
    #[test]
    fn counts_take_an_images_chunks() {
        let (name, image) = sets(256 * 1024, 3).swap_remove(0);
        assert_eq!(name, "levels");
        let levels: Vec<u8> = crate::core::convert::convert_slice(&image);
        let term = SquaredFrom(127.3);
        let (mut sum, mut taken) = (SUM_START, 0);
        for chunk in levels.chunks(COUNTED) {
            let want = one_by_one(sum, chunk, term);
            if let Some(got) = counted_sum(sum, chunk, term) {
                assert_same(got, want, "counted");
                taken += 1;
            }
            sum = want;
        }
        assert!(taken > 50, "{taken} of 64");

        // Units are 2 here: a square of 4 is two of them, one of 1 halfway.
        let start = 2f64.powi(53) + 2002.0;
        let (mut few, from_two) = (vec![2u8; COUNTED], SquaredFrom(2.0));
        few[9] = 4;
        assert_eq!(counted_sum(start, &few, from_two), Some(start + 4.0));
        few[10] = 3;
        assert_eq!(counted_sum(start, &few, from_two), None);
        assert_eq!(
            sum_terms(start, &few, from_two),
            one_by_one(start, &few, from_two)
        );
    }

    /// Four NaNs over a sum in `[1, 2)` are `2^62` units each, which wrap to
    /// none: the block is refused for their magnitude, not their total.
    #[test]
    fn units_that_overflow_are_refused() {
        let mut block = [0.0; BLOCK];
        block[7..11].fill(f64::NAN);
        assert_eq!(of_block(1.25, &block, Value), None);
        assert!(sum(1.25, &block).is_nan());
    }

    #[test]
    fn moments_are_exact() {
        fn check<T: ViewType + Into<i128>>(values: &[T])
        where
            i64: CastFrom<T>,
        {
            let sum: i128 = values.iter().map(|&x| x.into()).sum();
            let squares: i128 = values.iter().map(|&x| x.into() * x.into()).sum();
            assert_eq!(exact_moments(values), (sum, squares));
        }
        for n in [0usize, 1, 31, 70, 100_000] {
            check(&vec![u16::MAX; n]);
            check(&vec![i16::MIN; n]);
            check(&vec![u8::MAX; n]);
            check(&vec![i8::MIN; n]);
            check(&(0..n).map(|i| (i * 7919) as i16).collect::<Vec<_>>());
        }
    }
}
