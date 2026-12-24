//! Folding every line along an axis at once: a running value per line,
//! stepped through the buffer in memory order.
//!
//! Along any axis but the last, a line's elements are a row apart: read line
//! by line, each is copied out of its rows first and then folded with every
//! step waiting on the one before. Taking the rows as they lie instead steps
//! a whole row of lines at a time, which vectorises, and gives each line the
//! same steps in the same order, so the same bits.

use crate::core::buffer::ViewBuffer;
use crate::core::convert::CastFrom;
use crate::core::dispatch::{dispatch, SimdKernel};
use crate::core::dtype::{DTypeCategory, ViewType};
use crate::core::order::Ranked;
use crate::kernels::sum::{
    is_narrow, one_nan, sum_inline, sum_terms_inline, SquaredFrom, NARROW_CHUNK, SUM_START,
};
use crate::ops::util::displaces;
use std::cmp::Ordering::{Greater, Less};

/// The lines of a packed buffer along an axis: `data` is blocks of `len`
/// rows of `inner` elements each, and a block holds `inner` lines, one per
/// position in its rows.
#[derive(Clone, Copy)]
pub(crate) struct Lines<'a, T> {
    data: &'a [T],
    len: usize,
    inner: usize,
}

/// The longest lines of adjacent elements (a pixel's channels) folded side
/// by side; a longer one is folded on its own, a block at a time.
const SHORT: usize = 16;

/// [`SHORT`] for a sum of floats, whose additions are in f64.
const SHORT_FLOATS: usize = 7;

impl<'a, T: ViewType> Lines<'a, T> {
    /// The lines of `packed` along `axis`, or all of it as one. No axis is
    /// empty.
    pub(crate) fn of(packed: &'a ViewBuffer, axis: Option<usize>) -> Self {
        let shape = packed.shape();
        let (len, inner) = match axis {
            Some(axis) => (shape[axis], shape[axis + 1..].iter().product()),
            None => (shape.iter().product(), 1),
        };
        let data = packed.as_slice::<T>();
        Lines { data, len, inner }
    }

    /// The elements of each line.
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    /// How many lines there are.
    pub(crate) fn count(&self) -> usize {
        self.data.len() / self.len
    }

    /// The first element of each line.
    fn firsts(&self) -> Vec<T> {
        let blocks = self.data.chunks_exact(self.len * self.inner);
        blocks
            .flat_map(|block| &block[..self.inner])
            .copied()
            .collect()
    }

    /// Whether each line is adjacent elements, and enough of them to reduce
    /// on its own.
    #[inline(always)]
    fn are_long(&self) -> bool {
        self.inner == 1 && self.len > SHORT
    }

    /// [`are_long`](Self::are_long), to sum.
    #[inline(always)]
    fn are_long_to_sum(&self) -> bool {
        let floats = DTypeCategory::Float.accepts(T::DTYPE);
        self.are_long() || (floats && self.inner == 1 && self.len > SHORT_FLOATS)
    }

    /// Steps `a[line]` and `b[line]` through each line's elements in order.
    #[inline(always)]
    fn fold<S: Step<T>>(self, step: S, a: &mut [S::A], b: &mut [S::B]) {
        // A pixel's 3 or 4 channels, as either side: constants, so the loops
        // over them unroll.
        match (self.inner, self.len) {
            (1, 3) => adjacent(self.data, 3, 256, step, a, b),
            (1, 4) => adjacent(self.data, 4, 256, step, a, b),
            (1, len @ ..=SHORT) => adjacent(self.data, len, 256, step, a, b),
            (1, len) => adjacent(self.data, len, 16, step, a, b),
            (3, len) => pixels::<_, _, 3>(self.data, len, step, a, b),
            (4, len) => pixels::<_, _, 4>(self.data, len, step, a, b),
            (inner, len) => rows(self.data, len, inner, step, a, b),
        }
    }
}

/// What a fold does with each element of a line: update the line's running
/// values.
trait Step<T>: Copy {
    type A: Copy;
    type B: Copy;
    /// `#[inline(always)]`: it is compiled into each dispatched build.
    fn step(self, a: &mut Self::A, b: &mut Self::B, x: T, row: u32);
}

/// Lines of `len` adjacent elements, `block` of them stepped together.
#[inline(always)]
fn adjacent<T: Copy, S: Step<T>>(
    data: &[T],
    len: usize,
    block: usize,
    step: S,
    a: &mut [S::A],
    b: &mut [S::B],
) {
    let states = a.chunks_mut(block).zip(b.chunks_mut(block));
    for (lines, (a, b)) in data.chunks(block * len).zip(states) {
        for row in 0..len {
            let states = a.iter_mut().zip(b.iter_mut());
            for (line, (a, b)) in lines.chunks_exact(len).zip(states) {
                step.step(a, b, line[row], row as u32);
            }
        }
    }
}

/// Lines across rows of `inner` elements, a row stepped at a time.
#[inline(always)]
fn rows<T: Copy, S: Step<T>>(
    data: &[T],
    len: usize,
    inner: usize,
    step: S,
    a: &mut [S::A],
    b: &mut [S::B],
) {
    let states = a.chunks_exact_mut(inner).zip(b.chunks_exact_mut(inner));
    for (block, (a, b)) in data.chunks_exact(len * inner).zip(states) {
        for (row, xs) in block.chunks_exact(inner).enumerate() {
            let states = a.iter_mut().zip(b.iter_mut());
            for (&x, (a, b)) in xs.iter().zip(states) {
                step.step(a, b, x, row as u32);
            }
        }
    }
}

/// [`rows`] of `C` elements, their running values in registers.
#[inline(always)]
fn pixels<T: Copy, S: Step<T>, const C: usize>(
    data: &[T],
    len: usize,
    step: S,
    a: &mut [S::A],
    b: &mut [S::B],
) {
    let states = a.as_chunks_mut::<C>().0.iter_mut();
    let states = states.zip(b.as_chunks_mut::<C>().0);
    for (block, (a_out, b_out)) in data.chunks_exact(len * C).zip(states) {
        let (mut a, mut b) = (*a_out, *b_out);
        for (row, px) in block.as_chunks::<C>().0.iter().enumerate() {
            for c in 0..C {
                step.step(&mut a[c], &mut b[c], px[c], row as u32);
            }
        }
        (*a_out, *b_out) = (a, b);
    }
}

/// Each line's f64 sum, its elements added in order.
pub(crate) fn sums<T: ViewType>(lines: Lines<T>) -> Vec<f64>
where
    f64: CastFrom<T>,
    i64: CastFrom<T>,
{
    dispatch(Sums(lines))
}

/// The f64 sum, in order, of each line's squared distances from its mean.
pub(crate) fn squares<T: Ranked>(lines: Lines<T>, means: Vec<f64>) -> Vec<f64>
where
    f64: CastFrom<T>,
{
    dispatch(Squares { lines, means })
}

/// Each line's extreme ([`crate::ops::util::extreme`]'s value and bits), or
/// `None` where each line on its own is the faster read: long lines of
/// adjacent elements, and floats interleaved by the few.
pub(crate) fn extremes<T: ViewType + PartialOrd>(lines: Lines<T>, max: bool) -> Option<Vec<T>> {
    let few_floats = DTypeCategory::Float.accepts(T::DTYPE) && (2..=4).contains(&lines.inner);
    if lines.are_long() || few_floats {
        return None;
    }
    Some(if max {
        dispatch(Extremes::<T, true>(lines))
    } else {
        dispatch(Extremes::<T, false>(lines))
    })
}

/// The place in each line of its first extreme.
pub(crate) fn arg_extremes<T: ViewType + PartialOrd>(lines: Lines<T>, max: bool) -> Vec<i64> {
    assert!(
        u32::try_from(lines.len).is_ok(),
        "internal: a line of {} elements to index in 32 bits",
        lines.len
    );
    let at = if max {
        dispatch(ArgExtremes::<T, true>(lines))
    } else {
        dispatch(ArgExtremes::<T, false>(lines))
    };
    at.into_iter().map(i64::from).collect()
}

/// `x` added in f64.
#[derive(Clone, Copy)]
struct Add;

impl<T> Step<T> for Add
where
    f64: CastFrom<T>,
{
    type A = f64;
    type B = ();
    #[inline(always)]
    fn step(self, total: &mut f64, (): &mut (), x: T, _: u32) {
        *total += f64::cast_from(x);
    }
}

/// `x`, of 8 or 16 bits, added in i32: at most [`NARROW_CHUNK`] of them.
#[derive(Clone, Copy)]
struct AddNarrow;

impl<T> Step<T> for AddNarrow
where
    i64: CastFrom<T>,
{
    type A = i32;
    type B = ();
    #[inline(always)]
    fn step(self, total: &mut i32, (): &mut (), x: T, _: u32) {
        *total += i64::cast_from(x) as i32;
    }
}

/// `x`'s squared distance from the line's mean (`b`) added in f64.
#[derive(Clone, Copy)]
struct AddSquare;

impl<T> Step<T> for AddSquare
where
    f64: CastFrom<T>,
{
    type A = f64;
    type B = f64;
    #[inline(always)]
    fn step(self, total: &mut f64, mean: &mut f64, x: T, _: u32) {
        let d = f64::cast_from(x) - *mean;
        *total += d * d;
    }
}

/// `x` kept if it [`displaces`] the running extreme.
#[derive(Clone, Copy)]
struct Keep<const MAX: bool>;

impl<T: Copy + PartialOrd, const MAX: bool> Step<T> for Keep<MAX> {
    type A = T;
    type B = ();
    #[inline(always)]
    fn step(self, best: &mut T, (): &mut (), x: T, _: u32) {
        let better = displaces(best, &x, if MAX { Greater } else { Less });
        *best = if better { x } else { *best };
    }
}

/// [`Keep`], with the row it was kept from.
#[derive(Clone, Copy)]
struct KeepAt<const MAX: bool>;

impl<T: Copy + PartialOrd, const MAX: bool> Step<T> for KeepAt<MAX> {
    type A = T;
    type B = u32;
    #[inline(always)]
    fn step(self, best: &mut T, at: &mut u32, x: T, row: u32) {
        let better = displaces(best, &x, if MAX { Greater } else { Less });
        *best = if better { x } else { *best };
        // A mask, not a second choice, which LLVM turns into a branch.
        let mask = u32::from(better).wrapping_neg();
        *at = (row & mask) | (*at & !mask);
    }
}

#[derive(Clone)]
struct Sums<'a, T>(Lines<'a, T>);

impl<T: ViewType> SimdKernel for Sums<'_, T>
where
    f64: CastFrom<T>,
    i64: CastFrom<T>,
{
    type Output = Vec<f64>;

    #[inline(always)]
    fn run(self) -> Vec<f64> {
        let lines = self.0;
        if lines.are_long_to_sum() {
            let mut totals = Vec::with_capacity(lines.count());
            for line in lines.data.chunks_exact(lines.len) {
                totals.push(sum_inline(SUM_START, line));
            }
            return totals;
        }
        let nothing = &mut vec![(); lines.count()];
        // Exact, so the same as adding in f64.
        if is_narrow(T::DTYPE) && lines.len <= NARROW_CHUNK {
            let mut totals = vec![0i32; lines.count()];
            lines.fold(AddNarrow, &mut totals, nothing);
            return totals.into_iter().map(f64::from).collect();
        }
        let mut totals = vec![SUM_START; lines.count()];
        lines.fold(Add, &mut totals, nothing);
        totals.iter_mut().for_each(|total| *total = one_nan(*total));
        totals
    }
}

#[derive(Clone)]
struct Squares<'a, T> {
    lines: Lines<'a, T>,
    means: Vec<f64>,
}

impl<T: Ranked> SimdKernel for Squares<'_, T>
where
    f64: CastFrom<T>,
{
    type Output = Vec<f64>;

    #[inline(always)]
    fn run(self) -> Vec<f64> {
        let Squares { lines, mut means } = self;
        if lines.are_long_to_sum() {
            for (line, mean) in lines.data.chunks_exact(lines.len).zip(&mut means) {
                *mean = sum_terms_inline(SUM_START, line, SquaredFrom(*mean));
            }
            return means;
        }
        let mut totals = vec![SUM_START; lines.count()];
        lines.fold(AddSquare, &mut totals, &mut means);
        totals.iter_mut().for_each(|total| *total = one_nan(*total));
        totals
    }
}

#[derive(Clone)]
struct Extremes<'a, T, const MAX: bool>(Lines<'a, T>);

impl<T: ViewType + PartialOrd, const MAX: bool> SimdKernel for Extremes<'_, T, MAX> {
    type Output = Vec<T>;

    #[inline(always)]
    fn run(self) -> Vec<T> {
        let mut best = self.0.firsts();
        let nothing = &mut vec![(); self.0.count()];
        self.0.fold(Keep::<MAX>, &mut best, nothing);
        best
    }
}

#[derive(Clone)]
struct ArgExtremes<'a, T, const MAX: bool>(Lines<'a, T>);

impl<T: ViewType + PartialOrd, const MAX: bool> SimdKernel for ArgExtremes<'_, T, MAX> {
    type Output = Vec<u32>;

    #[inline(always)]
    fn run(self) -> Vec<u32> {
        let Lines { data, len, .. } = self.0;
        const BLOCK: usize = 64;
        if self.0.inner == 1 && len > 4 * BLOCK {
            // Few elements displace the best of those before them: a block is
            // compared with the best as it stands, which vectorises, and only
            // one that holds a better is searched, for each better in turn.
            // (An ascending line has one in each: 1.5 times a plain loop.)
            let wanted = if MAX { Greater } else { Less };
            let first = |line: &[T]| {
                let (mut best, mut at) = (line[0], 0);
                for (block, start) in line.chunks(BLOCK).zip((0..).step_by(BLOCK)) {
                    let better = |any, x| any | displaces(&best, x, wanted);
                    if !block.iter().fold(false, better) {
                        continue;
                    }
                    let mut from = 0;
                    while let Some(next) = block[from..]
                        .iter()
                        .position(|x| displaces(&best, x, wanted))
                    {
                        (best, at) = (block[from + next], start + from + next);
                        from += next + 1;
                    }
                }
                at as u32
            };
            return data.chunks_exact(len).map(first).collect();
        }
        let mut best = self.0.firsts();
        let mut at = vec![0; self.0.count()];
        self.0.fold(KeepAt::<MAX>, &mut best, &mut at);
        at
    }
}
