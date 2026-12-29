//! Reduction kernels: the global, per-axis, block and masked-select loops
//! behind `ReductionOp::execute`.

use crate::core::buffer::ViewBuffer;
use crate::core::convert::CastFrom;
use crate::core::dtype::{with_dtype, DType, ViewType};
use crate::core::map::for_each_run;
use crate::core::order::Ranked;
use crate::core::strided::RunSink;
use crate::kernels::axis::{self, arg_extremes, Lines};
use crate::kernels::counts::{is_countable, Counts};
use crate::kernels::sum::{sum, sum_terms, SquaredFrom, SUM_START};
use crate::ops::reduction::{Percent, Reduction, ReductionOp, SharedSum, Statistic};
use crate::ops::util::extreme;
use std::cmp::Ordering::{Greater, Less};

impl ReductionOp {
    /// Execute popcount reduction - count all set bits in the buffer.
    pub(crate) fn execute_popcount(&self, buffer: &ViewBuffer) -> ViewBuffer {
        let count: u64 = match buffer.dtype() {
            DType::U8 => buffer
                .as_slice::<u8>()
                .iter()
                .map(|x| x.count_ones() as u64)
                .sum(),
            DType::I8 => buffer
                .as_slice::<i8>()
                .iter()
                .map(|x| (*x as u8).count_ones() as u64)
                .sum(),
            DType::U16 => buffer
                .as_slice::<u16>()
                .iter()
                .map(|x| x.count_ones() as u64)
                .sum(),
            DType::I16 => buffer
                .as_slice::<i16>()
                .iter()
                .map(|x| (*x as u16).count_ones() as u64)
                .sum(),
            DType::U32 => buffer
                .as_slice::<u32>()
                .iter()
                .map(|x| x.count_ones() as u64)
                .sum(),
            DType::I32 => buffer
                .as_slice::<i32>()
                .iter()
                .map(|x| (*x as u32).count_ones() as u64)
                .sum(),
            DType::U64 => buffer
                .as_slice::<u64>()
                .iter()
                .map(|x| x.count_ones() as u64)
                .sum(),
            DType::I64 => buffer
                .as_slice::<i64>()
                .iter()
                .map(|x| (*x as u64).count_ones() as u64)
                .sum(),
            // For floats, cast to i64 and count bits
            DType::F32 => buffer
                .as_slice::<f32>()
                .iter()
                .map(|x| (*x as i64 as u64).count_ones() as u64)
                .sum(),
            DType::F64 => buffer
                .as_slice::<f64>()
                .iter()
                .map(|x| (*x as i64 as u64).count_ones() as u64)
                .sum(),
        };

        ViewBuffer::from_scalar(count as f64)
    }

    /// `argmax`/`argmin` along `axis`: the index of the first extreme, as i64.
    pub(crate) fn execute_arg(&self, buffer: &ViewBuffer) -> ViewBuffer {
        let (axis, is_max) = match self {
            ReductionOp::ArgMax { axis } => (*axis as usize, true),
            ReductionOp::ArgMin { axis } => (*axis as usize, false),
            ReductionOp::PopCount | ReductionOp::Blocks { .. } | ReductionOp::By { .. } => {
                unreachable!("only argmax and argmin reduce to an index")
            }
        };
        let shape = reduced_shape(buffer.shape(), axis);
        if line_count(buffer.shape(), axis) == 0 {
            return ViewBuffer::from_vec_with_shape(Vec::<i64>::new(), shape);
        }
        let packed = buffer.to_contiguous();
        let at = with_dtype!(buffer.dtype(), T => {
            arg_extremes(Lines::<T>::of(&packed, Some(axis)), is_max)
        });
        ViewBuffer::from_vec_with_shape(at, shape)
    }
}

/// `shape` without `axis`: the remaining axes, or `[1]` for a 1-D input.
fn reduced_shape(shape: &[usize], axis: usize) -> Vec<usize> {
    let mut out = shape.to_vec();
    out.remove(axis);
    if out.is_empty() {
        out.push(1);
    }
    out
}

/// How many lines along `axis` a buffer of `shape` holds: one per element of
/// the remaining axes (one for a 1-D input).
fn line_count(shape: &[usize], axis: usize) -> usize {
    shape
        .iter()
        .enumerate()
        .filter(|&(i, _)| i != axis)
        .map(|(_, &n)| n)
        .product()
}

/// `f` with each line of `buffer` along `axis`, in the row-major order of
/// the remaining axes: the one walk (`core::strided`) over the buffer with
/// `axis` moved last, a line read where it lies when it is packed (the last
/// axis of a contiguous buffer), else packed into a scratch.
fn for_each_line<T: ViewType>(buffer: &ViewBuffer, axis: usize, mut f: impl FnMut(&[T])) {
    use crate::core::strided::Walk;
    use std::mem::MaybeUninit;
    let rank = buffer.shape().len();
    let len = buffer.shape()[axis];
    let mut order: Vec<usize> = (0..rank).filter(|&i| i != axis).collect();
    order.push(axis);
    let lines = buffer.permute(&order);
    let walk = Walk::of(&lines);
    let mut cursor = walk.cursor();
    let mut scratch = vec![MaybeUninit::<u64>::uninit(); (len * size_of::<T>()).div_ceil(8)];
    for _ in 0..line_count(buffer.shape(), axis) {
        f(cursor.next::<T>(len, &mut scratch));
    }
}

/// [`masked_select`] over a `T` image and an `M` mask, both read where they
/// lie (a view is not packed first): the mask once to size the output, then
/// both in step, a block of pixels at a time.
pub(crate) fn gather<T: ViewType, M: ViewType + PartialOrd + Default>(
    buffer: &ViewBuffer,
    mask: &ViewBuffer,
    c: usize,
) -> ViewBuffer {
    use crate::core::strided::Walk;
    use std::mem::MaybeUninit;
    const SCRATCH: usize = 4096;
    let pixels: usize = mask.shape().iter().product();
    let block = (SCRATCH / c.max(1)).max(1);
    let (image, mask) = (Walk::of(buffer), Walk::of(mask));
    let mut mask_scratch = [MaybeUninit::<u64>::uninit(); SCRATCH];
    let mut kept = 0;
    let mut cursor = mask.cursor();
    for start in (0..pixels).step_by(block) {
        let n = block.min(pixels - start);
        let set = cursor.next::<M>(n, &mut mask_scratch);
        kept += set.iter().filter(|&&m| m > M::default()).count();
    }
    let mut out: Vec<T> = Vec::with_capacity(kept * c);
    // A pixel wider than the scratch (thousands of channels) reads one at a
    // time from the heap.
    let (mut stack, mut heap) = ([MaybeUninit::<u64>::uninit(); SCRATCH], Vec::new());
    let image_scratch: &mut [MaybeUninit<u64>] = if c <= SCRATCH {
        &mut stack
    } else {
        heap.resize(c, MaybeUninit::uninit());
        &mut heap
    };
    let (mut values_at, mut set_at) = (image.cursor(), mask.cursor());
    for start in (0..pixels).step_by(block) {
        let n = block.min(pixels - start);
        let set = set_at.next::<M>(n, &mut mask_scratch);
        let values = values_at.next::<T>(n * c, image_scratch);
        for (pixel, _) in set.iter().enumerate().filter(|(_, &m)| m > M::default()) {
            out.extend_from_slice(&values[pixel * c..(pixel + 1) * c]);
        }
    }
    let len = out.len();
    ViewBuffer::from_vec_with_shape(out, vec![len])
}

/// `reduce(reduction, axis)`: the one implementation of each statistic over
/// a whole buffer or along an axis, in f64. Lines of no values reduce to what
/// [`Reduction::of`] gives over none.
///
/// `sum` is the whole buffer's sum, for a caller reducing one buffer
/// several ways ([`SharedSum`]): read by a whole-buffer sum, mean or
/// standard deviation, and computed by the first of them. A reduction along
/// an axis has a sum per line and reads none of it.
pub(crate) fn reduce_by(
    buf: &ViewBuffer,
    reduction: Reduction,
    axis: Option<u32>,
    sum: Option<&SharedSum>,
) -> ViewBuffer {
    let axis = axis.map(|a| a as usize);
    let shape = axis.map_or(vec![1], |a| reduced_shape(buf.shape(), a));
    let values = if buf.shape().contains(&0) {
        // Lines of no values, or no lines at all.
        vec![reduction.of(&mut []); shape.iter().product()]
    } else {
        let packed = buf.to_contiguous();
        with_dtype!(buf.dtype(), T => line_stats::<T>(&packed, reduction, axis, sum))
    };
    ViewBuffer::from_vec_with_shape(values, shape)
}

/// `reduction` of each line of `packed` along `axis` (of all of it as one
/// line for none), no line empty, in f64. A min or max is taken in `T` (the
/// NaN rule's fold), then widened.
fn line_stats<T>(
    packed: &ViewBuffer,
    reduction: Reduction,
    axis: Option<usize>,
    sum: Option<&SharedSum>,
) -> Vec<f64>
where
    T: Ranked + PartialOrd + Default,
    f64: CastFrom<T>,
    i64: CastFrom<T>,
{
    let lines = Lines::<T>::of(packed, axis);
    let each_line = |f: &dyn Fn(&[T]) -> f64| match axis {
        None => vec![f(packed.as_slice())],
        Some(axis) => {
            let mut out = Vec::with_capacity(line_count(packed.shape(), axis));
            for_each_line(packed, axis, |line| out.push(f(line)));
            out
        }
    };
    let extremes = |want| match axis::extremes(lines, want == Greater) {
        Some(found) => found.into_iter().map(f64::cast_from).collect(),
        None => each_line(&|line| f64::cast_from(extreme(line, want))),
    };
    let stat = match reduction {
        Reduction::Percentile(q) => return each_line(&|line| InOrder::of_line(line).percentile(q)),
        Reduction::Named(stat) => stat,
    };
    let n = lines.len() as f64;
    match stat {
        Statistic::Count => vec![n; lines.count()],
        // Not `f64`'s `Sum` identity, -0, over zeros of that sign.
        Statistic::Sum => each(totals(lines, axis, sum), |total| 0.0 + total),
        Statistic::Mean => each(totals(lines, axis, sum), |total| total / n),
        Statistic::Std | Statistic::SampleStd => {
            let degrees = n - if stat == Statistic::SampleStd {
                1.0
            } else {
                0.0
            };
            if degrees <= 0.0 {
                return vec![f64::NAN; lines.count()];
            }
            let means = each(totals(lines, axis, sum), |total| total / n);
            each(axis::squares(lines, means), |squares| {
                (squares / degrees).sqrt()
            })
        }
        Statistic::Min => extremes(Less),
        Statistic::Max => extremes(Greater),
        Statistic::Median => each_line(&|line| InOrder::of_line(line).percentile(Percent::MEDIAN)),
    }
}

/// `f` of each of `values`.
fn each(mut values: Vec<f64>, f: impl Fn(f64) -> f64) -> Vec<f64> {
    values.iter_mut().for_each(|x| *x = f(*x));
    values
}

/// Each line's sum: the one addition a sum, a mean and a standard deviation
/// each start from, so the whole buffer's `sum`, kept from one of them, is
/// the number the others would have computed.
fn totals<T: ViewType>(lines: Lines<T>, axis: Option<usize>, sum: Option<&SharedSum>) -> Vec<f64>
where
    f64: CastFrom<T>,
    i64: CastFrom<T>,
{
    let shared = sum.filter(|_| axis.is_none());
    if let Some(known) = shared.and_then(SharedSum::get) {
        return vec![known];
    }
    let totals = axis::sums(lines);
    if let Some(shared) = shared {
        shared.set(Some(totals[0]));
    }
    totals
}

/// `[H, W(, C)]` pooled in `bh` x `bw` blocks (partial at the far edges),
/// each block and channel reduced by `reduction`: `[ceil(H/bh), ceil(W/bw)(, C)]`.
pub(crate) fn pool_blocks(
    buf: &ViewBuffer,
    bh: usize,
    bw: usize,
    reduction: Reduction,
) -> ViewBuffer {
    let shape = buf.shape();
    let (h, w) = (shape[0], shape[1]);
    let c = shape.get(2).copied().unwrap_or(1);
    let (oh, ow) = (h.div_ceil(bh), w.div_ceil(bw));
    let values = buf.cast_to(DType::F64).to_contiguous();
    let values = values.as_slice::<f64>();
    let mut out = Vec::with_capacity(oh * ow * c);
    // A block past the image holds the image, not its own size.
    let mut block = Vec::with_capacity(bh.min(h) * bw.min(w));
    for by in 0..oh {
        for bx in 0..ow {
            for ch in 0..c {
                block.clear();
                for y in by * bh..((by + 1) * bh).min(h) {
                    let row = &values[(y * w + bx * bw) * c..(y * w + ((bx + 1) * bw).min(w)) * c];
                    if c == 1 && row.len() >= 8 {
                        block.extend_from_slice(row);
                    } else {
                        for x in (ch..row.len()).step_by(c) {
                            block.push(row[x]);
                        }
                    }
                }
                out.push(reduction.of(&mut block));
            }
        }
    }
    let mut out_shape = vec![oh, ow];
    out_shape.extend_from_slice(&shape[2..]);
    ViewBuffer::from_vec_with_shape(out, out_shape)
}

impl Reduction {
    /// `values` reduced (reordered in place). Over no values: NaN, except a
    /// sum and a count (0).
    pub fn of(self, values: &mut [f64]) -> f64 {
        let n = values.len();
        let stat = match self {
            Reduction::Percentile(p) => return percentile_of(values, p.q()),
            Reduction::Named(stat) => stat,
        };
        match stat {
            Statistic::Count => n as f64,
            // Not `f64`'s `Sum` identity, -0, over zeros of that sign or none.
            Statistic::Sum => 0.0 + sum(SUM_START, values),
            Statistic::Median => percentile_of(values, Percent::MEDIAN.q()),
            _ if n == 0 => f64::NAN,
            Statistic::Mean => sum(SUM_START, values) / n as f64,
            Statistic::Min => extreme(values, Less),
            Statistic::Max => extreme(values, Greater),
            Statistic::Std | Statistic::SampleStd => {
                let ddof = usize::from(stat == Statistic::SampleStd);
                if n <= ddof {
                    return f64::NAN;
                }
                let mean = sum(SUM_START, values) / n as f64;
                let squares = sum_terms(SUM_START, values, SquaredFrom(mean));
                (squares / (n - ddof) as f64).sqrt()
            }
        }
    }

    /// The reduction `s` spells: a [`Statistic`]'s name, or `"pNN"`.
    pub fn parse(s: &str) -> Result<Self, String> {
        if let Some(stat) = crate::naming::lookup(Statistic::NAMED, s) {
            return Ok(Reduction::Named(stat));
        }
        // A percentile's digits, with a negative exponent if need be, as Python
        // and Polars write a float near 0: no sign, other exponent, space or
        // bare dot, which `f64::from_str` would otherwise take.
        let are_digits = |d: &str| !d.is_empty() && d.bytes().all(|b| b.is_ascii_digit());
        let percentile = s.strip_prefix('p').filter(|q| {
            let (decimal, exponent) = q.split_once("e-").map_or((*q, None), |(d, e)| (d, Some(e)));
            let (whole, frac) = decimal
                .split_once('.')
                .map_or((decimal, None), |(w, f)| (w, Some(f)));
            are_digits(whole) && frac.is_none_or(are_digits) && exponent.is_none_or(are_digits)
        });
        if let Some(q) = percentile.and_then(|q| q.parse::<f64>().ok()) {
            return Percent::new(q)
                .map(Reduction::Percentile)
                .map_err(|e| format!("reduction '{s}': {e}"));
        }
        Err(format!(
            "unknown reduction '{s}', expected one of {:?} or a percentile \
             spelled \"pNN\" (\"p90\", \"p62.5\")",
            crate::naming::names(Statistic::NAMED)
        ))
    }

    /// Its spelling: the statistic's name, or `"p62.5"`.
    pub fn spelling(self) -> std::borrow::Cow<'static, str> {
        match self {
            Reduction::Named(stat) => stat.spelling().into(),
            Reduction::Percentile(p) => format!("p{}", p.q()).into(),
        }
    }
}

/// Where a percentile lies among `n` ordered values, and its value once
/// they are found: NumPy's default linear interpolation, the one every
/// [`Reduction`] and `rank_filter` reads.
#[derive(Clone, Copy)]
pub(crate) struct PercentileAt {
    /// The order statistic (0-based) at or below the percentile.
    pub(crate) lo: usize,
    /// How far it lies towards the next one, in `[0, 1)`.
    pub(crate) frac: f64,
}

impl PercentileAt {
    /// The `q`-th percentile of `n >= 1` values.
    pub(crate) fn of(n: usize, q: f64) -> Self {
        debug_assert!(
            (0.0..=100.0).contains(&q),
            "a percentile's q is checked where it is given, got {q}"
        );
        let pos = q / 100.0 * (n - 1) as f64;
        let lo = pos.floor() as usize;
        PercentileAt {
            lo,
            frac: pos - lo as f64,
        }
    }

    /// The percentile, of the `lo`-th value and the next (none after the
    /// last). The next counts at `frac` 0 too: an infinite one gives NaN.
    #[inline(always)]
    pub(crate) fn between(self, low: f64, high: Option<f64>) -> f64 {
        match high {
            Some(high) => low * (1.0 - self.frac) + high * self.frac,
            None => low,
        }
    }
}

/// The `q`-th percentile of `values` (reordered in place, [`PercentileAt`]);
/// NaN if any value is NaN or there are none.
pub(crate) fn percentile_of(values: &mut [f64], q: f64) -> f64 {
    if values.is_empty() || q.is_nan() || values.iter().any(|v| v.is_nan()) {
        return f64::NAN;
    }
    let at = PercentileAt::of(values.len(), q);
    // Selection, not a sort: the `lo`-th value in order, then the least of
    // those after it is the next (O(n), where a sort is O(n log n)).
    let (_, &mut low, above) = values.select_nth_unstable_by(at.lo, f64::total_cmp);
    at.between(low, above.iter().copied().min_by(f64::total_cmp))
}

/// Values held so that the ones of given ranks are cheap to find, for the
/// percentiles read from them.
pub(crate) struct InOrder<T: Ranked> {
    len: usize,
    nan: bool,
    held: Held<T>,
}

enum Held<T: Ranked> {
    /// How many are of each rank ([`Counts`]): a scan finds any.
    Counts(Vec<u32>),
    /// Each value's [`Ranked::key`], to select among. Integers of the
    /// values' own width: selecting among the values widened to f64 took
    /// four times as long.
    Keys(Vec<T::Key>),
}

impl<T: Ranked + PartialEq> InOrder<T>
where
    f64: CastFrom<T>,
{
    pub(crate) fn of_view(buf: &ViewBuffer) -> Self {
        Self::of(buf.shape().iter().product(), |take| for_each_run(buf, take))
    }

    fn of_line(values: &[T]) -> Self {
        Self::of(values.len(), |take| take(values))
    }

    /// The `len` values `each_run` hands out.
    fn of(len: usize, each_run: impl FnOnce(&mut dyn FnMut(&[T]))) -> Self {
        let mut nan = false;
        let held = if is_countable::<T>(len) {
            let mut counts = Counts::new(1);
            each_run(&mut |run| counts.take(run));
            Held::Counts(counts.per_channel().swap_remove(0))
        } else {
            let mut keys = Vec::with_capacity(len);
            each_run(&mut |run| {
                for x in run {
                    #[allow(clippy::eq_op)]
                    let is_nan = x != x;
                    nan |= is_nan;
                }
                keys.extend(run.iter().map(|x| x.key()));
            });
            Held::Keys(keys)
        };
        InOrder { len, nan, held }
    }

    /// The `q`-th percentile, as [`percentile_of`] over the values as f64:
    /// widening keeps their order.
    pub(crate) fn percentile(&mut self, q: Percent) -> f64 {
        if self.len == 0 || self.nan {
            return f64::NAN;
        }
        let at = PercentileAt::of(self.len, q.q());
        let (low, next) = match &mut self.held {
            Held::Keys(keys) => {
                let (_, &mut low, above) = keys.select_nth_unstable(at.lo);
                (T::of_key(low), above.iter().copied().min().map(T::of_key))
            }
            Held::Counts(counts) => {
                let mut values = counts.iter().enumerate();
                let (mut value, mut past) = (0, 0);
                let mut of_rank = |rank: usize| {
                    while past <= rank {
                        let (next, &n) = values.next()?;
                        (value, past) = (next, past + n as usize);
                    }
                    Some(T::of_rank(value))
                };
                let low = of_rank(at.lo).expect("the counts add up to `len`, above any rank");
                (low, of_rank(at.lo + 1))
            }
        };
        at.between(f64::cast_from(low), next.map(f64::cast_from))
    }
}

/// [`reduce_masked`](crate::ops::reduction::reduce_masked) along `axis` 0 or
/// 1: each line's masked values, per channel, reduced by `reduction`.
pub(crate) fn reduce_masked_along(
    buffer: &ViewBuffer,
    mask: &ViewBuffer,
    reduction: Reduction,
    axis: usize,
) -> ViewBuffer {
    let shape = buffer.shape();
    let (h, w) = (shape[0], shape[1]);
    let c = shape.get(2).copied().unwrap_or(1);
    let values = buffer.cast_to(DType::F64).to_contiguous();
    let values = values.as_slice::<f64>();
    let mask = mask.cast_to(DType::F64).to_contiguous();
    let keep = mask.as_slice::<f64>();
    let at = |y: usize, x: usize, ch: usize| values[(y * w + x) * c + ch];
    let set = |y: usize, x: usize| keep[y * w + x] > 0.0;
    let mut selected = Vec::new();
    // Axis 0 runs down each column, axis 1 along each row.
    let (lines, len) = if axis == 0 { (w, h) } else { (h, w) };
    let mut out = Vec::with_capacity(lines * c);
    for line in 0..lines {
        for ch in 0..c {
            selected.clear();
            for i in 0..len {
                let (y, x) = if axis == 0 { (i, line) } else { (line, i) };
                if set(y, x) {
                    selected.push(at(y, x, ch));
                }
            }
            out.push(reduction.of(&mut selected));
        }
    }
    let out_shape = if shape.len() == 3 {
        vec![lines, c]
    } else {
        vec![lines]
    };
    ViewBuffer::from_vec_with_shape(out, out_shape)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic values with ties, negatives and fractions.
    fn values(n: usize) -> Vec<f64> {
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        (0..n)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((state >> 40) % 41) as f64 * 0.75 - 9.0
            })
            .collect()
    }

    /// A percentile, counted or selected, of a packed buffer or a view, is
    /// [`percentile_of`] over the values as f64.
    #[test]
    fn a_percentile_is_the_one_over_the_values_as_f64() {
        let special = [-0.0, 0.0, f64::INFINITY, -0.0, f64::NEG_INFINITY, f64::NAN];
        let percents = [0.0, 1.0, 37.5, 50.0, 99.0, 100.0].map(|q| Percent::new(q).unwrap());
        // Around where 8-bit values are counted, and past where 16-bit are.
        let lengths = (0..=70).chain([255, 256, 257, 1000, 65_535, 70_000]);
        for n in lengths {
            for &dtype in DType::ALL {
                with_dtype!(dtype, T => {
                    // Few values and many ties; the same with the first of
                    // `special`; and any bits at all.
                    let ties = values(n);
                    let mut sets: Vec<Vec<T>> = (0..=special.len())
                        .map(|k| {
                            let mut set = ties.clone();
                            for (x, &v) in set.iter_mut().rev().zip(&special[..k]) {
                                *x = v;
                            }
                            crate::core::convert::convert_slice(&set)
                        })
                        .collect();
                    let any = (0..n).map(|i| (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 7);
                    sets.push(any.map(|bits| T::of_rank(bits as usize)).collect());
                    for set in sets {
                        let mut wide: Vec<f64> = set.iter().map(|&x| f64::cast_from(x)).collect();
                        let flipped: Vec<T> = set.iter().rev().copied().collect();
                        let flipped = ViewBuffer::from_vec_with_shape(flipped, vec![n]).flip(&[0]);
                        let mut held = [InOrder::of_line(&set), InOrder::of_view(&flipped)];
                        for q in percents {
                            let want = percentile_of(&mut wide, q.q());
                            for held in &mut held {
                                let got = held.percentile(q);
                                let q = q.q();
                                assert!(same(got, want), "{n} {dtype:?} p{q}: {got} is not {want}");
                            }
                        }
                    }
                });
            }
        }
    }

    /// A sum kept between one buffer's reductions changes none of them,
    /// whichever runs first, and is read (a planted sum shows in the
    /// results that start from it, and in no other).
    #[test]
    fn a_shared_sum_gives_each_reduction_its_own_result() {
        let all = [
            "sum",
            "mean",
            "std",
            "sample_std",
            "min",
            "max",
            "median",
            "count",
            "p30",
        ];
        let mut data = values(331);
        data[17] = 0.1;
        data[200] = 1e17;
        let op = |name: &str, axis| ReductionOp::By {
            reduction: Reduction::parse(name).unwrap(),
            axis,
        };
        for dtype in [DType::U8, DType::I16, DType::F32, DType::F64] {
            let buf = ViewBuffer::from_vec_with_shape(data.clone(), vec![331]).cast(dtype);
            let alone = |name: &str| op(name, None).execute(&buf).as_slice::<f64>()[0].to_bits();
            for first in 0..all.len() {
                let sum = SharedSum::default();
                for name in all.iter().cycle().skip(first).take(all.len()) {
                    let shared = op(name, None).execute_sharing(&buf, &sum);
                    assert_eq!(
                        shared.as_slice::<f64>()[0].to_bits(),
                        alone(name),
                        "{name} {dtype:?}"
                    );
                }
                assert!(sum.get().is_some());
            }
            for name in all {
                let planted = SharedSum::new(Some(12345.0));
                let got = op(name, None)
                    .execute_sharing(&buf, &planted)
                    .as_slice::<f64>()[0];
                let starts_from_it = ["sum", "mean", "std", "sample_std"].contains(&name);
                assert_eq!(
                    got.to_bits() != alone(name),
                    starts_from_it,
                    "{name} {dtype:?}"
                );
                // Along an axis each line has its own sum.
                let lines = op(name, Some(0)).execute_sharing(&buf, &planted);
                assert_eq!(
                    lines.as_slice::<f64>()[0].to_bits(),
                    alone(name),
                    "{name} along an axis"
                );
            }
        }
    }

    /// Every line of `buf` along `axis`, in the row-major order of the other
    /// axes: each packed element scattered to its line by index arithmetic.
    fn reference_lines<T: ViewType>(buf: &ViewBuffer, axis: usize) -> Vec<Vec<T>> {
        let shape = buf.shape().to_vec();
        let packed = buf.to_contiguous();
        let data = packed.as_slice::<T>();
        let len = shape[axis];
        let mut lines = vec![Vec::with_capacity(len); line_count(&shape, axis)];
        for (i, &v) in data.iter().enumerate() {
            let (mut rest, mut slot, mut weight) = (i, 0, 1);
            for d in (0..shape.len()).rev() {
                let c = rest % shape[d];
                rest /= shape[d];
                if d != axis {
                    slot += c * weight;
                    weight *= shape[d];
                }
            }
            lines[slot].push(v);
        }
        lines
    }

    /// The layouts a line is read from: packed, a transpose, and a flip of
    /// every axis.
    fn layouts(buf: &ViewBuffer) -> Vec<ViewBuffer> {
        let rank = buf.shape().len();
        let reversed: Vec<usize> = (0..rank).rev().collect();
        let mut out = vec![buf.clone(), buf.permute(&reversed)];
        out.push(buf.flip(&(0..rank).collect::<Vec<_>>()));
        out
    }

    /// A line's reduction before the lines were folded together: each
    /// statistic over the line on its own, one element after another.
    fn one_line<T>(line: &[T], reduction: Reduction) -> f64
    where
        T: ViewType + PartialOrd,
        f64: CastFrom<T>,
    {
        let wide = |&x: &T| f64::cast_from(x);
        let n = line.len() as f64;
        let total = || line.iter().map(wide).sum::<f64>();
        let std = |ddof: f64| {
            if n - ddof <= 0.0 {
                return f64::NAN;
            }
            let mean = total() / n;
            // Not `powi`, which is `pow` on Windows: another last bit now and then.
            let square = |apart: f64| apart * apart;
            let squares = line.iter().map(|x| square(wide(x) - mean)).sum::<f64>();
            (squares / (n - ddof)).sqrt()
        };
        let extreme = |want| wide(&line[arg_extreme(line, want)]);
        let percentile = |q| percentile_of(&mut line.iter().map(wide).collect::<Vec<_>>(), q);
        match reduction {
            Reduction::Percentile(q) => percentile(q.q()),
            Reduction::Named(stat) => match stat {
                Statistic::Sum => 0.0 + total(),
                Statistic::Mean => total() / n,
                Statistic::Min => extreme(Less),
                Statistic::Max => extreme(Greater),
                Statistic::Std => std(0.0),
                Statistic::SampleStd => std(1.0),
                Statistic::Median => percentile(50.0),
                Statistic::Count => n,
            },
        }
    }

    /// The place of a line's first extreme: of its first NaN if it has one,
    /// else of the first value no other beats. Written out rather than folded
    /// with the rule the kernels fold with (`ops::util::displaces`).
    fn arg_extreme<T: PartialOrd>(line: &[T], want: std::cmp::Ordering) -> usize {
        let first_nan = line.iter().position(|x| x.partial_cmp(x).is_none());
        let mut best = 0;
        for (i, x) in line.iter().enumerate() {
            if x.partial_cmp(&line[best]) == Some(want) {
                best = i;
            }
        }
        first_nan.unwrap_or(best)
    }

    const SHAPES: &[&[usize]] = &[
        &[7],
        &[1],
        &[4, 5],
        &[1, 6],
        &[3, 4, 3],
        &[5, 1, 2],
        &[2, 3, 2, 4],
        // A line longer than the walk's own scratch.
        &[9000, 2],
        // Each way of folding, either side of where the next takes over:
        // rows of 3, 4 and other widths, short and long adjacent lines, and
        // more 16-bit values than an i32 adds up.
        &[6, 5, 4],
        &[5, 3],
        &[60, 7],
        &[60, 8],
        &[300, 16],
        &[40, 17],
        &[5, 256],
        &[5, 700],
        &[2, 70, 3],
        &[70_000, 2],
        &[64, 48, 3],
    ];

    /// Few values with many ties and halves; every bit pattern; and, for a
    /// float, zeros of both signs, infinities and a NaN here and there.
    fn data_sets<T: Ranked + CastFrom<f64>>(n: usize) -> Vec<Vec<T>> {
        let ties = values(n);
        let any_bits = |i: usize| (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 7;
        let mut specials = ties.clone();
        let odd = [0.0, -0.0, f64::INFINITY, f64::NEG_INFINITY, f64::NAN];
        for (i, x) in specials.iter_mut().enumerate() {
            let pick = any_bits(i) % 29;
            *x = odd.get(pick as usize).copied().unwrap_or(*x);
        }
        let mut one_nan = ties.clone();
        one_nan[n / 2] = f64::NAN;
        vec![
            crate::core::convert::convert_slice(&ties),
            crate::core::convert::convert_slice(&specials),
            crate::core::convert::convert_slice(&one_nan),
            (0..n).map(|i| T::of_rank(any_bits(i) as usize)).collect(),
        ]
    }

    /// Every axis line the kernels read is the line the per-element
    /// reference gathers, for every dtype, rank, axis and layout: a
    /// statistic and an arg-extreme over each are bit-identical, as is a
    /// statistic over the whole buffer.
    #[test]
    fn axis_lines_match_a_per_element_reference() {
        let named = Statistic::NAMED.iter().map(|&(_, s)| Reduction::Named(s));
        let reductions: Vec<_> = named
            .chain([Reduction::Percentile(Percent::MEDIAN)])
            .collect();
        for &dtype in DType::ALL {
            for &shape in SHAPES {
                let n: usize = shape.iter().product();
                if n > 100_000 && !crate::kernels::sum::is_narrow(dtype) {
                    continue; // These lines are about 16-bit sums.
                }
                // One set where a debug build would take seconds over more;
                // for those lines, the one whose sums are large.
                let sets = match n {
                    0..=1000 => 0..4,
                    1001..=100_000 => 1..2,
                    _ => 3..4,
                };
                with_dtype!(dtype, T => for data in data_sets::<T>(n).drain(sets) {
                    let base = ViewBuffer::from_vec_with_shape(data, shape.to_vec());
                    for view in layouts(&base) {
                        let all = view.to_contiguous();
                        for &reduction in &reductions {
                            let got = reduce_by(&view, reduction, None, None).as_slice::<f64>()[0];
                            let want = one_line(all.as_slice::<T>(), reduction);
                            assert!(same(got, want), "{reduction:?} {dtype:?} {shape:?}: {got} is not {want}");
                        }
                        for axis in 0..shape.len() {
                            lines_match::<T>(&view, axis, &reductions);
                        }
                    }
                });
            }
        }
    }

    /// The same bits, or both NaN.
    fn same(a: f64, b: f64) -> bool {
        a.to_bits() == b.to_bits() || a.is_nan() && b.is_nan()
    }

    /// Every line of `view` along `axis`, and each statistic and arg-extreme
    /// of it, against [`reference_lines`] reduced [`one_line`] at a time.
    fn lines_match<T>(view: &ViewBuffer, axis: usize, reductions: &[Reduction])
    where
        T: ViewType + PartialOrd,
        f64: CastFrom<T>,
    {
        let case = format!("{:?} {:?} axis {axis}", view.dtype(), view.shape());
        let lines = reference_lines::<T>(view, axis);
        let mut seen = 0;
        for_each_line::<T>(view, axis, |line| {
            let pairs = line.iter().zip(&lines[seen]);
            assert!(
                line.len() == lines[seen].len()
                    && pairs
                        .into_iter()
                        .all(|(&a, &b)| same(f64::cast_from(a), f64::cast_from(b))),
                "{case} line {seen}"
            );
            seen += 1;
        });
        assert_eq!(seen, lines.len());
        for &reduction in reductions {
            let got = reduce_by(view, reduction, Some(axis as u32), None);
            assert_eq!(got.shape(), &reduced_shape(view.shape(), axis)[..]);
            for (i, (&got, line)) in got.as_slice::<f64>().iter().zip(&lines).enumerate() {
                let want = one_line(line, reduction);
                assert!(
                    same(got, want),
                    "{reduction:?} {case} line {i}: {got} is not {want}"
                );
            }
        }
        for (op, want) in [
            (ReductionOp::ArgMax { axis: axis as u32 }, Greater),
            (ReductionOp::ArgMin { axis: axis as u32 }, Less),
        ] {
            let got = op.execute_arg(view);
            let expected: Vec<i64> = lines.iter().map(|l| arg_extreme(l, want) as i64).collect();
            assert_eq!(got.as_slice::<i64>(), &expected[..], "{case}");
            assert_eq!(got.shape(), &reduced_shape(view.shape(), axis)[..]);
        }
    }
}
