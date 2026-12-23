//! Reduction kernels: the global, per-axis, block and masked-select loops
//! behind `ReductionOp::execute`.

use crate::core::buffer::ViewBuffer;
use crate::core::convert::CastFrom;
use crate::core::dtype::{DType, ViewType};
use crate::core::map::for_each_run;
use crate::core::order::Ranked;
use crate::core::strided::RunSink;
use crate::kernels::counts::{is_countable, Counts};
use crate::kernels::sum::{self, SquaredFrom, SUM_START};
use crate::ops::reduction::{Percent, Reduction, ReductionOp, SharedSum, Statistic};
use crate::ops::util::{displaces, extreme};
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
        crate::core::dtype::with_dtype!(buffer.dtype(), T => {
            self.reduce_axis_argmax::<T>(buffer, axis, is_max)
        })
    }

    fn reduce_axis_argmax<T>(&self, buffer: &ViewBuffer, axis: usize, is_max: bool) -> ViewBuffer
    where
        T: Copy + PartialOrd + ViewType,
    {
        let want = if is_max { Greater } else { Less };
        let mut output = Vec::with_capacity(line_count(buffer.shape(), axis));
        for_each_line::<T>(buffer, axis, |line| {
            let mut best_val = line[0];
            let mut best_idx = 0usize;
            for (a, &val) in line.iter().enumerate().skip(1) {
                if displaces(&best_val, &val, want) {
                    best_val = val;
                    best_idx = a;
                }
            }
            output.push(best_idx as i64);
        });
        ViewBuffer::from_vec_with_shape(output, reduced_shape(buffer.shape(), axis))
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

/// `f` over each line of `buffer` along `axis`, as an f64 buffer of the
/// remaining axes (`[1]` for a 1-D input).
fn reduce_axis_to_f64<T, F>(buffer: &ViewBuffer, axis: usize, f: F) -> ViewBuffer
where
    T: ViewType,
    F: Fn(&[T]) -> f64,
{
    let mut output = Vec::with_capacity(line_count(buffer.shape(), axis));
    for_each_line::<T>(buffer, axis, |line| output.push(f(line)));
    ViewBuffer::from_vec_with_shape(output, reduced_shape(buffer.shape(), axis))
}

/// `reduce(reduction, axis)`: the one implementation of each statistic over
/// a whole buffer or along an axis, in f64. A count is the line length, and
/// lines of no values reduce to what [`Reduction::of`] gives over none.
///
/// `sum` is the whole buffer's [`total`], for a caller reducing one buffer
/// several ways ([`SharedSum`]): read by a whole-buffer sum, mean or
/// standard deviation, and computed by the first of them. A reduction along
/// an axis has a sum per line and reads none of it.
pub(crate) fn reduce_by(
    buf: &ViewBuffer,
    reduction: Reduction,
    axis: Option<u32>,
    sum: Option<&SharedSum>,
) -> ViewBuffer {
    let shape = buf.shape();
    let line = axis.map_or(shape.iter().product(), |a| shape[a as usize]);
    let count = reduction == Reduction::Named(Statistic::Count);
    if line == 0 || count {
        // A count, or lines of no values: one value fills the output.
        let value = if count {
            line as f64
        } else {
            reduction.of(&mut [])
        };
        return match axis {
            None => ViewBuffer::from_scalar(value),
            Some(a) => {
                let mut out: Vec<usize> = shape.to_vec();
                out.remove(a as usize);
                if out.is_empty() {
                    out.push(1);
                }
                let n = out.iter().product();
                ViewBuffer::from_vec_with_shape(vec![value; n], out)
            }
        };
    }
    crate::core::dtype::with_dtype!(buf.dtype(), T => match axis {
        None => ViewBuffer::from_scalar(line_stat::<T>(buf.as_slice::<T>(), reduction, sum)),
        Some(a) => reduce_axis_to_f64::<T, _>(buf, a as usize, |values: &[T]| {
            line_stat::<T>(values, reduction, None)
        }),
    })
}

/// `reduction` of a non-empty line of `T` values, in f64. A min or max is
/// taken in `T` (by [`extreme`], the NaN rule's fold), then widened.
fn line_stat<T>(values: &[T], reduction: Reduction, sum: Option<&SharedSum>) -> f64
where
    T: Ranked + PartialOrd + Default,
    f64: CastFrom<T>,
    i64: CastFrom<T>,
{
    let wide = f64::cast_from;
    let stat = match reduction {
        Reduction::Percentile(q) => return InOrder::of_line(values).percentile(q),
        Reduction::Named(stat) => stat,
    };
    match stat {
        Statistic::Sum => sum_f64(values, sum),
        Statistic::Mean => mean_f64(values, sum),
        Statistic::Min => wide(extreme(values, Less)),
        Statistic::Max => wide(extreme(values, Greater)),
        Statistic::Std => std_f64(values, 0, sum),
        Statistic::SampleStd => std_f64(values, 1, sum),
        Statistic::Median => InOrder::of_line(values).percentile(Percent::MEDIAN),
        Statistic::Count => values.len() as f64,
    }
}

/// The values added up in order, in f64: the one addition a sum, a mean and
/// a standard deviation each start from, so a `sum` kept from one of them is
/// the number the others would have computed.
fn total<T: ViewType>(values: &[T], sum: Option<&SharedSum>) -> f64
where
    f64: CastFrom<T>,
    i64: CastFrom<T>,
{
    if let Some(known) = sum.and_then(SharedSum::get) {
        return known;
    }
    let added = sum::sum(SUM_START, values);
    if let Some(sum) = sum {
        sum.set(Some(added));
    }
    added
}

/// The f64 mean of `values`.
fn mean_f64<T: ViewType>(values: &[T], sum: Option<&SharedSum>) -> f64
where
    f64: CastFrom<T>,
    i64: CastFrom<T>,
{
    total(values, sum) / values.len() as f64
}

/// The standard deviation of `values` with `ddof` delta degrees of freedom:
/// NaN when there are no more than `ddof` values.
fn std_f64<T: ViewType>(values: &[T], ddof: u8, sum: Option<&SharedSum>) -> f64
where
    f64: CastFrom<T>,
    i64: CastFrom<T>,
{
    let n = values.len() as f64;
    let denominator = n - ddof as f64;
    if denominator <= 0.0 {
        return f64::NAN;
    }
    let mean = mean_f64(values, sum);
    let squares = sum::sum_terms(SUM_START, values, SquaredFrom(mean));
    (squares / denominator).sqrt()
}

/// The f64 sum of `values`: the one sum `reduce("sum")` reads, whole or
/// along an axis. A sum of nothing is +0, not `f64`'s `Sum` identity, -0.
fn sum_f64<T: ViewType>(values: &[T], sum: Option<&SharedSum>) -> f64
where
    f64: CastFrom<T>,
    i64: CastFrom<T>,
{
    0.0 + total(values, sum)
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
    let mut block = Vec::with_capacity(bh * bw);
    for by in 0..oh {
        for bx in 0..ow {
            for ch in 0..c {
                block.clear();
                for y in by * bh..((by + 1) * bh).min(h) {
                    for x in bx * bw..((bx + 1) * bw).min(w) {
                        block.push(values[(y * w + x) * c + ch]);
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
            Statistic::Count => return n as f64,
            // Not `sum()` of nothing, which is -0 (`f64`'s `Sum` identity).
            Statistic::Sum if n == 0 => return 0.0,
            Statistic::Sum => return values.iter().sum(),
            _ if n == 0 => return f64::NAN,
            Statistic::Mean
            | Statistic::Min
            | Statistic::Max
            | Statistic::Std
            | Statistic::SampleStd
            | Statistic::Median => {}
        }
        match stat {
            Statistic::Mean => values.iter().sum::<f64>() / n as f64,
            Statistic::Min => extreme(values, Less),
            Statistic::Max => extreme(values, Greater),
            Statistic::Std | Statistic::SampleStd => {
                let ddof = usize::from(stat == Statistic::SampleStd);
                if n <= ddof {
                    return f64::NAN;
                }
                let mean = values.iter().sum::<f64>() / n as f64;
                let squares = values.iter().map(|v| (v - mean).powi(2)).sum::<f64>();
                (squares / (n - ddof) as f64).sqrt()
            }
            Statistic::Median => percentile_of(values, 50.0),
            Statistic::Count | Statistic::Sum => unreachable!("answered above"),
        }
    }

    /// The reduction `s` spells: a [`Statistic`]'s name, or `"pNN"`.
    pub fn parse(s: &str) -> Result<Self, String> {
        if let Some(stat) = crate::naming::lookup(Statistic::NAMED, s) {
            return Ok(Reduction::Named(stat));
        }
        // A percentile's digits only: no sign, exponent, space or bare dot,
        // which `f64::from_str` would otherwise take.
        let digits = s.strip_prefix('p').filter(|q| {
            let mut parts = q.split('.');
            let whole = parts.next().unwrap_or("");
            let frac = parts.next();
            parts.next().is_none()
                && !whole.is_empty()
                && whole.bytes().all(|b| b.is_ascii_digit())
                && frac.is_none_or(|f| !f.is_empty() && f.bytes().all(|b| b.is_ascii_digit()))
        });
        if let Some(q) = digits.and_then(|q| q.parse::<f64>().ok()) {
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
    use crate::core::dtype::with_dtype;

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
                                assert!(
                                    got.to_bits() == want.to_bits() || got.is_nan() && want.is_nan(),
                                    "{n} {dtype:?} p{}: {got} is not {want}",
                                    q.q()
                                );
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
            let alone = |name: &str| op(name, None).execute(&buf).scalar_f64().unwrap().to_bits();
            for first in 0..all.len() {
                let sum = SharedSum::default();
                for name in all.iter().cycle().skip(first).take(all.len()) {
                    let shared = op(name, None).execute_sharing(&buf, &sum);
                    assert_eq!(
                        shared.scalar_f64().unwrap().to_bits(),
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
                    .scalar_f64()
                    .unwrap();
                let starts_from_it = ["sum", "mean", "std", "sample_std"].contains(&name);
                assert_eq!(
                    got.to_bits() != alone(name),
                    starts_from_it,
                    "{name} {dtype:?}"
                );
                // Along an axis each line has its own sum.
                let lines = op(name, Some(0)).execute_sharing(&buf, &planted);
                assert_eq!(
                    lines.scalar_f64().unwrap().to_bits(),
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
    ];

    /// Every axis line the kernels read is the line the per-element
    /// reference gathers, for every dtype, rank, axis and layout: a
    /// statistic and an arg-extreme over each are bit-identical.
    #[test]
    fn axis_lines_match_a_per_element_reference() {
        let reductions = [
            Reduction::Named(Statistic::Sum),
            Reduction::Named(Statistic::Mean),
            Reduction::Named(Statistic::Min),
            Reduction::Named(Statistic::Max),
            Reduction::Named(Statistic::Std),
            Reduction::Named(Statistic::SampleStd),
            Reduction::Named(Statistic::Median),
            Reduction::Percentile(Percent::MEDIAN),
        ];
        for &dtype in DType::ALL {
            for &shape in SHAPES {
                let n: usize = shape.iter().product();
                let mut data = values(n);
                if matches!(dtype, DType::F32 | DType::F64) && n > 3 {
                    data[n / 2] = f64::NAN;
                }
                let base = ViewBuffer::from_vec_with_shape(data, shape.to_vec()).cast_to(dtype);
                for view in layouts(&base) {
                    for axis in 0..view.shape().len() {
                        with_dtype!(dtype, T => {
                            let lines = reference_lines::<T>(&view, axis);
                            let mut seen = 0;
                            for_each_line::<T>(&view, axis, |line| {
                                let same = line.len() == lines[seen].len()
                                    && line.iter().zip(&lines[seen]).all(|(a, b)| {
                                        f64::cast_from(*a).to_bits() == f64::cast_from(*b).to_bits()
                                    });
                                assert!(same, "{dtype:?} {shape:?} axis {axis} line {seen}");
                                seen += 1;
                            });
                            assert_eq!(seen, lines.len());
                            for reduction in reductions {
                                let got = reduce_by(&view, reduction, Some(axis as u32), None);
                                let want: Vec<u64> = lines
                                    .iter()
                                    .map(|l| line_stat::<T>(l, reduction, None).to_bits())
                                    .collect();
                                let got: Vec<u64> =
                                    got.as_slice::<f64>().iter().map(|v| v.to_bits()).collect();
                                assert_eq!(got, want, "{dtype:?} {shape:?} axis {axis}");
                            }
                            for (op, want) in [
                                (ReductionOp::ArgMax { axis: axis as u32 }, Greater),
                                (ReductionOp::ArgMin { axis: axis as u32 }, Less),
                            ] {
                                let got = op.execute_arg(&view);
                                let expected: Vec<i64> = lines
                                    .iter()
                                    .map(|l| {
                                        let mut best = 0;
                                        for a in 1..l.len() {
                                            if displaces(&l[best], &l[a], want) {
                                                best = a;
                                            }
                                        }
                                        best as i64
                                    })
                                    .collect();
                                assert_eq!(got.as_slice::<i64>(), &expected[..]);
                                assert_eq!(got.shape(), &reduced_shape(view.shape(), axis)[..]);
                            }
                        });
                    }
                }
            }
        }
    }
}
