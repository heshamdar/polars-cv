//! Reduction kernels: the global, per-axis, block and masked-select loops
//! behind `ReductionOp::execute`.

use crate::core::buffer::ViewBuffer;
use crate::core::convert::CastFrom;
use crate::core::dtype::{DType, ViewType};
use crate::ops::reduction::{percentile_of, Percent, Reduction, ReductionOp, Statistic};
use crate::ops::util::{displaces, maximum, minimum};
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
pub(crate) fn reduce_by(buf: &ViewBuffer, reduction: Reduction, axis: Option<u32>) -> ViewBuffer {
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
        None => ViewBuffer::from_scalar(line_stat::<T>(buf.as_slice::<T>(), reduction)),
        Some(a) => reduce_axis_to_f64::<T, _>(buf, a as usize, |values: &[T]| {
            line_stat::<T>(values, reduction)
        }),
    })
}

/// `reduction` of a non-empty line of `T` values, in f64. A min or max is
/// taken in `T` (by [`maximum`]/[`minimum`]'s NaN rule), then widened.
fn line_stat<T>(values: &[T], reduction: Reduction) -> f64
where
    T: Copy + PartialOrd,
    f64: CastFrom<T>,
{
    let wide = f64::cast_from;
    let stat = match reduction {
        Reduction::Percentile(q) => return percentile_line(values, q),
        Reduction::Named(stat) => stat,
    };
    match stat {
        Statistic::Sum => sum_f64(values),
        Statistic::Mean => mean_f64(values),
        Statistic::Min => wide(values.iter().copied().fold(values[0], minimum)),
        Statistic::Max => wide(values.iter().copied().fold(values[0], maximum)),
        Statistic::Std => std_f64(values, 0),
        Statistic::SampleStd => std_f64(values, 1),
        Statistic::Median => percentile_line(values, Percent::MEDIAN),
        Statistic::Count => values.len() as f64,
    }
}

/// The `q`-th percentile of `values`, widened to f64 ([`percentile_of`]).
fn percentile_line<T: Copy>(values: &[T], q: Percent) -> f64
where
    f64: CastFrom<T>,
{
    let mut wide: Vec<f64> = values.iter().map(|&x| f64::cast_from(x)).collect();
    percentile_of(&mut wide, q.q())
}

/// The f64 mean of `values`.
fn mean_f64<T: Copy>(values: &[T]) -> f64
where
    f64: CastFrom<T>,
{
    let sum: f64 = values.iter().map(|&x| f64::cast_from(x)).sum();
    sum / values.len() as f64
}

/// The standard deviation of `values` with `ddof` delta degrees of freedom:
/// NaN when there are no more than `ddof` values.
fn std_f64<T: Copy>(values: &[T], ddof: u8) -> f64
where
    f64: CastFrom<T>,
{
    let n = values.len() as f64;
    let denominator = n - ddof as f64;
    if denominator <= 0.0 {
        return f64::NAN;
    }
    let mean = mean_f64(values);
    let variance: f64 = values
        .iter()
        .map(|&x| {
            let xf = f64::cast_from(x);
            (xf - mean).powi(2)
        })
        .sum::<f64>()
        / denominator;
    variance.sqrt()
}

/// The f64 sum of `values`: the one sum `reduce("sum")` reads, whole or
/// along an axis. A sum of nothing is +0, not `f64`'s `Sum` identity, -0.
fn sum_f64<T: Copy>(values: &[T]) -> f64
where
    f64: CastFrom<T>,
{
    0.0 + values.iter().map(|&x| f64::cast_from(x)).sum::<f64>()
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
                                let got = reduce_by(&view, reduction, Some(axis as u32));
                                let want: Vec<u64> = lines
                                    .iter()
                                    .map(|l| line_stat::<T>(l, reduction).to_bits())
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
