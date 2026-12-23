//! The element-wise engine: **the one way a per-value compute op runs.**
//!
//! Every op whose output element depends only on its input element (and, for
//! a per-channel `normalize`, the element's channel) executes here: the scalar
//! family, `scale`, `relu`, `clamp`, `invert`, `adjust_gamma`,
//! `adjust_contrast`, `normalize` and fused chains. `cast` is the conversion
//! rule itself (`core::convert`).
//!
//! An op is first **lowered** ([`lower_to_scalars`], shared with fusion) to a
//! [`FusedKernel`]: read each element as f32, run the kernel's scalar passes
//! ([`Passes`], the one f32 arithmetic), write
//! `out_dtype` through the conversion rule. Ops with statistics (`normalize`,
//! `adjust_contrast`) compute them first ([`stats`]) and lower to a kernel
//! over the resulting constants. f64 input to the float-preserving ops
//! computes in f64 instead (`ScalarOp::apply_f64`), over the same constants:
//! a `ScalarOp` constant is an f64, which the f32 passes narrow where they
//! use it.
//!
//! How a kernel computes is decided once, here ([`strategy`]):
//! - **Integer affine** when the kernel is exactly `clamp(±x + c)` over
//!   8/16-bit input into the same dtype (`invert`, an integer shift).
//! - **Lookup table** for 8-bit input, and 16-bit input with at least 65,536
//!   elements per table, when the work cannot vectorise (`powf`): the kernel
//!   runs over every possible input value once and each element becomes a
//!   table read. The table is built by the same passes and conversion, so the
//!   result is identical by construction.
//! - **Blocked** otherwise: blocks of elements read as f32 into an L1
//!   scratch (an f32 output's own block), run through the passes, stored by
//!   the conversion rule. Constants that differ per channel repeat along the
//!   block, so a per-channel kernel is the same vectorised loop.
//!
//! Each strategy is an element map; *where* it reads and writes is the one
//! traversal's decision (`core::map`): **in place** when the buffer is its
//! own sole owner and the output dtype is the input dtype, else into a new
//! buffer, reading a view (a crop, a flip, a transpose) where it lies.
//! Statistics are read the same way.

use std::marker::PhantomData;
use std::mem::{discriminant, MaybeUninit};

use crate::core::buffer::ViewBuffer;
use crate::core::convert::{convert_slice, CastFrom};
use crate::core::dispatch::{dispatch_mut, SimdKernelMut};
use crate::core::dtype::{with_dtype, DType, ViewType};
use crate::core::map::{map_new, map_owned, ElementMap, ElementMapInPlace};
use crate::ops::compute::{ComputeOp, NormalizeMethod};
use crate::ops::scalar::{FusedKernel, ScalarOp};
use crate::ops::traits::Op;
use smallvec::SmallVec;

#[cfg(test)]
mod legacy;
#[cfg(test)]
mod tests;

/// Run the per-value compute op `op` on `buf`.
///
/// # Panics
/// Panics if `op` is not a per-value op (`cast`, the affine family).
pub(crate) fn apply(buf: ViewBuffer, op: &ComputeOp) -> ViewBuffer {
    match lower(op, &buf) {
        Lowered::Kernels(kernels) => run_kernels(buf, &kernels),
        Lowered::F64(ops) => match buf.dtype() {
            DType::F64 => map_owned::<f64, _>(buf, &F64Map(&ops)),
            dtype => with_dtype!(dtype, T => map_new::<T, f64, _>(&buf, &F64Map(&ops))),
        },
        Lowered::Zeros(out) => zeros(out, buf.shape()),
        Lowered::IntNot => match buf.dtype() {
            DType::U32 => map_owned::<u32, _>(buf, &Not),
            DType::I32 => map_owned::<i32, _>(buf, &Not),
            DType::U64 => map_owned::<u64, _>(buf, &Not),
            DType::I64 => map_owned::<i64, _>(buf, &Not),
            other => {
                unreachable!("invert lowers to a complement only for 32/64-bit, not {other:?}")
            }
        },
    }
}

/// Run one fused kernel on `buf`: [`apply`] for a kernel already built.
pub(crate) fn run_kernel(buf: ViewBuffer, kernel: &FusedKernel) -> ViewBuffer {
    run_kernels(buf, std::slice::from_ref(kernel))
}

/// What a per-value op computes once its statistics are known.
#[derive(Debug)]
enum Lowered {
    /// Read as f32, run the passes, write the kernels' (shared) `out_dtype`.
    /// One kernel applies to every element; `C` kernels apply per channel of
    /// a channels-last buffer.
    Kernels(Vec<FusedKernel>),
    /// Input whose accumulator is f64 (f64 and the 32/64-bit integers):
    /// read each element exactly as f64, compute ([`ScalarOp::apply_f64`])
    /// and write f64.
    F64(Vec<ScalarOp>),
    /// Every element is zero of this dtype (a normalize with no spread).
    Zeros(DType),
    /// `invert` of a 32/64-bit integer: `MAX + MIN - x`, the bitwise
    /// complement, in the input dtype. Those dtypes are not exact in f32, so
    /// they cannot take the scalar lowering the 8/16-bit ones do.
    IntNot,
}

fn lower(op: &ComputeOp, buf: &ViewBuffer) -> Lowered {
    let dtype = buf.dtype();
    let one = |ops: Vec<ScalarOp>, out_dtype: DType| {
        Lowered::Kernels(vec![FusedKernel { ops, out_dtype }])
    };
    match op {
        ComputeOp::Fused(kernel) => Lowered::Kernels(vec![kernel.clone()]),
        ComputeOp::Normalize { method, out_dtype } => {
            lower_normalize(*method, normalized(out_dtype), buf)
        }
        ComputeOp::NormalizePreset {
            mean,
            std,
            out_dtype,
        } => {
            let out_dtype = normalized(out_dtype);
            Lowered::Kernels(
                mean.iter()
                    .zip(std)
                    .map(|(&m, &s)| affine(m, s, out_dtype))
                    .collect(),
            )
        }
        ComputeOp::NormalizePercentile {
            low,
            high,
            out_dtype,
        } => {
            // The image's own percentiles, every channel together, over the
            // one owned copy a selection needs, read from the view where it
            // lies.
            let (lo, hi) = percentile_window(buf, *low, *high);
            window(lo, hi, normalized(out_dtype))
        }
        ComputeOp::NormalizeRange {
            low,
            high,
            out_dtype,
        } => window(*low, *high, normalized(out_dtype)),
        ComputeOp::AdjustContrast { factor } => {
            if dtype.accumulator() == DType::F64 {
                let mean = stats::mean_f64(buf);
                Lowered::F64(vec![
                    ScalarOp::Sub(mean),
                    ScalarOp::Mul(*factor),
                    ScalarOp::Add(mean),
                ])
            } else {
                let mean = stats::contrast_mean_f32(buf);
                one(
                    vec![
                        ScalarOp::Sub(mean.into()),
                        ScalarOp::Mul(*factor),
                        ScalarOp::Add(mean.into()),
                    ],
                    DType::F32,
                )
            }
        }
        ComputeOp::Cast { .. }
        | ComputeOp::Affine(_)
        | ComputeOp::RotateAffine { .. }
        | ComputeOp::WarpAffine { .. }
        | ComputeOp::RotateAndScale { .. }
        | ComputeOp::Rotate { .. } => {
            panic!("internal: `{}` is not a per-value op", op.name())
        }
        // The scalar family, scale, relu, clamp, gamma and invert: the
        // shared lowering.
        _ => {
            let out_dtype = op.output_dtype_rule().resolve(dtype);
            let mut ops = Vec::new();
            match (op, dtype) {
                (ComputeOp::Invert, DType::U32 | DType::I32 | DType::U64 | DType::I64) => {
                    return Lowered::IntNot;
                }
                // f64 and the 32/64-bit integers compute in f64
                // (`DType::accumulator`) and store f64 (`PromoteToFloat`).
                // Gamma maps the input's own range, its maximum exact here.
                (ComputeOp::AdjustGamma { gamma }, _) if dtype.accumulator() == DType::F64 => {
                    let max = dtype.value_range_max();
                    return Lowered::F64(vec![
                        ScalarOp::Div(max),
                        ScalarOp::Clamp(0.0, 1.0),
                        ScalarOp::Pow(*gamma),
                        ScalarOp::Mul(max),
                    ]);
                }
                // Brightness saturates at the input's own range, exact here.
                (ComputeOp::AdjustBrightness { factor }, _)
                    if dtype.accumulator() == DType::F64 =>
                {
                    return Lowered::F64(vec![
                        ScalarOp::Mul(*factor),
                        ScalarOp::Clamp(0.0, dtype.value_range_max()),
                    ]);
                }
                _ if dtype.accumulator() == DType::F64 => {
                    debug_assert_eq!(out_dtype, DType::F64, "`{}` stores f64", op.name());
                    // Lowered as for any float: invert's maximum is 1, and
                    // gamma and brightness are handled above.
                    assert!(
                        lower_to_scalars(op, DType::F32, true, &mut ops),
                        "internal: `{}` has no scalar lowering",
                        op.name()
                    );
                    return Lowered::F64(ops);
                }
                _ => {}
            }
            if lower_to_scalars(op, dtype, true, &mut ops) {
                return one(ops, out_dtype);
            }
            panic!(
                "internal: `{}` has no scalar lowering for {dtype:?}",
                op.name()
            )
        }
    }
}

/// A normalize op's output dtype: computed in f32, then cast to `out_dtype`
/// (f32 when none is given), as its `output_dtype_rule` states.
fn normalized(out_dtype: &Option<DType>) -> DType {
    out_dtype.unwrap_or(DType::F32)
}

/// `(x - sub) / div` in f32 (the normalize family's arithmetic), as
/// `out_dtype`.
fn affine(sub: f32, div: f32, out_dtype: DType) -> FusedKernel {
    FusedKernel {
        ops: vec![ScalarOp::Sub(sub.into()), ScalarOp::Div(div.into())],
        out_dtype,
    }
}

/// `normalize(method=)`: by the image's own min/max or mean/std; a buffer
/// with no spread is zeros.
fn lower_normalize(method: NormalizeMethod, out_dtype: DType, buf: &ViewBuffer) -> Lowered {
    match method {
        NormalizeMethod::MinMax => {
            let (min, max) = stats::min_max_f32(buf);
            let range = max - min;
            if range == 0.0 {
                Lowered::Zeros(out_dtype)
            } else {
                Lowered::Kernels(vec![affine(min, range, out_dtype)])
            }
        }
        NormalizeMethod::ZScore => {
            let (mean, var) = stats::mean_var_f64(buf);
            let std = var.sqrt() as f32;
            if std == 0.0 {
                Lowered::Zeros(out_dtype)
            } else {
                Lowered::Kernels(vec![affine(mean as f32, std, out_dtype)])
            }
        }
    }
}

/// The window `normalize_percentile` maps to [0, 1]: the `low` and `high`
/// percentiles of `buf`'s values, every channel together, by the one
/// interpolation (`reduction::percentile_of`); NaN over no value.
pub(crate) fn percentile_window(
    buf: &ViewBuffer,
    low: crate::ops::reduction::Percent,
    high: crate::ops::reduction::Percent,
) -> (f32, f32) {
    let mut values = stats::values_f64(buf);
    let mut at = |p: crate::ops::reduction::Percent| {
        crate::kernels::reduction::percentile_of(&mut values, p.q()) as f32
    };
    (at(low), at(high))
}

/// `[lo, hi]` mapped to [0, 1], clipped outside it; an empty window has no
/// spread, so every element is zero (as minmax over a constant image). A NaN
/// end is no window at all: it carries through the kernels (which propagate
/// NaN), as minmax's does, rather than reading as an empty one.
fn window(lo: f32, hi: f32, out_dtype: DType) -> Lowered {
    if hi <= lo {
        return Lowered::Zeros(out_dtype);
    }
    Lowered::Kernels(vec![FusedKernel {
        ops: vec![
            ScalarOp::Sub(lo.into()),
            ScalarOp::Div((hi - lo).into()),
            ScalarOp::Max(0.0),
            ScalarOp::Min(1.0),
        ],
        out_dtype,
    }])
}

fn zeros(out_dtype: DType, shape: &[usize]) -> ViewBuffer {
    let n = shape.iter().product::<usize>();
    with_dtype!(out_dtype, T => ViewBuffer::from_vec_with_shape(vec![0 as T; n], shape.to_vec()))
}

/// How a kernel computes each element. Every strategy is an element map run
/// by the one traversal (`core::map`), which decides whether it writes in
/// place and how a view is read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Strategy {
    /// The kernel is `clamp(sign·x + offset)` exactly: integer adds,
    /// subtracts and negations over 8/16-bit input returning the same dtype
    /// (`invert`, an integer brightness shift). Runs in integers at the speed
    /// of the op written natively.
    IntAffine { sign: i32, offset: i32 },
    /// Evaluate the kernel once per possible input value, then read a table.
    Lut,
    /// Stream fixed-size blocks through an f32 scratch in L1: convert in,
    /// run the passes, convert out. No image-sized f32 intermediate.
    Blocked,
}

/// **The one decision** of how a kernel runs.
///
/// A kernel that is an integer affine map of 8/16-bit input into the same
/// dtype runs in integers ([`int_affine`]).
///
/// A lookup table pays only when the per-value work cannot vectorise: a
/// `powf` per element (gamma). It needs an enumerable input (8-bit; 16-bit
/// once there are at least as many elements per table as entries). A
/// vectorisable kernel such as `255 - x` streams faster than a table read
/// (measured 0.23 vs 4.1 ms for a 1024² RGB u8 invert), one with constants
/// per channel included. Everything else streams in blocks.
pub(crate) fn strategy(in_dtype: DType, n_elems: usize, kernels: &[FusedKernel]) -> Strategy {
    let tables = kernels.len();
    if let [kernel] = kernels {
        if kernel.out_dtype == in_dtype
            && matches!(in_dtype, DType::U8 | DType::I8 | DType::U16 | DType::I16)
        {
            if let Some((sign, offset)) = int_affine(&kernel.ops) {
                return Strategy::IntAffine { sign, offset };
            }
        }
    }
    let enumerable = match in_dtype {
        DType::U8 | DType::I8 => true,
        DType::U16 | DType::I16 => n_elems >= tables * (1 << 16),
        _ => false,
    };
    let costly = kernels
        .iter()
        .any(|k| k.ops.iter().any(scalar_op_is_costly));
    if enumerable && costly {
        Strategy::Lut
    } else {
        Strategy::Blocked
    }
}

/// `(sign, offset)` when `ops` compute exactly `sign·x + offset` for every
/// 8/16-bit `x`: only integer `Add`/`Sub`, `Neg` and `Mul(±1)`, with every
/// intermediate below 2^24 in magnitude so each f32 step is exact. The f32
/// result is then an integer, which the output conversion only saturates,
/// so `clamp(sign·x + offset)` in integers is the same value. Each constant
/// is read as the f32 the passes would use, so this is the same kernel.
fn int_affine(ops: &[ScalarOp]) -> Option<(i32, i32)> {
    const LIMIT: i64 = 1 << 21;
    let int = |c: f64| {
        let c = c as f32;
        (c.fract() == 0.0 && (c.abs() as i64) <= LIMIT).then_some(c as i64)
    };
    let (mut sign, mut offset) = (1i64, 0i64);
    for op in ops {
        match *op {
            ScalarOp::Add(c) => offset += int(c)?,
            ScalarOp::Sub(c) => offset -= int(c)?,
            ScalarOp::Neg => (sign, offset) = (-sign, -offset),
            ScalarOp::Mul(c) if c as f32 == -1.0 => (sign, offset) = (-sign, -offset),
            ScalarOp::Mul(c) if c as f32 == 1.0 => {}
            _ => return None,
        }
        if offset.abs() > LIMIT {
            return None;
        }
    }
    Some((sign as i32, offset as i32))
}

/// An op with no vector instruction: `powf` is a libm call per element.
fn scalar_op_is_costly(op: &ScalarOp) -> bool {
    matches!(op, ScalarOp::Pow(_))
}

fn run_kernels(buf: ViewBuffer, kernels: &[FusedKernel]) -> ViewBuffer {
    let out_dtype = kernels[0].out_dtype;
    assert!(
        kernels.iter().all(|k| k.out_dtype == out_dtype),
        "internal: per-channel kernels must share an output dtype"
    );
    let n = buf.shape().iter().product::<usize>();
    assert!(
        kernels.len() == 1 || n % kernels.len() == 0,
        "internal: {} per-channel kernels over {n} elements",
        kernels.len()
    );
    let in_dtype = buf.dtype();
    match strategy(in_dtype, n, kernels) {
        Strategy::IntAffine { sign, offset } => {
            let map = IntAffine { sign, offset };
            match in_dtype {
                DType::U8 => map_owned::<u8, _>(buf, &map),
                DType::I8 => map_owned::<i8, _>(buf, &map),
                DType::U16 => map_owned::<u16, _>(buf, &map),
                DType::I16 => map_owned::<i16, _>(buf, &map),
                other => {
                    unreachable!("strategy picks integer affine only for 8/16-bit, not {other:?}")
                }
            }
        }
        Strategy::Lut => match in_dtype {
            DType::U8 => run_lut::<u8>(buf, kernels),
            DType::I8 => run_lut::<i8>(buf, kernels),
            DType::U16 => run_lut::<u16>(buf, kernels),
            DType::I16 => run_lut::<i16>(buf, kernels),
            other => unreachable!("strategy picks a table only for 8/16-bit, not {other:?}"),
        },
        Strategy::Blocked if in_dtype == out_dtype => {
            with_dtype!(in_dtype, S => map_owned::<S, _>(buf, &Blocked::<S, S>::new(kernels)))
        }
        Strategy::Blocked => with_dtype!(in_dtype, S => with_dtype!(out_dtype, D => {
            map_new(&buf, &Blocked::<S, D>::new(kernels))
        })),
    }
}

/// An 8/16-bit element type the integer affine strategy runs over.
trait SmallInt: ViewType {
    /// `data[i] = clamp(sign·data[i] + offset)`.
    fn affine_in_place(data: &mut [Self], sign: i32, offset: i32);
    /// `dst[i] = clamp(sign·src[i] + offset)`.
    fn affine_into(src: &[Self], dst: &mut [MaybeUninit<Self>], sign: i32, offset: i32);
}

/// The affine map on one element type, in the narrowest lanes that are
/// exact:
/// - `x → MAX + MIN − x` (`invert`) cannot saturate, so it is native wrapping
///   arithmetic in the element type itself (as many lanes as bytes allow);
/// - otherwise in `$wide` (i16 for 8-bit, i32 for 16-bit), after clamping the
///   offset to `±2·(MAX − MIN)`: beyond that every element saturates to the
///   same bound whatever the offset, so the clamp changes no result and keeps
///   `sign·x + offset` inside `$wide`.
macro_rules! small_int {
    ($t:ty, $wide:ty) => {
        impl SmallInt for $t {
            #[inline(always)]
            fn affine_in_place(data: &mut [Self], sign: i32, offset: i32) {
                let (min, max) = (i32::from(<$t>::MIN), i32::from(<$t>::MAX));
                if sign == -1 && offset == max + min {
                    let o = offset as $t;
                    for x in data.iter_mut() {
                        *x = o.wrapping_sub(*x);
                    }
                    return;
                }
                let span = 2 * (max - min);
                let (s, o) = (sign as $wide, offset.clamp(-span, span) as $wide);
                let (lo, hi) = (min as $wide, max as $wide);
                for x in data.iter_mut() {
                    *x = (s * (*x as $wide) + o).clamp(lo, hi) as $t;
                }
            }

            #[inline(always)]
            fn affine_into(src: &[Self], dst: &mut [MaybeUninit<Self>], sign: i32, offset: i32) {
                let (min, max) = (i32::from(<$t>::MIN), i32::from(<$t>::MAX));
                if sign == -1 && offset == max + min {
                    let o = offset as $t;
                    for (d, &x) in dst.iter_mut().zip(src) {
                        d.write(o.wrapping_sub(x));
                    }
                    return;
                }
                let span = 2 * (max - min);
                let (s, o) = (sign as $wide, offset.clamp(-span, span) as $wide);
                let (lo, hi) = (min as $wide, max as $wide);
                for (d, &x) in dst.iter_mut().zip(src) {
                    d.write((s * (x as $wide) + o).clamp(lo, hi) as $t);
                }
            }
        }
    };
}
small_int!(u8, i16);
small_int!(i8, i16);
small_int!(u16, i32);
small_int!(i16, i32);

/// The integer affine strategy's map.
#[derive(Debug, Clone, Copy)]
struct IntAffine {
    sign: i32,
    offset: i32,
}

// SAFETY: `affine_into` writes every element of `dst`.
unsafe impl<S: SmallInt> ElementMap<S, S> for IntAffine {
    #[inline(always)]
    fn map_into(&self, src: &[S], dst: &mut [MaybeUninit<S>], _at: usize) {
        S::affine_into(src, dst, self.sign, self.offset);
    }
}

impl<S: SmallInt> ElementMapInPlace<S> for IntAffine {
    #[inline(always)]
    fn map_in_place(&self, data: &mut [S]) {
        S::affine_in_place(data, self.sign, self.offset);
    }
}

/// The integer complement `!x` (`invert` of a 32/64-bit integer).
struct Not;

// SAFETY: `map_into` writes every element of `dst`.
unsafe impl<T: ViewType + std::ops::Not<Output = T>> ElementMap<T, T> for Not {
    #[inline(always)]
    fn map_into(&self, src: &[T], dst: &mut [MaybeUninit<T>], _at: usize) {
        for (d, &x) in dst.iter_mut().zip(src) {
            d.write(!x);
        }
    }
}

impl<T: ViewType + std::ops::Not<Output = T>> ElementMapInPlace<T> for Not {
    #[inline(always)]
    fn map_in_place(&self, data: &mut [T]) {
        for x in data.iter_mut() {
            *x = !*x;
        }
    }
}

/// Values a per-channel pass handles together. A multiple of the usual channel
/// counts (2, 3, 4, 6, 8), so that a channel's constant sits in the same lane
/// of every group, and of every vector width.
const LANES: usize = 24;

/// Elements per block of the blocked strategy: whole groups of lanes, in an
/// f32 scratch of just under 8 KiB on the stack, well inside L1.
const BLOCK: usize = 85 * LANES;

/// One constant of a pass in the order the elements meet it: element `i` of
/// the buffer takes channel `i % channels`'s.
struct Constant {
    /// The channels' values repeated for a period (at least [`LANES`] values,
    /// for more than one channel), then one more pixel, so that a period from
    /// any channel is a slice of it.
    values: SmallVec<[f32; 32]>,
    channels: usize,
}

impl Constant {
    fn new(per_channel: impl ExactSizeIterator<Item = f64> + Clone) -> Self {
        let channels = per_channel.len();
        let period = match channels {
            1 => 1,
            _ => channels * LANES.div_ceil(channels),
        };
        Constant {
            values: per_channel
                .map(|c| c as f32)
                .cycle()
                .take(period + channels)
                .collect(),
            channels,
        }
    }

    /// One period, starting at the constant of the buffer's element `at`.
    #[inline(always)]
    fn starting_at(&self, at: usize) -> &[f32] {
        let first = at % self.channels;
        &self.values[first..first + self.values.len() - self.channels]
    }
}

/// What one pass over a block computes.
enum Pass {
    Op(ScalarOp),
    /// `(x - a) / b`: the two ops every normalize ends in or is, in one pass,
    /// which takes little longer than the division alone.
    SubDiv,
}

/// The scalar passes of a chain: **the one f32 arithmetic** of every kernel.
///
/// Each op is a pass over the whole block, a loop with nothing to decide in
/// it, so the compiler vectorises it. One kernel applies to every element; `C`
/// kernels, the same ops over other constants, apply per channel of a
/// channels-last buffer: a pass then reads its constants from a pattern that
/// repeats along the elements.
struct Passes(Vec<(Pass, [Constant; 2])>);

impl Passes {
    /// # Panics
    /// Panics unless the kernels are one chain of ops, differing in their
    /// constants alone, and every `clamp`'s bounds are ordered.
    fn new(kernels: &[FusedKernel]) -> Self {
        let chain = &kernels[0].ops;
        assert!(
            kernels.iter().all(|k| k.ops.len() == chain.len()
                && k.ops
                    .iter()
                    .zip(chain)
                    .all(|(a, b)| discriminant(a) == discriminant(b))),
            "internal: per-channel kernels must be one chain of ops"
        );
        // Constant `k` of op `i`, over the channels.
        let constant = |i: usize, k: usize| {
            Constant::new(kernels.iter().map(move |f| f.ops[i].constants()[k]))
        };
        let mut passes = Vec::with_capacity(chain.len());
        let mut i = 0;
        while let Some(op) = chain.get(i) {
            if let (ScalarOp::Sub(_), Some(ScalarOp::Div(_))) = (op, chain.get(i + 1)) {
                passes.push((Pass::SubDiv, [constant(i, 0), constant(i + 1, 0)]));
                i += 2;
                continue;
            }
            let [a, b] = [constant(i, 0), constant(i, 1)];
            if let ScalarOp::Clamp(..) = op {
                assert!(
                    a.values.iter().zip(&b.values).all(|(lo, hi)| lo <= hi),
                    "clamp: the lower bound is above the upper one, or one is NaN"
                );
            }
            passes.push((Pass::Op(op.clone()), [a, b]));
            i += 1;
        }
        Passes(passes)
    }

    /// Every op over `data`, whose first value is element `at` of the buffer.
    #[inline(always)]
    fn run(&self, data: &mut [f32], at: usize) {
        use crate::ops::scalar::signum_numpy;
        use crate::ops::util::{maximum, minimum};
        for (pass, [a, b]) in &self.0 {
            let (a, b) = (a.starting_at(at), b.starting_at(at));
            match pass {
                Pass::SubDiv => map_block(data, a, b, |x, sub, div| (x - sub) / div),
                Pass::Op(op) => match op {
                    ScalarOp::Add(_) => map_block(data, a, b, |x, c, _| x + c),
                    ScalarOp::Sub(_) => map_block(data, a, b, |x, c, _| x - c),
                    ScalarOp::Mul(_) => map_block(data, a, b, |x, c, _| x * c),
                    ScalarOp::Div(_) => map_block(data, a, b, |x, c, _| x / c),
                    ScalarOp::Pow(_) => map_block(data, a, b, |x, c, _| x.powf(c)),
                    ScalarOp::Neg => map_block(data, a, b, |x, _, _| -x),
                    ScalarOp::Abs => map_block(data, a, b, |x, _, _| x.abs()),
                    ScalarOp::Sqrt => map_block(data, a, b, |x, _, _| x.sqrt()),
                    ScalarOp::Square => map_block(data, a, b, |x, _, _| x * x),
                    ScalarOp::Recip => map_block(data, a, b, |x, _, _| 1.0 / x),
                    ScalarOp::Min(_) => map_block(data, a, b, |x, c, _| minimum(x, c)),
                    ScalarOp::Max(_) => map_block(data, a, b, |x, c, _| maximum(x, c)),
                    ScalarOp::Sign => map_block(data, a, b, |x, _, _| signum_numpy(x)),
                    ScalarOp::Floor => map_block(data, a, b, |x, _, _| x.floor()),
                    ScalarOp::Ceil => map_block(data, a, b, |x, _, _| x.ceil()),
                    ScalarOp::Round => map_block(data, a, b, |x, _, _| x.round_ties_even()),
                    ScalarOp::Trunc => map_block(data, a, b, |x, _, _| x.trunc()),
                    ScalarOp::Relu => map_block(data, a, b, |x, _, _| maximum(x, 0.0)),
                    // `f32::clamp` without its check of the bounds, which
                    // `new` made: checked per lane, the loop stays scalar.
                    ScalarOp::Clamp(..) => map_block(data, a, b, |x, lo, hi| {
                        let x = if x < lo { lo } else { x };
                        if x > hi {
                            hi
                        } else {
                            x
                        }
                    }),
                },
            }
        }
    }
}

/// `x = f(x, a, b)` for every value of `data`, the constants `a` and `b`
/// repeating along it.
#[inline(always)]
fn map_block(data: &mut [f32], a: &[f32], b: &[f32], f: impl Fn(f32, f32, f32) -> f32) {
    if let (&[a], &[b]) = (a, b) {
        for x in data.iter_mut() {
            *x = f(*x, a, b);
        }
    } else if let (Ok(a), Ok(b)) = (<[f32; LANES]>::try_from(a), <[f32; LANES]>::try_from(b)) {
        let (groups, rest) = data.as_chunks_mut::<LANES>();
        for group in groups {
            for i in 0..LANES {
                group[i] = f(group[i], a[i], b[i]);
            }
        }
        for (i, x) in rest.iter_mut().enumerate() {
            *x = f(*x, a[i], b[i]);
        }
    } else {
        // A channel count `LANES` is no multiple of.
        for group in data.chunks_mut(a.len()) {
            for ((x, &a), &b) in group.iter_mut().zip(a).zip(b) {
                *x = f(*x, a, b);
            }
        }
    }
}

impl SimdKernelMut<f32> for Passes {
    #[inline(always)]
    fn run_mut(&self, data: &mut [f32]) {
        self.run(data, 0);
    }
}

/// The blocked strategy's map: each block of elements is read as f32, run
/// through the kernels' passes and stored as `D`.
struct Blocked<S, D> {
    passes: Passes,
    _types: PhantomData<fn(S) -> D>,
}

impl<S: ViewType, D> Blocked<S, D>
where
    f32: CastFrom<S>,
{
    fn new(kernels: &[FusedKernel]) -> Self {
        Blocked {
            passes: Passes::new(kernels),
            _types: PhantomData,
        }
    }

    /// The f32 result for `src`, a block whose first element is `at`, computed
    /// in the first `src.len()` slots of `acc`.
    #[inline(always)]
    fn compute<'a>(&self, src: &[S], acc: &'a mut [MaybeUninit<f32>], at: usize) -> &'a mut [f32] {
        let acc = &mut acc[..src.len()];
        for (a, &x) in acc.iter_mut().zip(src) {
            a.write(f32::cast_from(x));
        }
        // SAFETY: `acc` is as long as `src`, so the loop wrote every slot.
        let acc = unsafe { acc.assume_init_mut() };
        self.passes.run(acc, at);
        acc
    }
}

// SAFETY: the blocks of `dst` pair up with those of `src`, and each block
// writes one value per element.
unsafe impl<S, D> ElementMap<S, D> for Blocked<S, D>
where
    S: ViewType,
    D: ViewType + CastFrom<f32>,
    f32: CastFrom<S>,
{
    #[inline(always)]
    fn map_into(&self, src: &[S], dst: &mut [MaybeUninit<D>], at: usize) {
        for (k, (src, dst)) in src.chunks(BLOCK).zip(dst.chunks_mut(BLOCK)).enumerate() {
            let at = at + k * BLOCK;
            if let Some(dst) = as_f32_slots(dst) {
                // An f32 result is computed where it is stored.
                self.compute(src, dst, at);
                continue;
            }
            let mut scratch = [const { MaybeUninit::uninit() }; BLOCK];
            let acc = self.compute(src, &mut scratch, at);
            for (d, &a) in dst.iter_mut().zip(acc.iter()) {
                d.write(D::cast_from(a));
            }
        }
    }
}

impl<S> ElementMapInPlace<S> for Blocked<S, S>
where
    S: ViewType + CastFrom<f32>,
    f32: CastFrom<S>,
{
    #[inline(always)]
    fn map_in_place(&self, data: &mut [S]) {
        for (k, block) in data.chunks_mut(BLOCK).enumerate() {
            let at = k * BLOCK;
            if let Some(block) = as_f32_mut(block) {
                // Already f32: the passes run on the buffer's own blocks, with
                // no copy into the scratch and back (the conversions would be
                // the identity). Blocked, so a chain of passes stays in L1.
                self.passes.run(block, at);
                continue;
            }
            let mut scratch = [const { MaybeUninit::uninit() }; BLOCK];
            let acc = self.compute(block, &mut scratch, at);
            for (x, &a) in block.iter_mut().zip(acc.iter()) {
                *x = S::cast_from(a);
            }
        }
    }
}

/// `data` as f32, when that is its element type.
#[inline(always)]
fn as_f32_mut<S: ViewType>(data: &mut [S]) -> Option<&mut [f32]> {
    (S::DTYPE == DType::F32).then(|| {
        // SAFETY: `S::DTYPE` is `F32` only for `S = f32` (`ViewType`'s one
        // implementation per dtype), so this is the same slice.
        unsafe { std::slice::from_raw_parts_mut(data.as_mut_ptr().cast::<f32>(), data.len()) }
    })
}

/// [`as_f32_mut`] for slots not yet written.
#[inline(always)]
fn as_f32_slots<D: ViewType>(slots: &mut [MaybeUninit<D>]) -> Option<&mut [MaybeUninit<f32>]> {
    (D::DTYPE == DType::F32).then(|| {
        // SAFETY: as in `as_f32_mut`: `D` is `f32`, so this is the same slice.
        unsafe { std::slice::from_raw_parts_mut(slots.as_mut_ptr().cast(), slots.len()) }
    })
}

/// `entries[x]` for every element `x` of a u8 or u16 buffer, stored as
/// `out` by the conversion rule: `apply_lut`'s read, through the
/// element-map traversal (any view read where it lies; a u8/u16 buffer only
/// this read holds is written in place). Only the `entries` are converted
/// and held: no table padded to every possible input value.
pub(crate) fn lookup_column(buf: ViewBuffer, entries: &[f64], out: DType) -> ViewBuffer {
    match buf.dtype() {
        DType::U8 => lookup_typed::<u8>(buf, entries, out),
        DType::U16 => lookup_typed::<u16>(buf, entries, out),
        other => unreachable!("apply_lut refuses a {other:?} input in validate"),
    }
}

fn lookup_typed<S: LutIndex + CastFrom<f64>>(
    buf: ViewBuffer,
    entries: &[f64],
    out: DType,
) -> ViewBuffer {
    if out == S::DTYPE {
        return map_owned::<S, _>(buf, &Entries::<S, S>::new(convert_slice(entries)));
    }
    with_dtype!(out, D => map_new(&buf, &Entries::<S, D>::new(convert_slice(entries))))
}

/// A lookup table of its own entries, indexed by value. Unlike [`Lut`] (a
/// table over every possible value, for the fused kernels), it holds only
/// what it was given and checks each index: `apply_lut` has range-checked
/// its input, so the check never fails, and a caller that had not would
/// panic rather than read past the table. A table with an entry for every
/// value ([`Entries::whole`]) needs no check, and its length says so.
struct Entries<S, D> {
    table: Vec<D>,
    _source: PhantomData<fn(S)>,
}

impl<S, D> Entries<S, D> {
    fn new(table: Vec<D>) -> Self {
        Entries {
            table,
            _source: PhantomData,
        }
    }
}

impl<S: LutIndex, D> Entries<S, D> {
    /// The table when it has an entry for every value of `S`: a slice of
    /// `S::DOMAIN` entries, by which the compiler drops the index check.
    #[inline(always)]
    fn whole(&self) -> Option<&[D]> {
        self.table.get(..S::DOMAIN)
    }
}

// SAFETY: `map_into` writes every element of `dst` (one per `src` element).
unsafe impl<S: LutIndex, D: ViewType> ElementMap<S, D> for Entries<S, D> {
    #[inline(always)]
    fn map_into(&self, src: &[S], dst: &mut [MaybeUninit<D>], _at: usize) {
        if let Some(whole) = self.whole() {
            for (d, &x) in dst.iter_mut().zip(src) {
                d.write(whole[x.index()]);
            }
        } else {
            for (d, &x) in dst.iter_mut().zip(src) {
                d.write(self.table[x.index()]);
            }
        }
    }
}

impl<S: LutIndex> ElementMapInPlace<S> for Entries<S, S> {
    #[inline(always)]
    fn map_in_place(&self, data: &mut [S]) {
        if let Some(whole) = self.whole() {
            for x in data.iter_mut() {
                *x = whole[x.index()];
            }
        } else {
            for x in data.iter_mut() {
                *x = self.table[x.index()];
            }
        }
    }
}

/// An element type small enough to enumerate: a table index per value.
trait LutIndex: ViewType {
    /// How many values the type has.
    const DOMAIN: usize;
    /// The value's table index (its bit pattern).
    fn index(self) -> usize;
    /// The value at table index `i`, as the kernel reads it (`x as f32`).
    fn value_f32(i: usize) -> f32;
}

macro_rules! lut_index {
    ($t:ty, $bits:ty) => {
        impl LutIndex for $t {
            const DOMAIN: usize = 1 << (8 * std::mem::size_of::<$t>());
            #[inline(always)]
            fn index(self) -> usize {
                self as $bits as usize
            }
            #[inline(always)]
            fn value_f32(i: usize) -> f32 {
                (i as $bits as $t) as f32
            }
        }
    };
}
lut_index!(u8, u8);
lut_index!(i8, u8);
lut_index!(u16, u16);
lut_index!(i16, u16);

/// Each element of the u8 buffer `buf` through its channel's table:
/// `tables[c * 256 + x]` for value `x` of channel `c` (the position in the
/// last axis, of `channels`), in place when `buf` is its data's only owner
/// and packed, else into a new buffer. The table strategy's read, for a
/// kernel that computes its tables itself (`equalize_histogram`'s CDFs).
///
/// # Panics
/// Panics unless `channels` is at least 1 and `tables` holds `channels × 256`
/// entries.
pub(crate) fn apply_channel_tables_u8(
    buf: ViewBuffer,
    tables: Vec<u8>,
    channels: usize,
) -> ViewBuffer {
    map_owned::<u8, _>(buf, &Lut::<u8, u8>::from_tables(tables, channels))
}

/// Table strategy: the kernels over every possible value of `S`, then a
/// table read per element, in place when the output dtype is `S`.
fn run_lut<S: LutIndex + CastFrom<f32>>(buf: ViewBuffer, kernels: &[FusedKernel]) -> ViewBuffer {
    let out_dtype = kernels[0].out_dtype;
    if out_dtype == S::DTYPE {
        return map_owned::<S, _>(buf, &Lut::<S, S>::new(kernels));
    }
    with_dtype!(out_dtype, D => map_new(&buf, &Lut::<S, D>::new(kernels)))
}

/// A lookup table: `table[c * S::DOMAIN + x.index()]` is the kernel for
/// channel `c` applied to value `x`, computed by the kernel's own passes and
/// conversion, so a read equals the computation by construction.
struct Lut<S, D> {
    table: Vec<D>,
    channels: usize,
    _source: PhantomData<fn(S)>,
}

impl<S: LutIndex, D: ViewType + CastFrom<f32>> Lut<S, D> {
    fn new(kernels: &[FusedKernel]) -> Self {
        let domain: Vec<f32> = (0..S::DOMAIN).map(S::value_f32).collect();
        let mut table: Vec<D> = Vec::with_capacity(kernels.len() * S::DOMAIN);
        for kernel in kernels {
            let mut values = domain.clone();
            // Dispatched, so the wheels round a vector at a time.
            dispatch_mut(&Passes::new(std::slice::from_ref(kernel)), &mut values);
            table.extend(convert_slice::<f32, D>(&values));
        }
        Lut::from_tables(table, kernels.len())
    }
}

impl<S: LutIndex, D: ViewType> Lut<S, D> {
    /// A lookup table of `channels` tables of `S::DOMAIN` entries each,
    /// channel `c`'s from `table[c * S::DOMAIN]`: the bound [`lookup`]'s
    /// unchecked reads rest on.
    fn from_tables(table: Vec<D>, channels: usize) -> Self {
        assert!(
            channels >= 1 && table.len() == channels * S::DOMAIN,
            "internal: {} table entries for {channels} channels of {} values",
            table.len(),
            S::DOMAIN
        );
        Lut {
            table,
            channels,
            _source: PhantomData,
        }
    }
}

// SAFETY: every branch writes one value per element of `dst`.
unsafe impl<S: LutIndex, D: ViewType> ElementMap<S, D> for Lut<S, D> {
    #[inline(always)]
    fn map_into(&self, src: &[S], dst: &mut [MaybeUninit<D>], at: usize) {
        // A slice, not `&Vec`: the lookups then read its pointer from a
        // register rather than reloading it past every store.
        let (table, channels): (&[D], usize) = (&self.table, self.channels);
        if channels == 1 {
            for (d, &x) in dst.iter_mut().zip(src) {
                d.write(lookup(table, x.index()));
            }
        } else if at.is_multiple_of(channels) && src.len().is_multiple_of(channels) {
            // Whole pixels: the channel is the position in the pixel, a
            // constant for 3 or 4 channels (a loop over a run-time count
            // compiled 20% slower in the AVX2 build).
            match channels {
                3 => lut_pixels::<S, D, 3>(table, src, dst),
                4 => lut_pixels::<S, D, 4>(table, src, dst),
                _ => {
                    for (d, px) in dst
                        .chunks_exact_mut(channels)
                        .zip(src.chunks_exact(channels))
                    {
                        for (c, (d, &x)) in d.iter_mut().zip(px).enumerate() {
                            d.write(lookup(table, c * S::DOMAIN + x.index()));
                        }
                    }
                }
            }
        } else {
            let mut c = at % channels;
            for (d, &x) in dst.iter_mut().zip(src) {
                d.write(lookup(table, c * S::DOMAIN + x.index()));
                c += 1;
                if c == channels {
                    c = 0;
                }
            }
        }
    }
}

impl<S: LutIndex> ElementMapInPlace<S> for Lut<S, S> {
    #[inline(always)]
    fn map_in_place(&self, data: &mut [S]) {
        let (table, channels): (&[S], usize) = (&self.table, self.channels);
        if channels == 1 {
            for x in data.iter_mut() {
                *x = lookup(table, x.index());
            }
        } else {
            // As in `map_into`: a constant channel count for 3 or 4.
            // Inlined, so it is compiled into the dispatched build.
            #[inline(always)]
            fn pixels<S: LutIndex, const C: usize>(table: &[S], data: &mut [S]) {
                for px in data.as_chunks_mut::<C>().0 {
                    for (c, x) in px.iter_mut().enumerate() {
                        *x = lookup(table, c * S::DOMAIN + x.index());
                    }
                }
            }
            match channels {
                3 => pixels::<S, 3>(table, data),
                4 => pixels::<S, 4>(table, data),
                _ => {
                    for px in data.chunks_exact_mut(channels) {
                        for (c, x) in px.iter_mut().enumerate() {
                            *x = lookup(table, c * S::DOMAIN + x.index());
                        }
                    }
                }
            }
        }
    }
}

/// Table reads over whole `C`-channel pixels: `dst[i] = table[c * DOMAIN +
/// src[i]]` for element `i`, channel `c = i % C`.
#[inline(always)]
fn lut_pixels<S: LutIndex, D: Copy, const C: usize>(
    table: &[D],
    src: &[S],
    dst: &mut [MaybeUninit<D>],
) {
    let (src, _) = src.as_chunks::<C>();
    let (dst, _) = dst.as_chunks_mut::<C>();
    for (d, p) in dst.iter_mut().zip(src) {
        for c in 0..C {
            d[c].write(lookup(table, c * S::DOMAIN + p[c].index()));
        }
    }
}

/// `table[i]`, for an index built from a `LutIndex` value and a channel.
///
/// Unchecked: `index()` is below `S::DOMAIN` by construction and the channel
/// below the kernel count, and the table holds `kernels × S::DOMAIN`
/// entries. Checked in debug builds.
#[inline(always)]
fn lookup<D: Copy>(table: &[D], i: usize) -> D {
    debug_assert!(i < table.len());
    // SAFETY: see above; every caller indexes as `c * DOMAIN + index()`.
    unsafe { *table.get_unchecked(i) }
}

/// f64 input to a float-preserving op: each element through the ops in
/// order, in f64.
struct F64Map<'a>(&'a [ScalarOp]);

impl F64Map<'_> {
    #[inline(always)]
    fn apply(&self, x: f64) -> f64 {
        self.0.iter().fold(x, |v, op| op.apply_f64(v))
    }
}

// SAFETY: `map_into` writes every element of `dst`.
unsafe impl<S: ViewType> ElementMap<S, f64> for F64Map<'_>
where
    f64: CastFrom<S>,
{
    #[inline(always)]
    fn map_into(&self, src: &[S], dst: &mut [MaybeUninit<f64>], _at: usize) {
        for (d, &x) in dst.iter_mut().zip(src) {
            d.write(self.apply(f64::cast_from(x)));
        }
    }
}

impl ElementMapInPlace<f64> for F64Map<'_> {
    #[inline(always)]
    fn map_in_place(&self, data: &mut [f64]) {
        for x in data.iter_mut() {
            *x = self.apply(*x);
        }
    }
}

/// Statistics a per-value op needs before it can lower to a kernel, read in
/// logical element order from the buffer's runs, never from a packed copy.
pub(crate) mod stats {
    use crate::core::buffer::ViewBuffer;
    use crate::core::convert::CastFrom;
    use crate::core::dispatch::{dispatch, SimdKernel};
    use crate::core::dtype::{with_dtype, DType, ViewType};
    use crate::core::map::for_each_run;
    use crate::core::strided::{RunSink, Walk};
    use crate::ops::util::{extreme, maximum, minimum};
    use std::cmp::Ordering;
    use std::marker::PhantomData;

    /// The starting value of `f64`'s `Sum`, so a sum carried across runs
    /// adds exactly what one `sum()` over the elements would.
    fn sum_start() -> f64 {
        std::iter::empty::<f64>().sum()
    }

    /// Minimum and maximum of the elements as f32 read them. Integers take
    /// their integer extremes (`as f32` is monotone, so this equals a fold
    /// over the converted values); floats fold with the NaN rule
    /// ([`crate::ops::util::minimum`]/`maximum`), so a NaN makes both NaN —
    /// and MinMax normalize NaN throughout, as ZScore's mean already was.
    /// `(inf, -inf)` for no elements.
    pub(crate) fn min_max_f32(buf: &ViewBuffer) -> (f32, f32) {
        fn int_extremes<T: ViewType + Ord + num_traits::Bounded>(
            buf: &ViewBuffer,
        ) -> Option<(T, T)> {
            match dispatch(IntExtremes::<T> {
                buf,
                _type: PhantomData,
            })
            .as_slice()
            {
                &[lo, hi] => Some((lo, hi)),
                _ => None,
            }
        }
        fn float_extremes<T: ViewType>(buf: &ViewBuffer) -> (f32, f32)
        where
            f32: CastFrom<T>,
        {
            // A block at a time: each block's extremes are the values a fold
            // over it would keep (`extreme`), so folding them is folding the
            // elements, without deciding each on the one before.
            let (mut min, mut max) = (f32::INFINITY, f32::NEG_INFINITY);
            let mut scratch = [0.0f32; super::BLOCK];
            for_each_run::<T>(buf, |run| {
                for block in run.chunks(super::BLOCK) {
                    let values = &mut scratch[..block.len()];
                    for (v, &x) in values.iter_mut().zip(block) {
                        *v = f32::cast_from(x);
                    }
                    min = minimum(min, extreme(values, Ordering::Less));
                    max = maximum(max, extreme(values, Ordering::Greater));
                }
            });
            (min, max)
        }
        macro_rules! ints {
            ($t:ty) => {
                int_extremes::<$t>(buf).map_or((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi)| {
                    (lo as f32, hi as f32)
                })
            };
        }
        match buf.dtype() {
            DType::U8 => ints!(u8),
            DType::I8 => ints!(i8),
            DType::U16 => ints!(u16),
            DType::I16 => ints!(i16),
            DType::U32 => ints!(u32),
            DType::I32 => ints!(i32),
            DType::U64 => ints!(u64),
            DType::I64 => ints!(i64),
            DType::F32 => float_extremes::<f32>(buf),
            DType::F64 => float_extremes::<f64>(buf),
        }
    }

    /// The integer extremes of a buffer, one pass, as a dispatched kernel:
    /// `[min, max]`, or empty for no elements.
    ///
    /// Each run is folded [`LANES`] elements at a time into per-lane
    /// minima and maxima, which then fold to one pair, so the loop
    /// vectorises (a `min`/`max` per vector); `Iterator::min`/`max` over a
    /// run did not, and took two passes. Integer `min`/`max` are exact and
    /// order-free, so the result is the same pair.
    struct IntExtremes<'a, T> {
        buf: &'a ViewBuffer,
        _type: PhantomData<T>,
    }

    impl<T> Clone for IntExtremes<'_, T> {
        fn clone(&self) -> Self {
            IntExtremes {
                buf: self.buf,
                _type: PhantomData,
            }
        }
    }

    /// Lanes of the extremes fold: two AVX2 registers of u8, eight of u32.
    const LANES: usize = 64;

    /// The running extremes of the runs handed to it.
    struct ExtremesSink<T> {
        lo: T,
        hi: T,
        seen: bool,
    }

    impl<T: Copy + Ord> RunSink<T> for ExtremesSink<T> {
        #[inline(always)]
        fn take(&mut self, run: &[T]) {
            let (chunks, tail) = run.as_chunks::<LANES>();
            if let Some((first, rest)) = chunks.split_first() {
                let (mut lo, mut hi) = (*first, *first);
                for chunk in rest {
                    for i in 0..LANES {
                        lo[i] = lo[i].min(chunk[i]);
                        hi[i] = hi[i].max(chunk[i]);
                    }
                }
                for i in 0..LANES {
                    self.lo = self.lo.min(lo[i]);
                    self.hi = self.hi.max(hi[i]);
                }
                self.seen = true;
            }
            for &x in tail {
                self.lo = self.lo.min(x);
                self.hi = self.hi.max(x);
                self.seen = true;
            }
        }
    }

    impl<T: ViewType + Ord + num_traits::Bounded> SimdKernel for IntExtremes<'_, T> {
        type Output = Vec<T>;

        #[inline(always)]
        fn run(self) -> Vec<T> {
            let mut sink = ExtremesSink {
                lo: T::max_value(),
                hi: T::min_value(),
                seen: false,
            };
            if self.buf.layout.is_contiguous() {
                sink.take(self.buf.as_slice::<T>());
            } else {
                Walk::of(self.buf).for_each_run::<T>(1, &mut sink);
            }
            if sink.seen {
                vec![sink.lo, sink.hi]
            } else {
                Vec::new()
            }
        }
    }

    /// Values per block of an exact integer sum: a block of 16-bit values sums
    /// in an i32 and its squares, each below 2^32, in a u64: the narrow lanes
    /// the loops vectorise in.
    const SUM_BLOCK: usize = 4096;

    /// The exact sum of an 8/16-bit buffer.
    fn small_int_sum(buf: &ViewBuffer) -> Option<i64> {
        fn sum<T: ViewType + Into<i32>>(buf: &ViewBuffer) -> i64 {
            let mut sum = 0i64;
            for_each_run::<T>(buf, |run| {
                for block in run.chunks(SUM_BLOCK) {
                    sum += i64::from(block.iter().map(|&x| x.into()).sum::<i32>());
                }
            });
            sum
        }
        match buf.dtype() {
            DType::U8 => Some(sum::<u8>(buf)),
            DType::I8 => Some(sum::<i8>(buf)),
            DType::U16 => Some(sum::<u16>(buf)),
            DType::I16 => Some(sum::<i16>(buf)),
            _ => None,
        }
    }

    /// Exact sums of an 8/16-bit buffer: `(n, Σx, Σx²)`.
    fn small_int_sums(buf: &ViewBuffer) -> Option<(usize, i128, i128)> {
        fn sums<T: ViewType + Into<i32>>(buf: &ViewBuffer) -> (usize, i128, i128) {
            let (mut n, mut sum, mut sum_sq) = (0usize, 0i64, 0u128);
            for_each_run::<T>(buf, |run| {
                n += run.len();
                for block in run.chunks(SUM_BLOCK) {
                    let (mut block_sum, mut block_sq) = (0i32, 0u64);
                    for &x in block {
                        let x: i32 = x.into();
                        block_sum += x;
                        block_sq += u64::from(x.unsigned_abs() * x.unsigned_abs());
                    }
                    sum += i64::from(block_sum);
                    sum_sq += u128::from(block_sq);
                }
            });
            (n, i128::from(sum), sum_sq as i128)
        }
        match buf.dtype() {
            DType::U8 => Some(sums::<u8>(buf)),
            DType::I8 => Some(sums::<i8>(buf)),
            DType::U16 => Some(sums::<u16>(buf)),
            DType::I16 => Some(sums::<i16>(buf)),
            _ => None,
        }
    }

    /// The f64 sum of the elements read as f32, in element order: what
    /// `as_f32(buf).iter().map(|&x| x as f64).sum()` computes, without the
    /// f32 copy.
    fn f32_read_sum(buf: &ViewBuffer, term: impl Fn(f64) -> f64) -> f64 {
        let mut sum = sum_start();
        with_dtype!(buf.dtype(), T => for_each_run::<T>(buf, |run| {
            for &x in run {
                sum += term(f32::cast_from(x) as f64);
            }
        }));
        sum
    }

    /// `adjust_contrast`'s mean, as it has always been computed: the f64 sum
    /// of the elements read as f32, rounded to f32, over the count as f32.
    /// An 8/16-bit sum is taken exactly in integers, which equals that f64
    /// sum (every partial sum is an integer below 2^53).
    pub(crate) fn contrast_mean_f32(buf: &ViewBuffer) -> f32 {
        let n = buf.shape().iter().product::<usize>();
        if n == 0 {
            return 0.0;
        }
        let sum = match small_int_sum(buf) {
            Some(sum) => sum as f64,
            None => f32_read_sum(buf, |x| x),
        };
        sum as f32 / n as f32
    }

    /// The elements as f64, in element order, read from the view where it
    /// lies (no packed copy first): for a statistic that reorders them.
    pub(crate) fn values_f64(buf: &ViewBuffer) -> Vec<f64> {
        let mut values = Vec::with_capacity(buf.shape().iter().product());
        with_dtype!(buf.dtype(), T => for_each_run::<T>(buf, |run| {
            values.extend(run.iter().map(|&x| f64::cast_from(x)));
        }));
        values
    }

    /// The f64 mean of a buffer whose accumulator is f64 (f64, and the
    /// 32/64-bit integers read exactly as f64), summed in element order.
    pub(crate) fn mean_f64(buf: &ViewBuffer) -> f64 {
        let n = buf.shape().iter().product::<usize>();
        if n == 0 {
            return 0.0;
        }
        let mut sum = sum_start();
        with_dtype!(buf.dtype(), T => for_each_run::<T>(buf, |run| {
            for &x in run {
                sum += f64::cast_from(x);
            }
        }));
        sum / n as f64
    }

    /// Mean and (population) variance for `normalize(method="zscore")`, in
    /// f64. 8/16-bit input is exact: integer `Σx` and `Σx²`, and
    /// `var = (n·Σx² − (Σx)²) / n²` from an exact integer numerator. Other
    /// input is read as f32 (as the kernel reads it) and summed in f64 in two
    /// passes, in element order.
    pub(crate) fn mean_var_f64(buf: &ViewBuffer) -> (f64, f64) {
        if let Some((n, sum, sum_sq)) = small_int_sums(buf) {
            if n == 0 {
                return (f64::NAN, f64::NAN);
            }
            let n_i = n as i128;
            let numerator = n_i * sum_sq - sum * sum;
            let n_f = n as f64;
            return (sum as f64 / n_f, numerator as f64 / (n_f * n_f));
        }
        let n = buf.shape().iter().product::<usize>() as f64;
        let mean = f32_read_sum(buf, |x| x) / n;
        let var = f32_read_sum(buf, |x| {
            let d = x - mean;
            d * d
        }) / n;
        (mean, var)
    }
}

/// Lowers one `ComputeOp` into the scalar ops a `FusedKernel` runs.
///
/// **The one lowering**: fusion (`expr.rs::try_fuse`) and standalone
/// execution ([`apply`]) both read it, so a fused chain and the same ops run
/// one at a time compute the same thing.
///
/// `input_dtype` is needed because some lowerings are dtype-dependent:
/// `Invert` and the gamma family use the dtype's value range, so the same op
/// becomes different scalar work for `u8` than for `f32`.
///
/// `is_outer` marks the op at the end of the chain. An outer `Cast` lowers to
/// *no* scalar ops at all: the kernel already converts its `f32` result to
/// `FusedKernel::out_dtype` on write, and `try_fuse` pins that dtype to what
/// the unfused chain would have produced — so emitting a cast here would apply
/// the conversion twice.
pub(crate) fn lower_to_scalars(
    op: &ComputeOp,
    input_dtype: DType,
    is_outer: bool,
    list: &mut Vec<ScalarOp>,
) -> bool {
    // The fused kernel computes in f32, so it takes only an input whose
    // accumulator is f32 (`DType::accumulator`): f64 and the 32/64-bit
    // integers compute and store in f64 unfused, and fusing them would round
    // every element to f32 first.
    let promote_family_fusable = input_dtype.accumulator() == DType::F32;
    match op {
        ComputeOp::Scale { factor } if promote_family_fusable => {
            list.push(ScalarOp::Mul(*factor));
            true
        }
        ComputeOp::Relu if promote_family_fusable => {
            list.push(ScalarOp::Relu);
            true
        }
        ComputeOp::Clamp { min, max } if promote_family_fusable => {
            list.push(ScalarOp::Clamp(*min, *max));
            true
        }
        // The core math primitives: each is already a single `ScalarOp`, so
        // lowering is a direct push. f64 stays unfused (the kernel is f32),
        // via the same promote-family gate as the ops above.
        op if promote_family_fusable && op.scalar().is_some() => {
            list.extend(op.scalar());
            true
        }
        // Gamma is scan-free and lowers exactly to its unfused formula:
        // `((x / max).clamp(0, 1)).powf(g) * max`, max = the input dtype's
        // value range for integers, 1 for float inputs (matching
        // `apply_adjust_gamma` via the same `norm_range_max_f32`).
        ComputeOp::AdjustGamma { gamma: g } if promote_family_fusable => {
            let max_val: f32 = input_dtype.norm_range_max_f32();
            if max_val != 1.0 {
                list.push(ScalarOp::Div(max_val.into()));
            }
            list.push(ScalarOp::Clamp(0.0, 1.0));
            list.push(ScalarOp::Pow(*g));
            if max_val != 1.0 {
                list.push(ScalarOp::Mul(max_val.into()));
            }
            true
        }
        // Brightness is `scale` then a `clamp` to the input dtype's value
        // range (`DType::value_range_max`: exact in f32 for the dtypes this
        // gate admits): for u8, the `[Mul(factor), Clamp(0, 255)]` the two
        // ops lowered to when Python wrote the pair.
        ComputeOp::AdjustBrightness { factor } if promote_family_fusable => {
            list.push(ScalarOp::Mul(*factor));
            list.push(ScalarOp::Clamp(
                0.0,
                input_dtype.norm_range_max_f32().into(),
            ));
            true
        }
        // Invert maps the value range onto itself: `MAX + MIN - x` for an
        // integer dtype (`255 - x` for u8, `-1 - x` for a signed one, i.e.
        // `!x`), `1 - x` for a float. Written `-x + (MAX + MIN)`: exact in f32
        // for the 8/16-bit dtypes and bit-identical in IEEE for f32. f64 would
        // lose precision in the f32 kernel, and 32/64-bit integers are not
        // exact in f32, so those stay unfused (`Lowered::IntNot`).
        ComputeOp::Invert => {
            let max_val: f32 = match input_dtype {
                DType::U8 => 255.0,
                DType::U16 => 65535.0,
                DType::I8 => -1.0,
                DType::I16 => -1.0,
                DType::F32 => 1.0,
                _ => return false,
            };
            list.push(ScalarOp::Mul(-1.0));
            list.push(ScalarOp::Add(max_val.into()));
            true
        }
        // A cast is the kernel's own read/write conversion:
        // - as the chain's last op, the kernel's out_dtype performs it;
        // - mid-chain, only cast-to-f32 is a no-op (the kernel computes in
        //   f32 anyway); other mid-chain casts quantize and must materialize.
        ComputeOp::Cast { dtype: target } => is_outer || *target == DType::F32,
        // An existing kernel can be extended only while its result is still
        // raw f32 — a non-f32 out_dtype is a quantization step that later
        // ops must observe.
        ComputeOp::Fused(k) => {
            if !is_outer && k.out_dtype != DType::F32 {
                return false;
            }
            list.extend(k.ops.iter().cloned());
            true
        }
        _ => false,
    }
}
