//! Naive-reference equivalence tests for the vectorized `apply_convolve2d`.
//!
//! The production kernel uses an interior/border split with per-tap
//! shifted-slice accumulation. These tests preserve the original per-pixel
//! gather implementation as `naive_convolve_reference` (its reflected index
//! corrected to go on reflecting) and assert **bit-exact** equality: the optimized kernel visits taps in the same
//! `ky`-outer/`kx`-inner order and applies `norm_factor` as the same final
//! multiply, so no floating-point divergence is permitted.

use proptest::prelude::*;
use view_buffer::core::dtype::ViewType;
use view_buffer::execution::ExecutionPlan;
use view_buffer::ops::filter::{apply_convolve2d, BorderMode, ConvolveOp};
use view_buffer::{DType, ViewBuffer, ViewDto, ViewExpr};

// ---------------------------------------------------------------------------
// Reference implementation (the pre-optimization code)
// ---------------------------------------------------------------------------

/// `dcba|abcd|dcba`, over and over: an index outside is mirrored at the edge
/// it passed until it falls inside.
fn ref_reflect_index(mut idx: i64, size: usize) -> usize {
    let n = size as i64;
    while !(0..n).contains(&idx) {
        idx = if idx < 0 { -idx - 1 } else { 2 * n - 1 - idx };
    }
    idx as usize
}

/// The float the reference accumulates in: f32, or f64 for f64 and the
/// 32/64-bit integers (`DType::accumulator`).
trait RefAcc: ViewType + Copy + std::ops::Add<Output = Self> + std::ops::Mul<Output = Self> {
    const ZERO: Self;
    const ONE: Self;
    fn from_f64(k: f64) -> Self;
    fn abs(self) -> Self;
    fn gt_zero(self) -> bool;
    fn div(self, other: Self) -> Self;
    fn bits(self) -> u64;
    fn is_nan(self) -> bool;
}

impl RefAcc for f32 {
    const ZERO: Self = 0.0;
    const ONE: Self = 1.0;
    fn from_f64(k: f64) -> Self {
        k as f32
    }
    fn abs(self) -> Self {
        f32::abs(self)
    }
    fn gt_zero(self) -> bool {
        self > 0.0
    }
    fn div(self, other: Self) -> Self {
        self / other
    }
    fn bits(self) -> u64 {
        u64::from(self.to_bits())
    }
    fn is_nan(self) -> bool {
        f32::is_nan(self)
    }
}

impl RefAcc for f64 {
    const ZERO: Self = 0.0;
    const ONE: Self = 1.0;
    fn from_f64(k: f64) -> Self {
        k
    }
    fn abs(self) -> Self {
        f64::abs(self)
    }
    fn gt_zero(self) -> bool {
        self > 0.0
    }
    fn div(self, other: Self) -> Self {
        self / other
    }
    fn bits(self) -> u64 {
        self.to_bits()
    }
    fn is_nan(self) -> bool {
        f64::is_nan(self)
    }
}

#[allow(clippy::too_many_arguments)]
fn ref_sample_pixel<F: RefAcc>(
    data: &[F],
    h: usize,
    w: usize,
    c: usize,
    ch: usize,
    y: i64,
    x: i64,
    border: BorderMode,
) -> F {
    let (sy, sx) = match border {
        BorderMode::Zero => {
            if y < 0 || y >= h as i64 || x < 0 || x >= w as i64 {
                return F::ZERO;
            }
            (y as usize, x as usize)
        }
        BorderMode::Replicate => {
            let sy = y.clamp(0, h as i64 - 1) as usize;
            let sx = x.clamp(0, w as i64 - 1) as usize;
            (sy, sx)
        }
        BorderMode::Reflect => {
            let sy = ref_reflect_index(y, h);
            let sx = ref_reflect_index(x, w);
            (sy, sx)
        }
    };
    data[(sy * w + sx) * c + ch]
}

/// The pre-optimization convolution: the whole input cast to the
/// accumulator `F`, then a per-pixel gather summing `kernel * pixel` from
/// zero in `ky`-outer/`kx`-inner order, times `norm_factor`.
fn naive_convolve_in<F: RefAcc>(buf: &ViewBuffer, op: &ConvolveOp) -> ViewBuffer {
    let work_buf = if buf.dtype() != F::DTYPE {
        buf.cast(F::DTYPE)
    } else {
        buf.clone()
    };
    let contig = work_buf.to_contiguous();
    let shape = contig.shape();

    let h = shape[0];
    let w = shape[1];
    let c = shape.get(2).copied().unwrap_or(1);

    let src = contig.as_slice::<F>();

    let ksize = op.side();
    let half = (ksize / 2) as i64;
    // The coefficients as the accumulator reads them.
    let kernel: Vec<F> = op.kernel.iter().map(|&k| F::from_f64(k)).collect();

    let norm_factor = if op.normalize {
        let abs_sum: F = kernel.iter().fold(F::ZERO, |acc, k| acc + k.abs());
        if abs_sum.gt_zero() {
            F::ONE.div(abs_sum)
        } else {
            F::ONE
        }
    } else {
        F::ONE
    };

    let mut output = vec![F::ZERO; h * w * c];

    for ch in 0..c {
        for y in 0..h {
            for x in 0..w {
                let mut sum = F::ZERO;
                for ky in 0..ksize {
                    for kx in 0..ksize {
                        let sy = y as i64 + ky as i64 - half;
                        let sx = x as i64 + kx as i64 - half;
                        let pixel = ref_sample_pixel(src, h, w, c, ch, sy, sx, op.border);
                        sum = sum + kernel[ky * ksize + kx] * pixel;
                    }
                }
                output[(y * w + x) * c + ch] = sum * norm_factor;
            }
        }
    }

    if c == 1 && shape.len() == 2 {
        ViewBuffer::from_vec_with_shape(output, vec![h, w])
    } else {
        ViewBuffer::from_vec_with_shape(output, vec![h, w, c])
    }
}

/// [`naive_convolve_in`] in the input's accumulator.
fn naive_convolve_reference(buf: &ViewBuffer, op: &ConvolveOp) -> ViewBuffer {
    match buf.dtype().accumulator() {
        DType::F64 => naive_convolve_in::<f64>(buf, op),
        _ => naive_convolve_in::<f32>(buf, op),
    }
}

// ---------------------------------------------------------------------------
// Test inputs
// ---------------------------------------------------------------------------

/// Deterministic pseudo-random f32 image in [0, 255] (LCG; no rand dep).
fn seeded_image(h: usize, w: usize, c: usize, seed: u64) -> ViewBuffer {
    let mut state = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
    let mut next = move || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((state >> 33) % 256) as f32
    };
    let data: Vec<f32> = (0..h * w * c).map(|_| next()).collect();
    let shape = if c == 1 { vec![h, w] } else { vec![h, w, c] };
    ViewBuffer::from_vec_with_shape(data, shape)
}

/// Same image quantized to u8 (exercises the cast-to-f32 prologue).
fn seeded_image_u8(h: usize, w: usize, c: usize, seed: u64) -> ViewBuffer {
    seeded_image(h, w, c, seed).cast(DType::U8)
}

fn test_kernels(ksize: usize) -> Vec<(&'static str, Vec<f32>)> {
    let n = ksize * ksize;
    let mut kernels: Vec<(&'static str, Vec<f32>)> = Vec::new();

    // Identity (center 1).
    let mut identity = vec![0.0f32; n];
    identity[n / 2] = 1.0;
    kernels.push(("identity", identity));

    // Box.
    kernels.push(("box", vec![1.0; n]));

    // Seeded "random" kernel with mixed signs.
    let vals: Vec<f32> = (0..n).map(|i| ((i * 37 + 11) % 17) as f32 - 8.0).collect();
    kernels.push(("mixed", vals));

    if ksize == 3 {
        kernels.push(("sobel_x", vec![-1., 0., 1., -2., 0., 2., -1., 0., 1.]));
        kernels.push(("sobel_y", vec![-1., -2., -1., 0., 0., 0., 1., 2., 1.]));
        kernels.push(("sharpen", vec![-1., -1., -1., -1., 9., -1., -1., -1., -1.]));
    }

    kernels
}

fn assert_bit_exact(a: &ViewBuffer, b: &ViewBuffer, context: &str) {
    assert_eq!(a.shape(), b.shape(), "shape mismatch: {context}");
    assert_eq!(a.dtype(), b.dtype(), "dtype mismatch: {context}");
    let av = a.as_slice::<f32>();
    let bv = b.as_slice::<f32>();
    for (i, (x, y)) in av.iter().zip(bv).enumerate() {
        assert!(
            x.to_bits() == y.to_bits(),
            "bit mismatch at flat index {i}: {x:?} vs {y:?} ({context})"
        );
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[test]
fn convolve_matches_naive_reference_bit_exact() {
    let sizes: &[(usize, usize)] = &[(1, 1), (3, 3), (4, 5), (5, 4), (17, 31), (64, 64)];
    let channels: &[usize] = &[1, 3, 4];
    let ksizes: &[usize] = &[3, 5, 7];
    let borders = [BorderMode::Replicate, BorderMode::Zero, BorderMode::Reflect];

    for &(h, w) in sizes {
        for &c in channels {
            let img = seeded_image(h, w, c, (h * 1000 + w * 10 + c) as u64);
            for &ksize in ksizes {
                for (kname, kernel) in test_kernels(ksize) {
                    for border in borders {
                        for normalize in [false, true] {
                            let op = ConvolveOp {
                                kernel: kernel.iter().copied().map(f64::from).collect(),
                                normalize,
                                border,
                            };
                            let got = apply_convolve2d(&img, &op);
                            let want = naive_convolve_reference(&img, &op);
                            assert_bit_exact(
                                &got,
                                &want,
                                &format!(
                                    "h={h} w={w} c={c} ksize={ksize} kernel={kname} \
                                     border={border:?} normalize={normalize}"
                                ),
                            );
                        }
                    }
                }
            }
        }
    }
}

/// A kernel that reaches past the first mirror image of a small one, and past
/// the second.
#[test]
fn a_kernel_wider_than_the_image_goes_on_reading_its_border() {
    for (h, w) in [(1, 2), (2, 3), (3, 3), (5, 4)] {
        for ksize in [9, 13, 21] {
            let img = seeded_image(h, w, 3, (h * 10 + w) as u64);
            for (kname, kernel) in test_kernels(ksize) {
                for border in [BorderMode::Replicate, BorderMode::Zero, BorderMode::Reflect] {
                    let op = ConvolveOp {
                        kernel: kernel.iter().copied().map(f64::from).collect(),
                        normalize: false,
                        border,
                    };
                    assert_bit_exact(
                        &apply_convolve2d(&img, &op),
                        &naive_convolve_reference(&img, &op),
                        &format!("h={h} w={w} ksize={ksize} kernel={kname} border={border:?}"),
                    );
                }
            }
        }
    }
}

#[test]
fn convolve_matches_naive_reference_u8_input() {
    // u8 input exercises the PromoteToFloat cast prologue.
    for &(h, w) in &[(8, 8), (33, 17)] {
        for &c in &[1usize, 3] {
            let img = seeded_image_u8(h, w, c, 7);
            for &ksize in &[3usize, 5] {
                let op = ConvolveOp {
                    kernel: (test_kernels(ksize).pop().unwrap().1.into_iter())
                        .map(f64::from)
                        .collect(),
                    normalize: false,
                    border: BorderMode::Replicate,
                };
                let got = apply_convolve2d(&img, &op);
                let want = naive_convolve_reference(&img, &op);
                assert_bit_exact(&got, &want, &format!("u8 h={h} w={w} c={c} ksize={ksize}"));
            }
        }
    }
}

#[test]
fn convolve_identity_kernel_is_identity_on_interior() {
    // Sanity beyond equivalence: identity kernel must reproduce the input
    // exactly (everywhere — borders too, since the center tap is in-bounds).
    let img = seeded_image(16, 16, 3, 99);
    let mut kernel = vec![0.0f64; 9];
    kernel[4] = 1.0;
    let op = ConvolveOp {
        kernel,
        normalize: false,
        border: BorderMode::Replicate,
    };
    let got = apply_convolve2d(&img, &op);
    let src = img.as_slice::<f32>();
    let dst = got.as_slice::<f32>();
    for (i, (a, b)) in src.iter().zip(dst).enumerate() {
        // identity: sum = 0*… + 1*src + 0*… ; +0.0 terms keep the value.
        assert_eq!(a.to_bits(), b.to_bits(), "identity mismatch at {i}");
    }
}

// ---------------------------------------------------------------------------
// Property test: the engine against the reference over random cases
// ---------------------------------------------------------------------------

/// Plan from a clone and execute with the source moved in, as the plugin does.
fn exec_convolve(buf: ViewBuffer, op: ConvolveOp) -> ViewBuffer {
    let steps = ViewExpr::new_source(buf.clone())
        .apply_op(ViewDto::Filter(op))
        .plan()
        .steps;
    ExecutionPlan { source: buf, steps }.execute()
}

fn lcg(seed: u64, n: usize) -> impl Iterator<Item = u64> {
    let mut state = seed | 1;
    (0..n).map(move |_| {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        state >> 33
    })
}

/// A seeded `[h, w, c]` image of `dtype`. Float images carry the values a
/// reordered or skipped tap would change: NaN, ±inf, -0.0 and large
/// magnitudes beside small ones.
fn prop_image(h: usize, w: usize, c: usize, dtype: DType, seed: u64) -> ViewBuffer {
    let vals = lcg(seed, h * w * c);
    let shape = vec![h, w, c];
    match dtype {
        DType::U8 => ViewBuffer::from_vec_with_shape(vals.map(|v| v as u8).collect(), shape),
        DType::I8 => ViewBuffer::from_vec_with_shape(vals.map(|v| v as i8).collect(), shape),
        DType::U16 => ViewBuffer::from_vec_with_shape(vals.map(|v| v as u16).collect(), shape),
        DType::I16 => ViewBuffer::from_vec_with_shape(vals.map(|v| v as i16).collect(), shape),
        DType::I32 => ViewBuffer::from_vec_with_shape(vals.map(|v| v as i32).collect(), shape),
        DType::F32 => ViewBuffer::from_vec_with_shape(
            vals.map(|v| match v % 61 {
                0 => f32::NAN,
                1 => f32::INFINITY,
                2 => f32::NEG_INFINITY,
                3 => -0.0,
                4 => 3.0e38,
                _ => ((v >> 8) % 20_000) as f32 / 37.0 - 270.0,
            })
            .collect(),
            shape,
        ),
        DType::F64 => ViewBuffer::from_vec_with_shape(
            vals.map(|v| match v % 61 {
                0 => f64::NAN,
                1 => f64::INFINITY,
                3 => -0.0,
                _ => ((v >> 8) % 20_000) as f64 / 37.0 - 270.0,
            })
            .collect(),
            shape,
        ),
        other => panic!("no property image is {other:?}"),
    }
}

/// A view of `buf` (shape `[h, w, c]`): 0 none, 1 an interior crop, 2 flip_h,
/// 3 flip_v, 4 a transpose of the spatial axes.
fn prop_view(buf: ViewBuffer, kind: u8) -> ViewBuffer {
    let (h, w, c) = (buf.shape()[0], buf.shape()[1], buf.shape()[2]);
    match kind {
        1 if h > 2 && w > 2 => buf.slice(&[1, 1, 0], &[h - 1, w - 1, c]),
        2 => buf.flip(&[1]),
        3 => buf.flip(&[0]),
        4 => buf.permute(&[1, 0, 2]),
        _ => buf,
    }
}

/// A `side * side` kernel: 0 small integers with many zeros (the sobel and
/// laplacian family), 1 fractions, 2 integers with ±0.0 and one large
/// coefficient, 3 a single non-zero tap, 4 integers up to ±40 (either side of
/// where an integer sum stops fitting in i16).
fn prop_kernel(side: usize, kind: u8, seed: u64) -> Vec<f64> {
    let n = side * side;
    let vals: Vec<u64> = lcg(seed, n).collect();
    match kind {
        0 => vals
            .iter()
            .map(|v| (v % 9) as f64 - 4.0)
            .map(|k| if k.abs() > 2.0 { 0.0 } else { k })
            .collect(),
        1 => vals
            .iter()
            .map(|v| (v % 2001) as f64 / 997.0 - 1.0)
            .collect(),
        2 => vals
            .iter()
            .enumerate()
            .map(|(i, v)| match v % 5 {
                0 => -0.0,
                1 => 0.0,
                _ if i == n / 3 => 1.0e30,
                _ => (v % 7) as f64 - 3.0,
            })
            .collect(),
        4 => vals.iter().map(|v| (v % 81) as f64 - 40.0).collect(),
        _ => {
            let mut k = vec![0.0; n];
            k[(vals[0] as usize) % n] = (vals[0] % 5) as f64 - 2.0;
            k
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(400))]

    /// Every dtype family (the f32 accumulator's integer and float inputs,
    /// the f64 accumulator's), every view, border and normalize setting, at
    /// 3x3/5x5/7x7 over odd sizes either side of the kernel and of a
    /// register chunk: bit for bit against the cast-then-gather reference.
    #[test]
    fn convolve_matches_reference_on_any_input(
        h in 1usize..40,
        w in 1usize..70,
        c in prop::sample::select(vec![1usize, 2, 3, 4]),
        dtype in prop::sample::select(vec![
            DType::U8, DType::I8, DType::U16, DType::I16, DType::F32, DType::I32, DType::F64,
        ]),
        view in 0u8..5,
        side in prop::sample::select(vec![3usize, 5, 7]),
        kernel_kind in 0u8..5,
        border in prop::sample::select(vec![BorderMode::Zero, BorderMode::Replicate, BorderMode::Reflect]),
        normalize in any::<bool>(),
        seed in any::<u64>(),
    ) {
        let img = prop_view(prop_image(h, w, c, dtype, seed), view);
        let op = ConvolveOp {
            kernel: prop_kernel(side, kernel_kind, seed ^ 0x5eed),
            normalize,
            border,
        };
        let want = naive_convolve_reference(&img, &op);
        let got = exec_convolve(img, op);
        prop_assert_eq!(got.shape(), want.shape());
        prop_assert_eq!(got.dtype(), want.dtype());
        let mismatch = match want.dtype() {
            DType::F64 => first_mismatch::<f64>(&got, &want),
            _ => first_mismatch::<f32>(&got, &want),
        };
        prop_assert!(mismatch.is_none(), "first bit mismatch at {:?}", mismatch);
    }
}

/// The first flat index (with both values' bits) where `a` and `b` differ:
/// in their bits, or for a NaN, in being NaN. Which NaN a sum of two NaNs
/// gives is the hardware's choice of operand (x86 returns the first, and
/// LLVM may commute an add), so it can differ between two compilations of
/// the same loop — the reference's own gather against the kernel's, on x86
/// with the wheels' flags, before this kernel changed as after.
fn first_mismatch<F: RefAcc>(a: &ViewBuffer, b: &ViewBuffer) -> Option<(usize, u64, u64)> {
    let (a, b) = (a.to_contiguous(), b.to_contiguous());
    a.as_slice::<F>()
        .iter()
        .zip(b.as_slice::<F>())
        .position(|(x, y)| x.bits() != y.bits() && !(x.is_nan() && y.is_nan()))
        .map(|i| (i, a.as_slice::<F>()[i].bits(), b.as_slice::<F>()[i].bits()))
}

/// The kernel hands out its result without clearing it first, so an element it
/// left out would be memory nobody wrote. Miri reports reading one, and this is
/// the one test of this module it runs (`scripts/miri.sh`), so it is small:
/// sums in `i16`, `f32` and `f64`, over rows with no interior, one shorter than
/// every chunk, one for each chunk and one that ends in an overlapping chunk,
/// and then each other kernel size with a loop of its own.
#[test]
fn every_element_of_the_result_is_written() {
    let rows = [
        (3, 0),
        (3, 1),
        (3, 9),
        (3, 17),
        (3, 67),
        (5, 9),
        (7, 9),
        (9, 9),
    ];
    for (dtype, kernel_kind) in [(DType::U8, 0), (DType::U8, 1), (DType::F64, 1)] {
        for (side, interior) in rows {
            let img = prop_image(side, side - 1 + interior, 1, dtype, 7);
            let op = ConvolveOp {
                kernel: prop_kernel(side, kernel_kind, 11),
                normalize: false,
                border: BorderMode::Reflect,
            };
            let want = naive_convolve_reference(&img, &op);
            let got = apply_convolve2d(&img, &op);
            let mismatch = match want.dtype() {
                DType::F64 => first_mismatch::<f64>(&got, &want),
                _ => first_mismatch::<f32>(&got, &want),
            };
            assert_eq!(
                mismatch, None,
                "{dtype:?} side={side} kernel={kernel_kind} interior={interior}"
            );
        }
    }
}

/// Integer kernels over u8/i8 images at their extremes (every pixel 255, or
/// -128), with the absolute coefficient sum either side of where 255 times it
/// passes `i16::MAX` (128 and 129), in one sign and mixed: the largest sums
/// an integer accumulation can meet, against the f32 reference.
#[test]
fn integer_kernels_at_the_i16_bound_match_the_reference() {
    for (dtype, value) in [(DType::U8, 255.0f32), (DType::I8, -128.0)] {
        for side in [3usize, 5] {
            for abs_sum in [128usize, 129] {
                for mixed in [false, true] {
                    // `abs_sum` spread over the taps, the remainder on the
                    // centre; mixed alternates signs by row.
                    let n = side * side;
                    let mut kernel: Vec<f64> = (0..n).map(|_| (abs_sum / n) as f64).collect();
                    kernel[n / 2] += (abs_sum % n) as f64;
                    if mixed {
                        for (i, k) in kernel.iter_mut().enumerate() {
                            if (i / side) % 2 == 1 {
                                *k = -*k;
                            }
                        }
                    }
                    for border in [BorderMode::Zero, BorderMode::Replicate, BorderMode::Reflect] {
                        let img = ViewBuffer::from_vec_with_shape(
                            vec![value; 40 * 45 * 3],
                            vec![40, 45, 3],
                        )
                        .cast(dtype);
                        let op = ConvolveOp {
                            kernel: kernel.clone(),
                            normalize: false,
                            border,
                        };
                        let want = naive_convolve_reference(&img, &op);
                        let got = exec_convolve(img, op);
                        assert_eq!(
                            first_mismatch::<f32>(&got, &want),
                            None,
                            "{dtype:?} {value} side={side} sum|k|={abs_sum} mixed={mixed} {border:?}"
                        );
                    }
                }
            }
        }
    }
}
