//! 2-D convolution: the interior/border split, accumulating in f32 or f64.

use crate::core::buffer::ViewBuffer;
use crate::core::convert::CastFrom;
use crate::core::dispatch::{dispatch, SimdKernel};
use crate::core::dtype::ViewType;
use crate::core::strided::Walk;
use crate::ops::filter::{BorderMode, ConvolveOp};
use crate::ops::validation::is_integer_dtype;

/// The float a convolution accumulates in: f32 or f64
/// ([`DType::accumulator`]).
pub(crate) trait Acc:
    crate::core::dtype::ViewType
    + Lane<Self>
    + CastFrom<i16>
    + num_traits::Float
    + std::ops::AddAssign
    + num_traits::FromPrimitive
{
}
impl Acc for f32 {}
impl Acc for f64 {}

/// What an interior chunk sums in, for an output in `F`: `F` itself, or
/// `i16` on the narrow integer path, converted exactly to `F` at the end.
pub(crate) trait Lane<F>: Copy + std::ops::AddAssign + std::ops::Mul<Output = Self> {
    const ZERO: Self;
    /// The finished sum as an output: times `norm_factor`, in `F`.
    fn finish(self, norm_factor: F) -> F;
}

impl Lane<f32> for f32 {
    const ZERO: Self = 0.0;
    #[inline(always)]
    fn finish(self, norm_factor: f32) -> f32 {
        self * norm_factor
    }
}

impl Lane<f64> for f64 {
    const ZERO: Self = 0.0;
    #[inline(always)]
    fn finish(self, norm_factor: f64) -> f64 {
        self * norm_factor
    }
}

impl<F: Acc> Lane<F> for i16 {
    const ZERO: Self = 0;
    #[inline(always)]
    fn finish(self, norm_factor: F) -> F {
        F::cast_from(self) * norm_factor
    }
}

/// The rows the convolution reads, `w * c` packed elements each in the
/// accumulator `F`, from the top down: the view's own rows where they are
/// packed and already in `F` (contiguous, a crop, a vertical flip), or else
/// each row converted to `F` once, as it is reached, into a ring of the
/// `ksize` rows a tap can reach. Neither the image nor its conversion is
/// copied whole.
///
/// Output row `y` reads source rows `y - half ..= y + half` only, each
/// replicated or reflected into `0..h` (which lands no further from `y`), so
/// rows `..min(y + half + 1, h)` loaded and the last `ksize` of them kept
/// are every row it needs.
enum Rows<'a, T, F> {
    InPlace(Vec<&'a [F]>),
    Ring {
        view: &'a ViewBuffer,
        /// The view's rows in `T`, where they are packed and need converting.
        src: Option<Vec<&'a [T]>>,
        /// One row of `T` packed through its [`Walk`], for a view without
        /// packed rows whose dtype is not `F` (else empty).
        packed: Vec<T>,
        ring: Vec<F>,
        /// The same rows in `i16`, for the narrow integer path (else empty).
        narrow: Vec<i16>,
        row_elems: usize,
        /// Rows `0..loaded` have been loaded; the last `ksize` are kept.
        loaded: usize,
    },
}

impl<'a, T: ViewType, F: Acc + CastFrom<T>> Rows<'a, T, F>
where
    i16: CastFrom<T>,
{
    /// The rows of `view`, also kept in `i16` when `narrow` (a view whose
    /// dtype is not `F`).
    fn of(view: &'a ViewBuffer, ksize: usize, narrow: bool) -> Self {
        let same = T::DTYPE == F::DTYPE;
        if same {
            if let Some(rows) = view.dense_rows::<F>() {
                return Rows::InPlace(rows);
            }
        }
        let shape = view.shape();
        let row_elems: usize = shape[1..].iter().product();
        let src = if same { None } else { view.dense_rows::<T>() };
        let packed = if same || src.is_some() {
            Vec::new()
        } else {
            Vec::with_capacity(row_elems)
        };
        Rows::Ring {
            view,
            src,
            packed,
            ring: vec![F::zero(); ksize * row_elems],
            narrow: if narrow {
                vec![0; ksize * row_elems]
            } else {
                Vec::new()
            },
            row_elems,
            loaded: 0,
        }
    }

    /// Make rows `..upto` readable. Inlined so the conversion is compiled
    /// into the dispatched body.
    #[inline(always)]
    fn load(&mut self, upto: usize) {
        if let Rows::Ring {
            view,
            src,
            packed,
            ring,
            narrow,
            row_elems,
            loaded,
        } = self
        {
            let slots = ring.len() / *row_elems;
            while *loaded < upto {
                let y = *loaded;
                let slot = &mut ring[(y % slots) * *row_elems..][..*row_elems];
                let row: &[T] = match src {
                    Some(rows) => rows[y],
                    None => {
                        let rank = view.shape().len();
                        let mut start = vec![0; rank];
                        let mut end = view.shape().to_vec();
                        (start[0], end[0]) = (y, y + 1);
                        let row = view.slice(&start, &end);
                        if T::DTYPE == F::DTYPE {
                            // SAFETY: `slot` holds exactly the row's
                            // elements, of the row's dtype (`F` is `T`), and
                            // is not the view's data.
                            unsafe { Walk::of(&row).copy_to(slot.as_mut_ptr().cast()) };
                            *loaded += 1;
                            continue;
                        }
                        packed.clear();
                        // SAFETY: `packed` has room for exactly the row's
                        // elements, of the row's dtype `T`, and is not the
                        // view's data; every element is written before the
                        // length is set.
                        unsafe {
                            Walk::of(&row).copy_to(packed.as_mut_ptr().cast());
                            packed.set_len(*row_elems);
                        }
                        packed
                    }
                };
                for (d, &v) in slot.iter_mut().zip(row) {
                    *d = F::cast_from(v);
                }
                if !narrow.is_empty() {
                    let slot = &mut narrow[(y % slots) * *row_elems..][..*row_elems];
                    for (d, &v) in slot.iter_mut().zip(row) {
                        *d = i16::cast_from(v);
                    }
                }
                *loaded += 1;
            }
        }
    }

    /// Row `y`, loaded and among the last `ksize` loaded.
    #[inline(always)]
    fn row(&self, y: usize) -> &[F] {
        match self {
            Rows::InPlace(rows) => rows[y],
            Rows::Ring {
                ring, row_elems, ..
            } => {
                let slot = y % (ring.len() / row_elems);
                &ring[slot * row_elems..][..*row_elems]
            }
        }
    }

    /// Row `y` in `i16`, loaded and among the last `ksize` loaded, of rows
    /// made `narrow`.
    #[inline(always)]
    fn narrow_row(&self, y: usize) -> &[i16] {
        match self {
            Rows::Ring {
                narrow, row_elems, ..
            } if !narrow.is_empty() => {
                let slot = y % (narrow.len() / row_elems);
                &narrow[slot * row_elems..][..*row_elems]
            }
            _ => unreachable!("narrow rows are a ring made `narrow`"),
        }
    }
}

/// Convolve `buf` (elements `T`) accumulating in `F`, through [`dispatch`] so
/// the whole body (the row conversion, the interior sums) has an AVX2 build.
pub(crate) fn convolve_in<T, F>(buf: &ViewBuffer, op: &ConvolveOp) -> ViewBuffer
where
    T: ViewType,
    F: Acc + CastFrom<T>,
    i16: CastFrom<T>,
{
    dispatch(Convolve::<T, F> {
        buf,
        op,
        _elem: std::marker::PhantomData,
    })
}

struct Convolve<'a, T, F> {
    buf: &'a ViewBuffer,
    op: &'a ConvolveOp,
    _elem: std::marker::PhantomData<fn() -> (T, F)>,
}

// Derived `Clone` would demand `T: Clone` of the marker's parameters.
impl<T, F> Clone for Convolve<'_, T, F> {
    fn clone(&self) -> Self {
        Convolve {
            buf: self.buf,
            op: self.op,
            _elem: std::marker::PhantomData,
        }
    }
}

impl<T, F> SimdKernel for Convolve<'_, T, F>
where
    T: ViewType,
    F: Acc + CastFrom<T>,
    i16: CastFrom<T>,
{
    type Output = ViewBuffer;

    #[inline(always)]
    fn run(self) -> ViewBuffer {
        convolve_body::<T, F>(self.buf, self.op)
    }
}

/// One interior tap: source row `ky` of the window, read `off` elements
/// (`kx * c`) further along than the output, weighted by `w`.
struct Tap<A> {
    ky: usize,
    off: usize,
    w: A,
}

/// Outputs per register-held chunk of an interior row: four AVX2 vectors of
/// f32 (eight of f64).
const CHUNK: usize = 32;
/// [`CHUNK`] for i16 sums: four AVX2 vectors, or four full NEON ones.
const NARROW_CHUNK: usize = 64;

#[inline(always)]
fn convolve_body<T, F>(view: &ViewBuffer, op: &ConvolveOp) -> ViewBuffer
where
    T: ViewType,
    F: Acc + CastFrom<T>,
    i16: CastFrom<T>,
{
    let shape = view.shape();

    let h = shape[0];
    let w = shape[1];
    let c = shape.get(2).copied().unwrap_or(1);

    // The coefficients in the accumulator's precision: as given for f64,
    // narrowed for f32.
    let kernel: Vec<F> = op
        .kernel
        .iter()
        .map(|&k| F::from_f64(k).expect("an f64 coefficient converts"))
        .collect();
    let kernel = &kernel[..];
    let ksize = op.side();
    let half = ksize / 2;

    let norm_factor = if op.normalize {
        let abs_sum: F = kernel.iter().fold(F::zero(), |acc, k| acc + k.abs());
        if abs_sum > F::zero() {
            F::one() / abs_sum
        } else {
            F::one()
        }
    } else {
        F::one()
    };

    // The interior's taps in `ky`-outer, `kx`-inner order. Over an integer
    // input a zero coefficient's tap is left out: every pixel is finite, so
    // its product is ±0.0, and adding ±0.0 leaves a sum that started at +0.0
    // unchanged (such a sum is never -0.0 under round-to-nearest). A float
    // input keeps every tap: 0 · ±inf and 0 · NaN are NaN.
    let skip_zeros = is_integer_dtype(T::DTYPE);
    let taps: Vec<Tap<F>> = (0..ksize)
        .flat_map(|ky| (0..ksize).map(move |kx| (ky, kx)))
        .map(|(ky, kx)| Tap {
            ky,
            off: kx * c,
            w: kernel[ky * ksize + kx],
        })
        .filter(|tap| !(skip_zeros && tap.w == F::zero()))
        .collect();
    // The same taps in i16, where that sums exactly: over u8/i8 input
    // (|pixel| <= 255) with integer coefficients whose absolute sum times 255
    // is at most `i16::MAX`, every product and partial sum is an integer no
    // larger than that, so exact in f32 (below 2^24) in any order and exact in
    // i16. The f32 sum is then the integer sum, which the i16 sum converts to
    // exactly; a zero sum is +0.0 either way. Twice the lanes of f32.
    let narrow_taps: Option<Vec<Tap<i16>>> = if T::DTYPE.size_of() == 1 {
        let integral = taps.iter().all(|tap| tap.w.fract() == F::zero());
        let reach = taps.iter().fold(0.0f64, |sum, tap| {
            sum + tap.w.abs().to_f64().expect("a float converts to f64")
        }) * 255.0;
        (integral && reach <= f64::from(i16::MAX)).then(|| {
            taps.iter()
                .map(|tap| Tap {
                    ky: tap.ky,
                    off: tap.off,
                    w: tap.w.to_i16().expect("a coefficient below 2^15"),
                })
                .collect()
        })
    } else {
        None
    };

    let mut output = vec![F::zero(); h * w * c];
    let out_shape = if c == 1 && shape.len() == 2 {
        vec![h, w]
    } else {
        vec![h, w, c]
    };
    if output.is_empty() {
        return ViewBuffer::from_vec_with_shape(output, out_shape);
    }
    let mut rows = Rows::<T, F>::of(view, ksize, narrow_taps.is_some());
    // An image no larger than the kernel is gathered everywhere; otherwise
    // the interior of each row is register-held sums over shifted row
    // segments and its two ends, and the top and bottom `half` rows, are
    // gathered.
    let interior = h > 2 * half && w > 2 * half;
    let wc = w * c;
    let gather = |rows: &Rows<'_, T, F>, out: &mut [F], y, x0, x1| {
        convolve_gather_row(rows, out, h, w, c, op, kernel, norm_factor, y, x0, x1)
    };
    for y in 0..h {
        rows.load((y + half + 1).min(h));
        if interior && (half..h - half).contains(&y) {
            let out = &mut output[y * wc + half * c..(y + 1) * wc - half * c];
            let norm = norm_factor;
            match &narrow_taps {
                Some(nt) => match ksize {
                    3 => interior_row::<_, _, NARROW_CHUNK>(
                        &window::<_, 3>(|y| rows.narrow_row(y), y),
                        nt,
                        out,
                        norm,
                    ),
                    5 => interior_row::<_, _, NARROW_CHUNK>(
                        &window::<_, 5>(|y| rows.narrow_row(y), y),
                        nt,
                        out,
                        norm,
                    ),
                    7 => interior_row::<_, _, NARROW_CHUNK>(
                        &window::<_, 7>(|y| rows.narrow_row(y), y),
                        nt,
                        out,
                        norm,
                    ),
                    _ => {
                        let window: Vec<&[i16]> = (0..ksize)
                            .map(|ky| rows.narrow_row(y + ky - half))
                            .collect();
                        interior_row::<_, _, NARROW_CHUNK>(&window, nt, out, norm)
                    }
                },
                None => match ksize {
                    3 => interior_row::<_, _, CHUNK>(
                        &window::<_, 3>(|y| rows.row(y), y),
                        &taps,
                        out,
                        norm,
                    ),
                    5 => interior_row::<_, _, CHUNK>(
                        &window::<_, 5>(|y| rows.row(y), y),
                        &taps,
                        out,
                        norm,
                    ),
                    7 => interior_row::<_, _, CHUNK>(
                        &window::<_, 7>(|y| rows.row(y), y),
                        &taps,
                        out,
                        norm,
                    ),
                    _ => {
                        let window: Vec<&[F]> =
                            (0..ksize).map(|ky| rows.row(y + ky - half)).collect();
                        interior_row::<_, _, CHUNK>(&window, &taps, out, norm)
                    }
                },
            }
            gather(&rows, &mut output, y, 0, half);
            gather(&rows, &mut output, y, w - half, w);
        } else {
            gather(&rows, &mut output, y, 0, w);
        }
    }

    ViewBuffer::from_vec_with_shape(output, out_shape)
}

/// Source rows `y - K/2 ..= y + K/2` (all loaded and in `0..h`), each read
/// by `row`.
#[inline(always)]
fn window<'r, A: 'r, const K: usize>(row: impl Fn(usize) -> &'r [A], y: usize) -> [&'r [A]; K] {
    std::array::from_fn(|ky| row(y + ky - K / 2))
}

/// The interior of an output row (columns `half..w - half`): output element
/// `t` of `out_row` is `sum(tap.w * window[tap.ky][t + tap.off])` over the
/// taps in order, from zero, then finished (times `norm_factor`, in `F`) —
/// the per-pixel gather's operations exactly. A chunk of `N` sums (16 or 8
/// for a shorter segment) is held in registers across all the taps rather
/// than stored and reloaded per tap. A
/// row that no chunk divides ends with one more chunk, overlapping the
/// previous one: an element it recomputes gets the same operations, so the
/// same bits.
#[inline(always)]
fn interior_row<A: Lane<F>, F: Acc, const N: usize>(
    window: &[&[A]],
    taps: &[Tap<A>],
    out_row: &mut [F],
    norm_factor: F,
) {
    let seg = out_row.len();
    // A segment shorter than the chunk takes a smaller one rather than one
    // sum at a time: a narrow image's rows (a 64-wide gray tile under the
    // 64-lane i16 chunk) stay vectorised. Each element's operations are the
    // same at any chunk size.
    if seg < N {
        if N > 16 && seg >= 16 {
            return interior_row::<A, F, 16>(window, taps, out_row, norm_factor);
        }
        if N > 8 && seg >= 8 {
            return interior_row::<A, F, 8>(window, taps, out_row, norm_factor);
        }
        for (t, o) in out_row.iter_mut().enumerate() {
            let mut sum = A::ZERO;
            for tap in taps {
                sum += tap.w * window[tap.ky][t + tap.off];
            }
            *o = sum.finish(norm_factor);
        }
        return;
    }
    let last = seg - N;
    for x0 in (0..last).step_by(N).chain(std::iter::once(last)) {
        let mut acc = [A::ZERO; N];
        for tap in taps {
            let src = window[tap.ky][x0 + tap.off..]
                .first_chunk::<N>()
                .expect("an interior tap's chunk lies inside the row");
            for (a, &v) in acc.iter_mut().zip(src) {
                *a += tap.w * v;
            }
        }
        let out = out_row[x0..]
            .first_chunk_mut::<N>()
            .expect("an interior chunk lies inside the row");
        for (o, a) in out.iter_mut().zip(acc) {
            *o = a.finish(norm_factor);
        }
    }
}

/// Per-pixel gather convolution over columns `x0..x1` of output row `y`,
/// with the border handling: the taps in `ky`-outer, `kx`-inner order, as
/// the interior visits them.
#[allow(clippy::too_many_arguments)]
fn convolve_gather_row<T: ViewType, F: Acc + CastFrom<T>>(
    rows: &Rows<'_, T, F>,
    out: &mut [F],
    h: usize,
    w: usize,
    c: usize,
    op: &ConvolveOp,
    kernel: &[F],
    norm_factor: F,
    y: usize,
    x0: usize,
    x1: usize,
) where
    i16: CastFrom<T>,
{
    let ksize = op.side();
    let half = (ksize / 2) as i64;
    // The rows the taps read, each placed in `0..h` by the border rule once
    // for the whole output row (`None`: a zero border's row outside the
    // image); a sample is then an index into one. Looking a row up per
    // sample cost the ring's modulo every tap.
    // Inline up to a 15x15 kernel: no allocation per call on small images.
    let window: smallvec::SmallVec<[Option<&[F]>; 15]> = (0..ksize)
        .map(|ky| {
            let sy = y as i64 + ky as i64 - half;
            let sy = match op.border {
                BorderMode::Zero => (0..h as i64).contains(&sy).then_some(sy as usize),
                BorderMode::Replicate => Some(sy.clamp(0, h as i64 - 1) as usize),
                BorderMode::Reflect => Some(reflect_index(sy, h)),
            };
            sy.map(|sy| rows.row(sy))
        })
        .collect();

    for ch in 0..c {
        for x in x0..x1 {
            let mut sum = F::zero();
            for (ky, row) in window.iter().enumerate() {
                for kx in 0..ksize {
                    let sx = x as i64 + kx as i64 - half;
                    let pixel = sample_pixel(*row, w, c, ch, sx, op.border);
                    sum += kernel[ky * ksize + kx] * pixel;
                }
            }
            out[(y * w + x) * c + ch] = sum * norm_factor;
        }
    }
}

/// Sample column `x` (channel `ch`) of a tap's `row` with border handling:
/// zero for a zero border's sample outside the image, row or column.
#[inline]
fn sample_pixel<F: Acc>(
    row: Option<&[F]>,
    w: usize,
    c: usize,
    ch: usize,
    x: i64,
    border: BorderMode,
) -> F {
    let Some(row) = row else {
        return F::zero();
    };
    let sx = match border {
        BorderMode::Zero => {
            if x < 0 || x >= w as i64 {
                return F::zero();
            }
            x as usize
        }
        BorderMode::Replicate => x.clamp(0, w as i64 - 1) as usize,
        BorderMode::Reflect => reflect_index(x, w),
    };
    row[sx * c + ch]
}

/// Reflect an index about the edge: dcba|abcd|dcba
#[inline]
fn reflect_index(idx: i64, size: usize) -> usize {
    if idx < 0 {
        (-idx - 1).min(size as i64 - 1) as usize
    } else if idx >= size as i64 {
        let reflected = 2 * size as i64 - idx - 1;
        reflected.max(0) as usize
    } else {
        idx as usize
    }
}
