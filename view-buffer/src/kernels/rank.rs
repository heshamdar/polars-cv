//! The rank filter: each pixel's window percentile.
//!
//! Three ways to the same bits, by the window's size ([`apply_rank_filter`]):
//! a selection network up to [`NETWORK_PIXELS`] (`rank_network`, any dtype),
//! column histograms past it for 8-bit elements ([`Columns`]), whose cost no
//! longer depends on the window, and for a wider element the network still,
//! until its scratch would outgrow [`SCRATCH`], then a selection per window
//! ([`rank_filter_values`]). An image too small to repay building a network
//! ([`compares`]) goes without.

use std::marker::PhantomData;

use crate::core::buffer::ViewBuffer;
use crate::core::convert::CastFrom;
use crate::core::dispatch::{dispatch, SimdKernel};
use crate::core::dtype::{with_dtype, DType, ViewType};
use crate::core::layout::Dims;
use crate::kernels::rank_network::{scratch_bytes, Circuit, Select};
use crate::kernels::reduction::PercentileAt;
use crate::ops::filter::BorderMode;

/// The largest window, in pixels, an 8-bit image is filtered by a network
/// for: 15 x 15. There the two cost the same (9.7 against 9.3 ns per pixel;
/// 13 x 13 7.3 against 9.4, 17 x 17 12.6 against 9.3), and a flat or a tall
/// window of as many pixels is within a third of its cheaper way.
const NETWORK_PIXELS: usize = 15 * 15;

/// The most scratch a filter takes, in bytes, where another way takes less.
/// Networks of 127 x 127 windows over three f64 channels fit, past it each
/// window is selected on its own; histograms fit for 20,000 RGB pixels a row,
/// past it the image is filtered a strip at a time ([`in_strips`]).
const SCRATCH: usize = 64 << 20;

/// Each pixel's `height` x `width` window `q`-th percentile, per channel
/// (`reduction::PercentileAt`, the one interpolation), outside the image
/// read by `border` as `convolve2d` reads it; the result in the input's
/// dtype. `check` keeps both sides odd.
pub(crate) fn apply_rank_filter(
    buf: &ViewBuffer,
    height: usize,
    width: usize,
    q: f64,
    border: BorderMode,
) -> ViewBuffer {
    let buf = buf.to_dense_rows();
    let pixels = height.saturating_mul(width);
    let elements: usize = buf.shape().iter().product();
    // An element costs the histograms and the largest network the same, and
    // building a network costs about as much as it has compares.
    if pixels > NETWORK_PIXELS || elements < compares(pixels) {
        if buf.dtype() == DType::U8 {
            return over_rows::<u8>(&buf, border, |image| in_strips(image, height, width, q));
        }
        if buf.dtype() == DType::I8 {
            return over_rows::<i8>(&buf, border, |image| in_strips(image, height, width, q));
        }
    }
    // A window selected on its own costs about three steps a value.
    let repaid = elements.saturating_mul(pixels) >= 2 * compares(pixels);
    with_dtype!(buf.dtype(), T => over_rows::<T>(&buf, border, |image| {
        if repaid && scratch_bytes(&image, height, width) <= SCRATCH {
            network(image, height, width, q)
        } else {
            rank_filter_values(&buf, height, width, q, border)
                .into_iter()
                .map(T::cast_from)
                .collect()
        }
    }))
}

/// About how many compares the network of a window of `pixels` has: a merge
/// sort's `n * log2(n)^2 / 4`.
fn compares(pixels: usize) -> usize {
    let levels = pixels.ilog2() as usize + 1;
    pixels.saturating_mul(levels * levels) / 4
}

/// The buffer `filter` makes of the image `buf` (its elements `T`, its rows
/// packed), in its shape.
fn over_rows<T: Ranked>(
    buf: &ViewBuffer,
    border: BorderMode,
    filter: impl FnOnce(Image<'_, T>) -> Vec<T>,
) -> ViewBuffer {
    let shape = buf.shape();
    let rows = buf
        .dense_rows::<T>()
        .expect("a rank-2 or rank-3 buffer has packed rows after to_dense_rows");
    let image = Image {
        rows: &rows,
        width: shape[1],
        channels: shape.get(2).copied().unwrap_or(1),
        border,
    };
    // No pixel: no window either.
    let out = if shape.contains(&0) {
        Vec::new()
    } else {
        filter(image)
    };
    ViewBuffer::from_vec_with_shape(out, Dims::from_slice(shape))
}

/// An element as the rank filter orders it: by an integer key, whose order
/// is `f64::total_cmp`'s over the elements as `f64` (the order
/// `percentile_of` selects by), so that a compare is an integer min or max.
pub(super) trait Ranked: ViewType + Default + PartialOrd + CastFrom<f64> {
    type Key: Copy + Ord + Default + Send + Sync;
    /// Whether an order statistic is the percentile where nothing lies
    /// between two (`frac` 0). Not of a 64-bit integer, which `f64` rounds,
    /// nor of a float, where the next value counts even then: an infinite
    /// one makes the percentile NaN, and a positive one makes -0.0 0.0.
    const WHOLE: bool;
    fn key(self) -> Self::Key;
    fn of_key(key: Self::Key) -> Self;
    fn to_f64(self) -> f64;

    /// The percentile between two order statistics (the lower alone where
    /// [`next_counts`] says so), rounded to the element's dtype.
    #[inline(always)]
    fn percentile(at: PercentileAt, low: Self::Key, high: Option<Self::Key>) -> Self {
        let low = Self::of_key(low);
        match high {
            None if Self::WHOLE => low,
            _ => Self::cast_from(
                at.between(low.to_f64(), high.map(|high| Self::of_key(high).to_f64())),
            ),
        }
    }

    /// [`percentile`](Self::percentile) over slices of one length.
    #[inline(always)]
    fn percentiles(
        at: PercentileAt,
        low: &[Self::Key],
        high: Option<&[Self::Key]>,
        out: &mut [Self],
    ) {
        match high {
            None => {
                for (out, &low) in out.iter_mut().zip(low) {
                    *out = Self::percentile(at, low, None);
                }
            }
            Some(high) => {
                for ((out, &low), &high) in out.iter_mut().zip(low).zip(high) {
                    *out = Self::percentile(at, low, Some(high));
                }
            }
        }
    }
}

macro_rules! ranked {
    ($($t:ty: $whole:expr, $key:ty, |$v:ident| $to:expr, |$k:ident| $of:expr;)+) => {$(
        impl Ranked for $t {
            type Key = $key;
            const WHOLE: bool = $whole;
            #[inline(always)]
            fn key(self) -> $key {
                let $v = self;
                $to
            }
            #[inline(always)]
            fn of_key($k: $key) -> $t {
                $of
            }
            #[inline(always)]
            fn to_f64(self) -> f64 {
                f64::cast_from(self)
            }
        }
    )+};
}

// Four keys for ten dtypes. An integer of the key's other signedness has its
// top bit flipped (signed keys past 8 bits: SSE2 has a signed 16-bit min and
// no unsigned one). A float is `total_cmp`'s own key, its bits with all but
// the sign flipped where it is negative, and every NaN the largest key.
ranked! {
    u8: true, u8, |v| v, |k| k;
    i8: true, u8, |v| v as u8 ^ 0x80, |k| (k ^ 0x80) as i8;
    i16: true, i16, |v| v, |k| k;
    u16: true, i16, |v| (v ^ 0x8000) as i16, |k| k as u16 ^ 0x8000;
    i32: true, i32, |v| v, |k| k;
    u32: true, i32, |v| (v ^ 0x8000_0000) as i32, |k| k as u32 ^ 0x8000_0000;
    i64: false, i64, |v| v, |k| k;
    u64: false, i64, |v| (v ^ 1 << 63) as i64, |k| k as u64 ^ 1 << 63;
    f32: false, i32, |v| if v.is_nan() { i32::MAX } else { flip32(v.to_bits() as i32) },
        |k| f32::from_bits(flip32(k) as u32);
    f64: false, i64, |v| if v.is_nan() { i64::MAX } else { flip64(v.to_bits() as i64) },
        |k| f64::from_bits(flip64(k) as u64);
}

/// All but the sign bit flipped where the sign is set; its own inverse.
#[inline(always)]
fn flip32(bits: i32) -> i32 {
    bits ^ ((bits >> 31) as u32 >> 1) as i32
}

/// [`flip32`] for an f64's bits.
#[inline(always)]
fn flip64(bits: i64) -> i64 {
    bits ^ ((bits >> 63) as u64 >> 1) as i64
}

/// Whether the percentile at `at` reads the order statistic after its own,
/// among `n` of them.
fn next_counts<T: Ranked>(at: PercentileAt, n: usize) -> bool {
    at.lo + 1 < n && (at.frac != 0.0 || !T::WHOLE)
}

/// The image a rank filter reads: its rows, packed, and what lies outside.
#[derive(Clone, Copy)]
pub(super) struct Image<'a, T> {
    pub(super) rows: &'a [&'a [T]],
    pub(super) width: usize,
    pub(super) channels: usize,
    pub(super) border: BorderMode,
}

impl<T: Ranked> Image<'_, T> {
    /// Row `y`, in the image or out of it, as keys with `pad` columns either
    /// side, into the front of `dst`.
    #[inline(always)]
    pub(super) fn padded_row(&self, y: isize, pad: usize, dst: &mut [T::Key]) {
        let zero = T::default().key();
        let Some(y) = rank_border(self.border, y, self.rows.len()) else {
            return dst.fill(zero);
        };
        let (w, c) = (self.width, self.channels);
        for (key, &v) in dst[pad * c..].iter_mut().zip(self.rows[y]) {
            *key = v.key();
        }
        for i in 0..pad {
            for (at, x) in [
                (i, i as isize - pad as isize),
                (pad + w + i, (w + i) as isize),
            ] {
                match rank_border(self.border, x, w) {
                    Some(x) => dst.copy_within((pad + x) * c..(pad + x + 1) * c, at * c),
                    None => dst[at * c..][..c].fill(zero),
                }
            }
        }
    }
}

/// The in-image index an out-of-image one `i` reads on an axis of `n`, or
/// `None` for a zero (`BorderMode::Zero`).
fn rank_border(border: BorderMode, i: isize, n: usize) -> Option<usize> {
    let n_i = n as isize;
    match border {
        BorderMode::Zero => (0..n_i).contains(&i).then_some(i as usize),
        BorderMode::Replicate => Some(i.clamp(0, n_i - 1) as usize),
        // `dcba|abcd|dcba`, repeated for a window wider than the image.
        BorderMode::Reflect => {
            let period = 2 * n_i;
            let m = i.rem_euclid(period);
            Some(if m < n_i { m } else { period - 1 - m } as usize)
        }
    }
}

/// The rank filter by a selection network. A NaN makes every percentile of
/// a window that holds it NaN; as keys they are the largest, so those are
/// the windows whose maximum is one.
fn network<T: Ranked>(image: Image<'_, T>, height: usize, width: usize, q: f64) -> Vec<T> {
    let n = height * width;
    let select = |at: PercentileAt| {
        let next = next_counts::<T>(at, n);
        let circuit = Circuit::new(height, width, at.lo, next, image.rows.len());
        dispatch(Select {
            image,
            circuit: &circuit,
            at,
        })
    };
    let mut out = select(PercentileAt::of(n, q));
    #[allow(clippy::eq_op)]
    let is_nan = |v: T| v != v;
    let any_nan = |row: &[T]| row.iter().fold(false, |any, &v| any | is_nan(v));
    if image.rows.iter().any(|row| any_nan(row)) {
        let maxima = select(PercentileAt::of(n, 100.0));
        for (out, _) in out.iter_mut().zip(maxima).filter(|&(_, max)| is_nan(max)) {
            *out = T::cast_from(f64::NAN);
        }
    }
    out
}

/// The rank filter by a selection over each window's values (any dtype).
fn rank_filter_values(
    buf: &ViewBuffer,
    height: usize,
    width: usize,
    q: f64,
    border: BorderMode,
) -> Vec<f64> {
    let shape = buf.shape();
    let (h, w) = (shape[0], shape[1]);
    let c = shape.get(2).copied().unwrap_or(1);
    let values = buf.cast_to(DType::F64).to_contiguous();
    let values = values.as_slice::<f64>();
    let (ry, rx) = ((height / 2) as isize, (width / 2) as isize);
    let mut out = Vec::with_capacity(h * w * c);
    let mut window = Vec::with_capacity(height * width);
    for y in 0..h as isize {
        for x in 0..w as isize {
            for ch in 0..c {
                window.clear();
                for dy in -ry..=ry {
                    for dx in -rx..=rx {
                        window.push(
                            match (
                                rank_border(border, y + dy, h),
                                rank_border(border, x + dx, w),
                            ) {
                                (Some(sy), Some(sx)) => values[(sy * w + sx) * c + ch],
                                _ => 0.0,
                            },
                        );
                    }
                }
                out.push(crate::kernels::reduction::percentile_of(&mut window, q));
            }
        }
    }
    out
}

/// Bins of a [`Columns`] histogram level: 16 of 16 values, then 16 values.
const BINS: usize = 16;

/// [`columns`], over vertical strips of the image where the histograms of a
/// whole row's columns would outgrow [`SCRATCH`]. Each strip is filtered with
/// the columns its windows reach either side, which are then left out.
fn in_strips<T: Ranked<Key = u8>>(
    image: Image<'_, T>,
    height: usize,
    width: usize,
    q: f64,
) -> Vec<T> {
    let (w, c, reach) = (image.width, image.channels, width / 2);
    let a_column = c * (BINS + 1) * BINS * size_of::<u32>();
    if (w + 1).saturating_mul(a_column) <= SCRATCH {
        return columns(image, height, width, q);
    }
    let strip = (SCRATCH / a_column).saturating_sub(2 * reach);
    let strip = strip.max(reach + 1);
    let mut out = vec![T::default(); image.rows.len() * w * c];
    for from in (0..w).step_by(strip) {
        let to = w.min(from + strip);
        let (left, right) = (from.saturating_sub(reach), w.min(to + reach));
        let rows: Vec<&[T]> = image.rows.iter().map(|r| &r[left * c..right * c]).collect();
        let part = Image {
            rows: &rows,
            width: right - left,
            ..image
        };
        let part = columns(part, height, width, q);
        let part = part.chunks_exact((right - left) * c);
        for (out, part) in out.chunks_exact_mut(w * c).zip(part) {
            let part = &part[(from - left) * c..][..(to - from) * c];
            out[from * c..to * c].copy_from_slice(part);
        }
    }
    out
}

/// The rank filter of 8-bit elements by [`Columns`].
fn columns<T: Ranked<Key = u8>>(
    image: Image<'_, T>,
    height: usize,
    width: usize,
    q: f64,
) -> Vec<T> {
    // Every count is at most the window's pixels, which `ImageOp::check` holds
    // to 32 bits.
    if height * width <= usize::from(u16::MAX) {
        dispatch(Columns::<T, u16>::of(image, height, width, q))
    } else {
        dispatch(Columns::<T, u32>::of(image, height, width, q))
    }
}

/// The rank filter of 8-bit elements by a histogram per image column
/// (Perreault and Hebert, "Median filtering in constant time", 2007): the
/// next row moves each column's by one pixel out and one in, and the next
/// pixel moves the window's by one column out and one in, so a pixel's cost
/// does not depend on the window.
///
/// Two levels: `coarse` counts by a value's high four bits, `fine` by the low
/// four within each of those. The window's fine counts are brought up to
/// date only for the one segment its order statistic falls in. Counts are
/// cumulative (bin `b` counts the values up to `b`), which costs the same to
/// add and makes the search a comparison of all 16 bins at once: the bin
/// holding rank `r` is the number of bins counting `r` values or fewer.
#[derive(Clone)]
struct Columns<'a, T, N> {
    image: Image<'a, T>,
    height: usize,
    width: usize,
    at: PercentileAt,
    _count: PhantomData<N>,
}

impl<'a, T: Ranked, N> Columns<'a, T, N> {
    fn of(image: Image<'a, T>, height: usize, width: usize, q: f64) -> Self {
        Columns {
            image,
            height,
            width,
            at: PercentileAt::of(height * width, q),
            _count: PhantomData,
        }
    }
}

/// `bins` less `out`, which it includes, plus `new`.
#[inline(always)]
fn moved<N: num_traits::PrimInt>(bins: &mut [N; BINS], out: &[N; BINS], new: &[N; BINS]) {
    // By value: through the references the compiler keeps 16 scalar adds.
    let (mut sum, out, new) = (*bins, *out, *new);
    for ((sum, out), new) in sum.iter_mut().zip(out).zip(new) {
        *sum = *sum - out + new;
    }
    *bins = sum;
}

/// The bin of cumulative `bins` that holds rank `rank`, and how many values
/// lie below it.
#[inline(always)]
fn bin_of<N: num_traits::PrimInt>(bins: &[N; BINS], rank: N) -> (usize, N) {
    let mut passed = [0u8; BINS];
    for (passed, &count) in passed.iter_mut().zip(bins) {
        *passed = u8::from(count <= rank);
    }
    let bin = usize::from(passed.iter().sum::<u8>());
    (bin, if bin == 0 { N::zero() } else { bins[bin - 1] })
}

impl<T: Ranked<Key = u8>, N> SimdKernel for Columns<'_, T, N>
where
    N: num_traits::PrimInt + CastFrom<u32> + Send,
{
    type Output = Vec<T>;

    #[inline(always)]
    fn run(self) -> Vec<T> {
        let Columns {
            image,
            height,
            width,
            at,
            ..
        } = self;
        let (h, w, c) = (image.rows.len(), image.width, image.channels);
        let (ry, rx) = ((height / 2) as isize, (width / 2) as isize);
        let count = |n: usize| N::cast_from(n as u32);
        let none = [N::zero(); BINS];
        // One value in bin `b`, cumulative.
        let mut one = [none; BINS];
        for (b, one) in one.iter_mut().enumerate() {
            one[b..].fill(count(1));
        }

        // The columns, `c` per pixel, and past the last pixel's those a
        // window reads outside a zero border: `height` zeros, always.
        let stride = (w + 1) * c;
        let mut coarse = vec![none; stride];
        let mut fine = vec![none; BINS * stride];
        let zero = usize::from(T::default().key());
        coarse[w * c..].fill(one[zero >> 4].map(|n| n * count(height)));
        fine[(zero >> 4) * stride + w * c..][..c].fill(one[zero & 15].map(|n| n * count(height)));
        // Where the window's column `x - rx` is, by `x`.
        let column: Vec<usize> = (-rx..w as isize + rx)
            .map(|x| rank_border(image.border, x, w).unwrap_or(w) * c)
            .collect();
        let zeros = vec![T::default(); w * c];
        let row = |y: isize| rank_border(image.border, y, h).map_or(&zeros[..], |y| image.rows[y]);

        for y in -ry..=ry {
            for (j, v) in row(y).iter().enumerate() {
                let v = usize::from(v.key());
                moved(&mut coarse[j], &none, &one[v >> 4]);
                moved(&mut fine[(v >> 4) * stride + j], &none, &one[v & 15]);
            }
        }
        let ranks = [at.lo, at.lo + 1];
        let ranks = &ranks[..1 + usize::from(next_counts::<T>(at, height * width))];
        let mut out = vec![T::default(); h * w * c];
        for (y, out) in out.chunks_exact_mut(w * c).enumerate() {
            if y > 0 {
                let y = y as isize;
                for (j, (u, v)) in row(y - 1 - ry).iter().zip(row(y + ry)).enumerate() {
                    let (u, v) = (usize::from(u.key()), usize::from(v.key()));
                    moved(&mut coarse[j], &one[u >> 4], &one[v >> 4]);
                    moved(&mut fine[(u >> 4) * stride + j], &one[u & 15], &none);
                    moved(&mut fine[(v >> 4) * stride + j], &none, &one[v & 15]);
                }
            }
            for ch in 0..c {
                let mut window = none;
                for &j in &column[..width] {
                    moved(&mut window, &none, &coarse[j + ch]);
                }
                let mut segments = [none; BINS];
                // The pixel each segment was brought up to, plus one.
                let mut fresh = [0; BINS];
                for x in 0..w {
                    if x > 0 {
                        let (left, right) = (column[x - 1], column[x + width - 1]);
                        moved(&mut window, &coarse[left + ch], &coarse[right + ch]);
                    }
                    let mut found = [0u8; 2];
                    for (found, &rank) in found.iter_mut().zip(ranks) {
                        let (high, below) = bin_of(&window, count(rank));
                        let fine = &fine[high * stride..][..stride];
                        let segment = &mut segments[high];
                        let behind = x + 1 - fresh[high];
                        if fresh[high] == 0 || 2 * behind >= width {
                            *segment = none;
                            for &j in &column[x..x + width] {
                                moved(segment, &none, &fine[j + ch]);
                            }
                        } else {
                            for x in fresh[high]..x + 1 {
                                let (left, right) = (column[x - 1], column[x + width - 1]);
                                moved(segment, &fine[left + ch], &fine[right + ch]);
                            }
                        }
                        fresh[high] = x + 1;
                        let (low, _) = bin_of(segment, count(rank) - below);
                        *found = (high << 4 | low) as u8;
                    }
                    let next = (ranks.len() == 2).then_some(found[1]);
                    out[x * c + ch] = T::percentile(at, found[0], next);
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod rank_filter_tests {
    use super::*;
    use crate::core::dispatch::KernelOutput;

    /// A generator (xorshift).
    struct Random(u64);

    impl Random {
        fn below(&mut self, n: u64) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0 % n
        }
    }

    const BORDERS: [BorderMode; 3] = [BorderMode::Zero, BorderMode::Replicate, BorderMode::Reflect];

    /// A `[h, w, c]` image: few distinct values, the dtype's extremes, and
    /// for a float both zeros, both infinities and, `nans`, NaNs of either
    /// sign.
    fn image(dtype: DType, shape: [usize; 3], nans: bool, random: &mut Random) -> ViewBuffer {
        let n = shape.iter().product();
        with_dtype!(dtype, T => {
            let data: Vec<T> = (0..n)
                .map(|_| {
                    let v = match random.below(40) {
                        0 => f64::INFINITY,
                        1 => f64::NEG_INFINITY,
                        2 | 3 => -0.0,
                        4 | 5 => 0.0,
                        6 if nans => f64::NAN,
                        7 if nans => -f64::NAN,
                        _ => random.below(200) as f64 * 1.37 - 90.0,
                    };
                    T::cast_from(v)
                })
                .collect();
            ViewBuffer::from_vec_with_shape(data, shape.to_vec())
        })
    }

    /// The selection over each window, in the image's dtype: the oracle.
    fn selected(
        buf: &ViewBuffer,
        (wh, ww): (usize, usize),
        q: f64,
        border: BorderMode,
    ) -> ViewBuffer {
        let out = rank_filter_values(buf, wh, ww, q, border);
        ViewBuffer::from_vec_with_shape(out, buf.shape().to_vec()).cast(buf.dtype())
    }

    /// Hold `filter` to the selection over `buf`, every border and `qs`.
    fn assert_selected(
        buf: &ViewBuffer,
        window: (usize, usize),
        qs: &[f64],
        filter: impl Fn(&ViewBuffer, (usize, usize), f64, BorderMode) -> ViewBuffer,
    ) {
        for border in BORDERS {
            for &q in qs {
                let got = filter(buf, window, q, border);
                assert_eq!(got.dtype(), buf.dtype());
                assert_eq!(got.shape(), buf.shape());
                assert_eq!(
                    got.output_bytes(),
                    selected(buf, window, q, border).output_bytes(),
                    "{:?} {:?} window {window:?} {border:?} q={q}",
                    buf.dtype(),
                    buf.shape()
                );
            }
        }
    }

    fn filtered(
        buf: &ViewBuffer,
        (wh, ww): (usize, usize),
        q: f64,
        border: BorderMode,
    ) -> ViewBuffer {
        apply_rank_filter(buf, wh, ww, q, border)
    }

    /// The network alone, whatever the window's size.
    fn by_network(
        buf: &ViewBuffer,
        (wh, ww): (usize, usize),
        q: f64,
        border: BorderMode,
    ) -> ViewBuffer {
        with_dtype!(buf.dtype(), T => over_rows::<T>(buf, border, |image| {
            network(image, wh, ww, q)
        }))
    }

    /// The column histograms alone, whatever the window's size.
    fn by_columns(
        buf: &ViewBuffer,
        (wh, ww): (usize, usize),
        q: f64,
        border: BorderMode,
    ) -> ViewBuffer {
        if buf.dtype() == DType::U8 {
            over_rows::<u8>(buf, border, |image| columns(image, wh, ww, q))
        } else {
            over_rows::<i8>(buf, border, |image| columns(image, wh, ww, q))
        }
    }

    /// Percentiles on an order statistic and between two, and both ends.
    const QS: [f64; 6] = [0.0, 12.5, 33.333, 50.0, 90.0, 100.0];

    #[test]
    fn the_network_is_the_selection() {
        let mut random = Random(0x9e37_79b9_7f4a_7c15);
        for &dtype in DType::ALL {
            for (shape, window) in [
                ([1, 1, 1], (1, 1)),
                ([1, 1, 3], (3, 3)),
                ([5, 7, 1], (1, 1)),
                ([5, 7, 2], (3, 5)),
                ([9, 4, 3], (7, 9)),
                ([3, 40, 1], (1, 25)),
                ([40, 3, 4], (25, 1)),
                ([21, 70, 1], (5, 5)),
                ([18, 23, 3], (7, 3)),
                ([2, 5, 1], (15, 11)),
            ] {
                for nans in [false, true] {
                    let buf = image(dtype, shape, nans, &mut random);
                    assert_selected(&buf, window, &QS, by_network);
                }
            }
        }
    }

    /// Sizes around a register's lanes and a tile's rows, and more than one
    /// register across.
    #[test]
    fn every_image_size_is_the_selection() {
        let mut random = Random(0x2545_f491_4f6c_dd1d);
        for side in 1..70usize {
            for dtype in [DType::U8, DType::U16, DType::F32] {
                let buf = image(dtype, [side.div_ceil(5), side, 1], true, &mut random);
                assert_selected(&buf, (3, 3), &[50.0], filtered);
                let buf = image(dtype, [side, side.div_ceil(7), 3], false, &mut random);
                assert_selected(&buf, (5, 3), &[25.0], filtered);
            }
        }
        for dtype in [DType::U8, DType::U16, DType::F32, DType::F64] {
            let buf = image(dtype, [5, 401, 3], true, &mut random);
            assert_selected(&buf, (3, 5), &[50.0], filtered);
        }
    }

    #[test]
    fn the_column_histograms_are_the_selection() {
        let mut random = Random(0xd1b5_4a32_d192_ed03);
        for dtype in [DType::U8, DType::I8] {
            for (shape, window) in [
                ([1, 1, 1], (1, 1)),
                ([5, 7, 2], (3, 5)),
                ([9, 4, 3], (7, 9)),
                ([31, 40, 1], (19, 19)),
                ([20, 65, 3], (5, 11)),
                ([3, 50, 1], (1, 25)),
                ([50, 3, 1], (25, 1)),
            ] {
                let buf = image(dtype, shape, false, &mut random);
                assert_selected(&buf, window, &QS, by_columns);
                // Every value of the dtype: all 256 bins.
                let n = shape.iter().product();
                let bytes: Vec<u8> = (0..n).map(|_| random.below(256) as u8).collect();
                let buf = ViewBuffer::from_vec_with_shape(bytes, shape.to_vec());
                let buf = if dtype == DType::I8 {
                    let shifted = buf.cast(DType::I16).to_contiguous();
                    let shifted: Vec<i8> = shifted
                        .as_slice::<i16>()
                        .iter()
                        .map(|&v| (v - 128) as i8)
                        .collect();
                    ViewBuffer::from_vec_with_shape(shifted, shape.to_vec())
                } else {
                    buf
                };
                assert_selected(&buf, window, &QS, by_columns);
            }
        }
    }

    /// A window past [`NETWORK_PIXELS`] in every dtype, one whose counts
    /// outgrow 16 bits, and one whose scratch outgrows [`SCRATCH`].
    #[test]
    fn large_windows_are_the_selection() {
        let mut random = Random(0x94d0_49bb_1331_11eb);
        for &dtype in DType::ALL {
            let buf = image(dtype, [11, 26, 1], true, &mut random);
            assert_selected(&buf, (21, 19), &[50.0, 61.0], filtered);
        }
        let buf = image(DType::U8, [3, 4, 1], false, &mut random);
        assert!(257 * 257 > usize::from(u16::MAX));
        assert_selected(&buf, (257, 257), &[50.0], filtered);
        let buf = image(DType::F32, [2, 3, 1], false, &mut random);
        over_rows::<f32>(&buf, BorderMode::Zero, |image| {
            assert!(scratch_bytes(&image, 251, 251) > SCRATCH);
            image.rows.concat()
        });
        assert_selected(&buf, (251, 251), &[50.0], filtered);
    }

    /// An image whose histograms outgrow [`SCRATCH`] is filtered in strips:
    /// the whole image's pixels, at a strip's edges too.
    #[test]
    fn strips_are_the_whole_image() {
        let mut random = Random(0xd6e8_feb8_6659_fd93);
        let row = SCRATCH / ((BINS + 1) * BINS * size_of::<u32>());
        for (c, height, width) in [(1, 1, 257), (3, 5, 3), (1, 3, row / 2 + 1), (1, 1, 3 * row)] {
            let buf = image(DType::U8, [2, 2 * row / c + 7, c], false, &mut random);
            for border in BORDERS {
                over_rows::<u8>(&buf, border, |image| {
                    let whole = columns(image, height, width, 50.0);
                    let strips = in_strips(image, height, width, 50.0);
                    assert!(
                        strips == whole,
                        "{c} channels {height} x {width} {border:?}"
                    );
                    whole
                });
            }
        }
    }

    /// A view is read where it lies when its rows are packed, and packed
    /// otherwise: the same pixels either way.
    #[test]
    fn a_view_is_its_packed_copy() {
        let mut random = Random(0xbf58_476d_1ce4_e5b9);
        for dtype in [DType::U8, DType::I8, DType::U16, DType::F32] {
            let base = image(dtype, [40, 47, 3], true, &mut random);
            for view in [
                base.slice(&[3, 2, 0], &[37, 44, 3]),
                base.flip(&[0]),
                base.flip(&[0]).slice(&[1, 4, 0], &[35, 46, 2]),
                base.flip(&[1]),
                base.permute(&[1, 0, 2]),
            ] {
                for window in [(3, 3), (21, 19)] {
                    let packed = selected(&view.to_contiguous(), window, 50.0, BorderMode::Reflect);
                    let got = filtered(&view, window, 50.0, BorderMode::Reflect);
                    assert_eq!(
                        got.output_bytes(),
                        packed.output_bytes(),
                        "{dtype:?} {window:?}"
                    );
                }
            }
        }
    }

    /// Spelled out, since the selection reads its border through the same
    /// function: five pixels either side of `abc`.
    #[test]
    fn a_border_reads_these_pixels() {
        for (border, want) in [
            (BorderMode::Zero, ".....abc....."),
            (BorderMode::Replicate, "aaaaaabcccccc"),
            (BorderMode::Reflect, "bccbaabccbaab"),
        ] {
            let read = |i| rank_border(border, i, 3).map_or('.', |i| ['a', 'b', 'c'][i]);
            assert_eq!((-5..8).map(read).collect::<String>(), want, "{border:?}");
        }
    }

    #[test]
    fn an_empty_image_has_no_window() {
        for shape in [vec![5, 0, 1], vec![0, 4, 3], vec![0, 4], vec![3, 4, 0]] {
            for window in [3, 21] {
                let buf = ViewBuffer::from_vec_with_shape(Vec::<u8>::new(), shape.clone());
                let out = apply_rank_filter(&buf, window, window, 50.0, BorderMode::Replicate);
                assert_eq!(out.shape(), shape);
            }
        }
    }

    /// The keys order as the f64 the selection reads, and give the element
    /// back.
    #[test]
    fn a_key_orders_as_the_element() {
        let mut random = Random(0x9e6c_63d0_876a_3f6b);
        for &dtype in DType::ALL {
            let buf = image(dtype, [400, 1, 1], false, &mut random);
            with_dtype!(dtype, T => {
                let values = buf.as_slice::<T>();
                for pair in values.windows(2) {
                    let [a, b] = [pair[0], pair[1]];
                    assert_eq!(a.key().cmp(&b.key()), a.to_f64().total_cmp(&b.to_f64()));
                    assert_eq!(T::of_key(a.key()).to_f64().to_bits(), a.to_f64().to_bits());
                }
            });
        }
        assert!(f32::NAN.key() > f32::INFINITY.key());
        assert!((-f64::NAN).key() > f64::INFINITY.key());
    }
}
