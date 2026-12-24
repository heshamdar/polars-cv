//! The affine warp: `rotate` by a non-lattice angle and `warp_affine`.
//!
//! Inverse mapping: each output pixel asks where it came from, and samples
//! the input there (nearest, or bilinear in `f64`). The kernel is compiled per
//! channel count (1–4, and one for any other count) and through the CPU
//! dispatch (M1). Along an output row the source coordinates are two straight
//! lines, so the pixels whose samples all lie inside the image are one span,
//! found once per row: they are computed a block at a time, coordinates first,
//! with no test per pixel. Only the pixels on the image's edge take the
//! general path, and one that misses the image altogether is never visited.
//! Those spans of a u8 image, the usual one, are blended in whole numbers
//! (`kernels::warp_bytes`), and in `f64` only where that might round
//! differently.
//!
//! **Bit-identical to the kernel it replaced**, which the tests keep as their
//! oracle: every source coordinate is `a * x + b * y + t`, added in that
//! order, and every sample and store converts exactly as before.

use crate::core::buffer::ViewBuffer;
use crate::core::convert::CastFrom;
use crate::core::dispatch::{dispatch, IntrinsicKernel};
use crate::core::dtype::{with_dtype, DType, ViewType};
use crate::kernels::warp_bytes::{self, Bytes};
use crate::ops::affine::{AffineParams, InterpolationType};
use std::ops::Range;

/// Rotate `buf` about its centre, as `ComputeOp::RotateAffine` lowers it.
///
/// 0° is how `ComputeOp::lowered` spells the identity (a near-0° angle
/// lowers to exactly 0, never to a warp), and it is the input, packed: the op
/// declares `RequiresContiguous`, so a planned input already is, and its data
/// is shared rather than warped. A 0° warp returned the same values for
/// finite pixels, but smeared a NaN or infinity into its left and upper
/// neighbours (`NaN * 0.0` is NaN).
pub(crate) fn rotate(
    buf: ViewBuffer,
    angle_deg: f32,
    expand: bool,
    interpolation: InterpolationType,
    border_value: f64,
) -> ViewBuffer {
    if angle_deg == 0.0 && !expand {
        return buf.to_contiguous();
    }
    let h = buf.shape()[0] as u32;
    let w = buf.shape()[1] as u32;
    let params = AffineParams::from_rotation(angle_deg, h, w, expand, interpolation, border_value);
    apply_affine_warp(buf, params)
}

/// Apply a 2D affine warp to a `ViewBuffer`, in its own dtype.
pub(crate) fn apply_affine_warp(buf: ViewBuffer, params: AffineParams) -> ViewBuffer {
    if buf.shape().len() < 2 {
        return buf;
    }
    with_dtype!(buf.dtype(), T => warp_typed::<T>(buf, &params))
}

fn warp_typed<T: WarpElem>(buf: ViewBuffer, params: &AffineParams) -> ViewBuffer
where
    f64: CastFrom<T>,
{
    let shape = buf.shape();
    let (in_h, in_w) = (shape[0], shape[1]);
    let channels = shape.get(2).copied().unwrap_or(1);
    // Whether the input carried an explicit channel axis, as distinct from a
    // channel *count* of 1: `[H, W]` and `[H, W, 1]` have the same count but
    // different ranks, and the output must keep whichever the input had.
    let has_channel_axis = shape.len() >= 3;
    let (out_h, out_w) = (params.output_height as usize, params.output_width as usize);

    // The user-facing matrix follows OpenCV convention (forward mapping);
    // inverse mapping needs its inverse. A singular matrix is rejected where
    // the user supplies it (`AffineParams::is_invertible`), so it cannot reach
    // here: substituting the identity, as this once did, reported a transform
    // that had not happened.
    debug_assert!(
        params.is_invertible(),
        "affine warp reached the runner with a singular matrix (det = {}); \
         invertibility is enforced when the matrix is accepted",
        params.determinant()
    );
    let [a_fwd, b_fwd, tx_fwd, c_fwd, d_fwd, ty_fwd] = params.matrix;
    let inv_det = 1.0 / params.determinant();
    let a = d_fwd * inv_det;
    let b = -b_fwd * inv_det;
    let c = -c_fwd * inv_det;
    let d = a_fwd * inv_det;
    let tx = -(a * tx_fwd + b * ty_fwd);
    let ty = -(c * tx_fwd + d * ty_fwd);

    let contiguous = buf.to_contiguous();
    let src: &[T] = contiguous.as_slice::<T>();
    let kernel = |ch| Warp {
        src,
        in_h,
        in_w,
        ch,
        out_h,
        out_w,
        inverse: [a, b, tx, c, d, ty],
        interpolation: params.interpolation,
        border_value: params.border_value,
    };
    let dst = match channels {
        1 => dispatch(kernel(1).channels::<1>()),
        2 => dispatch(kernel(2).channels::<2>()),
        3 => dispatch(kernel(3).channels::<3>()),
        4 => dispatch(kernel(4).channels::<4>()),
        other => dispatch(kernel(other)),
    };
    // Mirror `ComputeOp::Affine`'s `shape`, which replaces H and W and leaves
    // the rest of the input shape alone.
    let output_shape = if has_channel_axis {
        vec![out_h, out_w, channels]
    } else {
        vec![out_h, out_w]
    };
    ViewBuffer::from_vec(dst).reshape(output_shape)
}

/// One warp of a packed `[in_h, in_w, ch]` image into a fresh
/// `[out_h, out_w, ch]` one. `C` is the channel count when it is 1–4 (so the
/// per-channel loops unroll), and 0 for any other, read from `ch`.
#[derive(Clone)]
struct Warp<'a, T, const C: usize> {
    src: &'a [T],
    in_h: usize,
    in_w: usize,
    ch: usize,
    out_h: usize,
    out_w: usize,
    /// The inverse matrix `[a, b, tx, c, d, ty]`: output `(x, y)` samples
    /// input `(a x + b y + tx, c x + d y + ty)`.
    inverse: [f64; 6],
    interpolation: InterpolationType,
    border_value: f64,
}

impl<'a, T> Warp<'a, T, 0> {
    /// The same warp, compiled for exactly `K` channels.
    fn channels<const K: usize>(self) -> Warp<'a, T, K> {
        debug_assert_eq!(self.ch, K);
        Warp {
            src: self.src,
            in_h: self.in_h,
            in_w: self.in_w,
            ch: self.ch,
            out_h: self.out_h,
            out_w: self.out_w,
            inverse: self.inverse,
            interpolation: self.interpolation,
            border_value: self.border_value,
        }
    }
}

/// The element types a warp reads as `f64` and stores back from it, both
/// through the crate's one conversion rule (M5, `core::convert`): exact to
/// `f64`, and round-then-saturate back to an integer.
pub(crate) trait WarpElem: ViewType + Default + CastFrom<f64>
where
    f64: CastFrom<Self>,
{
}

impl<T> WarpElem for T
where
    T: ViewType + Default + CastFrom<f64>,
    f64: CastFrom<T>,
{
}

/// A sample in the `f64` the interpolation computes in.
#[inline(always)]
fn load<T: WarpElem>(v: T) -> f64
where
    f64: CastFrom<T>,
{
    f64::cast_from(v)
}

/// An interpolated value stored as `T`: rounded (half away from zero) and
/// saturated for an integer dtype, as is for a float one.
#[inline(always)]
fn store<T: WarpElem>(v: f64) -> T
where
    f64: CastFrom<T>,
{
    T::cast_from(v)
}

/// Pixels of an output row handled together: their coordinates first, a loop
/// the compiler vectorises, then their samples.
const BLOCK: usize = 16;

/// What computing a pixel again in `f64` costs, in pixels that were not: each of
/// those saved a quarter as much.
const REPEAT: isize = 4;

/// By how many pixels the cost of those computed again may exceed what the
/// others saved, before the rest of a warp goes straight to `f64`: a few rows'
/// worth, as single rows of any map can lie where most blends are close to a
/// half.
const REPEATS: isize = 1024;

/// One source coordinate along an output row: `slope * x + row + shift`,
/// added in that order. `row` is the output row's own term, the same value for
/// every `x`, so it is computed once and never re-associated.
#[derive(Clone, Copy, Debug)]
struct Line {
    slope: f64,
    row: f64,
    shift: f64,
}

impl Line {
    #[inline(always)]
    fn at(self, x: f64) -> f64 {
        self.slope * x + self.row + self.shift
    }

    /// The `x` of `0..n` with `lo <= at(x) < hi`, for a line finite over them.
    ///
    /// Rounding keeps order, so `at` never turns back along the row, and each
    /// bound is crossed once. Inverting the line finds the crossing to within
    /// rounding; `at` itself then decides, so the span is exact.
    #[inline(always)]
    fn span(self, n: usize, lo: f64, hi: f64) -> Range<usize> {
        if self.slope >= 0.0 {
            self.first(n, lo, |v| v >= lo)..self.first(n, hi, |v| v >= hi)
        } else {
            self.first(n, hi, |v| v < hi)..self.first(n, lo, |v| v < lo)
        }
    }

    /// The first `x` of `0..n` whose coordinate has crossed `bound`, `n` if
    /// none has.
    #[inline(always)]
    fn first(self, n: usize, bound: f64, crossed: impl Fn(f64) -> bool) -> usize {
        if self.slope == 0.0 {
            // The same coordinate all along: no line to invert, and with a
            // slope of `-0.0` the guess would be the wrong end of the row.
            return if crossed(self.at(0.0)) { 0 } else { n };
        }
        let guess = ((bound - self.row - self.shift) / self.slope).ceil();
        let mut x = (guess as usize).min(n);
        while x > 0 && crossed(self.at((x - 1) as f64)) {
            x -= 1;
        }
        while x < n && !crossed(self.at(x as f64)) {
            x += 1;
        }
        x
    }
}

/// Where an output row samples the source: pixel `x` at `(u.at(x), v.at(x))`.
#[derive(Clone, Copy)]
struct RowMap {
    u: Line,
    v: Line,
    /// The row's length.
    n: usize,
}

impl RowMap {
    /// Whether every coordinate is finite: a line that is at both ends is
    /// between them.
    #[inline(always)]
    fn is_finite(self) -> bool {
        let last = (self.n - 1) as f64;
        [self.u, self.v]
            .iter()
            .all(|line| line.at(0.0).is_finite() && line.at(last).is_finite())
    }

    /// The pixels with `lo <= u < u_hi` and `lo <= v < v_hi`, for finite
    /// coordinates.
    #[inline(always)]
    fn within(self, lo: f64, u_hi: f64, v_hi: f64) -> Range<usize> {
        let (u, v) = (self.u.span(self.n, lo, u_hi), self.v.span(self.n, lo, v_hi));
        let start = u.start.max(v.start);
        start..u.end.min(v.end).max(start)
    }

    /// The coordinates of pixel `first + i`, `i` below [`BLOCK`]. The sum is
    /// exact, as `(first + i) as f64` is, and `i` converts in 32-bit lanes.
    #[inline(always)]
    fn at(self, first: usize, i: usize) -> (f64, f64) {
        let x = first as f64 + f64::from(i as i32);
        (self.u.at(x), self.v.at(x))
    }
}

/// The bilinear blend, in the one order every sample is computed in.
#[inline(always)]
fn lerp(dx: f64, dy: f64, v00: f64, v10: f64, v01: f64, v11: f64) -> f64 {
    let v0 = v00 * (1.0 - dx) + v10 * dx;
    let v1 = v01 * (1.0 - dx) + v11 * dx;
    v0 * (1.0 - dy) + v1 * dy
}

/// One pixel blended from two rows of two.
///
/// A function for its signature: `px` is a `&mut` apart from the rows, so the
/// compiler may blend channels side by side. Written out in the block's loop,
/// each channel's store might have changed the next one's samples, and an f32
/// RGB pixel took a third longer.
#[inline(always)]
fn blend<T: WarpElem>(px: &mut [T], top: &[T], bottom: &[T], dx: f64, dy: f64)
where
    f64: CastFrom<T>,
{
    let ch = px.len();
    for k in 0..ch {
        px[k] = store(lerp(
            dx,
            dy,
            load(top[k]),
            load(top[ch + k]),
            load(bottom[k]),
            load(bottom[ch + k]),
        ));
    }
}

impl<T: WarpElem, const C: usize> IntrinsicKernel for Warp<'_, T, C>
where
    f64: CastFrom<T>,
{
    type Output = Vec<T>;

    #[inline(always)]
    unsafe fn run_build<const AVX2: bool>(self) -> Vec<T> {
        let ch = if C == 0 { self.ch } else { C };
        // Stored by the conversion rule, as every blended pixel is.
        let border: T = T::cast_from(self.border_value);
        let mut dst = vec![border; self.out_h * self.out_w * ch];
        if dst.is_empty() {
            return dst;
        }
        let [a, b, tx, c, d, ty] = self.inverse;
        let mut bytes = self.bytes::<AVX2>();
        let mut repeats = 0;
        for (y, row) in dst.chunks_exact_mut(self.out_w * ch).enumerate() {
            let y = y as f64;
            let line = |slope, row, shift| Line { slope, row, shift };
            let map = RowMap {
                u: line(a, b * y, tx),
                v: line(c, d * y, ty),
                n: self.out_w,
            };
            // SAFETY: the caller's CPU has the build's instructions.
            repeats += unsafe { self.warp_row::<AVX2>(row, map, ch, bytes) };
            if repeats > REPEATS {
                bytes = None;
            }
        }
        dst
    }
}

impl<T: WarpElem, const C: usize> Warp<'_, T, C>
where
    f64: CastFrom<T>,
{
    /// The sampler of [`Self::bytes_block`], for a warp it can run.
    #[inline(always)]
    fn bytes<const AVX2: bool>(&self) -> Option<Bytes> {
        let runs = T::DTYPE == DType::U8
            && matches!(C, 1..=4)
            && self.interpolation == InterpolationType::Bilinear
            && self.out_w >= warp_bytes::BLOCK
            && self.in_w * self.in_h <= u32::MAX as usize;
        runs.then(|| Bytes::new::<AVX2>(self.inverse, [self.out_w, self.out_h]))?
    }

    /// One output row, holding the border value: its pixels inside the image a
    /// block at a time, with no bounds left to test, and those on the edge one
    /// by one. Returns what computing pixels again after `bytes` cost, less what
    /// it saved ([`REPEAT`]).
    ///
    /// # Safety
    /// With `AVX2`, the CPU must support AVX2.
    #[inline(always)]
    unsafe fn warp_row<const AVX2: bool>(
        &self,
        row: &mut [T],
        map: RowMap,
        ch: usize,
        bytes: Option<Bytes>,
    ) -> isize {
        let (reached, inside) = self.spans(map);
        for x in (reached.start..inside.start).chain(inside.end..reached.end) {
            let px = &mut row[x * ch..(x + 1) * ch];
            let (u, v) = map.at(x, 0);
            match self.interpolation {
                InterpolationType::Nearest => self.nearest(px, u, v),
                InterpolationType::Bilinear => self.bilinear(px, u, v),
            }
        }
        let mut x = inside.start;
        let mut repeats = 0;
        if let Some(sampler) = bytes {
            let within = self.within_margin(map);
            if within.len() >= warp_bytes::BLOCK {
                self.blocks(row, map, ch, x..within.start, inside.end);
                x = within.start;
                while x < within.end {
                    let first = x.min(within.end - warp_bytes::BLOCK);
                    // SAFETY: the pixels from `first` are `within_margin`, and
                    // the caller's CPU has the build's instructions.
                    let unsure = unsafe { self.bytes_block(sampler, row, map, first) };
                    repeats -= warp_bytes::BLOCK as isize;
                    for (i, _) in unsure.iter().flatten().enumerate().filter(|(_, u)| **u) {
                        let x = first + i;
                        let (u, v) = map.at(x, 0);
                        self.bilinear(&mut row[x * ch..(x + 1) * ch], u, v);
                        repeats += REPEAT;
                    }
                    x = first + warp_bytes::BLOCK;
                }
            }
        }
        self.blocks(row, map, ch, x..inside.end, inside.end);
        repeats
    }

    /// The pixels `xs` of a row, a [`BLOCK`] at a time. The last block is a
    /// whole one too: it reaches back from `end`, the end of the row's `inside`
    /// pixels, over some already written, with the values it writes again.
    #[inline(always)]
    fn blocks(&self, row: &mut [T], map: RowMap, ch: usize, xs: Range<usize>, end: usize) {
        let mut x = xs.start;
        while x < xs.end {
            let first = x.min(end - BLOCK);
            let block = &mut row[first * ch..(first + BLOCK) * ch];
            match self.interpolation {
                InterpolationType::Nearest => self.nearest_block(block, map, first, ch),
                InterpolationType::Bilinear => self.bilinear_block(block, map, first, ch),
            }
            x = first + BLOCK;
        }
    }

    /// The pixels of a row as far within the image as [`Bytes::block`] asks:
    /// some of its `inside` ones.
    #[inline(always)]
    fn within_margin(&self, map: RowMap) -> Range<usize> {
        let last = |n: usize, after: usize| n as f64 - (1 + after) as f64 - warp_bytes::MARGIN;
        map.within(
            warp_bytes::MARGIN,
            last(self.in_w, 0),
            last(self.in_h, warp_bytes::rows_after(C)),
        )
    }

    /// The [`warp_bytes::BLOCK`] pixels from `first`, by `sampler`: which of
    /// them may differ from [`Self::bilinear`]'s, if any.
    ///
    /// # Safety
    /// They are `within_margin`, and `sampler` is this warp's ([`Self::bytes`]),
    /// made in a build whose instructions the CPU has.
    #[inline(always)]
    unsafe fn bytes_block(
        &self,
        sampler: Bytes,
        row: &mut [T],
        map: RowMap,
        first: usize,
    ) -> Option<[bool; warp_bytes::BLOCK]> {
        let block = &mut row[first * C..(first + warp_bytes::BLOCK) * C];
        // SAFETY: `bytes` made the sampler because `T` is u8, whose slices these
        // are; `block` is that many pixels. The rest is the caller's contract.
        unsafe {
            let src = std::slice::from_raw_parts(self.src.as_ptr().cast(), self.src.len());
            let block = &mut *block.as_mut_ptr().cast();
            let step = (map.u.slope, map.v.slope);
            sampler.block::<C>(src, self.in_w, map.at(first, 0), step, block)
        }
    }

    /// The pixels of a row that sample the image (`reached`; any other keeps
    /// the border value) and, of those, the ones whose every sample lies
    /// inside it (`inside`: empty, or at least a [`BLOCK`]). An `inside`
    /// pixel's coordinates, rounded or floored, are column and row numbers of
    /// the image, and below 2^31.
    #[inline(always)]
    fn spans(&self, map: RowMap) -> (Range<usize>, Range<usize>) {
        let n = map.n;
        // A coordinate that is not finite orders with nothing: every pixel
        // takes the general path.
        if !map.is_finite() || self.in_w.max(self.in_h) > i32::MAX as usize {
            return (0..n, n..n);
        }
        let (w, h) = (self.in_w as f64, self.in_h as f64);
        let (reached, inside) = match self.interpolation {
            // `round(v)` (half away from zero) lands in `0..n` exactly when
            // `-0.5 < v < n - 0.5`.
            InterpolationType::Nearest => {
                let inside = map.within((-0.5f64).next_up(), w - 0.5, h - 0.5);
                (inside.clone(), inside)
            }
            // A neighbour lies inside when `-1 <= floor(v) < n`, both when
            // `0 <= floor(v)` and `floor(v) + 1 < n`.
            InterpolationType::Bilinear => {
                (map.within(-1.0, w, h), map.within(0.0, w - 1.0, h - 1.0))
            }
        };
        if inside.len() < BLOCK {
            (reached.clone(), reached.end..reached.end)
        } else {
            (reached, inside)
        }
    }

    /// The block of `inside` pixels from `first`: each copies the pixel its
    /// coordinates round to.
    #[inline(always)]
    fn nearest_block(&self, block: &mut [T], map: RowMap, first: usize, ch: usize) {
        // Rounding half away from zero, for a value above `-0.5`: add the
        // largest number below one half and truncate. In vector lanes at every
        // instruction set, which `round` is not.
        const HALF: f64 = 0.5f64.next_down();
        let (mut sx, mut sy) = ([0i32; BLOCK], [0i32; BLOCK]);
        for i in 0..BLOCK {
            let (u, v) = map.at(first, i);
            // SAFETY: an `inside` coordinate rounds to a column or row of the
            // image, below 2^31 (`spans`).
            unsafe {
                sx[i] = (u + HALF).to_int_unchecked();
                sy[i] = (v + HALF).to_int_unchecked();
            }
        }
        for (i, px) in block.chunks_exact_mut(ch).enumerate() {
            let at = (sy[i] as usize * self.in_w + sx[i] as usize) * ch;
            px.copy_from_slice(&self.src[at..at + ch]);
        }
    }

    /// The block of `inside` pixels from `first`: each blends two rows of two
    /// pixels.
    #[inline(always)]
    fn bilinear_block(&self, block: &mut [T], map: RowMap, first: usize, ch: usize) {
        let (mut x0, mut y0) = ([0i32; BLOCK], [0i32; BLOCK]);
        let (mut dx, mut dy) = ([0.0f64; BLOCK], [0.0f64; BLOCK]);
        for i in 0..BLOCK {
            let (u, v) = map.at(first, i);
            // SAFETY: an `inside` coordinate is at least 0 and below the
            // image's last column or row, itself below 2^31 (`spans`).
            unsafe {
                x0[i] = u.to_int_unchecked();
                y0[i] = v.to_int_unchecked();
            }
            dx[i] = u - f64::from(x0[i]);
            dy[i] = v - f64::from(y0[i]);
        }
        for (i, px) in block.chunks_exact_mut(ch).enumerate() {
            let at = (y0[i] as usize * self.in_w + x0[i] as usize) * ch;
            let below = at + self.in_w * ch;
            blend(
                px,
                &self.src[at..at + 2 * ch],
                &self.src[below..below + 2 * ch],
                dx[i],
                dy[i],
            );
        }
    }

    /// One pixel at any coordinates: off the image, it keeps its value.
    #[inline(always)]
    fn nearest(&self, px: &mut [T], u: f64, v: f64) {
        let (sx, sy) = (u.round() as i64, v.round() as i64);
        if sx >= 0 && sy >= 0 && (sx as usize) < self.in_w && (sy as usize) < self.in_h {
            let at = (sy as usize * self.in_w + sx as usize) * px.len();
            px.copy_from_slice(&self.src[at..at + px.len()]);
        }
    }

    /// One pixel at any coordinates: a neighbour off the image reads the
    /// border value, and a pixel with none on it keeps its value.
    #[inline(always)]
    fn bilinear(&self, px: &mut [T], u: f64, v: f64) {
        let (w, h, ch) = (self.in_w as i64, self.in_h as i64, px.len());
        let (x0, y0) = (u.floor() as i64, v.floor() as i64);
        // Saturating: a huge source coordinate saturates `as i64` to
        // `i64::MAX`, which is off the image either way.
        let (x1, y1) = (x0.saturating_add(1), y0.saturating_add(1));
        if x1 < 0 || y1 < 0 || x0 >= w || y0 >= h {
            return;
        }
        let (dx, dy) = (u - x0 as f64, v - y0 as f64);
        let sample = |x: i64, y: i64, k: usize| {
            if x >= 0 && y >= 0 && x < w && y < h {
                load(self.src[(y as usize * self.in_w + x as usize) * ch + k])
            } else {
                self.border_value
            }
        };
        for (k, out) in px.iter_mut().enumerate() {
            *out = store(lerp(
                dx,
                dy,
                sample(x0, y0, k),
                sample(x1, y0, k),
                sample(x0, y1, k),
                sample(x1, y1, k),
            ));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::dispatch::{has_intrinsics, KernelOutput};
    use crate::core::dtype::DType;

    /// The warp as it was before Phase 7, kept verbatim as the parity oracle.
    // Verbatim includes its `NumCast` conversions (clippy.toml).
    #[allow(clippy::disallowed_methods)]
    pub(super) fn reference_warp<T>(
        buf: ViewBuffer,
        params: &crate::ops::affine::AffineParams,
    ) -> ViewBuffer
    where
        T: crate::core::dtype::ViewType + Default + num_traits::NumCast + CastFrom<f64>,
    {
        use crate::ops::affine::InterpolationType;
        use num_traits::NumCast;

        let shape = buf.shape();
        let in_h = shape[0];
        let in_w = shape[1];
        let channels = shape.get(2).copied().unwrap_or(1);
        // Whether the input carried an explicit channel axis, as distinct from a
        // channel *count* of 1: `[H, W]` and `[H, W, 1]` have the same count but
        // different ranks, and the output must keep whichever the input had.
        let has_channel_axis = shape.len() >= 3;

        let out_h = params.output_height as usize;
        let out_w = params.output_width as usize;

        // The user-facing matrix follows OpenCV convention (forward mapping).
        // Invert the 2x3 matrix for inverse-mapping interpolation.
        let [a_fwd, b_fwd, tx_fwd, c_fwd, d_fwd, ty_fwd] = params.matrix;
        // A singular matrix is rejected where the user supplies it (the plugin's
        // `warp_affine` arm, via `AffineParams::is_invertible`), so it cannot reach
        // here. This used to substitute the identity instead, which handed back the
        // input and reported a transform that had not happened — a fallback that
        // hid the one case inverse mapping cannot express. `debug_assert` pins the
        // invariant at its consumer without a release-build branch; the arithmetic
        // below has no other way to fail.
        debug_assert!(
            params.is_invertible(),
            "affine warp reached the runner with a singular matrix (det = {}); \
             invertibility is enforced when the matrix is accepted",
            params.determinant()
        );
        let inv_det = 1.0 / params.determinant();
        let a = d_fwd * inv_det;
        let b = -b_fwd * inv_det;
        let c = -c_fwd * inv_det;
        let d = a_fwd * inv_det;
        let tx = -(a * tx_fwd + b * ty_fwd);
        let ty = -(c * tx_fwd + d * ty_fwd);

        let contig_buf = if buf.layout.is_contiguous() {
            buf
        } else {
            buf.to_contiguous()
        };
        let src_data: &[T] = contig_buf.as_slice::<T>();

        let output_size = out_h * out_w * channels;
        // The one deliberate change to this oracle (2026-09-28, the owner's
        // decision): the border fill is stored by the conversion rule, as
        // the new kernel's is. It was `NumCast::from(border).unwrap_or(0)`,
        // truncating 7.5 to 7 and storing 0 for an out-of-range border.
        let border_val: T = <T as CastFrom<f64>>::cast_from(params.border_value);
        let mut dst_data: Vec<T> = vec![border_val; output_size];

        let is_float = matches!(T::DTYPE, crate::DType::F32 | crate::DType::F64);

        for y_dst in 0..out_h {
            for x_dst in 0..out_w {
                let x_src = a * x_dst as f64 + b * y_dst as f64 + tx;
                let y_src = c * x_dst as f64 + d * y_dst as f64 + ty;

                match params.interpolation {
                    InterpolationType::Nearest => {
                        let sx = x_src.round() as i64;
                        let sy = y_src.round() as i64;
                        if sx >= 0 && sy >= 0 && (sx as usize) < in_w && (sy as usize) < in_h {
                            let src_idx = (sy as usize * in_w + sx as usize) * channels;
                            let dst_idx = (y_dst * out_w + x_dst) * channels;
                            dst_data[dst_idx..dst_idx + channels]
                                .copy_from_slice(&src_data[src_idx..src_idx + channels]);
                        }
                    }
                    InterpolationType::Bilinear => {
                        let x0 = x_src.floor() as i64;
                        let y0 = y_src.floor() as i64;
                        // Wrapping, as the release build this oracle stands
                        // for behaved; `+ 1` panicked in debug builds at a
                        // saturated coordinate.
                        let x1 = x0.wrapping_add(1);
                        let y1 = y0.wrapping_add(1);

                        // Fully out of bounds — dst already filled with border_val
                        if x1 < 0 || y1 < 0 || x0 >= in_w as i64 || y0 >= in_h as i64 {
                            continue;
                        }

                        let dx = x_src - x0 as f64;
                        let dy = y_src - y0 as f64;

                        let bv: f64 = params.border_value;

                        let in_bounds = |px: i64, py: i64| -> bool {
                            px >= 0 && py >= 0 && (px as usize) < in_w && (py as usize) < in_h
                        };

                        let dst_idx = (y_dst * out_w + x_dst) * channels;
                        for ch in 0..channels {
                            let sample = |px: i64, py: i64| -> f64 {
                                if in_bounds(px, py) {
                                    let idx = (py as usize * in_w + px as usize) * channels + ch;
                                    NumCast::from(src_data[idx]).unwrap_or(bv)
                                } else {
                                    bv
                                }
                            };

                            let v00 = sample(x0, y0);
                            let v10 = sample(x1, y0);
                            let v01 = sample(x0, y1);
                            let v11 = sample(x1, y1);

                            let v0 = v00 * (1.0 - dx) + v10 * dx;
                            let v1 = v01 * (1.0 - dx) + v11 * dx;
                            let v = v0 * (1.0 - dy) + v1 * dy;

                            let clamped = if is_float {
                                v
                            } else {
                                crate::kernels::clamp_for_dtype(v, T::DTYPE)
                            };
                            dst_data[dst_idx + ch] = NumCast::from(clamped).unwrap_or(T::default());
                        }
                    }
                }
            }
        }

        // Mirror `ComputeOp::Affine`'s `shape`, which replaces H and W and
        // leaves the rest of the input shape alone. Collapsing a `[H, W, 1]` input
        // to `[H, W]` here contradicted that contract, so a single-channel affine
        // planned rank 3 and produced rank 2.
        let output_shape = if has_channel_axis {
            vec![out_h, out_w, channels]
        } else {
            vec![out_h, out_w]
        };

        ViewBuffer::from_vec(dst_data).reshape(output_shape)
    }

    /// Every dtype, as a pattern with its extremes, and NaN and infinities
    /// for the floats, so saturation and non-finite arithmetic are compared too.
    /// The 64-bit integers stay below 2^63: at the top of their range the
    /// reference stored 0 (`sixty_four_bit_values_saturate_rather_than_become_zero`).
    fn image(dtype: DType, shape: &[usize]) -> ViewBuffer {
        let n: usize = shape.iter().product();
        let wave = |i: usize| ((i * 37 + 11) % 256) as f64;
        macro_rules! make {
            ($t:ty, $f:expr) => {
                ViewBuffer::from_vec_with_shape((0..n).map($f).collect::<Vec<$t>>(), shape.to_vec())
            };
        }
        match dtype {
            DType::U8 => make!(u8, |i| wave(i) as u8),
            DType::I8 => make!(i8, |i| (wave(i) - 128.0) as i8),
            DType::U16 => make!(u16, |i| (wave(i) * 257.0) as u16),
            DType::I16 => make!(i16, |i| ((wave(i) - 128.0) * 255.0) as i16),
            DType::U32 => make!(u32, |i| (wave(i) * 16_000_000.0) as u32),
            DType::I32 => make!(i32, |i| ((wave(i) - 128.0) * 16_000_000.0) as i32),
            DType::U64 => make!(u64, |i| if i % 5 == 0 { 1 << 62 } else { wave(i) as u64 }),
            DType::I64 => make!(i64, |i| match i % 5 {
                0 => i64::MIN,
                3 => 1 << 62,
                _ => wave(i) as i64,
            }),
            DType::F32 => make!(f32, |i| match i % 23 {
                7 => f32::NAN,
                13 => f32::INFINITY,
                17 => f32::NEG_INFINITY,
                _ => (wave(i) * 1.37 - 40.0) as f32,
            }),
            DType::F64 => make!(f64, |i| match i % 19 {
                5 => f64::NAN,
                11 => f64::INFINITY,
                _ => wave(i) * 0.731 - 20.0,
            }),
        }
    }

    fn reference(buf: ViewBuffer, params: &AffineParams) -> ViewBuffer {
        match buf.dtype() {
            DType::U8 => reference_warp::<u8>(buf, params),
            DType::I8 => reference_warp::<i8>(buf, params),
            DType::U16 => reference_warp::<u16>(buf, params),
            DType::I16 => reference_warp::<i16>(buf, params),
            DType::U32 => reference_warp::<u32>(buf, params),
            DType::I32 => reference_warp::<i32>(buf, params),
            DType::F32 => reference_warp::<f32>(buf, params),
            DType::F64 => reference_warp::<f64>(buf, params),
            DType::U64 => reference_warp::<u64>(buf, params),
            DType::I64 => reference_warp::<i64>(buf, params),
        }
    }

    const DTYPES: [DType; 10] = [
        DType::U8,
        DType::I8,
        DType::U16,
        DType::I16,
        DType::U32,
        DType::I32,
        DType::U64,
        DType::I64,
        DType::F32,
        DType::F64,
    ];

    /// Input shapes: rank 2 and 3, 1–5 channels, square and not, down to 1x1.
    const SHAPES: [&[usize]; 8] = [
        &[1, 1, 3],
        &[2, 3],
        &[7, 5, 1],
        &[9, 16, 2],
        &[16, 9, 3],
        &[13, 21, 4],
        &[6, 8, 5],
        &[20, 20],
    ];

    fn assert_same(got: &ViewBuffer, want: &ViewBuffer, what: &str) {
        assert_eq!(got.shape(), want.shape(), "{what}");
        assert_eq!(got.dtype(), want.dtype(), "{what}");
        assert!(
            got.output_bytes() == want.output_bytes(),
            "{what}: the warp differs from the reference kernel"
        );
    }

    #[test]
    fn rotations_match_the_reference_kernel_bit_for_bit() {
        for dtype in DTYPES {
            for shape in SHAPES {
                let buf = image(dtype, shape);
                for angle in [1.0f32, 30.0, 45.0, 137.0, 200.5, -17.0] {
                    for expand in [false, true] {
                        for interpolation in
                            [InterpolationType::Bilinear, InterpolationType::Nearest]
                        {
                            for border in [0.0, 7.5, -3.0] {
                                let params = AffineParams::from_rotation(
                                    angle,
                                    shape[0] as u32,
                                    shape[1] as u32,
                                    expand,
                                    interpolation,
                                    border,
                                );
                                let what = format!(
                                    "{dtype:?} {shape:?} {angle}° expand={expand} \
                                     {interpolation:?} border={border}"
                                );
                                let got = rotate(buf.clone(), angle, expand, interpolation, border);
                                assert_same(&got, &reference(buf.clone(), &params), &what);
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn affine_warps_match_the_reference_kernel_bit_for_bit() {
        // Scale, shear, a translation off the image, a mirror, a huge scale
        // whose source coordinates saturate the i64 conversions, and NaN ones.
        let matrices = [
            [0.5, 0.0, 1.25, 0.0, 0.5, -0.75],
            [1.0, 0.3, 0.0, -0.2, 1.0, 2.0],
            [1.0, 0.0, 400.0, 0.0, 1.0, -400.0],
            [-1.0, 0.0, 8.0, 0.0, 1.0, 0.0],
            [1e-7, 0.0, 5e20, 0.0, 1e-7, -5e20],
            // Inverse translation `inf - inf`: every source coordinate is NaN.
            [1e-7, 1e-7, 1e305, 0.0, 1e-7, 1e305],
        ];
        for dtype in DTYPES {
            for shape in SHAPES {
                let buf = image(dtype, shape);
                for matrix in matrices {
                    for (out_h, out_w) in [(5, 7), (shape[0] as u32, shape[1] as u32)] {
                        for interpolation in
                            [InterpolationType::Bilinear, InterpolationType::Nearest]
                        {
                            let params = AffineParams {
                                matrix,
                                output_height: out_h,
                                output_width: out_w,
                                interpolation,
                                border_value: 2.5,
                            };
                            let what = format!("{dtype:?} {shape:?} {matrix:?} {interpolation:?}");
                            let got = apply_affine_warp(buf.clone(), params.clone());
                            assert_same(&got, &reference(buf.clone(), &params), &what);
                        }
                    }
                }
            }
        }
    }

    /// Every size up to past four blocks, so that the pixels inside the image
    /// are none, fewer than a block, whole blocks and every remainder; a real
    /// size; and views. The angles put the edges at every slant: close to the
    /// axes, where a coordinate barely moves along a row, and on them.
    #[test]
    fn every_size_matches_the_reference_kernel_bit_for_bit() {
        let check = |buf: ViewBuffer, angle: f32, what: &str| {
            let (h, w) = (buf.shape()[0] as u32, buf.shape()[1] as u32);
            for interpolation in [InterpolationType::Bilinear, InterpolationType::Nearest] {
                let params = AffineParams::from_rotation(angle, h, w, false, interpolation, 9.0);
                let got = apply_affine_warp(buf.clone(), params.clone());
                let what = format!("{what} {:?} {angle}° {interpolation:?}", buf.shape());
                assert_same(&got, &reference(buf.clone(), &params), &what);
            }
        };
        let angles = [17.0f32, -3.0, 0.01, 90.0, 89.99, 180.0, 179.9, 271.0];
        for n in 1..=70 {
            let buf = image(DType::U8, &[n, 71 - n, 3]);
            for angle in angles {
                check(buf.clone(), angle, "u8");
            }
            for (dtype, ch) in [(DType::U8, 1), (DType::F32, 3), (DType::U16, 4)] {
                check(image(dtype, &[n, n, ch]), angles[n % 8], "square");
            }
        }
        for dtype in [DType::U8, DType::U16, DType::F32] {
            let buf = image(dtype, &[240, 319, 3]);
            check(buf.clone(), 17.0, "real size");
            check(buf.flip(&[1]), 17.0, "flipped");
            check(buf.slice(&[3, 5, 0], &[200, 211, 2]), -40.0, "cropped");
        }
    }

    /// The whole-number blend of a u8 image, on images wide enough for it:
    /// noise, and only 0 and 255, where a weight's error shows the most. Under
    /// turns, scales and shears; under maps whose blends often land on a half,
    /// exactly (halves, quarters) or but for rounding (tenths, sixths); and
    /// under ones that run along the image's edges and pixel centres, on them
    /// or off by less than the fixed-point coordinates resolve.
    #[test]
    fn bytes_match_the_reference_kernel_bit_for_bit() {
        let noise = |i: usize| ((i as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 56) as u8;
        // The maps from output to input, which the warp inverts to get back.
        let mut maps = vec![
            [0.5, 0.0, 0.25, 0.0, 0.5, 0.75],
            [1.0, 0.0, 0.5, 0.0, 1.0, 0.5],
            [0.9, 0.0, 0.3, 0.0, 0.9, 0.7],
            [1.0 / 6.0, 0.0, 0.5, 0.0, 1.0 / 6.0, 0.5],
            [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            [1.0, 0.0, 1.0, 0.0, 1.0, 2.0],
            [2.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            [-1.0, 0.0, 96.0, 0.0, 1.0, 0.0],
            [1.0, 0.0, -1e-12, 0.0, 1.0, -1e-12],
            [1.0, 0.0, 1e-12, 0.0, 1.0, 1e-12],
            [1.0 + 1e-10, 1e-10, 0.0, -1e-10, 1.0 - 1e-10, 0.0],
            [1.0, 1e-3, 0.0, 1e-3, 1.0, 0.0],
            [1.0, 0.0, 0.0, 0.02, 1.0, -1.0],
            [0.01, 0.0, 40.0, 0.0, 0.01, 20.0],
            // Exact slopes and shifts that are not: tenths, a shift of 16
            // fractional bits, and the one found furthest from exact, which a
            // chequerboard shows.
            [1.0, 0.0, 0.1, 0.0, 1.0, 0.1],
            [1.0, 0.0, 1.0001068115234375, 0.0, 1.0, 1.566680908203125],
            [1.0, 0.0, 1.9999700742959976, 0.0, 1.0, 1.9980690437555313],
        ];
        for turn in [0.3f64, 17.0, 45.0, 90.0, 133.0, 180.0, 269.9] {
            for scale in [0.37, 1.0, 1.9] {
                let (sin, cos) = turn.to_radians().sin_cos();
                let (sin, cos) = (sin * scale, cos * scale);
                let (x, y) = (
                    48.0 - cos * 48.0 + sin * 20.0,
                    20.0 - sin * 48.0 - cos * 20.0,
                );
                maps.push([cos, -sin, x, sin, cos, y]);
            }
        }
        for ch in 1..=5 {
            for (h, w) in [(41, 97), (3, 160), (120, 34)] {
                let values = (0..h * w * ch).map(noise);
                let noisy = ViewBuffer::from_vec_with_shape(values.collect(), vec![h, w, ch]);
                let values = (0..h * w * ch).map(|i| if noise(i) < 128 { 0u8 } else { 255 });
                let harsh = ViewBuffer::from_vec_with_shape(values.collect(), vec![h, w, ch]);
                let values = (0..h * w * ch).map(|i| match (i / ch / w + i / ch % w) % 2 {
                    0 => 0u8,
                    _ => 255,
                });
                let chequered = ViewBuffer::from_vec_with_shape(values.collect(), vec![h, w, ch]);
                for [a, b, x, c, d, y] in maps.clone() {
                    let det = a * d - b * c;
                    let (a, b, c, d) = (d / det, -b / det, -c / det, a / det);
                    let params = AffineParams {
                        matrix: [a, b, -(a * x + b * y), c, d, -(c * x + d * y)],
                        output_height: h as u32,
                        output_width: w as u32 + 5,
                        interpolation: InterpolationType::Bilinear,
                        border_value: 9.0,
                    };
                    for buf in [&noisy, &harsh, &chequered] {
                        let got = apply_affine_warp(buf.clone(), params.clone());
                        let want = reference(buf.clone(), &params);
                        let what = format!("{h}x{w}x{ch} {:?}", params.matrix);
                        assert_same(&got, &want, &what);
                    }
                }
            }
        }
    }

    /// A warp by its inverse map, of a noisy image: the usual kernel, and the
    /// one for any channel count, which blends in `f64` throughout.
    fn both_ways<const C: usize>(inverse: [f64; 6], [h, w]: [usize; 2]) -> [Vec<u8>; 2] {
        let noise = |i: usize| ((i as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 56) as u8;
        let src: Vec<u8> = (0..h * w * C).map(noise).collect();
        let warp = Warp::<u8, 0> {
            src: &src,
            in_h: h,
            in_w: w,
            ch: C,
            out_h: 6,
            out_w: 70,
            inverse,
            interpolation: InterpolationType::Bilinear,
            border_value: 9.0,
        };
        // The build that has a sampler for it, where there is one.
        const AVX2: bool = cfg!(target_arch = "x86_64");
        let bytes = warp.clone().channels::<C>().bytes::<AVX2>();
        assert_eq!(bytes.is_some(), has_intrinsics(AVX2), "{C} channels");
        [dispatch(warp.clone().channels::<C>()), dispatch(warp)]
    }

    /// Rows that end on the image's first column, or its first row, where only
    /// rounding puts the last pixel inside: in `f64`, but not always in the
    /// fixed point stepped there from the block's start. In the first row a
    /// column of -1 is off the image altogether, as a row of -1 is anywhere.
    #[test]
    fn a_coordinate_on_the_edge_stays_inside() {
        for i in 0..600 {
            // Every bit of a fraction, for its sums to round.
            let bits = (i as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 11;
            let slope = bits as f64 / (1u64 << 53) as f64;
            let (x, y) = (40 + i % 7, i % 5);
            let [x, y] = [x, y].map(f64::from);
            let to_edge = x - slope * y;
            for inverse in [
                [-1.0, slope, to_edge, 0.0, 1.0, 0.25 - y],
                [0.0, 1.0, 0.25, -1.0, slope, to_edge],
            ] {
                let [got, want] = both_ways::<1>(inverse, [70, 64]);
                assert!(got == want, "{inverse:?}");
                let [got, want] = both_ways::<3>(inverse, [70, 64]);
                assert!(got == want, "{inverse:?}, RGB");
            }
        }
    }

    /// The coordinates whose block arithmetic differs from the general path's
    /// by one rounding: `-0.0`, whose fraction is `-0.0`, the largest number below one half, which rounds down, and NaN
    /// on a row the image covers, which samples its first column.
    #[test]
    fn coordinates_on_a_rounding_edge_match_the_reference_kernel() {
        let below_half = 0.5f64.next_down();
        // Negative zeros over positive values: the blend is `-0.0` or `0.0` as
        // the fraction is.
        let zeros = |i: usize| if i < 60 { -0.0f32 } else { i as f32 };
        let image = ViewBuffer::from_vec_with_shape((0..240).map(zeros).collect(), vec![4, 20, 3]);
        for (what, matrix) in [
            ("v = -0.0", [1.0, 0.0, 0.0, -0.0, -1.0, -0.0]),
            (
                "u = 0.5 - ulp",
                [1.0, 0.0, -below_half, 0.0, 1.0, -below_half],
            ),
            ("u = NaN", [1e-7, 1e302, 0.0, 0.0, 1.0, 0.0]),
        ] {
            for interpolation in [InterpolationType::Bilinear, InterpolationType::Nearest] {
                let params = AffineParams {
                    matrix,
                    output_height: 4,
                    output_width: 20,
                    interpolation,
                    border_value: 2.5,
                };
                let got = apply_affine_warp(image.clone(), params.clone());
                let want = reference(image.clone(), &params);
                assert_same(&got, &want, &format!("{what} {interpolation:?}"));
            }
        }
    }

    /// A row's span is the pixels a test of each one's coordinate keeps, for
    /// lines that rise, fall, stand still and cancel to rounding noise.
    #[test]
    fn a_span_is_the_pixels_whose_coordinate_is_within_bounds() {
        let mut seed = 7u64;
        let mut random = || {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            (seed >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
        };
        let slopes = [
            0.0, -0.0, 1.0, -1.0, 0.3, -0.956, 1e-3, -1e-17, 1e-300, 40.0,
        ];
        for round in 0..2000 {
            let slope = slopes[round % 10] * if round % 3 == 0 { 1.0 } else { random() };
            let row = random() * [1.0, 100.0, 1e17][round % 7 % 3];
            let line = Line {
                slope,
                row,
                shift: random() * 60.0 - if round % 2 == 0 { row } else { 0.0 },
            };
            for n in [1, 2, 15, 64] {
                for (lo, hi) in [(-1.0, 40.0), (0.0, 39.0), ((-0.5f64).next_up(), 39.5)] {
                    let kept: Vec<usize> = (0..n)
                        .filter(|&x| (lo..hi).contains(&line.at(x as f64)))
                        .collect();
                    let span = line.span(n, lo, hi);
                    let what = format!("{line:?} over {n} in {lo}..{hi}");
                    assert_eq!(span.collect::<Vec<_>>(), kept, "{what}");
                }
            }
        }
    }

    /// A 64-bit value at the top of its range is stored saturated, as every
    /// float→integer conversion in the crate is (M5). The warp's own store
    /// clamped to `u64::MAX as f64` (2^64, one past the range), which the
    /// conversion after it refused, and stored 0 instead.
    #[test]
    fn sixty_four_bit_values_saturate_rather_than_become_zero() {
        // A mirror: every source coordinate is an exact pixel centre.
        let params = AffineParams {
            matrix: [-1.0, 0.0, 3.0, 0.0, 1.0, 0.0],
            output_height: 4,
            output_width: 4,
            interpolation: InterpolationType::Bilinear,
            border_value: 0.0,
        };
        let u = ViewBuffer::from_vec_with_shape(vec![u64::MAX; 16], vec![4, 4]);
        let got = apply_affine_warp(u, params.clone());
        assert_eq!(got.as_slice::<u64>(), &[u64::MAX; 16]);
        let i = ViewBuffer::from_vec_with_shape(vec![i64::MAX; 16], vec![4, 4]);
        let got = apply_affine_warp(i, params);
        assert_eq!(got.as_slice::<i64>(), &[i64::MAX; 16]);
    }

    /// Pixels off the image are the border value stored by the conversion
    /// rule, as every blended pixel is: rounded and saturated for an integer
    /// dtype. It used a truncating `NumCast`, so a u8 border of 7.5 filled 7
    /// while pixels at the edge blended toward 7.5, and an out-of-range
    /// border (300 for u8) filled 0.
    #[test]
    fn the_border_fill_is_stored_by_the_conversion_rule() {
        // A translation far off the image: every output pixel is border.
        let params = |border_value| AffineParams {
            matrix: [1.0, 0.0, 400.0, 0.0, 1.0, 400.0],
            output_height: 3,
            output_width: 2,
            interpolation: InterpolationType::Bilinear,
            border_value,
        };
        let warp_u8 = |border| {
            let buf = ViewBuffer::from_vec_with_shape(vec![1u8; 4], vec![2, 2]);
            apply_affine_warp(buf, params(border))
                .as_slice::<u8>()
                .to_vec()
        };
        assert_eq!(warp_u8(7.5), [8; 6], "7.5 rounds half away from zero");
        assert_eq!(warp_u8(7.4), [7; 6]);
        assert_eq!(warp_u8(300.0), [255; 6], "saturates, not 0");
        assert_eq!(warp_u8(-1.0), [0; 6]);
        let buf = ViewBuffer::from_vec_with_shape(vec![1i8; 4], vec![2, 2]);
        let got = apply_affine_warp(buf, params(-200.0));
        assert_eq!(got.as_slice::<i8>(), [i8::MIN; 6]);
        let buf = ViewBuffer::from_vec_with_shape(vec![1u16; 4], vec![2, 2]);
        let got = apply_affine_warp(buf, params(70_000.0));
        assert_eq!(got.as_slice::<u16>(), [u16::MAX; 6]);
        let buf = ViewBuffer::from_vec_with_shape(vec![1.0f32; 4], vec![2, 2]);
        let got = apply_affine_warp(buf, params(7.5));
        assert_eq!(got.as_slice::<f32>(), [7.5; 6]);
    }

    /// A 0° rotation is its input: the data is shared, not warped.
    #[test]
    fn a_zero_degree_rotation_shares_its_input() {
        let buf = image(DType::U8, &[16, 9, 3]);
        let before = buf.as_slice::<u8>().as_ptr();
        let got = rotate(buf.clone(), 0.0, false, InterpolationType::Bilinear, 0.0);
        assert_eq!(got.as_slice::<u8>().as_ptr(), before);
        assert_eq!(got.shape(), buf.shape());
    }

    /// Through the engine, as the plugin runs it: `rotate(0)` and a near-0
    /// angle lower to the identity, which keeps a NaN where it was. The warp
    /// it replaced turned its left and upper neighbours into NaN too.
    #[test]
    fn a_zero_degree_rotation_leaves_every_value_where_it_was() {
        use crate::ops::compute::ComputeOp;
        use crate::{ViewDto, ViewExpr};
        let mut values: Vec<f32> = (0..20).map(|v| v as f32).collect();
        values[12] = f32::NAN;
        let buf = ViewBuffer::from_vec_with_shape(values.clone(), vec![4, 5]);
        for angle in [0.0f32, 360.0, 0.0004] {
            let op = ViewDto::Compute(ComputeOp::Rotate {
                angle,
                expand: false,
                interpolation: InterpolationType::Bilinear,
                border_value: 0.0,
            });
            let got = ViewExpr::new_source(buf.clone())
                .apply_op(op)
                .plan()
                .execute();
            let got = got.to_contiguous();
            assert_eq!(
                got.as_slice::<f32>()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                values.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "{angle}°"
            );
        }
    }
}
