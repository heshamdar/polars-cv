//! Two-tap bilinear resampling of u8 images, in fixed point.
//!
//! fast_image_resize's convolution handles a kernel in chunks of 8 and 4
//! taps; a 2-tap one falls through to its remainder branch, which copies
//! the taps' pixels into a scratch array for every output pixel of every
//! row. That made a 640x480 RGB -> 224x224 resize 13x slower than OpenCV's
//! `INTER_LINEAR`. Here each output row is two passes of two taps, kept as
//! integers and rounded once: when the image shrinks vertically, the two
//! source rows are blended first (a contiguous loop the compiler
//! vectorises) and the blend is sampled across; otherwise each source row
//! is sampled across once and two such rows are blended, so a row read by
//! several output rows is resampled once.
//!
//! It serves the resizes whose kernel has two taps on both axes:
//! `filter="linear"` at any scale, and `"bilinear"` when neither axis
//! shrinks (the triangle kernel then keeps its 1-pixel radius; this rounds
//! up to 1 level differently from fir there). Output
//! pixel `j` samples `(j + 1/2) * in / out - 1/2`, clamped to the image,
//! from the two pixels around it. Weights are Q11 (sum 2048) on each axis
//! and the result is rounded once, so it is within 1 of the exact value.
//! Only 1- and 3-channel images: fir premultiplies alpha for 2 and 4.

use crate::core::buffer::ViewBuffer;
use crate::core::dtype::DType;
use crate::ops::FilterType;

/// Fractional bits of each axis's weights.
const BITS: u32 = 11;
const ONE: i32 = 1 << BITS;

/// One output position's two source positions (element offsets along the
/// axis, in units of the axis's element step) and their Q11 weights.
#[derive(Clone, Copy)]
struct Tap {
    i0: usize,
    i1: usize,
    w0: i32,
    w1: i32,
}

fn taps(in_size: usize, out_size: usize) -> Vec<Tap> {
    let scale = in_size as f64 / out_size as f64;
    let last = in_size - 1;
    (0..out_size)
        .map(|j| {
            let x = (j as f64 + 0.5) * scale - 0.5;
            if x <= 0.0 {
                Tap {
                    i0: 0,
                    i1: 0,
                    w0: ONE,
                    w1: 0,
                }
            } else if x >= last as f64 {
                Tap {
                    i0: last,
                    i1: last,
                    w0: ONE,
                    w1: 0,
                }
            } else {
                let i = x.floor() as usize;
                let w1 = ((x - i as f64) * f64::from(ONE)).round() as i32;
                Tap {
                    i0: i,
                    i1: i + 1,
                    w0: ONE - w1,
                    w1,
                }
            }
        })
        .collect()
}

/// Whether [`resize`] computes this resize of `buf`: u8 with 1 or 3
/// channels, and a kernel of two taps on both axes.
pub(crate) fn serves(buf: &ViewBuffer, width: u32, height: u32, filter: FilterType) -> bool {
    let shape = buf.shape();
    let channels = shape.get(2).copied().unwrap_or(1);
    let two_taps = match filter {
        FilterType::Linear => true,
        FilterType::Triangle => width as usize >= shape[1] && height as usize >= shape[0],
        _ => false,
    };
    buf.dtype() == DType::U8 && matches!(channels, 1 | 3) && two_taps
}

/// Resize `buf` (u8, `[H, W]` or `[H, W, C]` with C 1 or 3) to `width` x
/// `height` with two-tap bilinear interpolation (module docs).
pub(crate) fn resize(buf: &ViewBuffer, width: usize, height: usize) -> ViewBuffer {
    let shape = buf.shape();
    let (h, w) = (shape[0], shape[1]);
    let c = shape.get(2).copied().unwrap_or(1);
    let mut out_shape = shape.to_vec();
    out_shape[0] = height;
    out_shape[1] = width;
    if width == 0 || height == 0 || h == 0 || w == 0 {
        return ViewBuffer::from_vec_with_shape(vec![0u8; width * height * c], out_shape);
    }
    let packed;
    let src = if buf.layout_facts().is_dense_rows() {
        buf
    } else {
        packed = buf.to_contiguous();
        &packed
    };
    let rows = src
        .dense_rows::<u8>()
        .expect("a contiguous buffer has packed rows");
    let out = match (c, height < h) {
        (1, false) => across_first::<1>(&rows, w, h, width, height),
        (3, false) => across_first::<3>(&rows, w, h, width, height),
        (1, true) => down_first::<1>(&rows, w, h, width, height),
        (3, true) => down_first::<3>(&rows, w, h, width, height),
        _ => unreachable!("`serves` admits 1 or 3 channels, not {c}"),
    };
    ViewBuffer::from_vec_with_shape(out, out_shape)
}

/// Horizontal taps as element offsets into a row of `C`-channel pixels.
fn pixel_taps<const C: usize>(w: usize, tw: usize) -> Vec<Tap> {
    taps(w, tw)
        .into_iter()
        .map(|t| Tap {
            i0: t.i0 * C,
            i1: t.i1 * C,
            ..t
        })
        .collect()
}

/// Rounding constant and shift of the two Q11 passes.
const ROUND: i32 = 1 << (2 * BITS - 1);

/// Each output row: blend its two source rows, then sample the blend across.
fn down_first<const C: usize>(rows: &[&[u8]], w: usize, h: usize, tw: usize, th: usize) -> Vec<u8> {
    let xs = pixel_taps::<C>(w, tw);
    let n = tw * C;
    let mut out = vec![0u8; th * n];
    let mut blend = vec![0i32; w * C];
    for (y, dst) in taps(h, th).iter().zip(out.chunks_exact_mut(n)) {
        let (r0, r1) = (rows[y.i0], rows[y.i1]);
        for ((b, &p0), &p1) in blend.iter_mut().zip(r0).zip(r1) {
            *b = y.w0 * i32::from(p0) + y.w1 * i32::from(p1);
        }
        for (t, d) in xs.iter().zip(dst.as_chunks_mut::<C>().0) {
            for (ch, d) in d.iter_mut().enumerate() {
                // SAFETY: `t.i0, t.i1 <= (w - 1) * C` (`taps` clamps to the
                // last pixel), so `t.i? + ch < w * C == blend.len()`.
                let (a, b) = unsafe {
                    (
                        *blend.get_unchecked(t.i0 + ch),
                        *blend.get_unchecked(t.i1 + ch),
                    )
                };
                *d = ((t.w0 * a + t.w1 * b + ROUND) >> (2 * BITS)) as u8;
            }
        }
    }
    out
}

/// Each source row an output row reads: sample it across once; then blend
/// two such rows per output row.
fn across_first<const C: usize>(
    rows: &[&[u8]],
    w: usize,
    h: usize,
    tw: usize,
    th: usize,
) -> Vec<u8> {
    let xs = pixel_taps::<C>(w, tw);
    let ys = taps(h, th);
    let n = tw * C;
    let mut out = vec![0u8; th * n];
    // The last two horizontally resampled source rows, by source row index.
    let mut slots: [(usize, Vec<i32>); 2] = [(usize::MAX, vec![0; n]), (usize::MAX, vec![0; n])];
    for (y, dst) in ys.iter().zip(out.chunks_exact_mut(n)) {
        let a = fetch::<C>(&mut slots, y.i0, y.i1, rows, &xs);
        if y.w1 == 0 {
            for (d, &v) in dst.iter_mut().zip(&slots[a].1) {
                *d = ((v + (1 << (BITS - 1))) >> BITS) as u8;
            }
            continue;
        }
        let b = fetch::<C>(&mut slots, y.i1, y.i0, rows, &xs);
        let (r0, r1) = (&slots[a].1, &slots[b].1);
        for ((d, &v0), &v1) in dst.iter_mut().zip(r0).zip(r1) {
            *d = ((y.w0 * v0 + y.w1 * v1 + ROUND) >> (2 * BITS)) as u8;
        }
    }
    out
}

/// The slot holding source row `row` resampled horizontally, computing it
/// into the slot that does not hold `keep` when neither has it.
fn fetch<const C: usize>(
    slots: &mut [(usize, Vec<i32>); 2],
    row: usize,
    keep: usize,
    rows: &[&[u8]],
    xs: &[Tap],
) -> usize {
    if let Some(i) = slots.iter().position(|s| s.0 == row) {
        return i;
    }
    let i = usize::from(slots[0].0 == keep);
    horizontal::<C>(rows[row], xs, &mut slots[i].1);
    slots[i].0 = row;
    i
}

#[inline]
fn horizontal<const C: usize>(row: &[u8], xs: &[Tap], out: &mut [i32]) {
    assert!(xs.iter().all(|t| t.i0.max(t.i1) + C <= row.len()));
    for (t, o) in xs.iter().zip(out.as_chunks_mut::<C>().0) {
        for (ch, o) in o.iter_mut().enumerate() {
            // SAFETY: every tap's pixel lies in `row` (asserted above).
            let (p0, p1) =
                unsafe { (*row.get_unchecked(t.i0 + ch), *row.get_unchecked(t.i1 + ch)) };
            *o = t.w0 * i32::from(p0) + t.w1 * i32::from(p1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The exact value of two-tap bilinear at every output element.
    fn exact(src: &[u8], (h, w, c): (usize, usize, usize), th: usize, tw: usize) -> Vec<f64> {
        let at = |n: usize, m: usize, j: usize| -> (usize, usize, f64) {
            let x = ((j as f64 + 0.5) * n as f64 / m as f64 - 0.5).clamp(0.0, (n - 1) as f64);
            let i = x.floor() as usize;
            (i, (i + 1).min(n - 1), x - i as f64)
        };
        let mut out = Vec::with_capacity(th * tw * c);
        for y in 0..th {
            let (y0, y1, fy) = at(h, th, y);
            for x in 0..tw {
                let (x0, x1, fx) = at(w, tw, x);
                for ch in 0..c {
                    let p = |yy: usize, xx: usize| f64::from(src[(yy * w + xx) * c + ch]);
                    let top = p(y0, x0) * (1.0 - fx) + p(y0, x1) * fx;
                    let bottom = p(y1, x0) * (1.0 - fx) + p(y1, x1) * fx;
                    out.push(top * (1.0 - fy) + bottom * fy);
                }
            }
        }
        out
    }

    /// Within 1 of the exact value, shrinking, enlarging and mixed, on noise
    /// (the worst case for rounding), through a crop's strided rows too.
    #[test]
    fn within_one_of_the_exact_value() {
        let sizes = [(1, 1), (2, 3), (7, 5), (37, 53), (64, 48)];
        for c in [1, 3] {
            for (h, w) in sizes {
                let src: Vec<u8> = (0..h * w * c)
                    .map(|i| ((i * 151 + 7) % 256) as u8)
                    .collect();
                let shape = if c == 1 { vec![h, w] } else { vec![h, w, c] };
                let buf = ViewBuffer::from_vec_with_shape(src.clone(), shape);
                for (th, tw) in [(1, 1), (3, 2), (5, 13), (17, 9), (40, 70), (129, 61)] {
                    let got = resize(&buf, tw, th);
                    let want = exact(&src, (h, w, c), th, tw);
                    for (i, (&g, &e)) in got.as_slice::<u8>().iter().zip(&want).enumerate() {
                        assert!(
                            (f64::from(g) - e).abs() <= 1.0,
                            "{h}x{w}x{c} -> {th}x{tw} at {i}: {g} vs {e}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn a_strided_view_reads_where_it_lies() {
        let src: Vec<u8> = (0..20 * 30 * 3).map(|i| (i % 251) as u8).collect();
        let full = ViewBuffer::from_vec_with_shape(src, vec![20, 30, 3]);
        let crop = full.slice(&[3, 4, 0], &[15, 22, 3]);
        let packed = crop.to_contiguous();
        assert_eq!(
            resize(&crop, 9, 7).as_slice::<u8>(),
            resize(&packed, 9, 7).as_slice::<u8>()
        );
    }
}
