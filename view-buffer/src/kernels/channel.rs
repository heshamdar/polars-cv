//! Channel data movement: reorder and merge, in the buffer's own dtype.
//!
//! Both take pixels apart into one plane per channel, a block at a time, and
//! put them together from other planes. Each half is an interleaved load or
//! store of a constant width, which LLVM vectorises; picking each value of a
//! pixel by an index known only at run time it does not.

use std::collections::TryReserveError;
use std::mem::MaybeUninit;

use crate::core::buffer::ViewBuffer;
use crate::core::dispatch::{dispatch, SimdKernel};
use crate::core::dtype::{with_dtype, ViewType};
use crate::core::map::{map_pixels, PixelMap};

/// Pixels taken apart at a time: a few vectors of each channel, in L1.
const BLOCK: usize = 64;

/// One channel of a block.
type Plane<T> = [T; BLOCK];

/// Write channel `c` of each of the block's `C`-element pixels to
/// `planes[c]`.
#[inline(always)]
fn split<T: Copy, const C: usize>(pixels: &[[T; C]; BLOCK], planes: &mut [Plane<T>]) {
    let planes: &mut [Plane<T>; C] = planes.try_into().expect("a plane per channel");
    for i in 0..BLOCK {
        for c in 0..C {
            planes[c][i] = pixels[i][c];
        }
    }
}

/// Write the block's pixels, channel `c` from `planes[c]`.
#[inline(always)]
fn join<T: Copy, const C: usize>(
    planes: [&Plane<T>; C],
    pixels: &mut [[MaybeUninit<T>; C]; BLOCK],
) {
    for i in 0..BLOCK {
        for c in 0..C {
            pixels[i][c].write(planes[c][i]);
        }
    }
}

/// Output channel `c` is input channel `.0[c]`.
struct Reorder<const C: usize>([usize; C]);

// SAFETY: every pixel of `dst` is written, in a block by `join` or one by one
// after the last.
unsafe impl<T: ViewType, const C: usize> PixelMap<T, T, C, C> for Reorder<C> {
    #[inline(always)]
    fn map_into(&self, src: &[[T; C]], dst: &mut [MaybeUninit<T>]) {
        let (blocks, rest) = src.as_chunks::<BLOCK>();
        let (dst_blocks, dst_rest) = dst.as_chunks_mut::<C>().0.as_chunks_mut::<BLOCK>();
        for (pixels, out) in blocks.iter().zip(dst_blocks) {
            let mut planes = [[pixels[0][0]; BLOCK]; C];
            split(pixels, &mut planes);
            join(self.0.map(|c| &planes[c]), out);
        }
        for (pixel, out) in rest.iter().zip(dst_rest) {
            for (out, &c) in out.iter_mut().zip(&self.0) {
                out.write(pixel[c]);
            }
        }
    }
}

/// Reorder the channels of an `[H, W, C]` buffer: output channel `i` is
/// input channel `order[i]`. Pure data movement, in the input's own dtype —
/// the one channel reorder (`channel_swap`, and the colour conversions'
/// RGB <-> BGR). An image of up to four channels is read where it lies,
/// whatever the view.
pub fn apply_channel_swap(buf: &ViewBuffer, order: &[usize]) -> ViewBuffer {
    let shape = buf.shape();
    assert!(shape.len() == 3, "ChannelSwap requires 3D [H, W, C] input");
    let (h, w, c) = (shape[0], shape[1], shape[2]);
    assert!(
        order.len() == c,
        "ChannelSwap order length {} must match channel count {}",
        order.len(),
        c
    );
    with_dtype!(buf.dtype(), T => match *order {
        [a, b] => map_pixels::<T, T, 2, 2, _>(buf, &Reorder([a, b])),
        [a, b, c] => map_pixels::<T, T, 3, 3, _>(buf, &Reorder([a, b, c])),
        [a, b, c, d] => map_pixels::<T, T, 4, 4, _>(buf, &Reorder([a, b, c, d])),
        _ => {
            let packed = buf.to_contiguous();
            let mut out: Vec<T> = Vec::with_capacity(h * w * c);
            for pixel in packed.as_slice::<T>().chunks_exact(c.max(1)) {
                out.extend(order.iter().map(|&i| pixel[i]));
            }
            ViewBuffer::from_vec_with_shape(out, vec![h, w, c])
        }
    })
}

/// One input of a merge: its packed values and its channel count.
type Input<'a, T> = (&'a [T], usize);

/// Join the inputs' channel axes: each `[H, W]` input brings one channel,
/// each `[H, W, C]` input its `C`, in order, into one `[H, W, total]` buffer.
pub fn apply_channel_merge(buffers: &[&ViewBuffer]) -> ViewBuffer {
    try_channel_merge(buffers).unwrap_or_else(|e| panic!("ChannelMerge: {e}"))
}

/// [`apply_channel_merge`], or an error where there is no memory for its output.
pub(crate) fn try_channel_merge(buffers: &[&ViewBuffer]) -> Result<ViewBuffer, TryReserveError> {
    assert!(
        !buffers.is_empty(),
        "ChannelMerge requires at least one input"
    );
    let h = buffers[0].shape()[0];
    let w = buffers[0].shape()[1];
    // Every input [H, W] or [H, W, C] of one H and W (`validate_channel_merge`).
    let counts: Vec<usize> = buffers
        .iter()
        .enumerate()
        .map(|(i, buf)| match buf.shape() {
            [bh, bw] if *bh == h && *bw == w => 1,
            [bh, bw, c] if *bh == h && *bw == w => *c,
            s => panic!("ChannelMerge input {i} has shape {s:?}, expected [{h}, {w}(, C)]"),
        })
        .collect();
    let c: usize = counts.iter().sum();

    let contigs: Vec<ViewBuffer> = (buffers.iter())
        .map(|buffer| buffer.try_to_contiguous())
        .collect::<Result<_, _>>()?;
    // Pure data movement, in the inputs' own dtype (they share one:
    // `validate_channel_merge`).
    with_dtype!(buffers[0].dtype(), T => {
        let slices = contigs.iter().map(|b| b.as_slice::<T>());
        let inputs: Vec<Input<T>> = slices.zip(counts).filter(|&(_, n)| n > 0).collect();
        let (inputs, pixels) = (&inputs[..], h * w);
        let mut out: Vec<T> = Vec::new();
        out.try_reserve_exact(pixels * c)?;
        let out = match c {
            2 => dispatch(Merge::<T, 2> { inputs, pixels, out }),
            3 => dispatch(Merge::<T, 3> { inputs, pixels, out }),
            4 => dispatch(Merge::<T, 4> { inputs, pixels, out }),
            _ => {
                merge_pixels(inputs, 0..pixels, &mut out);
                out
            }
        };
        Ok(ViewBuffer::from_vec_with_shape(out, vec![h, w, c]))
    })
}

/// Append the merged pixels of `range` to `out`, one by one.
fn merge_pixels<T: Copy>(inputs: &[Input<T>], range: std::ops::Range<usize>, out: &mut Vec<T>) {
    for pixel in range {
        for &(values, n) in inputs {
            out.extend_from_slice(&values[pixel * n..(pixel + 1) * n]);
        }
    }
}

/// A merge into pixels of `C` channels, the sum of the inputs'.
#[derive(Clone)]
struct Merge<'a, T, const C: usize> {
    inputs: &'a [Input<'a, T>],
    pixels: usize,
    /// Empty, with room for the pixels.
    out: Vec<T>,
}

impl<T: ViewType, const C: usize> SimdKernel for Merge<'_, T, C> {
    type Output = Vec<T>;

    #[inline(always)]
    fn run(self) -> Vec<T> {
        let mut out = self.out;
        // The clone that a debug build runs too has no room yet.
        out.reserve_exact(self.pixels * C);
        let dst = &mut out.spare_capacity_mut()[..self.pixels * C];
        let (blocks, _) = dst.as_chunks_mut::<C>().0.as_chunks_mut::<BLOCK>();
        let whole = blocks.len() * BLOCK;
        for (b, pixels) in blocks.iter_mut().enumerate() {
            let mut planes = [[self.inputs[0].0[0]; BLOCK]; C];
            let mut left = &mut planes[..];
            for &(values, n) in self.inputs {
                let (own, others) = left.split_at_mut(n);
                left = others;
                let values = &values[b * BLOCK * n..][..BLOCK * n];
                match n {
                    1 => own[0].copy_from_slice(values),
                    2 => split::<T, 2>(block_of(values), own),
                    3 => split::<T, 3>(block_of(values), own),
                    _ => split::<T, C>(block_of(values), own),
                }
            }
            join(planes.each_ref(), pixels);
        }
        // SAFETY: `join` wrote every element of the first `whole` pixels.
        unsafe { out.set_len(whole * C) };
        merge_pixels(self.inputs, whole..self.pixels, &mut out);
        out
    }
}

/// A block's packed values as its pixels.
#[inline(always)]
fn block_of<T, const C: usize>(values: &[T]) -> &[[T; C]; BLOCK] {
    let pixels = values.as_chunks::<C>().0;
    pixels.try_into().expect("a block of whole pixels")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::dtype::DType;

    fn image(h: usize, w: usize, c: usize, first: usize, dtype: DType) -> ViewBuffer {
        let values: Vec<f64> = (0..h * w * c)
            .map(|i| ((i * 37 + first) % 251) as f64)
            .collect();
        ViewBuffer::from_vec_with_shape(values, vec![h, w, c]).cast(dtype)
    }

    fn values(buf: &ViewBuffer) -> Vec<f64> {
        buf.cast(DType::F64).to_contiguous().as_slice().to_vec()
    }

    /// Every order of up to four channels and one of five, on widths beside a
    /// block's and through views, is each pixel's values picked one by one.
    #[test]
    fn a_reorder_picks_each_pixels_values() {
        for &dtype in &[DType::U8, DType::U16, DType::F32, DType::F64] {
            for c in 1..=5usize {
                let orders = (0..c.pow(c.min(4) as u32)).map(|mut k| {
                    let digit = |_| {
                        let d = k % c;
                        k /= c;
                        d
                    };
                    (0..c).map(digit).collect::<Vec<_>>()
                });
                for order in orders {
                    for w in [1, 63, 64, 65, 200] {
                        let whole = image(3, w, c, c, dtype);
                        for view in [whole.flip(&[1]), whole.permute(&[1, 0, 2]), whole] {
                            let got = values(&apply_channel_swap(&view, &order));
                            let from = values(&view);
                            let want = from.chunks(c).flat_map(|px| order.iter().map(|&i| px[i]));
                            assert!(got.iter().copied().eq(want), "{dtype:?} {order:?} {w}");
                        }
                    }
                }
            }
        }
    }

    /// Any split of the output's channels over the inputs.
    #[test]
    fn a_merge_joins_each_pixels_values() {
        let splits: [&[usize]; 12] = [
            &[1],
            &[1, 1],
            &[2, 0],
            &[1, 1, 1],
            &[2, 1],
            &[1, 2],
            &[3, 1],
            &[1, 3],
            &[2, 2],
            &[4],
            &[1, 1, 1, 1],
            &[3, 2, 1],
        ];
        for &dtype in &[DType::U8, DType::U16, DType::F32, DType::F64] {
            for counts in splits {
                for w in [1, 63, 64, 65, 200] {
                    let inputs: Vec<ViewBuffer> = (counts.iter().enumerate())
                        .map(|(i, &c)| image(3, w, c, i * 50, dtype))
                        .collect();
                    let got = apply_channel_merge(&inputs.iter().collect::<Vec<_>>());
                    let planes: Vec<Vec<f64>> = inputs.iter().map(values).collect();
                    let want: Vec<f64> = (0..3 * w)
                        .flat_map(|p| {
                            let pixel =
                                |(v, &n): (&Vec<f64>, &usize)| v[p * n..(p + 1) * n].to_vec();
                            planes
                                .iter()
                                .zip(counts)
                                .flat_map(pixel)
                                .collect::<Vec<_>>()
                        })
                        .collect();
                    assert_eq!(values(&got), want, "{dtype:?} {counts:?} {w}");
                }
            }
        }
    }
}
