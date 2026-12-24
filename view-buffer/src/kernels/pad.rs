//! Padding kernels: constant, edge, reflect and symmetric modes, in the
//! buffer's own dtype (all ten, so `pad` preserves the input dtype).

use std::ops::Range;

use crate::core::buffer::ViewBuffer;
use crate::core::convert::CastFrom;
use crate::core::dtype::ViewType;
use crate::ops::filter::BorderMode;
use crate::ops::pad::PadMode;

/// `buffer` with a border around it: of `value`, stored in the image's dtype
/// by the one conversion rule ([`CastFrom`]), or of the image's own pixels.
pub(crate) fn pad_generic<T: ViewType + CastFrom<f64>>(
    buffer: &ViewBuffer,
    top: u32,
    bottom: u32,
    left: u32,
    right: u32,
    value: f64,
    mode: PadMode,
) -> ViewBuffer {
    let shape = buffer.shape();
    assert!(
        shape.len() == 2 || shape.len() == 3,
        "pad requires a [H, W] or [H, W, C] buffer, got shape {shape:?}"
    );
    let input_h = shape[0];
    let input_w = shape[1];
    let channels = if shape.len() > 2 { shape[2] } else { 1 };
    let (top, bottom, left, right) = (top as usize, bottom as usize, left as usize, right as usize);
    let output_h = input_h + top + bottom;
    let output_w = input_w + left + right;
    let out_shape = if shape.len() == 2 {
        vec![output_h, output_w]
    } else {
        vec![output_h, output_w, channels]
    };

    // Read in place, at the view's own row stride (a crop, a vertical flip).
    let rows_buf = buffer.to_dense_rows();
    let rows: Vec<&[T]> = rows_buf
        .dense_rows::<T>()
        .expect("a rank-2 or rank-3 buffer has packed rows after to_dense_rows");
    let source: fn(isize, usize) -> usize = match mode {
        PadMode::Constant => {
            let mut output = vec![T::cast_from(value); output_h * output_w * channels];
            // Interior rows are memcpy'd; the fill initialization covers borders.
            for (y, row) in rows.iter().enumerate() {
                let dst = ((y + top) * output_w + left) * channels;
                output[dst..dst + row.len()].copy_from_slice(row);
            }
            return ViewBuffer::from_vec_with_shape(output, out_shape);
        }
        PadMode::Edge => |i, n| border_index(BorderMode::Replicate, i, n),
        PadMode::Symmetric => |i, n| border_index(BorderMode::Reflect, i, n),
        PadMode::Reflect => reflect_index,
    };
    // An empty input is extended only by "constant" (the op's contract), so
    // under any other mode its output is empty too: nothing to read or write.
    if input_h * input_w * channels == 0 {
        debug_assert_eq!(
            output_h * output_w * channels,
            0,
            "the contract refuses extending an empty axis"
        );
        return ViewBuffer::from_vec_with_shape(Vec::<T>::new(), out_shape);
    }

    // The input row or column each output row, and each border column, copies.
    let axis = |before: usize, len: usize, out: Range<usize>| -> Vec<usize> {
        out.map(|i| source(i as isize - before as isize, len))
            .collect()
    };
    let borders = Borders {
        rows: axis(top, input_h, 0..output_h),
        left: axis(left, input_w, 0..left),
        right: axis(left, input_w, left + input_w..output_w),
    };
    let output = match channels {
        1 => borders.extend::<T, 1>(&rows),
        2 => borders.extend::<T, 2>(&rows),
        3 => borders.extend::<T, 3>(&rows),
        4 => borders.extend::<T, 4>(&rows),
        _ => borders.by_element(channels).extend::<T, 1>(&rows),
    };
    ViewBuffer::from_vec_with_shape(output, out_shape)
}

/// Where a mode that extends the image reads each part of its output.
struct Borders {
    /// The input row each output row is made of.
    rows: Vec<usize>,
    /// The input column of each pixel left and right of the interior.
    left: Vec<usize>,
    right: Vec<usize>,
}

impl Borders {
    /// These borders for a row of `channels`-element pixels, by element.
    fn by_element(self, channels: usize) -> Self {
        let elements = |pixels: Vec<usize>| {
            pixels
                .into_iter()
                .flat_map(|x| x * channels..(x + 1) * channels)
                .collect()
        };
        Borders {
            rows: self.rows,
            left: elements(self.left),
            right: elements(self.right),
        }
    }

    /// The output, of `C`-element pixels: for each of its rows the left
    /// border, the input row in one copy, and the right border, or a copy of
    /// the output row already made of that input row.
    fn extend<T: Copy, const C: usize>(&self, rows: &[&[T]]) -> Vec<T> {
        let width = self.left.len() + rows[0].len() / C + self.right.len();
        let mut output: Vec<[T; C]> = Vec::with_capacity(self.rows.len() * width);
        // Where the first output row made of each input row starts.
        let mut written = vec![None; rows.len()];
        for &y in &self.rows {
            if let Some(start) = written[y] {
                output.extend_from_within(start..start + width);
                continue;
            }
            written[y] = Some(output.len());
            let (row, _) = rows[y].as_chunks::<C>();
            output.extend(self.left.iter().map(|&x| row[x]));
            output.extend_from_slice(row);
            output.extend(self.right.iter().map(|&x| row[x]));
        }
        output.into_flattened()
    }
}

/// The input index `border` copies to index `i` of an axis of `n`.
fn border_index(border: BorderMode, i: isize, n: usize) -> usize {
    border
        .index(i, n)
        .expect("a border of the image's own pixels has one everywhere")
}

/// The input index a "reflect" border copies: mirrored without repeating the
/// edge (NumPy's `mode="reflect"`, `dcb|abcd|cba`), over and over.
fn reflect_index(i: isize, n: usize) -> usize {
    let last = n as isize - 1;
    if last == 0 {
        return 0;
    }
    let at = i.rem_euclid(2 * last);
    at.min(2 * last - at) as usize
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::dtype::{with_dtype, DType};

    fn bytes(buf: &ViewBuffer) -> Vec<u8> {
        with_dtype!(buf.dtype(), T => buf
            .as_slice::<T>()
            .iter()
            .flat_map(|x| x.to_ne_bytes())
            .collect())
    }

    /// The definition, one pixel at a time: what the kernel ran before it
    /// copied whole rows.
    fn reference(
        image: &ViewBuffer,
        [top, bottom, left, right]: [usize; 4],
        mode: PadMode,
    ) -> Vec<u8> {
        let image = image.to_contiguous();
        let (h, w) = (image.shape()[0], image.shape()[1]);
        let pixel = image.shape().get(2).copied().unwrap_or(1) * image.dtype().size_of();
        let data = bytes(&image);
        let index = |i: usize, before: usize, len: usize| {
            let i = i as isize - before as isize;
            match mode {
                PadMode::Constant => unreachable!("not an extending mode"),
                PadMode::Edge => i.max(0).min(len as isize - 1) as usize,
                // Mirrored at the edge it passed until it falls inside.
                PadMode::Reflect | PadMode::Symmetric => {
                    let (mut i, last) = (i, len as isize - 1);
                    let repeated = isize::from(mode == PadMode::Symmetric);
                    while last > 0 && !(0..=last).contains(&i) {
                        i = if i < 0 {
                            -i - repeated
                        } else {
                            2 * last + repeated - i
                        };
                    }
                    i.clamp(0, last) as usize
                }
            }
        };
        let mut out = Vec::new();
        for y in 0..h + top + bottom {
            for x in 0..w + left + right {
                let at = (index(y, top, h) * w + index(x, left, w)) * pixel;
                out.extend_from_slice(&data[at..at + pixel]);
            }
        }
        out
    }

    /// A fill the image's dtype cannot hold is rounded and saturated, as a
    /// warp's border is.
    #[test]
    fn the_fill_is_stored_by_the_conversion_rule() {
        let filled = |dtype: DType, value: f64| {
            let image = ViewBuffer::from_vec_with_shape(vec![1u8], vec![1, 1]).cast(dtype);
            let out = crate::ops::pad::pad(&image, 1, 0, 0, 0, value, PadMode::Constant);
            out.cast(DType::F64).as_slice::<f64>()[0]
        };
        for (value, stored) in [(7.5, 8.0), (7.4, 7.0), (254.9, 255.0), (300.0, 255.0)] {
            assert_eq!(filled(DType::U8, value), stored);
        }
        assert_eq!(filled(DType::I16, -7.6), -8.0);
        assert_eq!(filled(DType::F64, 7.5), 7.5);
    }

    /// Every mode that extends the image is its per-pixel definition, bit for
    /// bit (NaN and -0.0 included): for every dtype and channel count, in
    /// place and packed views, borders narrower and several times wider than
    /// the image, and a real size.
    #[test]
    fn extending_modes_match_the_per_pixel_definition() {
        let pads = [[0, 0, 0, 0], [1, 2, 3, 4], [0, 5, 40, 0], [17, 0, 1, 23]];
        let sizes = [(1, 1), (1, 7), (2, 3), (5, 1), (9, 16), (33, 70)];
        let check = |view: &ViewBuffer, pad: [usize; 4]| {
            let [top, bottom, left, right] = pad.map(|p| p as u32);
            for mode in [PadMode::Edge, PadMode::Reflect, PadMode::Symmetric] {
                let got = crate::ops::pad::pad(view, top, bottom, left, right, 0.0, mode);
                assert_eq!(got.dtype(), view.dtype());
                assert_eq!(
                    bytes(&got),
                    reference(view, pad, mode),
                    "{mode:?} {pad:?} of a {:?} {:?} image",
                    view.shape(),
                    view.dtype()
                );
            }
        };
        let image = |dtype: DType, h: usize, w: usize, c: usize| {
            with_dtype!(dtype, T => {
                let special = [f64::NAN, -0.0, f64::INFINITY, 3.7];
                let value = |i: usize| {
                    let plain = (i * 37 % 251) as f64;
                    special.get(i % 11).copied().unwrap_or(plain)
                };
                let data: Vec<T> = (0..h * w * c).map(|i| value(i) as T).collect();
                ViewBuffer::from_vec_with_shape(data, vec![h, w, c])
            })
        };
        for dtype in [DType::U8, DType::I16, DType::U16, DType::F32, DType::F64] {
            for c in 1..=5 {
                for (h, w) in sizes {
                    let img = image(dtype, h, w, c);
                    let views = [
                        img.clone(),
                        img.flip(&[0]),
                        img.flip(&[1]),
                        img.permute(&[1, 0, 2]),
                        img.slice(&[h / 3, w / 3, 0], &[h, w, c]),
                    ];
                    for view in &views {
                        for pad in pads {
                            check(view, pad);
                        }
                    }
                }
            }
        }
        // Rank 2, and a real size.
        check(&image(DType::U8, 20, 30, 1).reshape(vec![20, 30]), pads[1]);
        check(&image(DType::U8, 240, 320, 3), [32, 32, 32, 32]);
    }
}
