//! Resize with fast_image_resize, and the dispatch to the exact resamplers
//! (`kernels::resample`) for what it cannot hold.

use super::{area, bilinear, box_mean};
use crate::core::buffer::ViewBuffer;
use crate::core::dtype::{with_dtype, DType};
use crate::core::layout::Dims;
use crate::ops::FilterType;

use fast_image_resize as fir;

/// Map our filter types to fast_image_resize algorithm types.
#[inline]
fn to_fir_algorithm(filter: &FilterType) -> fir::ResizeAlg {
    match filter {
        // fir steps through source positions in floating point and breaks an
        // exact pixel-centre tie either way; nearest never reaches it.
        FilterType::Nearest => unreachable!(
            "nearest is resampled exactly by `kernels::resample::nearest` (resize_strided)"
        ),
        FilterType::Triangle => fir::ResizeAlg::Convolution(fir::FilterType::Bilinear),
        FilterType::CatmullRom => fir::ResizeAlg::Convolution(fir::FilterType::CatmullRom),
        FilterType::Gaussian => fir::ResizeAlg::Convolution(fir::FilterType::Gaussian),
        FilterType::Lanczos3 => fir::ResizeAlg::Convolution(fir::FilterType::Lanczos3),
        FilterType::Area => unreachable!("area resamples in f64 (`kernels::resample`)"),
        // The kernel keeps its own support when shrinking: no antialiasing.
        FilterType::Linear => fir::ResizeAlg::Interpolation(fir::FilterType::Bilinear),
    }
}

/// Resize using fast_image_resize with SIMD optimization.
///
/// Nearest, of any dtype, is an exact gather (`kernels::resample::nearest`):
/// fir's floating-point source positions break exact pixel-centre ties
/// either way. For the convolution filters, U8, U16 and F32 with 1–4
/// channels are fast_image_resize's own pixel types ([`resize_pixels`]). i8
/// and i16 are resized as F32 (which holds them exactly) and cast back; the
/// 32/64-bit integers and f64 are resampled in f64 by `kernels::resample`.
/// The output keeps the input's dtype and rank, and is the input, its data
/// shared, where that has the target's size.
pub(crate) fn resize_strided(
    buf: ViewBuffer,
    target_width: u32,
    target_height: u32,
    filter: FilterType,
) -> ViewBuffer {
    use fir::pixels::{F32x2, F32x3, F32x4, U16x2, U16x3, U16x4, U8x2, U8x3, U8x4, F32, U16, U8};
    let (w, h) = (target_width, target_height);
    // To the size it has, whatever the filter or the dtype: the image itself.
    if buf.shape()[..2] == [h as usize, w as usize] {
        return buf.to_contiguous();
    }
    // No pixel to read or to make, or pixels of no channel: no kernel's work.
    let mut resized = Dims::from_slice(buf.shape());
    (resized[0], resized[1]) = (h as usize, w as usize);
    if buf.shape().contains(&0) || resized.contains(&0) {
        return with_dtype!(buf.dtype(), T => {
            let zeros = vec![T::default(); resized.iter().product()];
            ViewBuffer::from_vec_with_shape(zeros, resized)
        });
    }
    if filter == FilterType::Nearest {
        return super::resample::nearest(&buf, w as usize, h as usize);
    }
    if let Some(out) = resize_plain_bytes(&buf, w as usize, h as usize, filter) {
        return out;
    }
    // fir has no area resampler (its `Box` is a centre-sampled box, which
    // includes or drops a pixel on a rounding tie): every dtype takes the
    // exact overlap weights in f64.
    if filter == FilterType::Area {
        return super::resample::resample(&buf, w as usize, h as usize, filter);
    }
    let channels = buf.shape().get(2).copied().unwrap_or(1);
    match (buf.dtype(), channels) {
        (DType::U8, 1) => resize_pixels::<U8>(buf, w, h, filter, None),
        (DType::U8, 2) => resize_pixels::<U8x2>(buf, w, h, filter, None),
        (DType::U8, 3) => resize_pixels::<U8x3>(buf, w, h, filter, None),
        (DType::U8, 4) => resize_pixels::<U8x4>(buf, w, h, filter, None),
        (DType::U16, 1) => resize_pixels::<U16>(buf, w, h, filter, None),
        (DType::U16, 2) => resize_pixels::<U16x2>(buf, w, h, filter, None),
        (DType::U16, 3) => resize_pixels::<U16x3>(buf, w, h, filter, None),
        (DType::U16, 4) => resize_pixels::<U16x4>(buf, w, h, filter, None),
        (DType::F32, 1) => resize_pixels::<F32>(buf, w, h, filter, None),
        (DType::F32, 2) => resize_pixels::<F32x2>(buf, w, h, filter, None),
        (DType::F32, 3) => resize_pixels::<F32x3>(buf, w, h, filter, None),
        (DType::F32, 4) => resize_pixels::<F32x4>(buf, w, h, filter, None),
        (dtype @ (DType::U8 | DType::U16 | DType::F32), _) => unreachable!(
            "resize's contract (`ImageOp::validate`) refuses more than 4 channels, \
             so {dtype:?} with {channels} cannot reach the resampler"
        ),
        // i8/i16 resample exactly as f32 (`DType::accumulator`); the
        // 32/64-bit integers and f64 have no fir pixel type and resample in
        // f64 (`kernels::resample`).
        (other, _) if other.accumulator() == DType::F32 => {
            resize_strided(buf.cast(DType::F32), w, h, filter).cast(other)
        }
        _ => super::resample::resample(&buf, w as usize, h as usize, filter),
    }
}

/// `buf` resized to `width` x `height` by the kernel written for u8 images
/// without alpha, gray or RGB, if one takes this resize: a pixel with alpha is
/// premultiplied, which only the general resamplers do.
fn resize_plain_bytes(
    buf: &ViewBuffer,
    width: usize,
    height: usize,
    filter: FilterType,
) -> Option<ViewBuffer> {
    let channels = buf.shape().get(2).copied().unwrap_or(1);
    if buf.dtype() != DType::U8 || crate::ops::color::has_alpha(channels) {
        return None;
    }
    let from = [buf.shape()[0], buf.shape()[1]];
    let to = [height, width];
    // At a half and a quarter `area` is the mean of a box, and `linear` at a half.
    if let Some(side) = box_mean::side(from, to) {
        if filter == FilterType::Area || (filter == FilterType::Linear && side == 2) {
            return Some(box_mean::resize(buf, side));
        }
    }
    if filter == FilterType::Area {
        return area::serves(from, to).then(|| area::resize(buf, width, height));
    }
    // A two-tap kernel is fir's slowest case.
    bilinear::serves(from, to, filter).then(|| bilinear::resize(buf, width, height))
}

/// Resample the top-left `region` (`(width, height)` in pixels, fractional,
/// inside the image) of a u8 `[H, W, 1]` or `[H, W, 3]` image onto its own
/// `H x W` grid, with Lanczos3.
pub(crate) fn stretch_region(buf: ViewBuffer, region: (f64, f64)) -> ViewBuffer {
    use fir::pixels::{U8x3, U8};
    let (h, w) = (buf.shape()[0] as u32, buf.shape()[1] as u32);
    let filter = FilterType::Lanczos3;
    match (buf.dtype(), buf.shape().get(2).copied().unwrap_or(1)) {
        (DType::U8, 1) => resize_pixels::<U8>(buf, w, h, filter, Some(region)),
        (DType::U8, 3) => resize_pixels::<U8x3>(buf, w, h, filter, Some(region)),
        (dtype, c) => unreachable!("stretch_region takes u8 gray or RGB, not {dtype:?} x {c}"),
    }
}

/// Resize an image of fast_image_resize pixel type `P` into a new buffer of
/// the same dtype and rank.
///
/// A view whose pixels are packed within each row (contiguous, a crop, a
/// vertical flip) is read where it lies; any other layout is packed first.
fn resize_pixels<P>(
    buf: ViewBuffer,
    target_width: u32,
    target_height: u32,
    filter: FilterType,
    region: Option<(f64, f64)>,
) -> ViewBuffer
where
    P: fir::PixelTrait,
    P::Component: crate::core::dtype::ViewType + Default,
{
    use crate::interop::fir::{as_pixels_mut, FirViewAdapter};
    use crate::interop::ExternalView;

    let buf = buf.to_dense_rows();
    let src = FirViewAdapter::<P>::try_view(&buf).unwrap_or_else(|e| panic!("resize: {e}"));
    let mut out_shape = crate::core::layout::Dims::from_slice(buf.shape());
    out_shape[0] = target_height as usize;
    out_shape[1] = target_width as usize;
    let options = fir::ResizeOptions::new().resize_alg(to_fir_algorithm(&filter));
    // The source's top-left `(width, height)`, fractional, instead of all of
    // it (`stretch_region`).
    let options = match region {
        Some((width, height)) => options.crop(0.0, 0.0, width, height),
        None => options,
    };
    let usual = P::components_is_u8();
    let from = [buf.shape()[0], buf.shape()[1]];
    let to = [out_shape[0], out_shape[1]];
    let first = super::resample::vertical_first(usual, from, to, P::size());
    let options = options.vertical_first(Some(first));
    let resized = |premultiply: bool| {
        let mut out = vec![P::Component::default(); out_shape.iter().product()];
        let mut dst = fir::images::TypedImage::<P>::from_pixels_slice(
            target_width,
            target_height,
            as_pixels_mut::<P>(&mut out),
        )
        .expect("the output holds target_width * target_height pixels");
        FIR_RESIZER.with(|cell| {
            cell.borrow_mut()
                .resize_typed(&src, &mut dst, &options.use_alpha(premultiply))
                .expect("Resize failed");
        });
        ViewBuffer::from_vec_with_shape(out, out_shape.clone())
    };
    // Premultiplied exactly when the declaration says the last channel is
    // alpha (`ops::color::has_alpha`), not by fir's default for its 2/4
    // channel pixel types.
    let has_alpha = crate::ops::color::has_alpha(buf.shape().get(2).copied().unwrap_or(1));
    // Multiplying by an alpha of 255 changes no pixel, and nor does dividing
    // by one. (An axis shrunk a hundred thousand times has weights too small
    // for fir's fixed point: they may make an alpha of 255 less.)
    if has_alpha && is_opaque(&buf) {
        let out = resized(false);
        if is_opaque(&out) {
            return out;
        }
    }
    resized(has_alpha)
}

/// Whether `buf`, whose last channel is alpha and whose rows are packed, is u8
/// with an alpha of 255 throughout.
fn is_opaque(buf: &ViewBuffer) -> bool {
    if buf.dtype() != DType::U8 {
        return false;
    }
    let channels = buf.shape()[2];
    let opaque = |pixels: &[u8]| {
        pixels
            .chunks_exact(channels)
            .all(|p| p[channels - 1] == 255)
    };
    let rows = buf.dense_rows::<u8>().expect("the caller packed the rows");
    rows.iter().all(|row| {
        // Eight bytes are whole pixels, of 2 channels or 4: the bits that all
        // of a row's have.
        let (words, rest) = row.as_chunks();
        let all = words
            .iter()
            .fold(u64::MAX, |all, &word| all & u64::from_ne_bytes(word));
        opaque(&all.to_ne_bytes()) && opaque(rest)
    })
}

thread_local! {
    /// Reused across resize calls on the same worker thread to avoid
    /// reallocating fast_image_resize's internal scratch buffers on every row.
    /// `fir::Resizer` adapts to the pixel type and dimensions on each `resize`
    /// call, so a single instance safely serves U8/U16/F32 at any size. It is
    /// thread-local, so streaming morsel workers never share one.
    static FIR_RESIZER: std::cell::RefCell<fir::Resizer> =
        std::cell::RefCell::new(fir::Resizer::new());
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::interop::fir::FirViewAdapter;
    use crate::interop::ExternalView;
    use crate::kernels::test_images::noise;
    use fir::pixels::{U8x2, U8x4};

    /// `alpha(i)` is pixel `i`'s; the colours are noise.
    fn image(h: usize, w: usize, c: usize, alpha: impl Fn(usize) -> u8) -> ViewBuffer {
        let element = |i: usize| {
            if i % c == c - 1 {
                alpha(i / c)
            } else {
                noise(i)
            }
        };
        ViewBuffer::from_vec_with_shape((0..h * w * c).map(element).collect(), vec![h, w, c])
    }

    /// An image of no channel, or no pixel, has nothing to resize, and takes
    /// the shape it would have: every filter, dtype and kernel alike.
    #[test]
    fn an_empty_image_takes_the_new_shape() {
        for dtype in [DType::U8, DType::U16, DType::F32, DType::F64] {
            for &(_, filter) in FilterType::NAMED {
                for (h, w) in [(4, 4), (5, 5), (3, 20), (16, 16)] {
                    let of = |shape: [usize; 3]| {
                        ViewBuffer::from_vec_with_shape(Vec::<u8>::new(), shape.to_vec())
                            .cast(dtype)
                    };
                    let out = resize_strided(of([8, 8, 0]), w as u32, h as u32, filter);
                    assert_eq!((out.shape(), out.dtype()), (&[h, w, 0][..], dtype));
                    let out = resize_strided(of([0, 8, 3]), w as u32, h as u32, filter);
                    assert_eq!((out.shape(), out.dtype()), (&[h, w, 3][..], dtype));
                }
            }
        }
    }

    /// A pixel with alpha is premultiplied at every scale: none of the kernels
    /// for plain bytes takes an image that has it.
    #[test]
    fn a_kernel_for_plain_bytes_never_reads_alpha() {
        for c in 1..=4 {
            let buf = image(12, 16, c, |i| i as u8);
            // A half, a quarter, another shrink and an enlargement.
            for (w, h) in [(8, 6), (4, 3), (7, 5), (20, 13)] {
                for filter in [FilterType::Area, FilterType::Linear, FilterType::Triangle] {
                    let out = resize_plain_bytes(&buf, w, h, filter);
                    let serves = match filter {
                        FilterType::Area => w < 16,
                        FilterType::Triangle => w > 16,
                        _ => true,
                    };
                    assert_eq!(
                        out.is_some(),
                        serves && c % 2 == 1,
                        "{c} {w}x{h} {filter:?}"
                    );
                }
            }
        }
    }

    /// fir's resize with both alpha passes, whatever the alpha.
    fn premultiplied(buf: &ViewBuffer, w: u32, h: u32, filter: FilterType) -> Vec<u8> {
        fn resized<P>(buf: &ViewBuffer, w: u32, h: u32, filter: FilterType) -> Vec<u8>
        where
            P: fir::PixelTrait<Component = u8>,
        {
            let buf = buf.to_contiguous();
            let src = FirViewAdapter::<P>::try_view(&buf).expect("packed");
            let mut dst = fir::images::TypedImage::<P>::new(w, h);
            let options = fir::ResizeOptions::new()
                .resize_alg(to_fir_algorithm(&filter))
                .use_alpha(true);
            fir::Resizer::new()
                .resize_typed(&src, &mut dst, &options)
                .expect("resized");
            P::components(dst.pixels()).to_vec()
        }
        match buf.shape()[2] {
            2 => resized::<U8x2>(buf, w, h, filter),
            _ => resized::<U8x4>(buf, w, h, filter),
        }
    }

    const FILTERS: [FilterType; 5] = [
        FilterType::Triangle,
        FilterType::CatmullRom,
        FilterType::Gaussian,
        FilterType::Lanczos3,
        FilterType::Linear,
    ];

    #[track_caller]
    fn assert_premultiplied(buf: &ViewBuffer, h: usize, w: usize, filter: FilterType) {
        let want = premultiplied(buf, w as u32, h as u32, filter);
        let got = resize_strided(buf.clone(), w as u32, h as u32, filter);
        let what = format!("{:?} -> {h}x{w} {filter:?}", buf.shape());
        assert!(got.as_slice::<u8>() == want, "{what}");
    }

    #[test]
    fn an_opaque_image_is_resized_as_if_premultiplied() {
        for c in [2, 4] {
            for filter in FILTERS {
                for (h, w) in [(1, 1), (7, 5), (48, 64), (301, 200), (33, 1)] {
                    let img = image(h, w, c, |_| 255);
                    for (th, tw) in [(1, 1), (3, 9), (22, 22), (h, 2 * w), (2 * h, w), (90, 41)] {
                        assert_premultiplied(&img, th, tw, filter);
                    }
                }
                let img = image(40, 50, c, |_| 255);
                for view in [
                    img.slice(&[3, 5, 0], &[37, 44, c]),
                    img.flip(&[1]),
                    img.permute(&[1, 0, 2]),
                ] {
                    assert_premultiplied(&view, 17, 23, filter);
                }
            }
        }
    }

    /// Every filter hands back an image that has the size asked for: its data
    /// shared, what an alpha of 0 hides and a 64-bit value f64 cannot hold
    /// included.
    #[test]
    fn a_resize_to_the_same_size_shares_the_image() {
        let filters = FILTERS.into_iter();
        for filter in filters.chain([FilterType::Nearest, FilterType::Area]) {
            let img = image(5, 7, 4, |i| (i % 3) as u8);
            let same = resize_strided(img.clone(), 7, 5, filter);
            assert_eq!(
                same.as_slice::<u8>().as_ptr(),
                img.as_slice::<u8>().as_ptr()
            );
            let flipped = resize_strided(img.flip(&[1]), 7, 5, filter);
            assert_eq!(
                flipped.as_slice::<u8>(),
                img.flip(&[1]).to_contiguous().as_slice::<u8>()
            );
            let large = vec![i64::MAX - 1, i64::MIN + 1, 0, 1];
            let large = ViewBuffer::from_vec_with_shape(large, vec![2, 2]);
            let same = resize_strided(large.clone(), 2, 2, filter);
            assert_eq!(same.as_slice::<i64>(), large.as_slice::<i64>());
        }
    }

    /// One pixel of another alpha, wherever it is, and both passes run.
    #[test]
    fn one_translucent_pixel_is_premultiplied() {
        for c in [2, 4] {
            for w in 1..=9 {
                for at in 0..3 * w {
                    let img = image(3, w, c, |i| if i == at { 254 } else { 255 });
                    assert!(!is_opaque(&img), "{w} wide, pixel {at}");
                }
                assert!(is_opaque(&image(3, w, c, |_| 255)), "{w} wide");
            }
            let img = image(40, 50, c, |i| if i == 1999 { 0 } else { 255 });
            for filter in FILTERS {
                assert_premultiplied(&img, 22, 22, filter);
            }
        }
    }

    /// Shrunk this far, 255 throughout is no longer 255 after: the division
    /// is not by 1.
    #[test]
    fn an_opaque_image_that_comes_out_translucent_is_divided() {
        let img = image(1, 700_000, 2, |_| 255);
        let want = premultiplied(&img, 1, 1, FilterType::Gaussian);
        assert!(want[1] < 255, "alpha {}", want[1]);
        assert_premultiplied(&img, 1, 1, FilterType::Gaussian);
    }
}
