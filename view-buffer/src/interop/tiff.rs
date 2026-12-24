//! TIFF encoding: a buffer as one image of zlib-compressed strips.
//!
//! The `tiff` crate writes the file, and its directory; the strips are made
//! here, because the crate's own compressors are an order of magnitude slower
//! on photos (LZW: 40 ns per RGB pixel against 3) and write larger files.

use std::io::{Cursor, Write};

use num_traits::{ToBytes, WrappingSub, Zero};
use tiff::encoder::{Rational, TiffEncoder};
use tiff::tags::{
    CompressionMethod, ExtraSamples, PhotometricInterpretation, Predictor, ResolutionUnit,
    SampleFormat, Tag,
};
use tiff::{TiffError, TiffFormatError, TiffResult};

use crate::core::buffer::ViewBuffer;
use crate::core::dtype::{DType, ViewType};
use crate::ops::color::{color_channels, has_alpha};

/// The uncompressed size a strip reaches before the next one starts.
const STRIP_BYTES: usize = 1_000_000;

/// Encodes a `[H, W]` or `[H, W, C]` buffer that
/// [`ImageCodec::Tiff`](super::image::ImageCodec::Tiff) admits, of `channels`
/// channels: gray, gray and alpha, RGB or RGBA.
pub(super) fn encode(buffer: &ViewBuffer, channels: usize) -> TiffResult<Vec<u8>> {
    let dtype = buffer.dtype();
    let height = u32::try_from(buffer.shape()[0])?;
    let width = u32::try_from(buffer.shape()[1])?;
    if height == 0 || width == 0 {
        let empty = TiffFormatError::InvalidDimensions(width, height);
        return Err(TiffError::FormatError(empty));
    }
    let row_bytes = width as usize * channels * dtype.size_of();
    let rows_per_strip = STRIP_BYTES.div_ceil(row_bytes);

    let (strips, predictor, format) = match dtype {
        DType::U8 => (
            strips(buffer, rows_per_strip, |strip| {
                residues::<u8>(strip, channels)
            }),
            Predictor::Horizontal,
            SampleFormat::Uint,
        ),
        DType::U16 => (
            strips(buffer, rows_per_strip, |strip| {
                residues::<u16>(strip, channels)
            }),
            Predictor::Horizontal,
            SampleFormat::Uint,
        ),
        DType::F32 => (
            strips(buffer, rows_per_strip, floats::<f32>),
            Predictor::None,
            SampleFormat::IEEEFP,
        ),
        DType::F64 => (
            strips(buffer, rows_per_strip, floats::<f64>),
            Predictor::None,
            SampleFormat::IEEEFP,
        ),
        other => unreachable!("ImageCodec::Tiff does not admit {other:?}"),
    };

    let mut bytes = Vec::new();
    let mut encoder = TiffEncoder::new(Cursor::new(&mut bytes))?;
    let mut image = encoder.image_directory()?;
    let (mut offsets, mut sizes) = (Vec::new(), Vec::new());
    for strip in &strips {
        offsets.push(u32::try_from(image.write_data(&strip[..])?)?);
        sizes.push(u32::try_from(strip.len())?);
    }
    let gray = color_channels(channels) == 1;
    let photometric = if gray {
        PhotometricInterpretation::BlackIsZero
    } else {
        PhotometricInterpretation::RGB
    };
    image.write_tag(Tag::ImageWidth, width)?;
    image.write_tag(Tag::ImageLength, height)?;
    image.write_tag(Tag::PhotometricInterpretation, photometric)?;
    image.write_tag(Tag::SamplesPerPixel, u16::try_from(channels)?)?;
    if gray && has_alpha(channels) {
        // Without it readers do not know the second channel. RGBA goes
        // undeclared: every reader takes a fourth channel for alpha, and
        // OpenCV multiplies 8-bit colours by one that is declared.
        let alpha = [ExtraSamples::UnassociatedAlpha];
        image.write_tag(Tag::ExtraSamples, &alpha[..])?;
    }
    let bits = u16::try_from(8 * dtype.size_of())?;
    image.write_tag(Tag::BitsPerSample, &vec![bits; channels][..])?;
    image.write_tag(Tag::SampleFormat, &vec![format; channels][..])?;
    image.write_tag(Tag::Compression, CompressionMethod::Deflate)?;
    image.write_tag(Tag::Predictor, predictor)?;
    image.write_tag(Tag::RowsPerStrip, u32::try_from(rows_per_strip)?)?;
    image.write_tag(Tag::StripOffsets, &offsets[..])?;
    image.write_tag(Tag::StripByteCounts, &sizes[..])?;
    image.write_tag(Tag::XResolution, Rational { n: 1, d: 1 })?;
    image.write_tag(Tag::YResolution, Rational { n: 1, d: 1 })?;
    image.write_tag(Tag::ResolutionUnit, ResolutionUnit::None)?;
    image.finish()?;
    Ok(bytes)
}

/// The buffer's rows, `rows_per_strip` at a time, through `compress`.
fn strips<T: ViewType>(
    buffer: &ViewBuffer,
    rows_per_strip: usize,
    compress: impl Fn(&[&[T]]) -> Vec<u8>,
) -> Vec<Vec<u8>> {
    let buffer = buffer.to_dense_rows();
    let rows = buffer.dense_rows::<T>().expect("to_dense_rows packs rows");
    rows.chunks(rows_per_strip).map(compress).collect()
}

/// A strip of integers: each sample's difference to the one before it in its
/// row and channel ([`Predictor::Horizontal`]), through [`deflate`].
fn residues<T>(rows: &[&[T]], channels: usize) -> Vec<u8>
where
    T: ViewType + WrappingSub + Zero + ToBytes,
{
    let size = T::DTYPE.size_of();
    let mut residues = vec![0; rows.len() * rows[0].len() * size];
    for (out, row) in residues.chunks_exact_mut(rows[0].len() * size).zip(rows) {
        let (first, rest) = out.split_at_mut(channels * size);
        let store = |out: &mut [u8], sample: &T, before: &T| {
            out.copy_from_slice(sample.wrapping_sub(before).to_ne_bytes().as_ref());
        };
        for (out, sample) in first.chunks_exact_mut(size).zip(*row) {
            store(out, sample, &T::zero());
        }
        let pairs = row[channels..].iter().zip(*row);
        for (out, (sample, before)) in rest.chunks_exact_mut(size).zip(pairs) {
            store(out, sample, before);
        }
    }
    deflate(&residues)
}

/// `residues` compressed by whichever of two encoders suits them, judged on a
/// piece from their middle.
///
/// `fdeflate`, which the `png` crate uses, has one fixed code for the small
/// residues of a photo and looks for runs of zeros alone: 0.7 ns a byte
/// against 3.5, and as small a file to within 12%. Text, patterns, noise and
/// 12-bit samples in the high bits of 16 are none of that: there zlib's level
/// 1 is a third smaller at least, 100 times at most.
fn deflate(residues: &[u8]) -> Vec<u8> {
    let zlib = |bytes: &[u8]| {
        let mut zlib = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::fast());
        zlib.write_all(bytes).expect("writing to a Vec");
        zlib.finish().expect("writing to a Vec")
    };
    let length = (residues.len() / 32).clamp(4 << 10, 32 << 10);
    let middle = residues.len().saturating_sub(length) / 2;
    let piece = &residues[middle..(middle + length).min(residues.len())];
    let fixed = fdeflate::compress_to_vec(piece).len();
    if zlib(piece).len() * 5 < fixed * 4 || fixed > piece.len() {
        zlib(residues)
    } else {
        fdeflate::compress_to_vec(residues)
    }
}

/// A strip of floats, as they are: few readers undo TIFF's float predictor,
/// and it gains little here. Level 2 is where size stops falling fast: a
/// photo over 255 takes 1.22 bytes a pixel at 15 ns, 1.12 at 32 ns at level 3.
fn floats<T: ViewType + ToBytes>(rows: &[&[T]]) -> Vec<u8> {
    let mut zlib = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::new(2));
    let mut bytes = Vec::with_capacity(rows[0].len() * T::DTYPE.size_of());
    for row in rows {
        bytes.clear();
        for sample in *row {
            bytes.extend_from_slice(sample.to_ne_bytes().as_ref());
        }
        zlib.write_all(&bytes).expect("writing to a Vec");
    }
    zlib.finish().expect("writing to a Vec")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::interop::image::ImageAdapter;

    fn round_trips<T: ViewType + PartialEq>(image: &ViewBuffer) -> usize {
        let bytes = ImageAdapter::encode_tiff(image).unwrap();
        let back = ImageAdapter::decode_tiff(&bytes).unwrap();
        assert_eq!(back.dtype(), image.dtype());
        let (back, image) = (back.to_contiguous(), image.to_contiguous());
        assert!(back.as_slice::<T>() == image.as_slice::<T>());
        bytes.len()
    }

    /// Several strips, the last one short, at every channel count, and the
    /// views that are read in place or packed first.
    #[test]
    fn strips_and_views_round_trip() {
        for channels in 1..=4 {
            let (h, w) = (1100, 700);
            let ramp = |k: usize| (k / channels % 251 + k % channels * 3) as u8;
            let data = (0..h * w * channels).map(ramp).collect::<Vec<u8>>();
            let image = ViewBuffer::from_vec_with_shape(data, vec![h, w, channels]);
            round_trips::<u8>(&image);
            round_trips::<u16>(&image.cast_to(DType::U16));
            round_trips::<u8>(&image.slice(&[3, 5, 0], &[1000, 600, channels]));
            round_trips::<u8>(&image.flip(&[0]));
            round_trips::<u8>(&image.flip(&[1]));
        }
        let floats = (0..1100 * 700).map(|k| (k as f32).sin()).collect();
        let floats = ViewBuffer::from_vec_with_shape(floats, vec![1100, 700, 1]);
        round_trips::<f32>(&floats);
        round_trips::<f64>(&floats.cast_to(DType::F64));
    }

    /// What repeats is found, at either encoder's sample size and depth.
    #[test]
    fn patterns_compress() {
        let side = 1000;
        for (h, w) in [(side, side), (60, 60)] {
            let checks = (0..h * w).map(|k| ((k / w + k % w) % 2 * 255) as u8);
            let checks = ViewBuffer::from_vec_with_shape(checks.collect(), vec![h, w, 1]);
            assert!(round_trips::<u8>(&checks) < 400 + h * w / 50);
            // 12-bit values in the high bits, as many detectors give them.
            let wave = |k: usize| (((k / w) as f32 / 40.0).sin() * 2000.0 + 2048.0) as u16;
            let shifted = (0..h * w).map(|k| (wave(k) + (k * k % 7) as u16) << 4);
            let shifted = ViewBuffer::from_vec_with_shape(shifted.collect(), vec![h, w, 1]);
            assert!(round_trips::<u16>(&shifted) < 400 + h * w / 2);
        }
    }

    /// Noise is about its own size, not expanded by a code for small residues.
    #[test]
    fn noise_does_not_grow() {
        let mut x = 1u32;
        let mut noise = || {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            x as u8
        };
        let data: Vec<u8> = (0..500 * 500 * 3).map(|_| noise()).collect();
        let size = data.len();
        let image = ViewBuffer::from_vec_with_shape(data, vec![500, 500, 3]);
        assert!(round_trips::<u8>(&image) < size + 1000);
    }
}
