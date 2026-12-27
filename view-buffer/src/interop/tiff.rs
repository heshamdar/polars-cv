//! TIFF: a buffer as one image of zlib-compressed strips, and the strips and tiles
//! of others.
//!
//! The `tiff` crate writes and reads the file and its directory. The strips are
//! made here, because the crate's own compressors are an order of magnitude slower
//! on photos (LZW: 40 ns per RGB pixel against 3) and write larger files; and the
//! common ones are unpacked here, in a quarter of the time that the crate takes.

use std::io::{Cursor, Write};

use num_traits::{FromBytes, ToBytes, WrappingAdd, WrappingSub, Zero};
use tiff::decoder::{ChunkType, Decoder, DecodingResult, Limits};
use tiff::encoder::{Rational, TiffEncoder};
use tiff::tags::{
    ByteOrder, CompressionMethod, ExtraSamples, PhotometricInterpretation, PlanarConfiguration,
    Predictor, ResolutionUnit, SampleFormat, Tag, Type,
};
use tiff::{ColorType, TiffError, TiffFormatError, TiffResult};

use crate::core::buffer::ViewBuffer;
use crate::core::dtype::{DType, ViewType};
use crate::interop::jpeg::Jpegs;
use crate::kernels::lzw::Lzw;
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

/// What [`Decoder::read_image`] gives for `file`.
///
/// The usual kinds of compressed file are unpacked here. The crate decodes the
/// others, and decodes or refuses what is damaged.
pub(super) fn read_image(
    decoder: &mut Decoder<Cursor<&[u8]>>,
    file: &[u8],
) -> TiffResult<DecodingResult> {
    match unpack(decoder, file) {
        Some(image) => Ok(image),
        None => {
            check_claims(decoder, file)?;
            decoder.read_image()
        }
    }
}

/// Refuses strips and tiles that would take more memory than the crate gives a whole
/// image, and ones whose JPEG has rows of another length.
///
/// Before it reads any of them, the crate (0.11.3) makes room for a row of a tile as
/// its tags describe it, and for all of a JPEG as that describes itself, however small
/// the image: 200 bytes can ask for petabytes, and an allocation that fails ends the
/// process. It also reads a JPEG's rows as if they had the length of the strip's: the
/// image comes out skewed if they have not.
fn check_claims(decoder: &mut Decoder<Cursor<&[u8]>>, file: &[u8]) -> TiffResult<()> {
    let most = Limits::default().decoding_buffer_size as u64;
    let mut tag = |tag, default: u16| -> TiffResult<u16> {
        Ok(decoder.find_tag_unsigned(tag)?.unwrap_or(default))
    };
    let is_jpeg = tag(Tag::Compression, 1)? == CompressionMethod::ModernJPEG.to_u16();
    let is_chunky = tag(Tag::PlanarConfiguration, 1)? == PlanarConfiguration::Chunky.to_u16();
    let samples = match is_chunky {
        true => tag(Tag::SamplesPerPixel, 1)?,
        false => 1,
    };
    let bits = decoder.find_tag_unsigned_vec::<u8>(Tag::BitsPerSample)?;
    let bits = bits.map_or(1, |bits| bits.first().copied().unwrap_or(1));
    let (width, _) = decoder.chunk_dimensions();
    // 32 + 16 + 8 bits at most.
    let row = (u64::from(width) * u64::from(samples) * u64::from(bits)).div_ceil(8);
    if row > most {
        return Err(TiffError::LimitsExceeded);
    }
    if !is_jpeg {
        return Ok(());
    }

    let limits = Limits::default();
    if decoder.image_buffer_layout()?.len > limits.decoding_buffer_size {
        return Err(TiffError::LimitsExceeded);
    }
    let (offsets, sizes) = match decoder.get_chunk_type() {
        ChunkType::Tile => (Tag::TileOffsets, Tag::TileByteCounts),
        ChunkType::Strip => (Tag::StripOffsets, Tag::StripByteCounts),
    };
    let offsets = decoder.get_tag_u64_vec(offsets)?;
    let sizes = decoder.get_tag_u64_vec(sizes)?;
    let tables = decoder.find_tag(Tag::JPEGTables)?;
    let tables = tables.map(|tables| tables.into_u8_vec()).transpose()?;
    let jpegs = Jpegs::new(tables.as_deref());
    for (offset, size) in offsets.into_iter().zip(sizes) {
        // The crate does not read one that says it has more, nor go on after it.
        if size > limits.intermediate_buffer_size as u64 {
            return Err(TiffError::LimitsExceeded);
        }
        let from = usize::try_from(offset).unwrap_or(usize::MAX);
        let strip = file.get(from..).unwrap_or_default();
        let strip = &strip[..strip.len().min(size as usize)];
        let Some(jpeg) = jpegs.frame(strip) else {
            // Nor after this one: it says what is wrong with it.
            return Ok(());
        };
        let length = (jpeg.width * jpeg.components * jpeg.bits).div_ceil(8) as u64;
        // A height of 0 says that it comes after the pixels, which a strip's may not.
        if jpeg.height == 0 || length != row {
            let error = TiffFormatError::InconsistentSizesEncountered;
            return Err(TiffError::FormatError(error));
        }
        if length * jpeg.height as u64 > most {
            return Err(TiffError::LimitsExceeded);
        }
    }
    Ok(())
}

fn unpack(decoder: &mut Decoder<Cursor<&[u8]>>, file: &[u8]) -> Option<DecodingResult> {
    let mut tag = |tag, default: u16| -> Option<u16> {
        let value = decoder.find_tag_unsigned(tag).ok()?;
        Some(value.unwrap_or(default))
    };
    let method = CompressionMethod::from_u16(tag(Tag::Compression, 1)?)?;
    let predictor = Predictor::from_u16(tag(Tag::Predictor, 1)?)?;
    let samples = usize::from(tag(Tag::SamplesPerPixel, 1)?);
    let planar = tag(Tag::PlanarConfiguration, 1)?;
    let photometric = tag(Tag::PhotometricInterpretation, 0)?;
    let is_inverted = photometric == PhotometricInterpretation::WhiteIsZero.to_u16();
    let (bits, channels) = match decoder.colortype().ok()? {
        ColorType::Gray(bits) => (bits, 1),
        ColorType::Multiband {
            bit_depth,
            num_samples: 2,
        } if !is_inverted => (bit_depth, 2),
        ColorType::RGB(bits) => (bits, 3),
        ColorType::RGBA(bits) => (bits, 4),
        _ => return None,
    };
    let kind = match bits {
        8 => Type::BYTE,
        16 => Type::SHORT,
        32 => Type::LONG,
        64 => Type::LONG8,
        _ => return None,
    };
    if planar != PlanarConfiguration::Chunky.to_u16() || predictor == Predictor::FloatingPoint {
        return None;
    }
    // Bands beyond the colours are left out. The crate (0.11.3) does so too, but
    // gives wrong pixels for tiles, and for the horizontal predictor
    // (image-rs/image-tiff#400 and #425).
    let has_more = samples > channels;
    let (mut lzw, is_packed) = match method {
        CompressionMethod::LZW => (Some(Lzw::default()), true),
        CompressionMethod::Deflate | CompressionMethod::OldDeflate => (None, true),
        CompressionMethod::None if has_more => (None, false),
        _ => return None,
    };
    // A strip or tile into what it is to fill.
    let mut unpack = |packed: &[u8], out: &mut [u8]| match &mut lzw {
        Some(lzw) => lzw.unpack(packed, out),
        None if is_packed => inflate(packed, out),
        None => {
            out.copy_from_slice(packed.get(..out.len())?);
            Some(())
        }
    };

    let limits = Limits::default();
    let mut image = DecodingResult::U8(Vec::new());
    let layout = decoder.image_buffer_layout().ok()?;
    image.resize_to(&layout, &limits).ok()?;
    if is_inverted && !matches!(image, DecodingResult::U8(_) | DecodingResult::U16(_)) {
        return None;
    }

    let is_tiled = decoder.get_chunk_type() == ChunkType::Tile;
    let (offsets, sizes) = match is_tiled {
        true => (Tag::TileOffsets, Tag::TileByteCounts),
        false => (Tag::StripOffsets, Tag::StripByteCounts),
    };
    let offsets = decoder.get_tag_u64_vec(offsets).ok()?;
    let sizes = decoder.get_tag_u64_vec(sizes).ok()?;
    let (width, height) = decoder.chunk_dimensions();
    let (width, height) = (width as usize, height as usize);
    // The crate reads no more than the image takes. Tiles that go on far below it,
    // or that all have the same bytes, are unpacked whole here, and are left to it.
    let is_far = is_tiled && height / 64 > decoder.dimensions().ok()?.1 as usize;
    let all = sizes
        .iter()
        .try_fold(0, |all: u64, &size| all.checked_add(size))?;
    let most = sizes.iter().max().map_or(0, |&size| size as usize);
    if is_far || all > file.len() as u64 || most > limits.intermediate_buffer_size {
        return None;
    }

    // Bytes of a pixel, and of a row, of a tile and of the image.
    let size = usize::from(bits / 8);
    let (packed_pixel, pixel) = (samples * size, channels * size);
    let (tile_row, row) = (width * packed_pixel, layout.row_stride?.get());
    let across = row.div_ceil(width * pixel);
    let mut buffer = image.as_buffer(0);
    let bytes = buffer.as_bytes_mut();
    let mut tile = Vec::new();
    for (index, (&offset, &size)) in offsets.iter().zip(&sizes).enumerate() {
        let packed = file.get(usize::try_from(offset).ok()?..)?;
        let packed = packed.get(..usize::try_from(size).ok()?)?;
        let rows = decoder.chunk_data_dimensions(index as u32).1 as usize;
        let out = &mut bytes[index / across * height * row..][..rows * row];
        // Tiles go on past the edges of the image, strips do not.
        let tile_rows = if is_tiled { height } else { rows };
        let is_part = (tile_row, tile_rows) == (row, rows) && !has_more;
        if !is_part && tile.is_empty() {
            let size = tile_rows.checked_mul(tile_row)?;
            if size > limits.intermediate_buffer_size {
                return None;
            }
            tile = vec![0; size];
        }
        let unpacked = match is_part {
            true => &mut *out,
            false => &mut tile[..tile_rows * tile_row],
        };
        unpack(packed, unpacked)?;
        decoder
            .byte_order()
            .convert(kind, unpacked, ByteOrder::native());
        if predictor == Predictor::Horizontal {
            match bits {
                8 => add_up::<u8, 1>(unpacked, samples, tile_row),
                16 => add_up::<u16, 2>(unpacked, samples, tile_row),
                32 => add_up::<u32, 4>(unpacked, samples, tile_row),
                _ => add_up::<u64, 8>(unpacked, samples, tile_row),
            }
        }
        if is_part {
            continue;
        }
        let from = index % across * width * pixel;
        let lines = tile.chunks_exact(tile_row);
        for (out, line) in out.chunks_exact_mut(row).zip(lines) {
            let out = &mut out[from..];
            if !has_more {
                let used = out.len().min(tile_row);
                out[..used].copy_from_slice(&line[..used]);
                continue;
            }
            let pixels = line.chunks_exact(packed_pixel);
            for (out, packed) in out.chunks_exact_mut(pixel).zip(pixels) {
                out.copy_from_slice(&packed[..pixel]);
            }
        }
    }
    if is_inverted {
        bytes.iter_mut().for_each(|byte| *byte = !*byte);
    }
    Some(image)
}

/// Unpacks the zlib stream `packed`; `None` if it is damaged or does not just fill
/// `out`.
fn inflate(packed: &[u8], out: &mut [u8]) -> Option<()> {
    let mut decompressor = fdeflate::Decompressor::new();
    let (mut read, mut written) = (0, 0);
    while !decompressor.is_done() {
        let (more_read, more_written) = decompressor
            .read(&packed[read..], out, written, true)
            .ok()?;
        if (more_read, more_written) == (0, 0) {
            return None;
        }
        read += more_read;
        written += more_written;
    }
    (written == out.len()).then_some(())
}

/// Undoes [`Predictor::Horizontal`] in rows of so many bytes, whose samples have
/// `SIZE` bytes. Floats are added up as if they were integers.
fn add_up<T, const SIZE: usize>(rows: &mut [u8], samples: usize, row: usize)
where
    T: Copy + WrappingAdd + Zero + FromBytes<Bytes = [u8; SIZE]> + ToBytes<Bytes = [u8; SIZE]>,
{
    // Inlined, so that there is one for each of the usual numbers of samples.
    #[inline(always)]
    fn add_up<T, const SIZE: usize>(row: &mut [u8], sums: &mut [T])
    where
        T: Copy + WrappingAdd + Zero + FromBytes<Bytes = [u8; SIZE]> + ToBytes<Bytes = [u8; SIZE]>,
    {
        let (samples, _) = row.as_chunks_mut::<SIZE>();
        for pixel in samples.chunks_exact_mut(sums.len()) {
            for (sum, sample) in sums.iter_mut().zip(pixel) {
                *sum = sum.wrapping_add(&T::from_ne_bytes(sample));
                *sample = sum.to_ne_bytes();
            }
        }
    }
    for row in rows.chunks_exact_mut(row) {
        match samples {
            1 => add_up(row, &mut [T::zero(); 1]),
            2 => add_up(row, &mut [T::zero(); 2]),
            3 => add_up(row, &mut [T::zero(); 3]),
            4 => add_up(row, &mut [T::zero(); 4]),
            _ => add_up(row, &mut vec![T::zero(); samples]),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::interop::image::{ChromaResolution, ImageAdapter};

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

    /// Random numbers, the same ones every run.
    fn random() -> impl FnMut(usize) -> usize {
        let mut x = 1u32;
        move |end| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            x as usize % end
        }
    }

    /// Noise is about its own size, not expanded by a code for small residues.
    #[test]
    fn noise_does_not_grow() {
        let mut random = random();
        let data: Vec<u8> = (0..500 * 500 * 3).map(|_| random(256) as u8).collect();
        let size = data.len();
        let image = ViewBuffer::from_vec_with_shape(data, vec![500, 500, 3]);
        assert!(round_trips::<u8>(&image) < size + 1000);
    }

    /// A file as other programs write them.
    struct File {
        order: ByteOrder,
        method: CompressionMethod,
        predictor: Predictor,
        width: usize,
        height: usize,
        channels: usize,
        /// Bytes to a sample.
        sample: usize,
        format: SampleFormat,
        photometric: PhotometricInterpretation,
        extra: Vec<ExtraSamples>,
        /// Width and height of a tile, or the rows of a strip.
        tile: (Option<usize>, usize),
        /// Whether all have the bytes of the first.
        shared: bool,
    }

    impl File {
        /// The samples of a tile as they are compressed.
        fn tile(&self, image: &[u8], left: usize, top: usize) -> Vec<u8> {
            let (width, rows) = match self.tile {
                (Some(width), rows) => (width, rows),
                (None, rows) => (self.width, rows.min(self.height - top)),
            };
            let at = |y: usize, x: usize, channel: usize| {
                let mut value = [0; 8];
                if x < self.width && y < self.height {
                    let at = ((y * self.width + x) * self.channels + channel) * self.sample;
                    value[..self.sample].copy_from_slice(&image[at..at + self.sample]);
                }
                u64::from_le_bytes(value)
            };
            let mut tile = Vec::new();
            for y in top..top + rows {
                for x in left..left + width {
                    for channel in 0..self.channels {
                        let mut value = at(y, x, channel);
                        if self.predictor == Predictor::Horizontal && x > left {
                            value = value.wrapping_sub(at(y, x - 1, channel));
                        }
                        match self.order {
                            ByteOrder::LittleEndian => {
                                tile.extend(&value.to_le_bytes()[..self.sample]);
                            }
                            ByteOrder::BigEndian => {
                                tile.extend(&value.to_be_bytes()[8 - self.sample..]);
                            }
                        }
                    }
                }
            }
            tile
        }

        /// A tile of `width` as a JPEG.
        fn jpeg(&self, tile: Vec<u8>, width: usize) -> Vec<u8> {
            let shape = vec![tile.len() / width / self.channels, width, self.channels];
            let tile = ViewBuffer::from_vec_with_shape(tile, shape);
            ImageAdapter::encode_jpeg(&tile, 90, ChromaResolution::Full).unwrap()
        }

        fn write(&self, image: &[u8]) -> Vec<u8> {
            use tiff::encoder::compression::{
                CompressionAlgorithm, Deflate, Lzw, Packbits, Uncompressed,
            };
            let short = |value: u16| match self.order {
                ByteOrder::LittleEndian => value.to_le_bytes(),
                ByteOrder::BigEndian => value.to_be_bytes(),
            };
            let long = |value: usize| match self.order {
                ByteOrder::LittleEndian => (value as u32).to_le_bytes(),
                ByteOrder::BigEndian => (value as u32).to_be_bytes(),
            };
            let mut file = match self.order {
                ByteOrder::LittleEndian => b"II".to_vec(),
                ByteOrder::BigEndian => b"MM".to_vec(),
            };
            file.extend(short(42));
            file.extend([0; 4]);
            let (mut offsets, mut sizes) = (Vec::new(), Vec::new());
            let (width, rows) = (self.tile.0.unwrap_or(self.width), self.tile.1);
            for top in (0..self.height).step_by(rows) {
                for left in (0..self.width).step_by(width) {
                    if self.shared && !offsets.is_empty() {
                        offsets.push(offsets[0]);
                        sizes.push(sizes[0]);
                        continue;
                    }
                    let tile = self.tile(image, left, top);
                    offsets.push(file.len());
                    match self.method {
                        CompressionMethod::LZW => Lzw.write_to(&mut file, &tile),
                        CompressionMethod::None => Uncompressed.write_to(&mut file, &tile),
                        CompressionMethod::PackBits => Packbits.write_to(&mut file, &tile),
                        CompressionMethod::ModernJPEG => {
                            Uncompressed.write_to(&mut file, &self.jpeg(tile, width))
                        }
                        _ => Deflate::default().write_to(&mut file, &tile),
                    }
                    .unwrap();
                    sizes.push(file.len() - offsets[sizes.len()]);
                }
            }
            let samples = vec![8 * self.sample; self.channels];
            let formats = vec![usize::from(self.format.to_u16()); self.channels];
            let mut tags = vec![
                (Tag::ImageWidth, vec![self.width]),
                (Tag::ImageLength, vec![self.height]),
                (Tag::BitsPerSample, samples),
                (Tag::Compression, vec![self.method.to_u16().into()]),
                (
                    Tag::PhotometricInterpretation,
                    vec![self.photometric.to_u16().into()],
                ),
                (Tag::SamplesPerPixel, vec![self.channels]),
                (Tag::Predictor, vec![self.predictor.to_u16().into()]),
                (Tag::SampleFormat, formats),
            ];
            if !self.extra.is_empty() {
                let extra = self.extra.iter().map(|extra| extra.to_u16().into());
                tags.push((Tag::ExtraSamples, extra.collect()));
            }
            match self.tile {
                (Some(width), rows) => tags.extend([
                    (Tag::TileWidth, vec![width]),
                    (Tag::TileLength, vec![rows]),
                    (Tag::TileOffsets, offsets),
                    (Tag::TileByteCounts, sizes),
                ]),
                (None, rows) => tags.extend([
                    (Tag::StripOffsets, offsets),
                    (Tag::RowsPerStrip, vec![rows]),
                    (Tag::StripByteCounts, sizes),
                ]),
            }
            tags.sort_by_key(|(tag, _)| tag.to_u16());
            let mut directory = short(tags.len() as u16).to_vec();
            for (tag, values) in tags {
                let is_short = values.iter().all(|&value| value < 1 << 16);
                let kind = if is_short { Type::SHORT } else { Type::LONG };
                let mut bytes: Vec<u8> = match kind {
                    Type::SHORT => values.iter().flat_map(|&v| short(v as u16)).collect(),
                    _ => values.iter().flat_map(|&value| long(value)).collect(),
                };
                directory.extend(short(tag.to_u16()));
                directory.extend(short(kind.to_u16()));
                directory.extend(long(values.len()));
                if bytes.len() > 4 {
                    directory.extend(long(file.len()));
                    file.append(&mut bytes);
                } else {
                    bytes.resize(4, 0);
                    directory.extend(bytes);
                }
            }
            let at = long(file.len());
            file[4..8].copy_from_slice(&at);
            file.extend(directory);
            file.extend([0; 4]);
            file
        }
    }

    /// The type and the bytes of what is unpacked here, and of what the crate reads.
    fn both(file: &[u8]) -> [Option<(std::mem::Discriminant<DecodingResult>, Vec<u8>)>; 2] {
        let decoder = || Decoder::new(Cursor::new(file)).ok();
        let bytes = |mut image: DecodingResult| {
            let kind = std::mem::discriminant(&image);
            (kind, image.as_buffer(0).as_bytes().to_vec())
        };
        let ours = decoder().and_then(|mut decoder| unpack(&mut decoder, file));
        let theirs = decoder().and_then(|mut decoder| decoder.read_image().ok());
        [ours.map(bytes), theirs.map(bytes)]
    }

    /// A file of a kind that is unpacked here.
    fn usual_file(random: &mut impl FnMut(usize) -> usize) -> File {
        let (sample, format) = [
            (1, SampleFormat::Uint),
            (2, SampleFormat::Uint),
            (4, SampleFormat::IEEEFP),
            (8, SampleFormat::IEEEFP),
        ][random(4)];
        use PhotometricInterpretation::{BlackIsZero, WhiteIsZero, RGB};
        let (photometric, extra, channels) = match random(if sample > 2 { 4 } else { 5 }) {
            0 => (BlackIsZero, vec![], 1),
            1 => (BlackIsZero, vec![ExtraSamples::UnassociatedAlpha], 2),
            2 => (RGB, vec![], 3),
            3 => (RGB, vec![ExtraSamples::AssociatedAlpha], 4),
            // Of integers alone.
            _ => (WhiteIsZero, vec![], 1),
        };
        let tile = [None, Some(16 * (1 + random(5)))][random(2)];
        File {
            order: [ByteOrder::LittleEndian, ByteOrder::BigEndian][random(2)],
            method: [
                CompressionMethod::LZW,
                CompressionMethod::Deflate,
                CompressionMethod::OldDeflate,
            ][random(3)],
            predictor: [Predictor::None, Predictor::Horizontal][random(2)],
            width: 1 + random(120),
            height: 1 + random(120),
            channels,
            sample,
            format,
            photometric,
            extra,
            tile: (tile, tile.map_or(1 + random(130), |_| 16 * (1 + random(5)))),
            shared: false,
        }
    }

    /// Whether a file, an RGB one, has bands that are left out: the crate has those
    /// wrong.
    fn has_more_bands(file: &[u8]) -> bool {
        let mut decoder = Decoder::new(Cursor::new(file)).unwrap();
        let samples: u16 = decoder.get_tag_unsigned(Tag::SamplesPerPixel).unwrap();
        match decoder.colortype().unwrap() {
            ColorType::RGB(_) => samples > 3,
            ColorType::RGBA(_) => samples > 4,
            _ => false,
        }
    }

    /// Strips and tiles of every kind that is unpacked here, sound and damaged, are
    /// what the crate reads. It refuses some sound tiles of LZW
    /// (image-rs/image-tiff#395).
    #[test]
    fn compressed_files_are_as_the_crate_reads_them() {
        let mut random = random();
        for _ in 0..300 {
            let file = usual_file(&mut random);
            let count = file.width * file.height * file.channels * file.sample;
            let most = [1, 3, 30, 256][random(4)];
            let mut image: Vec<u8> = (0..count).map(|_| random(most) as u8).collect();
            let written = file.write(&image);
            if file.photometric == PhotometricInterpretation::WhiteIsZero {
                image.iter_mut().for_each(|byte| *byte = !*byte);
            }
            let is_refused = file.tile.0.is_some() && file.method == CompressionMethod::LZW;
            let [ours, theirs] = both(&written);
            assert_eq!(ours.as_ref().expect("a usual file").1, image);
            assert!(ours == theirs || theirs.is_none() && is_refused);
            for _ in 0..20 {
                let mut damaged = written.clone();
                let at = random(damaged.len());
                match random(3) {
                    0 => damaged.truncate(at),
                    1 => damaged[at] ^= 1 << random(8),
                    _ => damaged[at] = random(256) as u8,
                }
                let [ours, theirs] = both(&damaged);
                let is_right = ours == theirs || theirs.is_none() && is_refused;
                assert!(ours.is_none() || is_right || has_more_bands(&damaged));
            }
        }
    }

    #[test]
    fn unusual_files_are_left_to_the_crate() {
        let mut random = random();
        let usual = |random: &mut _| {
            let mut file = usual_file(random);
            (file.width, file.height, file.tile) = (30, 20, (None, 7));
            (file.photometric, file.channels, file.extra) =
                (PhotometricInterpretation::BlackIsZero, 1, vec![]);
            (file.sample, file.format) = (4, SampleFormat::IEEEFP);
            (file.method, file.predictor) = (CompressionMethod::LZW, Predictor::None);
            file
        };
        let mut check = |change: fn(&mut File), is_ours: bool| {
            let mut file = usual(&mut random);
            change(&mut file);
            let [ours, theirs] = both(&file.write(&vec![7; 30 * 20 * 4]));
            assert!(theirs.is_some() && ours.is_some() == is_ours);
        };
        check(|_| {}, true);
        check(|file| file.method = CompressionMethod::None, false);
        check(|file| file.method = CompressionMethod::PackBits, false);
        check(|file| file.predictor = Predictor::FloatingPoint, false);
        // Integers are inverted here, floats are one less themselves.
        check(
            |file| file.photometric = PhotometricInterpretation::WhiteIsZero,
            false,
        );
    }

    /// RGB files can have more bands, such as the near infrared of aerial images.
    #[test]
    fn bands_beyond_the_colours_are_left_out() {
        let mut random = random();
        for _ in 0..200 {
            let mut file = usual_file(&mut random);
            file.photometric = PhotometricInterpretation::RGB;
            file.channels = 4 + random(4);
            file.extra = vec![ExtraSamples::Unspecified; file.channels - 3];
            if random(3) == 0 {
                (file.method, file.predictor) = (CompressionMethod::None, Predictor::None);
            }
            let count = file.width * file.height * file.channels * file.sample;
            let image: Vec<u8> = (0..count).map(|_| random(256) as u8).collect();
            let pixels = image.chunks(file.channels * file.sample);
            let colours: Vec<u8> = pixels.flat_map(|p| p[..3 * file.sample].to_vec()).collect();
            assert_eq!(both(&file.write(&image))[0].as_ref().unwrap().1, colours);
        }
    }

    /// Tiles that all have the same bytes, or that go on far below the image, would
    /// be unpacked over and over, or for nothing.
    #[test]
    fn a_file_that_asks_for_far_more_than_its_image_is_left_to_the_crate() {
        let mut random = random();
        let mut file = usual_file(&mut random);
        (file.width, file.height, file.tile) = (400, 3, (Some(16), 16));
        let image = vec![7; file.width * file.height * file.channels * file.sample];
        assert!(both(&file.write(&image))[0].is_some());
        file.shared = true;
        assert!(both(&file.write(&image))[0].is_none());
        (file.shared, file.tile) = (false, (Some(16), 64 * 4));
        assert!(both(&file.write(&image))[0].is_none());
    }

    /// A small file of `method` in strips of 16 rows, or in tiles that are wider than it.
    fn small_file(method: CompressionMethod, channels: usize, is_tiled: bool) -> File {
        File {
            order: ByteOrder::LittleEndian,
            method,
            predictor: Predictor::None,
            width: 20,
            height: 40,
            channels,
            sample: 1,
            format: SampleFormat::Uint,
            photometric: match channels {
                1 => PhotometricInterpretation::BlackIsZero,
                _ => PhotometricInterpretation::RGB,
            },
            extra: vec![ExtraSamples::Unspecified; channels.saturating_sub(3)],
            tile: (is_tiled.then_some(32), 16),
            shared: false,
        }
    }

    /// Where the value of `tag` is in a little-endian file, if the directory holds it.
    fn place_of(file: &[u8], tag: Tag) -> usize {
        let at = u32::from_le_bytes(file[4..8].try_into().unwrap()) as usize + 2;
        let index = (file[at..].as_chunks::<12>().0.iter())
            .take_while(|entry| entry[..2] != [0; 2])
            .position(|entry| entry[..2] == tag.to_u16().to_le_bytes());
        at + 12 * index.expect("the tag is in the file") + 8
    }

    /// The file with another number as the value of `tag`.
    fn with_tag(file: &[u8], tag: Tag, value: u32) -> Vec<u8> {
        let mut file = file.to_vec();
        let at = place_of(&file, tag);
        file[at - 6..at - 4].copy_from_slice(&Type::LONG.to_u16().to_le_bytes());
        file[at..at + 4].copy_from_slice(&value.to_le_bytes());
        file
    }

    fn check(file: &[u8]) -> TiffResult<()> {
        check_claims(&mut Decoder::new(Cursor::new(file)).unwrap(), file)
    }

    /// Whether the claim is refused for its size, and by [`read_image`] too.
    fn is_too_large(file: &[u8]) -> bool {
        let is_refused = matches!(check(file), Err(TiffError::LimitsExceeded));
        if is_refused {
            let read = read_image(&mut Decoder::new(Cursor::new(file)).unwrap(), file);
            assert!(matches!(read, Err(TiffError::LimitsExceeded)));
        }
        is_refused
    }

    /// A row of a tile takes as much memory as its tags say, before one is read: up to
    /// what a whole image may take, and no more.
    #[test]
    fn a_tile_wider_than_an_image_may_be_large_is_refused() {
        let most = Limits::default().decoding_buffer_size as u32;
        for channels in [1, 4, 7] {
            let file = small_file(CompressionMethod::PackBits, channels, true);
            let sound = file.write(&vec![7; 20 * 40 * channels]);
            assert!(check(&sound).is_ok());
            let widest = most / channels as u32;
            for (width, is_wide) in [(widest, false), (widest + 1, true), (u32::MAX, true)] {
                let claim = with_tag(&sound, Tag::TileWidth, width);
                assert_eq!(is_too_large(&claim), is_wide, "{width} of {channels}");
            }
        }
        // Of one bit, eight pixels to a byte.
        let sound = small_file(CompressionMethod::None, 1, true).write(&[7; 20 * 40]);
        let sound = with_tag(&sound, Tag::BitsPerSample, 1);
        assert!(!is_too_large(&with_tag(
            &sound,
            Tag::TileWidth,
            u32::MAX / 2
        )));
        assert!(is_too_large(&with_tag(
            &sound,
            Tag::TileWidth,
            u32::MAX / 2 + 2
        )));
    }

    /// A JPEG in tables that come before every strip, and the rest of it.
    fn split_tables(jpeg: &[u8]) -> (Vec<u8>, Vec<u8>) {
        let (mut tables, mut rest) = (vec![0xFF, 0xD8], vec![0xFF, 0xD8]);
        let mut at = 2;
        while jpeg[at + 1] != 0xDA {
            let end = at + 2 + usize::from(u16::from_be_bytes([jpeg[at + 2], jpeg[at + 3]]));
            let is_table = matches!(jpeg[at + 1], 0xC4 | 0xDB);
            let part = if is_table { &mut tables } else { &mut rest };
            part.extend_from_slice(&jpeg[at..end]);
            at = end;
        }
        tables.extend([0xFF, 0xD9]);
        rest.extend_from_slice(&jpeg[at..]);
        (tables, rest)
    }

    /// One strip, the size of the image, which is that JPEG; and the tables.
    fn jpeg_file(size: (u32, u32), channels: usize, jpeg: &[u8], tables: &[u8]) -> Vec<u8> {
        jpeg_file_of(size, channels, jpeg, tables, false)
    }

    /// [`jpeg_file`], or one whose planes are strips of their own, all of them that JPEG.
    fn jpeg_file_of(
        size: (u32, u32),
        channels: usize,
        jpeg: &[u8],
        tables: &[u8],
        is_planar: bool,
    ) -> Vec<u8> {
        let mut file = b"II\x2a\0\0\0\0\0".to_vec();
        let mut place = |bytes: &[u8]| {
            file.extend_from_slice(bytes);
            (file.len() - bytes.len()) as u32
        };
        let (strip, tables_at) = (place(jpeg), place(tables));
        let bits = place(&[8u16.to_le_bytes(); 4].concat());
        let (planes, length) = if is_planar {
            (3, 0)
        } else {
            (1, jpeg.len() as u32)
        };
        let strips = place(&[strip.to_le_bytes(); 3].concat());
        let sizes = place(&[(jpeg.len() as u32).to_le_bytes(); 3].concat());
        let (strips, sizes) = if is_planar {
            (strips, sizes)
        } else {
            (strip, length)
        };
        let directory = place(&[]);
        let photometric = if channels == 1 { 1 } else { 2 };
        let bits = if channels == 1 { 8 } else { bits };
        let count = channels as u32;
        let mut tags = vec![
            (Tag::ImageWidth, Type::LONG, 1, size.0),
            (Tag::ImageLength, Type::LONG, 1, size.1),
            (Tag::BitsPerSample, Type::SHORT, count, bits),
            (Tag::Compression, Type::SHORT, 1, 7),
            (Tag::PhotometricInterpretation, Type::SHORT, 1, photometric),
            (Tag::StripOffsets, Type::LONG, planes, strips),
            (Tag::SamplesPerPixel, Type::SHORT, 1, count),
            (Tag::RowsPerStrip, Type::LONG, 1, size.1),
            (Tag::StripByteCounts, Type::LONG, planes, sizes),
            (
                Tag::PlanarConfiguration,
                Type::SHORT,
                1,
                1 + u32::from(is_planar),
            ),
        ];
        if !tables.is_empty() {
            let length = tables.len() as u32;
            tags.push((Tag::JPEGTables, Type::UNDEFINED, length, tables_at));
        }
        file[4..8].copy_from_slice(&directory.to_le_bytes());
        file.extend((tags.len() as u16).to_le_bytes());
        for (tag, kind, count, value) in tags {
            file.extend(tag.to_u16().to_le_bytes());
            file.extend(kind.to_u16().to_le_bytes());
            file.extend(count.to_le_bytes());
            file.extend(value.to_le_bytes());
        }
        file.extend([0; 4]);
        file
    }

    /// An image of `width` columns and 8 rows as a JPEG that says it has `size`.
    fn jpeg_that_says(size: (u16, u16), width: usize, channels: usize) -> Vec<u8> {
        let image: Vec<u8> = (0..8 * width * channels).map(|k| (k % 200) as u8).collect();
        let image = ViewBuffer::from_vec_with_shape(image, vec![8, width, channels]);
        let mut jpeg = ImageAdapter::encode_jpeg(&image, 90, ChromaResolution::Full).unwrap();
        let frame = jpeg.windows(2).position(|at| at == [0xFF, 0xC0]).unwrap();
        jpeg[frame + 5..frame + 7].copy_from_slice(&size.1.to_be_bytes());
        jpeg[frame + 7..frame + 9].copy_from_slice(&size.0.to_be_bytes());
        jpeg
    }

    /// Strips and tiles in JPEG, with tables of their own and without, are still what
    /// the crate reads.
    #[test]
    fn sound_jpeg_strips_and_tiles_decode_as_the_crate_does() {
        let mut random = random();
        let same = |file: &[u8]| {
            let decoder = || Decoder::new(Cursor::new(file)).unwrap();
            let bytes =
                |image: TiffResult<DecodingResult>| image.unwrap().as_buffer(0).as_bytes().to_vec();
            let theirs = bytes(decoder().read_image());
            assert_eq!(bytes(read_image(&mut decoder(), file)), theirs);
            theirs.len()
        };
        for channels in [1, 3, 4] {
            for is_tiled in [false, true] {
                let mut file = small_file(CompressionMethod::ModernJPEG, channels.min(3), is_tiled);
                (file.width, file.height) = (33 + random(60), 1 + random(60));
                let count = file.width * file.height * file.channels;
                let image: Vec<u8> = (0..count).map(|k| (k / 7 % 256) as u8).collect();
                assert_eq!(same(&file.write(&image)), count);
            }
        }
        for channels in [1, 3] {
            let jpeg = jpeg_that_says((40, 8), 40, channels);
            let (tables, rest) = split_tables(&jpeg);
            for file in [
                jpeg_file((40, 8), channels, &jpeg, &[]),
                jpeg_file((40, 8), channels, &rest, &tables),
                // More rows than the strip: the last one of a file can be whole.
                jpeg_file((40, 5), channels, &jpeg, &[]),
            ] {
                same(&file);
            }
        }
    }

    /// A JPEG in a strip is decoded at the size that it says itself, whatever the
    /// strip's. It may say so in the tables too.
    #[test]
    fn a_jpeg_strip_larger_than_an_image_may_be_is_refused() {
        let most = Limits::default().decoding_buffer_size;
        let width = 16384;
        let highest = (most / (3 * width)) as u16;
        for (height, is_high) in [
            (8, false),
            (highest, false),
            (highest + 1, true),
            (16384, true),
        ] {
            let jpeg = jpeg_that_says((width as u16, height), width, 3);
            let (tables, rest) = split_tables(&jpeg);
            // The frame header in the tables, none in the strip.
            let start = jpeg.windows(2).position(|at| at == [0xFF, 0xDA]).unwrap();
            let head = [&jpeg[..start], &[0xFF, 0xD9]].concat();
            let scan = [&[0xFF, 0xD8], &jpeg[start..]].concat();
            // Bytes that belong to no segment, which zune passes over.
            let odd = [&jpeg[..2], &[1, 2, 3], &jpeg[2..]].concat();
            for (strip, tables) in [
                (&jpeg, &vec![]),
                (&rest, &tables),
                (&scan, &head),
                (&odd, &vec![]),
                (&odd, &tables),
            ] {
                let file = jpeg_file((width as u32, 8), 3, strip, tables);
                assert_eq!(is_too_large(&file), is_high, "{height}");
                // It says that it goes on after the end of the file.
                let length = strip.len() as u32 + 1000;
                let file = with_tag(&file, Tag::StripByteCounts, length);
                assert_eq!(is_too_large(&file), is_high, "{height}");
            }
        }
    }

    /// What comes first counts, wherever it is: tables with a frame and a scan header, and
    /// a comment in them that goes on over the strip's own frame header.
    #[test]
    fn a_frame_header_in_the_tables_does_not_hide_behind_another() {
        let segment = |jpeg: &[u8], marker: u8| {
            let at = jpeg.windows(2).position(|at| at == [0xFF, marker]).unwrap();
            let length = usize::from(u16::from_be_bytes([jpeg[at + 2], jpeg[at + 3]]));
            at..at + 2 + length
        };
        let own = jpeg_that_says((40, 8), 40, 3);
        let large = jpeg_that_says((16384, 16384), 40, 3);
        let is_refused = |strip: &[u8], tables: &[u8]| {
            let file = jpeg_file((40, 8), 3, strip, tables);
            let read = read_image(&mut Decoder::new(Cursor::new(&file[..])).unwrap(), &file);
            let is_refused = check(&file).is_err();
            assert!(!is_refused || read.is_err());
            (is_refused, read.is_err())
        };
        assert_eq!(is_refused(&own, &[]), (false, false));

        let scan = segment(&large, 0xDA);
        let tables = [&large[..scan.end], &[0xFF, 0xD9]].concat();
        assert_eq!(is_refused(&own, &tables), (true, true));

        // The strip: its own frame header, which the comment covers, and then the other.
        let (small, frame) = (segment(&own, 0xC0), segment(&large, 0xC0));
        let covered = &own[small];
        let strip = [
            &own[..2],
            covered,
            &large[2..frame.start],
            &large[frame.start..],
        ]
        .concat();
        let length = (2 + covered.len()) as u16;
        let comment = [&[0xFF, 0xFE][..], &length.to_be_bytes()].concat();
        let tables = [&[0xFF, 0xD8], &comment[..], &[0xFF, 0xD9]].concat();
        assert_eq!(is_refused(&strip, &tables), (true, true));
        // Where nothing covers it there are two, which is for the crate to refuse.
        assert_eq!(is_refused(&strip, &[]), (false, true));
    }

    /// A JPEG whose rows are not as long as the strip's came out skewed.
    #[test]
    fn a_jpeg_strip_of_another_width_is_refused() {
        let is_inconsistent = |file: &[u8]| {
            let inconsistent = TiffFormatError::InconsistentSizesEncountered.to_string();
            let error = check(file).err().map(|error| error.to_string());
            assert!(error.iter().all(|error| error.contains(&inconsistent)));
            error.is_some()
        };
        for (size, channels, is_wrong) in [
            ((40, 8), 1, false),
            ((40, 100), 1, false),
            ((41, 8), 1, true),
            ((39, 8), 1, true),
            ((48, 8), 1, true),
            ((40, 0), 1, true),
            ((40, 8), 3, false),
            ((120, 8), 3, true),
        ] {
            let jpeg = jpeg_that_says(size, 40, channels);
            let file = jpeg_file((40, 8), channels, &jpeg, &[]);
            assert_eq!(is_inconsistent(&file), is_wrong, "{size:?} of {channels}");
        }
        // Each of several is held to it: the first, one between and the last.
        for is_tiled in [false, true] {
            let file = small_file(CompressionMethod::ModernJPEG, 1, is_tiled);
            let file = file.write(&[7; 20 * 40]);
            assert!(!is_inconsistent(&file));
            let frames = file.windows(2).enumerate();
            let frames = frames.filter(|(_, at)| *at == [0xFF, 0xC0]);
            assert_eq!(frames.clone().count(), 3);
            for (frame, _) in frames {
                let mut file = file.clone();
                file[frame + 8] += 8;
                assert!(is_inconsistent(&file));
            }
        }
        // As large as the largest image, which is allowed.
        let largest = jpeg_that_says((16384, 16384), 16384, 1);
        assert!(check(&jpeg_file((16384, 8), 1, &largest, &[])).is_ok());
        // With tables of their own, each plane is read behind those.
        let (tables, rest) = split_tables(&jpeg_that_says((40, 8), 40, 1));
        let file = jpeg_file_of((40, 8), 3, &rest, &tables, true);
        assert!(!is_inconsistent(&file));
        let (tables, rest) = split_tables(&jpeg_that_says((41, 8), 40, 1));
        let file = jpeg_file_of((40, 8), 3, &rest, &tables, true);
        assert!(is_inconsistent(&file));
        // Samples of 16 bits by the tag and of 8 by the JPEG: two came out as one, where
        // it has enough. A JPEG with 12 or 16 is the crate's to refuse.
        let jpeg = jpeg_that_says((40, 8), 40, 1);
        let frame = jpeg.windows(2).position(|at| at == [0xFF, 0xC0]).unwrap();
        for (tag, bits, is_wrong) in [
            (16, 8, true),
            (12, 8, true),
            (12, 12, false),
            (16, 16, false),
        ] {
            let mut jpeg = jpeg.clone();
            (jpeg[frame + 1], jpeg[frame + 4]) = (0xC1, bits);
            let file = with_tag(&jpeg_file((40, 4), 1, &jpeg, &[]), Tag::BitsPerSample, tag);
            assert_eq!(is_inconsistent(&file), is_wrong, "{tag} {bits}");
            assert!(read_image(&mut Decoder::new(Cursor::new(&file[..])).unwrap(), &file).is_err());
        }
        // Gray in a strip of RGB, and the other way round.
        let jpeg = |channels| jpeg_that_says((40, 8), 40, channels);
        assert!(is_inconsistent(&jpeg_file((40, 8), 3, &jpeg(1), &[])));
        assert!(is_inconsistent(&jpeg_file((40, 8), 1, &jpeg(3), &[])));
        // A plane has one component of the three.
        let planar = |channels| jpeg_file_of((40, 8), 3, &jpeg(channels), &[], true);
        assert!(!is_inconsistent(&planar(1)));
        assert!(is_inconsistent(&planar(3)));
    }

    /// The crate stops at a strip that says it has over 128 MiB, and at one whose header
    /// is damaged, so no strip after either is looked at: there can be many, each with
    /// the rest of the file.
    #[test]
    fn no_strip_is_read_that_the_crate_would_not_get_to() {
        let image = small_file(CompressionMethod::ModernJPEG, 1, false).write(&[7; 20 * 40]);
        let mut frames = image.windows(2).enumerate();
        let mut next = || frames.find(|(_, at)| *at == [0xFF, 0xC0]).unwrap().0;
        let (first, second) = (next(), next());
        let with = |changes: &[(usize, u8)]| {
            let mut file = image.clone();
            changes.iter().for_each(|&(at, byte)| file[at] = byte);
            file
        };
        // The second is 8 columns wider than the image, and the first of no known kind.
        let wider = (second + 8, image[second + 8] + 8);
        assert!(check(&with(&[wider])).is_err());
        let file = with(&[wider, (first + 1, 0xC5)]);
        assert!(check(&file).is_ok());
        assert!(read_image(&mut Decoder::new(Cursor::new(&file[..])).unwrap(), &file).is_err());

        let jpeg = jpeg_that_says((40, 8), 40, 1);
        let file = jpeg_file((40, 8), 1, &jpeg, &[]);
        let most = Limits::default().intermediate_buffer_size as u32;
        let says = |size| with_tag(&file, Tag::StripByteCounts, size);
        assert!(check(&says(most)).is_ok());
        assert!(is_too_large(&says(most + 1)));
        // Nor any of an image that is itself too large.
        let wide = jpeg_that_says((16384, 8), 16384, 1);
        let high = |height| jpeg_file((16384, height), 1, &wide, &[]);
        assert!(check(&high(16384)).is_ok());
        assert!(is_too_large(&high(16385)));
    }

    /// What is no JPEG at all is left for the crate to refuse.
    #[test]
    fn a_strip_without_a_frame_header_is_the_crates_to_refuse() {
        let jpeg = jpeg_that_says((40, 8), 40, 1);
        for strip in [&[][..], &[0xFF, 0xD8], &[7; 50], &jpeg[..30]] {
            let file = jpeg_file((40, 8), 1, strip, &[]);
            assert!(check(&file).is_ok());
            assert!(read_image(&mut Decoder::new(Cursor::new(&file[..])).unwrap(), &file).is_err());
        }
    }
}
