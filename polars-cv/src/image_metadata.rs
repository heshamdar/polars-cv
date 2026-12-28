//! Header-only image metadata extraction.
//!
//! Provides Polars expression functions that extract width, height, channels,
//! and dtype from image binary data without performing a full decode. Supports
//! both the image formats the workspace's `image` features decode, via the
//! `image` crate's header-only reader (a JPEG's via the engine's `Jpeg`), and
//! the VIEW binary protocol via direct header parsing.

use image::ImageDecoder;
use polars::prelude::*;
use pyo3_polars::derive::polars_expr;
use std::io::Cursor;

use crate::fetch::NoHeader;
use view_buffer::interop::image::ExifCutOff;
use view_buffer::protocol::{u8_to_dtype, HEADER_SIZE, MAGIC_BYTES};
use view_buffer::DType as VbDType;
use view_buffer::Jpeg;

/// Parsed metadata from an image or VIEW blob header.
#[cfg_attr(test, derive(Debug, PartialEq))]
struct ImageMeta {
    width: u32,
    height: u32,
    /// `None` when the colour type was not recognised. Dimensions are read
    /// from the header before the colour type is consulted and stay valid,
    /// so an unknown colour type nulls these two fields only.
    channels: Option<u32>,
    dtype: Option<&'static str>,
    /// The file's orientation tag (1..=8): read only when asked for
    /// (`image_info`), `None` when absent, invalid, or the bytes are a VIEW
    /// blob, which has none.
    orientation: Option<u8>,
}

/// Try to extract metadata from VIEW protocol header (first 64 bytes).
fn try_view_header(bytes: &[u8]) -> Option<ImageMeta> {
    if bytes.len() < HEADER_SIZE || bytes[..4] != MAGIC_BYTES {
        return None;
    }
    let dtype_code = bytes[6];
    let rank = bytes[7] as usize;
    let dt = u8_to_dtype(dtype_code)?;
    let dtype_str = dt.numpy_name();

    // Shape dimensions are stored after the 64-byte header, each as u64 LE
    let shape_start = HEADER_SIZE;
    let shape_bytes_needed = shape_start + rank * 8;
    if bytes.len() < shape_bytes_needed {
        return None;
    }

    let mut shape = Vec::with_capacity(rank);
    for i in 0..rank {
        let offset = shape_start + i * 8;
        let dim = u64::from_le_bytes(bytes[offset..offset + 8].try_into().ok()?) as u32;
        shape.push(dim);
    }

    // Deliberately *not* `ImageCodec::channels_from_shape`, which the sink
    // contract's two halves share. That one answers "what may this be encoded
    // as", so a rank outside 2/3 has no channel count and it says so with
    // `None`, leaving the rank check to do the rejecting.
    //
    // This answers `.cv.width()`/`height()`/`channels()` for whatever buffer is
    // in the column, including ranks no encoder accepts, and its callers need a
    // number rather than a maybe. So it interprets every rank: a 1-D buffer is
    // one row of pixels, a rank-4+ buffer is described by its leading three
    // dimensions. Merging the two would force one of them to lie.
    let (height, width, channels) = match shape.len() {
        0 => (0, 0, 0),
        1 => (1, shape[0], 1),
        2 => (shape[0], shape[1], 1),
        _ => (shape[0], shape[1], shape[2]),
    };

    Some(ImageMeta {
        width,
        height,
        channels: Some(channels),
        dtype: Some(dtype_str),
        orientation: None,
    })
}

/// Try to extract metadata from an encoded image's headers: a JPEG's through
/// the engine's own reader, any other format's through the `image` crate.
/// [`NoHeader::Unfinished`] too when `bytes` are not the `whole` file and the rest
/// of it could change the answer.
fn try_image_header(
    bytes: &[u8],
    whole: bool,
    with_orientation: bool,
) -> Result<ImageMeta, NoHeader> {
    /// Bytes that tell the format: what `with_guessed_format` looks at, and more
    /// than the marks of a JPEG and a VIEW blob.
    const SIGNATURE: usize = 16;
    if Jpeg::is_jpeg(bytes) {
        let jpeg = Jpeg::open(bytes).map_err(|_| NoHeader::Unfinished)?;
        let (width, height) = jpeg.size();
        return Ok(ImageMeta {
            width: width as u32,
            height: height as u32,
            channels: Some(jpeg.channels() as u32),
            dtype: Some(VbDType::U8.numpy_name()),
            orientation: match with_orientation {
                true => jpeg.orientation(),
                false => None,
            },
        });
    }
    let mut cursor = Cursor::new(bytes);
    let reader = image::ImageReader::new(&mut cursor)
        .with_guessed_format()
        .map_err(|_| NoHeader::Unfinished)?;

    let format = reader.format().ok_or(match bytes.len() {
        ..SIGNATURE => NoHeader::Unfinished,
        _ => NoHeader::Unknown,
    })?;

    let mut decoder = reader.into_decoder().map_err(|_| NoHeader::Unfinished)?;
    let (width, height) = decoder.dimensions();
    let color = decoder.color_type();

    // Channel count and dtype are two facts about one colour type, so they are
    // read in one match: splitting them let the two arms disagree about which
    // variants they covered, and each carried its own `_` guess (1 channel,
    // "uint8") for the ones it did not. `image::ColorType` is `#[non_exhaustive]`,
    // so a catch-all is mandatory — but an unrecognised colour type means we do
    // not know these two facts, and `None` says that. Reporting a confident
    // "uint8"/1-channel answer for a format we failed to recognise is worse
    // than a null: it is indistinguishable from a real greyscale image.
    //
    // Only these two are nulled. `width`/`height` come off the header above,
    // before the colour type is consulted, and are equally valid whether or
    // not we recognise it — failing them too would make a future `image`
    // release that adds a variant silently regress `.cv.width()`/`.cv.height()`
    // on files whose dimensions we read perfectly well.
    let channels_and_dtype = match color {
        image::ColorType::L8 => Some((1, VbDType::U8)),
        image::ColorType::L16 => Some((1, VbDType::U16)),
        image::ColorType::La8 => Some((2, VbDType::U8)),
        image::ColorType::La16 => Some((2, VbDType::U16)),
        image::ColorType::Rgb8 => Some((3, VbDType::U8)),
        image::ColorType::Rgb16 => Some((3, VbDType::U16)),
        image::ColorType::Rgb32F => Some((3, VbDType::F32)),
        image::ColorType::Rgba8 => Some((4, VbDType::U8)),
        image::ColorType::Rgba16 => Some((4, VbDType::U16)),
        image::ColorType::Rgba32F => Some((4, VbDType::F32)),
        _ => None,
    };

    // The tag, through the engine's one reader of it (the decode's): a TIFF's
    // own tag, any other format's EXIF block, from this same decoder.
    let orientation = match (with_orientation, format) {
        (false, _) => None,
        (true, image::ImageFormat::Tiff) => view_buffer::ImageAdapter::tiff_orientation(bytes),
        (true, _) => match view_buffer::ImageAdapter::exif_orientation_of(&mut decoder) {
            Ok(tag) => tag,
            // A WebP keeps the block behind its pixels. Cut off by the end of
            // the file itself, it is a malformed one: no tag.
            Err(ExifCutOff) if whole => None,
            Err(ExifCutOff) => return Err(NoHeader::Unfinished),
        },
    };

    // The headers of PNM and Radiance files are text, and their decoders take
    // the end of the bytes for the end of a number. So an answer that took the
    // last byte of a file's beginning is not one yet. (Other formats must not be
    // asked: a decoder may read ahead of its header, as that of a GIF does.)
    drop(decoder);
    let is_text = matches!(format, image::ImageFormat::Pnm | image::ImageFormat::Hdr);
    if !whole && is_text && cursor.position() >= bytes.len() as u64 {
        return Err(NoHeader::Unfinished);
    }

    Ok(ImageMeta {
        width,
        height,
        channels: channels_and_dtype.map(|(c, _)| c),
        dtype: channels_and_dtype.map(|(_, d)| d.numpy_name()),
        orientation,
    })
}

/// Extract metadata by trying VIEW protocol first, then image format, from
/// the `whole` file or its leading bytes.
///
/// `with_orientation` also reads the orientation tag: only `image_info`
/// reports it, so only it asks.
fn extract_metadata(
    bytes: &[u8],
    whole: bool,
    with_orientation: bool,
) -> Result<ImageMeta, NoHeader> {
    try_view_header(bytes).map_or_else(|| try_image_header(bytes, whole, with_orientation), Ok)
}

/// Static kwargs of the metadata functions: how to reach a *path* column's
/// files, exactly as `.cv.read_bytes()` takes them. Closed, and refused on a
/// binary column, where there is no path for them to apply to.
#[derive(Debug, Default, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MetaKwargs {
    #[serde(default)]
    cloud_options: Option<std::collections::HashMap<String, String>>,
    #[serde(default)]
    on_error: Option<String>,
    #[serde(default)]
    allowed_roots: Option<Vec<String>>,
}

/// Refuse a column that holds neither image bytes nor paths.
fn metadata_column(dtype: &DataType) -> PolarsResult<()> {
    polars_ensure!(
        matches!(dtype, DataType::Binary | DataType::String | DataType::Null),
        ComputeError:
        "image metadata is read from a Binary column of image bytes or a String column \
         of paths, got {}",
        dtype
    );
    Ok(())
}

/// Each row's header metadata: from the bytes of a `Binary` column, or from
/// the files a `String` column of paths names — read only as far as the
/// header needs ([`crate::fetch::Fetcher::header`]). `None` for a null row, an
/// unrecognised format, or (with `on_error="null"`) an unreadable path.
fn metas(
    inputs: &[Series],
    kwargs: &MetaKwargs,
    name: &str,
    with_orientation: bool,
) -> PolarsResult<Vec<Option<ImageMeta>>> {
    let extract = |bytes: &[u8], whole: bool| extract_metadata(bytes, whole, with_orientation);
    let input = &inputs[0];
    match input.dtype() {
        DataType::Binary => {
            if kwargs.cloud_options.is_some()
                || kwargs.on_error.is_some()
                || kwargs.allowed_roots.is_some()
            {
                polars_bail!(ComputeError:
                    "{}: cloud_options, on_error and allowed_roots apply to a path \
                     column; this column holds bytes",
                    name
                );
            }
            Ok(input
                .binary()?
                .iter()
                .map(|b| b.and_then(|bytes| extract(bytes, true).ok()))
                .collect())
        }
        DataType::String | DataType::Null => {
            // Before the data is looked at, so a missing sandbox is the call's
            // error whatever the column holds, and under every `on_error`.
            let policy = crate::fetch::PathPolicy::resolve(kwargs.allowed_roots.as_deref())
                .map_err(|e| polars_err!(ComputeError: "{}: {}", name, e))?;
            if input.dtype() == &DataType::Null {
                return Ok((0..input.len()).map(|_| None).collect());
            }
            let ca = input.str()?;
            let null_on_error =
                crate::fetch::parse_on_error(kwargs.on_error.as_deref().unwrap_or("raise"), name)?;
            let options = kwargs
                .cloud_options
                .as_ref()
                .map(crate::cloud::CloudOptions::from_map)
                .transpose()
                .map_err(|e| polars_err!(ComputeError: "{}: {}", name, e))?;
            let fetcher = crate::fetch::HeaderFetcher::new(ca, options.as_ref(), &policy);
            // Each local row opens and reads its file, so the rows are split
            // over the plugin's pool as a pipeline's are; in one thread a
            // path column's header ran at one file open at a time.
            let parts = crate::row_split::run_split(ca.len(), |_, range| {
                range
                    .map(|row| match fetcher.header(row, extract) {
                        Ok(meta) => Ok(meta),
                        Err(_) if null_on_error => Ok(None),
                        Err(e) => Err(polars_err!(ComputeError: "{}: {}", name, e)),
                    })
                    .collect::<PolarsResult<Vec<_>>>()
            });
            let mut rows = Vec::with_capacity(ca.len());
            for part in parts {
                rows.extend(part?);
            }
            Ok(rows)
        }
        other => Err(metadata_column(other).expect_err("neither bytes nor paths")),
    }
}

/// A size column, as `Int64`.
///
/// Signed, not `UInt32`, because the first thing done with an image's size is
/// arithmetic: `width() - 32` on a 31-wide image is -1, which an op parameter
/// refuses as negative. In `UInt32` polars wrapped it to 4294967295 before
/// polars-cv saw it, and the error named a window of ~2^32 instead.
fn size_column(
    inputs: &[Series],
    kwargs: MetaKwargs,
    name: &'static str,
    field: impl Fn(&ImageMeta) -> Option<u32>,
) -> PolarsResult<Series> {
    let out: Int64Chunked = metas(inputs, &kwargs, name, false)?
        .iter()
        .map(|m| m.as_ref().and_then(&field).map(i64::from))
        .collect();
    Ok(out.with_name(inputs[0].name().clone()).into_series())
}

/// Image width (header-only, no full decode).
#[polars_expr(output_type_func=size_output)]
fn image_width(inputs: &[Series], kwargs: MetaKwargs) -> PolarsResult<Series> {
    size_column(inputs, kwargs, "width()", |m| Some(m.width))
}

/// Image height (header-only, no full decode).
#[polars_expr(output_type_func=size_output)]
fn image_height(inputs: &[Series], kwargs: MetaKwargs) -> PolarsResult<Series> {
    size_column(inputs, kwargs, "height()", |m| Some(m.height))
}

/// Image channel count (header-only, no full decode).
#[polars_expr(output_type_func=size_output)]
fn image_channels(inputs: &[Series], kwargs: MetaKwargs) -> PolarsResult<Series> {
    size_column(inputs, kwargs, "channels()", |m| m.channels)
}

/// Image element dtype (header-only, no full decode).
#[polars_expr(output_type_func=dtype_output)]
fn image_dtype(inputs: &[Series], kwargs: MetaKwargs) -> PolarsResult<Series> {
    let out: StringChunked = metas(inputs, &kwargs, "image_dtype()", false)?
        .iter()
        .map(|m| m.as_ref().and_then(|m| m.dtype))
        .collect();
    Ok(out.with_name(inputs[0].name().clone()).into_series())
}

/// The fields of `image_info`, in order: the four metadata functions' values.
fn image_info_fields() -> Vec<Field> {
    vec![
        Field::new(PlSmallStr::from_static("width"), DataType::Int64),
        Field::new(PlSmallStr::from_static("height"), DataType::Int64),
        Field::new(PlSmallStr::from_static("channels"), DataType::Int64),
        Field::new(PlSmallStr::from_static("dtype"), DataType::String),
        Field::new(PlSmallStr::from_static("orientation"), DataType::Int64),
    ]
}

/// The output field of a metadata function: named for its column, which is
/// refused as the query is planned if it holds neither bytes nor paths.
fn output(fields: &[Field], dtype: DataType) -> PolarsResult<Field> {
    metadata_column(fields[0].dtype())?;
    Ok(Field::new(fields[0].name().clone(), dtype))
}
fn size_output(fields: &[Field]) -> PolarsResult<Field> {
    output(fields, DataType::Int64)
}
fn dtype_output(fields: &[Field]) -> PolarsResult<Field> {
    output(fields, DataType::String)
}
fn info_output(fields: &[Field]) -> PolarsResult<Field> {
    output(fields, DataType::Struct(image_info_fields()))
}

/// Width, height, channels, dtype and the orientation tag from one header
/// read per row. Width and height are the stored ones, whatever the tag.
#[polars_expr(output_type_func=info_output)]
fn image_info(inputs: &[Series], kwargs: MetaKwargs) -> PolarsResult<Series> {
    let metas = metas(inputs, &kwargs, "image_info()", true)?;
    let [w, h, c, d, o] =
        ["width", "height", "channels", "dtype", "orientation"].map(PlSmallStr::from_static);
    let size = |f: fn(&ImageMeta) -> Option<u32>| -> Int64Chunked {
        metas
            .iter()
            .map(|m| m.as_ref().and_then(f).map(i64::from))
            .collect()
    };
    let width = size(|m| Some(m.width));
    let height = size(|m| Some(m.height));
    let channels = size(|m| m.channels);
    let orientation = size(|m| m.orientation.map(u32::from));
    let dtype: StringChunked = metas
        .iter()
        .map(|m| m.as_ref().and_then(|m| m.dtype))
        .collect();
    let fields = [
        width.with_name(w).into_series(),
        height.with_name(h).into_series(),
        channels.with_name(c).into_series(),
        dtype.with_name(d).into_series(),
        orientation.with_name(o).into_series(),
    ];
    let mut out = StructChunked::from_series(inputs[0].name().clone(), metas.len(), fields.iter())?;
    if metas.iter().any(Option::is_none) {
        let validity: polars_arrow::bitmap::Bitmap = metas.iter().map(Option::is_some).collect();
        out = out.with_outer_validity(Some(validity));
    }
    Ok(out.into_series())
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::ImageEncoder;

    /// A path is parsed from its file's beginning, so no beginning may give an
    /// answer that the whole file does not: over every length of a file per
    /// format, and of three with an orientation tag.
    #[test]
    fn no_beginning_of_a_file_gives_another_answer() {
        let samples = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/formats");
        let mut files: Vec<(String, Vec<u8>)> = std::fs::read_dir(samples)
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .filter(|path| path.file_stem().is_some_and(|stem| stem == "sample"))
            .map(|path| (path.display().to_string(), std::fs::read(&path).unwrap()))
            .collect();
        assert_eq!(files.len(), 13, "a sample of every format");
        // A big-endian block with one entry: orientation (0x112), a short, 6.
        let exif = b"MM\0*\0\0\0\x08\0\x01\x01\x12\0\x03\0\0\0\x01\0\x06\0\0\0\0\0\0";
        fn encode(mut to: impl ImageEncoder, exif: &[u8]) {
            to.set_exif_metadata(exif.to_vec()).unwrap();
            to.write_image(&[7; 12], 2, 2, image::ExtendedColorType::Rgb8)
                .unwrap();
        }
        let (mut webp, mut png, mut jpeg) = (vec![], vec![], vec![]);
        encode(
            image::codecs::webp::WebPEncoder::new_lossless(&mut webp),
            exif,
        );
        encode(image::codecs::png::PngEncoder::new(&mut png), exif);
        encode(image::codecs::jpeg::JpegEncoder::new(&mut jpeg), exif);
        for (name, file) in [("webp", webp), ("png", png), ("jpeg", jpeg)] {
            let tag = extract_metadata(&file, true, true).unwrap().orientation;
            assert_eq!(tag, Some(6), "{name}");
            files.push((format!("{name} with a tag"), file));
        }

        // `image_info()` asks for the tag, `width()` and the others do not.
        for (name, file) in files {
            for with_tag in [true, false] {
                let whole = extract_metadata(&file, true, with_tag);
                assert!(whole.is_ok(), "{name}");
                let mut answers = 0;
                for n in 0..file.len() {
                    let part = extract_metadata(&file[..n], false, with_tag);
                    assert!(
                        part == Err(NoHeader::Unfinished) || part == whole,
                        "{name}: {n} of {} bytes give {part:?}, all of them {whole:?}",
                        file.len()
                    );
                    answers += usize::from(part.is_ok());
                }
                // Or the file would be read to its end for its header. A WebP
                // with a tag is: it keeps the tag there.
                assert!(answers > 0 || name == "webp with a tag", "{name}");
            }
        }
    }

    /// The beginning of a file that is no image says so, or the file, however
    /// large, would be read to its end for a header.
    #[test]
    fn the_beginning_of_no_image_is_enough() {
        let video = [&b"\0\0\0\x20ftypisom"[..], &[7; 100]].concat();
        for bytes in [&video[..], &[0; 100], b"a page of text, not an image"] {
            let answer = extract_metadata(bytes, false, true);
            assert_eq!(answer, Err(NoHeader::Unknown), "{bytes:?}");
        }
    }
}
