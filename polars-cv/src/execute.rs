//! Image decode and byte-sink encode helpers shared by graph execution.
//!
//! [`decode_image_bytes`] turns encoded image bytes into a `ViewBuffer`
//! (with the reduced JPEG/PNG decodes a node's [`DecodeHint`] and the
//! source's `decode_max_size` allow), and [`encode_sink`] encodes a buffer
//! for the byte sinks (`png`/`jpeg`/`webp`/`tiff`/`blob`).
//!
//! Every reduced decode checks `ImageAdapter::within_decode_budget` before it
//! allocates, and declines to the full decoder, which refuses what is over
//! the budget.

use polars::prelude::*;

use view_buffer::{ImageAdapter, PlannedDType, ViewBuffer};
use zune_jpeg::IdctScale;

use crate::formats::sink::Sink;
use crate::formats::source::{ChannelLayout, Source};
use crate::formats::Format as _;

/// What a node's leading steps let its image decode skip, settled once when
/// the graph compiles (`graph::compiled::compile`) and passed to every row's
/// [`decode_image_bytes`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DecodeHint {
    /// The rows a leading literal `crop` reads (its last row). A PNG decodes
    /// only those, bit-identical to their full decode on a sound file;
    /// damage below them is never read (`decode_from_plan="approximate"`).
    pub rows_needed: Option<u32>,
    /// With `rows_needed`: the columns that crop reads (its right edge). A
    /// PNG narrower than this decodes in full, so the crop's error names
    /// the image's own shape.
    pub cols_needed: u32,
    /// Approximate (`decode_from_plan="approximate"`): a leading literal
    /// `resize`'s `(width, height)`, as displayed. A JPEG decodes at the
    /// smallest IDCT scale whose output still covers both.
    pub scale_to: Option<(u32, u32)>,
    /// Approximate: the node starts with `grayscale` and the decode stays u8.
    /// A YCbCr JPEG decodes its luma (Y) channel alone, as `[H, W, 1]`, and
    /// at `scale_to`'s scale too when there is one.
    pub luma: bool,
}

/// How far a JPEG may be scaled down: the one choice of IDCT scale.
#[derive(Debug, Clone, Copy)]
enum JpegScale {
    /// `decode_max_size`: the long side stays `>= min(max_size, original)`.
    LongSide(u32),
    /// `decode_from_plan` before a resize: both stored sides stay `>=` these.
    Cover { width: u32, height: u32 },
}

/// The smallest IDCT scale whose output covers `width` x `height` on both
/// sides of a JPEG stored at `full` (`decode_from_plan`), or `None` when
/// only the full size does.
fn cover_scale(full: (usize, usize), width: u32, height: u32) -> Option<IdctScale> {
    [IdctScale::Eighth, IdctScale::Quarter, IdctScale::Half]
        .into_iter()
        .find(|scale| {
            scale.scaled(full.0) >= width as usize && scale.scaled(full.1) >= height as usize
        })
}

/// Whether `bytes` start with the JPEG SOI marker.
fn is_jpeg(bytes: &[u8]) -> bool {
    bytes.starts_with(&[0xFF, 0xD8])
}

/// Decode a JPEG at a reduced IDCT scale for `decode_max_size`: the
/// smallest of jpeg-decoder's factors (1/8, 1/4, 1/2) keeping the long side
/// `>= min(max_size, original)`.
///
/// Returns `None` for pixel formats the scaled path does not cover (16-bit,
/// CMYK, lossless), on any decode error, when the factor is 1, and when the
/// scaled decode would exceed the decode allocation budget
/// ([`long_side_decode_bytes`]): the caller falls back to the full decoder.
/// A factor of 1 has no work to skip, and this
/// decoder is not the full one: it is slower at full size (about 30%) and
/// its pixels differ. So a `max_size` the image already meets is the full
/// decode, byte for byte.
fn decode_jpeg_long_side(bytes: &[u8], max_size: u32) -> Option<ViewBuffer> {
    let mut decoder = jpeg_decoder::Decoder::new(std::io::Cursor::new(bytes));
    // The stored size, read before `scale` replaces it with the scaled one.
    decoder.read_info().ok()?;
    let full = decoder.info()?;
    let requested = max_size.min(u16::MAX as u32) as u16;
    let (width, height) = decoder.scale(requested, requested).ok()?;
    if (width, height) == (full.width, full.height) {
        return None;
    }
    // Before `decode` allocates anything: jpeg-decoder checks its own size
    // limit only after its planes are allocated and filled.
    if !ImageAdapter::within_decode_budget(long_side_decode_bytes(&full, width, height)?) {
        return None;
    }
    let pixels = decoder.decode().ok()?;
    let info = decoder.info()?;
    let (h, w) = (height as usize, width as usize);
    // Shapes mirror ImageAdapter::decode: grayscale is [H, W, 1].
    match info.pixel_format {
        jpeg_decoder::PixelFormat::L8 => {
            Some(ViewBuffer::from_vec_with_shape(pixels, vec![h, w, 1]))
        }
        jpeg_decoder::PixelFormat::RGB24 => {
            Some(ViewBuffer::from_vec_with_shape(pixels, vec![h, w, 3]))
        }
        _ => None,
    }
}

/// An upper bound on the bytes jpeg-decoder holds to decode the image `full`
/// describes at `width` x `height`, the size its `scale` chose; `None` for a
/// coding process the scaled path does not cover (lossless, which has no
/// IDCT to scale and decodes at full size).
///
/// What it allocates: one plane per component at the scaled size, the
/// interleaved output when there is more than one component (a single
/// component's plane is the output), and, for a progressive file, every
/// component's coefficients at the *full* size (64 `i16`s per 8x8 block,
/// i.e. two bytes per stored sample) whatever the scale.
fn long_side_decode_bytes(full: &jpeg_decoder::ImageInfo, width: u16, height: u16) -> Option<u64> {
    use jpeg_decoder::{CodingProcess, PixelFormat};
    let components: u64 = match full.pixel_format {
        PixelFormat::L8 | PixelFormat::L16 => 1,
        PixelFormat::RGB24 => 3,
        PixelFormat::CMYK32 => 4,
    };
    let scaled = u64::from(width) * u64::from(height) * components;
    let held = if components == 1 { scaled } else { scaled * 2 };
    let coefficients = match full.coding_process {
        CodingProcess::DctSequential => 0,
        CodingProcess::DctProgressive => {
            u64::from(full.width) * u64::from(full.height) * components * 2
        }
        CodingProcess::Lossless => return None,
    };
    Some(held + coefficients)
}

/// `decode_from_plan`'s JPEG decode: zune-jpeg (the decoder `image` decodes
/// every JPEG with, configured as it does) at the smallest IDCT scale
/// covering `cover` and, under `luma`, the Y channel alone, in one decode.
///
/// Only YCbCr and grayscale files: the colour models whose first component
/// is the luma and whose RGB output `image` also asks zune for. `None` when
/// that leaves nothing to skip (the full decode is this one, byte for
/// byte), on any decode error, for other colour models, and for an image
/// whose full decode exceeds its allocation budget
/// (`ImageAdapter::within_decode_budget`): the caller falls back to the full
/// decoder, which reports what it reports without the shortcut. A luma decode lands as `[H, W, 1]`: the shape
/// `ImageAdapter::decode` gives a gray JPEG, which `grayscale` maps exactly
/// as it maps the full decode's `[H, W, 3]` under either `keepdims` (`[H, W,
/// 1]` packed, or reshaped to `[H, W]`), so the node's output shape is the
/// full decode's.
fn decode_jpeg_planned(bytes: &[u8], cover: Option<(u32, u32)>, luma: bool) -> Option<ViewBuffer> {
    use zune_core::{bytestream::ZCursor, colorspace::ColorSpace, options::DecoderOptions};
    let options = DecoderOptions::default()
        .set_strict_mode(false)
        .set_max_width(usize::MAX)
        .set_max_height(usize::MAX);
    let mut decoder = zune_jpeg::JpegDecoder::new_with_options(ZCursor::new(bytes), options);
    decoder.decode_headers().ok()?;
    // The full decode's size against its budget: `image` lifts zune's own
    // size limits as these options do, and holds the RGB (or gray) output it
    // asks zune for to that budget instead.
    let (width, height) = decoder.dimensions()?;
    let full_channels: u64 = match decoder.input_colorspace()? {
        ColorSpace::Luma => 1,
        _ => 3,
    };
    if !ImageAdapter::within_decode_budget(
        (width as u64 * height as u64).saturating_mul(full_channels),
    ) {
        return None;
    }
    let (out, drops_chroma) = match decoder.input_colorspace()? {
        ColorSpace::YCbCr if luma => (ColorSpace::Luma, true),
        ColorSpace::YCbCr => (ColorSpace::RGB, false),
        ColorSpace::Luma => (ColorSpace::Luma, false),
        _ => return None,
    };
    let scale = cover
        .and_then(|(width, height)| cover_scale(decoder.dimensions()?, width, height))
        .unwrap_or(IdctScale::Full);
    if scale == IdctScale::Full && !drops_chroma {
        return None;
    }
    decoder.set_options(decoder.options().jpeg_set_out_colorspace(out));
    decoder.set_idct_scale(scale);
    let pixels = decoder.decode().ok()?;
    let (w, h) = decoder.dimensions()?;
    let channels = out.num_components();
    if pixels.len() != w * h * channels {
        return None;
    }
    let buf = ViewBuffer::from_vec_with_shape(pixels, vec![h, w, channels]);
    // The image spans `stored * block / 8` of the rounded-up output; a
    // partial last block's pixel is mostly padding, resampled away
    // (`stretch_decoded_region`). `width` x `height` is the stored size.
    let block = scale.block_size() as f64;
    let region = (width as f64 * block / 8.0, height as f64 * block / 8.0);
    Some(match region == (w as f64, h as f64) {
        true => buf,
        false => view_buffer::ops::stretch_decoded_region(buf, region),
    })
}

/// The decode a JPEG's leading steps allow in place of the full one, or
/// `None` for the full decode: not a JPEG, nothing to skip, or a file the
/// shortcut does not reproduce the shape of.
///
/// `decode_max_size` (`LongSide`) scales with jpeg-decoder;
/// `decode_from_plan`'s `Cover` and `luma` both go through zune-jpeg, which
/// does the two in one decode. The two options are refused together, so
/// `luma` is never set beside `LongSide`.
fn decode_jpeg_reduced(bytes: &[u8], scale: Option<JpegScale>, luma: bool) -> Option<ViewBuffer> {
    if !is_jpeg(bytes) {
        return None;
    }
    match scale {
        Some(JpegScale::LongSide(max_size)) => decode_jpeg_long_side(bytes, max_size),
        Some(JpegScale::Cover { width, height }) => {
            decode_jpeg_planned(bytes, Some((width, height)), luma)
        }
        None => decode_jpeg_planned(bytes, None, luma),
    }
}

/// Decode encoded image bytes (PNG/JPEG/TIFF/…) into a ViewBuffer, honouring
/// the source's decode-scale and dtype settings.
///
/// Reached for `image_bytes` sources, `file_path` sources once their bytes are
/// read, and `auto` sources routed to image bytes. The executor dispatches on
/// the (routed) `Source` before calling and passes it for its `dtype` and
/// `decode_max_size`. `blob`/`raw`
/// sources never reach it: they decode zero-copy via
/// `graph::decode::decode_binary_row`.
///
/// `hint` is what the node's leading steps let the decode skip
/// ([`DecodeHint`]): a PNG decodes only the rows a leading crop reads (not
/// with an orientation applied, where stored rows are not displayed rows),
/// and under `decode_from_plan="approximate"` a JPEG decodes scaled or as
/// luma.
pub fn decode_image_bytes(
    bytes: &[u8],
    source: &Source,
    hint: &DecodeHint,
) -> PolarsResult<ViewBuffer> {
    let tag = match source.applies_orientation() {
        true => ImageAdapter::orientation(bytes),
        false => None,
    };
    // How far a JPEG may scale down: an explicit assertion, or a leading
    // resize's target. The target is as displayed, so under a tag that
    // transposes (5..=8) its width is a stored height.
    let scale = match (source.decode_max_size(), hint.scale_to) {
        (Some(max_size), _) => Some(JpegScale::LongSide(max_size)),
        (None, Some((width, height))) => Some(match tag {
            Some(5..=8) => JpegScale::Cover {
                width: height,
                height: width,
            },
            _ => JpegScale::Cover { width, height },
        }),
        (None, None) => None,
    };
    let reduced = || decode_jpeg_reduced(bytes, scale, hint.luma);
    let partial = || {
        let rows = hint.rows_needed.filter(|_| !source.applies_orientation())?;
        ImageAdapter::decode_png_rows(bytes, rows as usize, hint.cols_needed as usize)
    };
    let buf = match reduced().or_else(partial) {
        Some(buf) => buf,
        None => ImageAdapter::decode(bytes)
            .map_err(|e| polars_err!(ComputeError: "Failed to decode image: {}", e))?,
    };
    // The file's orientation tag, when the source asks for the displayed
    // image: one step after either decoder, so a scaled decode (whose scale
    // was chosen from the stored size) is turned the same way.
    let buf = match tag {
        Some(tag) => ImageAdapter::oriented(buf, tag),
        None => buf,
    };
    // The channel layout the source asks for, after the turn (a view either
    // way), before the dtype cast.
    let buf = match source.channel_layout() {
        Some(ChannelLayout::Rgb) => ImageAdapter::to_rgb(buf)
            .map_err(|e| polars_err!(ComputeError: "channels=\"rgb\": {}", e))?,
        Some(ChannelLayout::Stored) | None => buf,
    };
    // If source spec declares an expected dtype, cast to it.
    // This is a no-op when the decoded dtype already matches.
    if let Some(target) = source.dtype() {
        if buf.dtype() != target {
            return Ok(buf.cast(target));
        }
    }
    Ok(buf)
}

/// Encode the result buffer to a binary sink format.
///
/// Handles the byte-producing sinks only: `png`/`jpeg`/`webp`/`tiff`/`blob`.
/// The other sink formats never reach this function — `tensor` is
/// encoded as zero-copy structs (`crate::output`) and `list`/`array` as typed
/// nested values, both directly in `graph::encode::encode_node_output` (the
/// sole caller).
pub fn encode_sink(buffer: &ViewBuffer, sink: &Sink) -> PolarsResult<Vec<u8>> {
    if let Sink::Blob = sink {
        // VIEW protocol: self-describing, so no codec precondition applies.
        return Ok(buffer.to_blob());
    }

    let Some(codec) = sink.image_codec() else {
        return Err(polars_err!(ComputeError: "the '{}' sink is not a byte encoding", sink.name()));
    };

    // The same check the planner ran before publishing this query's schema
    // (`dtype_for_output`). Reaching a failure here means the planner had less
    // information than we do now — a source whose dtype was still "auto", or a
    // shape only the data could settle — not that the two disagree.
    codec
        .check_shape(
            PlannedDType::Known(buffer.dtype()),
            Some(buffer.shape()),
            None,
        )
        .map_err(|msg| polars_err!(ComputeError: "{}", msg))?;

    // Each codec's settings are its sink's fields.
    let encoded = match sink {
        Sink::Png => ImageAdapter::encode(buffer, image::ImageFormat::Png),
        Sink::Jpeg { quality } => ImageAdapter::encode_jpeg(buffer, quality.get()),
        Sink::WebP => ImageAdapter::encode(buffer, image::ImageFormat::WebP),
        Sink::Tiff => ImageAdapter::encode_tiff(buffer),
        Sink::Array { .. } | Sink::Blob | Sink::List | Sink::Long { .. } | Sink::Tensor { .. } => {
            unreachable!("only an image sink has a codec")
        }
    };
    encoded.map_err(|e| polars_err!(ComputeError: "Failed to encode {}: {}", codec.name(), e))
}

#[cfg(test)]
mod tests {
    use super::{cover_scale, decode_jpeg_long_side, long_side_decode_bytes};
    use view_buffer::{ImageAdapter, ViewBuffer};
    use zune_jpeg::IdctScale;

    /// A small baseline JPEG whose frame header claims `width` x `height`.
    fn jpeg_claiming(width: u16, height: u16) -> Vec<u8> {
        let image = ViewBuffer::from_vec_with_shape(vec![128u8; 16 * 16 * 3], vec![16, 16, 3]);
        let mut bytes = ImageAdapter::encode_jpeg(&image, 90).unwrap();
        let sof = bytes.windows(2).position(|m| m == [0xFF, 0xC0]).unwrap();
        bytes[sof + 5..sof + 7].copy_from_slice(&height.to_be_bytes());
        bytes[sof + 7..sof + 9].copy_from_slice(&width.to_be_bytes());
        bytes
    }

    /// `decode_max_size` over a header claiming 30000 x 30000: the 1/2-scale
    /// decode is 15000 x 15000 x 3 (675 MB, over the decode budget), so the
    /// scaled path declines before jpeg-decoder allocates its planes and
    /// output. It used to run the decode: jpeg-decoder checks its own size
    /// limit only after allocating.
    #[test]
    fn a_scaled_jpeg_decode_over_the_budget_allocates_nothing() {
        let bytes = jpeg_claiming(30000, 30000);
        let (decoded, large) =
            crate::test_alloc::large_allocations(64 << 20, || decode_jpeg_long_side(&bytes, 15000));
        assert!(decoded.is_none(), "a decode over the budget was returned");
        assert_eq!(large, 0, "{large} allocations of 64 MiB or more");
    }

    /// The same file at a scale within the budget is still the scaled
    /// path's to decode (1/8: 3750 x 3750 x 3 is 42 MB, twice held).
    #[test]
    fn a_scaled_jpeg_decode_within_the_budget_is_not_declined() {
        let info = |coding_process| jpeg_decoder::ImageInfo {
            width: 30000,
            height: 30000,
            pixel_format: jpeg_decoder::PixelFormat::RGB24,
            coding_process,
        };
        let sequential = info(jpeg_decoder::CodingProcess::DctSequential);
        let bytes = long_side_decode_bytes(&sequential, 3750, 3750).unwrap();
        assert_eq!(bytes, 3750 * 3750 * 3 * 2);
        assert!(ImageAdapter::within_decode_budget(bytes));
        // A progressive file's coefficients are held at the full size
        // whatever the scale: 30000 x 30000 x 3 samples of two bytes.
        let progressive = info(jpeg_decoder::CodingProcess::DctProgressive);
        let bytes = long_side_decode_bytes(&progressive, 3750, 3750).unwrap();
        assert_eq!(bytes, 3750 * 3750 * 3 * 2 + 30000 * 30000 * 3 * 2);
        assert!(!ImageAdapter::within_decode_budget(bytes));
        // Lossless has no IDCT to scale.
        let lossless = info(jpeg_decoder::CodingProcess::Lossless);
        assert_eq!(long_side_decode_bytes(&lossless, 3750, 3750), None);
    }

    /// The decoded size `cover_scale` picks for a JPEG stored at `full`.
    fn cover_size(full: (usize, usize), width: u32, height: u32) -> Option<(usize, usize)> {
        cover_scale(full, width, height).map(|s| (s.scaled(full.0), s.scaled(full.1)))
    }

    /// `decode_from_plan` covers the target on *both* sides; `decode_max_size`'s
    /// rule needs only one.
    #[test]
    fn a_cover_scale_keeps_both_sides_at_least_the_target() {
        // 1600x1200 -> 224x224: 1/4 (400x300); 1/8 (200x150) is too small.
        assert_eq!(cover_size((1600, 1200), 224, 224), Some((400, 300)));
        assert_eq!(
            cover_scale((1600, 1200), 224, 224),
            Some(IdctScale::Quarter)
        );
        // A wide target the long side alone would accept at 1/8 (200 >= 150)
        // but whose short side then falls short (150 < 160): 1/4.
        assert_eq!(cover_size((1600, 1200), 150, 160), Some((400, 300)));
        // Odd sizes round up, as the decoder does: 1001/8 is 126.
        assert_eq!(cover_size((1001, 1001), 126, 126), Some((126, 126)));
        // Nothing smaller than full size covers it.
        assert_eq!(cover_size((400, 300), 224, 224), None);
    }
}
