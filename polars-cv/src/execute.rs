//! Image decode and byte-sink encode helpers shared by graph execution.
//!
//! [`decode_image_bytes`] turns encoded image bytes into a `ViewBuffer`
//! (with the reduced JPEG/PNG decodes a node's [`DecodeHint`] and the
//! source's `decode_max_size` allow, or the part of the image that the row's
//! crops read), and [`encode_sink`] encodes a buffer for the byte sinks
//! (`png`/`jpeg`/`webp`/`tiff`/`blob`).
//!
//! Every reduced decode checks `ImageAdapter::within_decode_budget` before it
//! allocates, and declines to the full decoder, which refuses what is over
//! the budget.

use std::ops::Range;

use polars::prelude::*;

use view_buffer::{ImageAdapter, Jpeg, JpegScale, PlannedDType, ViewBuffer};

use crate::formats::sink::Sink;
use crate::formats::source::{ChannelLayout, DecodeFromPlan, Source};
use crate::formats::Format as _;
use crate::row_split::Idle;

/// What a node's leading steps let its image decode approximate
/// (`decode_from_plan="approximate"`), settled once when the graph compiles
/// (`graph::compiled::compile`) and passed to every row's
/// [`decode_image_bytes`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DecodeHint {
    /// A leading literal `resize`'s `(width, height)`, as displayed. A JPEG
    /// decodes at the smallest IDCT scale whose output still covers both.
    pub scale_to: Option<(u32, u32)>,
    /// The node starts with `grayscale` and the decode stays u8. A YCbCr JPEG
    /// decodes its luma (Y) channel alone, as `[H, W, 1]`, and at
    /// `scale_to`'s scale too when there is one.
    pub luma: bool,
}

/// Which rows and columns of an image a row's steps read, given the shape it
/// decodes to (`[H, W, C]`, as displayed); `None` for all of it.
pub type Reads<'a> = &'a dyn Fn(&[usize]) -> Option<[Range<usize>; 2]>;

/// Where a part of an image lies: its first row and column, and the image's
/// shape.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Place {
    pub origin: [usize; 2],
    pub shape: [usize; 3],
}

/// A decoded image, or a part of it that holds what the row's steps read.
pub struct Decoded {
    pub pixels: ViewBuffer,
    /// Where they lie in the image; `None` when they are all of it.
    pub place: Option<Place>,
}

/// How far a JPEG may be scaled down.
#[derive(Debug, Clone, Copy)]
enum ScaleRule {
    /// `decode_max_size`: the long side stays `>= min(max_size, original)`.
    LongSide(u32),
    /// `decode_from_plan` before a resize: both stored sides stay `>=` these.
    Cover { width: u32, height: u32 },
}

impl ScaleRule {
    /// The one choice of IDCT scale: the smallest that keeps the rule for a
    /// JPEG stored at `(width, height)`, or `None` when only the full size
    /// does.
    fn scale(self, (width, height): (usize, usize)) -> Option<JpegScale> {
        [JpegScale::Eighth, JpegScale::Quarter, JpegScale::Half]
            .into_iter()
            .find(|scale| {
                let covers = |side: usize, target: u32| {
                    side.div_ceil(scale.denominator()) >= target as usize
                };
                match self {
                    Self::LongSide(max_size) => covers(width.max(height), max_size),
                    Self::Cover {
                        width: target_w,
                        height: target_h,
                    } => covers(width, target_w) && covers(height, target_h),
                }
            })
    }
}

/// The scale a JPEG's `rule` gives, and whether it and `luma` (its Y channel
/// alone, for a leading `grayscale`) allow a decode that is not the full one.
/// `None` where they do not: when that leaves nothing to skip, and when it
/// would exceed the decode budget.
///
/// `decode_max_size` asks for the reduced image, so what is held to the
/// budget is the reduced decode, unless the full one is within it: that holds
/// more of everything (the same coefficients, a larger output).
/// `decode_from_plan` is a shortcut to the result of the full decode, so that
/// is: an image too large for it is refused with and without the shortcut.
fn reduced_scale(jpeg: &Jpeg, rule: Option<ScaleRule>, luma: bool) -> Option<Option<JpegScale>> {
    let scale = rule.and_then(|rule| rule.scale(jpeg.size()));
    if scale.is_none() && !(luma && jpeg.has_plain_luma()) {
        return None;
    }
    let within_budget = jpeg.full_size_within_budget()
        || match (rule, scale) {
            (Some(ScaleRule::LongSide(_)), Some(scale)) => {
                ImageAdapter::within_decode_budget(jpeg.scaled_bytes(scale)?)
            }
            _ => false,
        };
    within_budget.then_some(scale)
}

/// The decode [`reduced_scale`] allows in place of the full one, or `None` for
/// the full decode: where it allows none, and on any decode error, which the
/// full decode then reports.
///
/// A luma decode lands as `[H, W, 1]`: the shape a gray JPEG decodes to,
/// which `grayscale` maps exactly as it maps the full decode's `[H, W, 3]`
/// under either `keepdims` (`[H, W, 1]` packed, or reshaped to `[H, W]`), so
/// the node's output shape is the full decode's.
fn decode_jpeg_reduced(jpeg: Jpeg, rule: Option<ScaleRule>, luma: bool) -> Option<ViewBuffer> {
    let (width, height) = jpeg.size();
    let scale = reduced_scale(&jpeg, rule, luma)?;
    let buf = jpeg.decode_reduced(scale, luma, &Idle).ok()?;
    let (Some(ScaleRule::Cover { .. }), Some(scale)) = (rule, scale) else {
        return Some(buf);
    };
    // The image spans `stored / denominator` of the rounded-up output; a
    // partial last block's pixel is mostly padding, resampled away
    // (`stretch_decoded_region`).
    let span = |side: usize| side as f64 / scale.denominator() as f64;
    let region = (span(width), span(height));
    Some(
        match region == (buf.shape()[1] as f64, buf.shape()[0] as f64) {
            true => buf,
            false => view_buffer::ops::stretch_decoded_region(buf, region),
        },
    )
}

/// The part of a JPEG that the row's steps read, of the image its `rule` (a
/// `decode_max_size`) gives. `None` for a whole decode: where they read all
/// of it or are refused, or it is over the decode budget, and for a file only
/// that does for ([`Jpeg::decode_window`]).
fn decode_jpeg_part(
    jpeg: &mut Jpeg,
    source: &Source,
    rule: Option<ScaleRule>,
    tag: Option<u8>,
    reads: Reads<'_>,
) -> Option<(ViewBuffer, Place)> {
    if !Jpeg::decodes_windows() {
        return None;
    }
    let scale = match rule {
        // A leading resize reads the whole image.
        Some(ScaleRule::Cover { .. }) => return None,
        Some(ScaleRule::LongSide(_)) => reduced_scale(jpeg, rule, false).flatten(),
        None => None,
    };
    if scale.is_none() && !jpeg.full_size_within_budget() {
        return None;
    }
    let (width, height) = match scale {
        Some(scale) => jpeg.scaled_size(scale)?,
        None => jpeg.size(),
    };
    let (stored, tag) = ([height, width], tag.unwrap_or(1));
    let [height, width] = ImageAdapter::oriented_size(stored, tag);
    let shape = [height, width, channels_of(source, jpeg.channels())];
    let read = reads(&shape).filter(|read| *read != [0..height, 0..width])?;
    let origin = [read[0].start, read[1].start];
    let window = ImageAdapter::stored_window(read, stored, tag);
    let pixels = jpeg.decode_window(scale, false, window, &Idle)?;
    Some((pixels, Place { origin, shape }))
}

/// The channels of an image that stores `stored` once `source` has laid them
/// out.
fn channels_of(source: &Source, stored: usize) -> usize {
    match source.channel_layout() {
        Some(ChannelLayout::Rgb) => 3,
        Some(ChannelLayout::Stored) | None => stored,
    }
}

/// An image's pixels as the file stores them, where they lie if they are a
/// part of it, and the orientation tag when the source applies one.
type StoredImage = (ViewBuffer, Option<Place>, Option<u8>);

/// A JPEG's decode, reduced as its source and leading steps allow.
fn decode_jpeg(
    bytes: &[u8],
    source: &Source,
    hint: &DecodeHint,
    reads: Reads<'_>,
) -> Result<StoredImage, image::ImageError> {
    let mut jpeg = Jpeg::open(bytes)?;
    let tag = match source.applies_orientation() {
        true => jpeg.orientation(),
        false => None,
    };
    // An explicit assertion, or a leading resize's target. The target is as
    // displayed, so under a tag that transposes (5..=8) its width is a
    // stored height.
    let rule = match (source.decode_max_size(), hint.scale_to, tag) {
        (Some(max_size), _, _) => Some(ScaleRule::LongSide(max_size)),
        (None, Some((width, height)), Some(5..=8)) => Some(ScaleRule::Cover {
            width: height,
            height: width,
        }),
        (None, Some((width, height)), _) => Some(ScaleRule::Cover { width, height }),
        (None, None, _) => None,
    };
    if let Some((part, place)) = decode_jpeg_part(&mut jpeg, source, rule, tag, reads) {
        return Ok((part, Some(place), tag));
    }
    if rule.is_none() && !hint.luma {
        return Ok((jpeg.decode(&Idle)?, None, tag));
    }
    let buf = match decode_jpeg_reduced(jpeg, rule, hint.luma) {
        Some(buf) => buf,
        None => Jpeg::open(bytes)?.decode(&Idle)?,
    };
    Ok((buf, None, tag))
}

/// Any other encoding's decode. A PNG's stops after the last row that the
/// row's steps read, under `decode_from_plan="approximate"`: the pixels are
/// the full decode's, but damage below them, which would fail the row, is
/// never read.
fn decode_other(
    bytes: &[u8],
    source: &Source,
    reads: Reads<'_>,
) -> Result<StoredImage, image::ImageError> {
    if source.applies_orientation() {
        // Stored rows are not displayed rows, so none can be left out.
        let tag = ImageAdapter::orientation(bytes);
        return Ok((ImageAdapter::decode_with(bytes, &Idle)?, None, tag));
    }
    if source.decode_from_plan() == DecodeFromPlan::Approximate {
        let mut place = None;
        let rows = ImageAdapter::decode_png_rows(bytes, |[height, width, channels]| {
            let shape = [height, width, channels_of(source, channels)];
            let read = reads(&shape)?;
            place = Some(Place {
                origin: [0, 0],
                shape,
            });
            Some(read[0].end)
        });
        if let Some(rows) = rows {
            return Ok((rows, place, None));
        }
    }
    Ok((ImageAdapter::decode_with(bytes, &Idle)?, None, None))
}

/// Decode encoded image bytes (PNG/JPEG/TIFF/…), honouring the source's
/// decode-scale and dtype settings.
///
/// Reached for `image_bytes` sources, `file_path` sources once their bytes are
/// read, and `auto` sources routed to image bytes. The executor dispatches on
/// the (routed) `Source` before calling and passes it for its `dtype` and
/// `decode_max_size`. `blob`/`raw`
/// sources never reach it: they decode zero-copy via
/// `graph::decode::decode_binary_row`.
///
/// `hint` is what the node's leading steps let the decode approximate
/// ([`DecodeHint`]), and `reads` what they read of the image, once its shape is
/// known: a decode that gives just the pixels it would give there anyway, or
/// fails just as it would, may then leave out the rest.
pub fn decode_image_bytes(
    bytes: &[u8],
    source: &Source,
    hint: &DecodeHint,
    reads: Reads<'_>,
) -> PolarsResult<Decoded> {
    let decoded = match Jpeg::is_jpeg(bytes) {
        true => decode_jpeg(bytes, source, hint, reads),
        false => decode_other(bytes, source, reads),
    };
    let (buf, place, tag) =
        decoded.map_err(|e| polars_err!(ComputeError: "Failed to decode image: {}", e))?;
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
    let pixels = match source.dtype() {
        Some(target) if buf.dtype() != target => buf.cast(target),
        _ => buf,
    };
    Ok(Decoded { pixels, place })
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
        Sink::Jpeg { quality, chroma } => {
            ImageAdapter::encode_jpeg(buffer, quality.get(), chroma.get())
        }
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
    use super::{decode_jpeg_reduced, ScaleRule};
    use view_buffer::{ChromaResolution, ImageAdapter, Jpeg, JpegScale, ViewBuffer};

    /// A small JPEG whose frame header claims `width` x `height`.
    fn jpeg_claiming(width: u16, height: u16, progressive: bool) -> Vec<u8> {
        let image = ViewBuffer::from_vec_with_shape(vec![128u8; 16 * 16 * 3], vec![16, 16, 3]);
        let mut bytes = ImageAdapter::encode_jpeg(&image, 90, ChromaResolution::Full).unwrap();
        let sof = bytes.windows(2).position(|m| m == [0xFF, 0xC0]).unwrap();
        bytes[sof + 5..sof + 7].copy_from_slice(&height.to_be_bytes());
        bytes[sof + 7..sof + 9].copy_from_slice(&width.to_be_bytes());
        if progressive {
            bytes[sof + 1] = 0xC2;
        }
        bytes
    }

    /// `decode_max_size` over a header claiming 30000 x 30000: the 1/2-scale
    /// decode is 15000 x 15000 x 3 (675 MB, over the decode budget), so it is
    /// declined before anything is allocated.
    #[test]
    fn a_scaled_jpeg_decode_over_the_budget_allocates_nothing() {
        let bytes = jpeg_claiming(30000, 30000, false);
        let (decoded, large) = crate::test_alloc::large_allocations(64 << 20, || {
            let jpeg = Jpeg::open(&bytes).unwrap();
            decode_jpeg_reduced(jpeg, Some(ScaleRule::LongSide(15000)), false)
        });
        assert!(decoded.is_none(), "a decode over the budget was returned");
        assert_eq!(large, 0, "{large} allocations of 64 MiB or more");
    }

    /// The same file at a scale within the budget is still the scaled
    /// decode's (1/8: 3750 x 3750 x 3 is 42 MB, twice held), though the full
    /// image is over it.
    #[test]
    fn a_scaled_jpeg_decode_within_the_budget_is_not_declined() {
        let baseline = jpeg_claiming(30000, 30000, false);
        let jpeg = Jpeg::open(&baseline).unwrap();
        assert!(!jpeg.full_size_within_budget());
        let bytes = jpeg.scaled_bytes(JpegScale::Eighth).unwrap();
        assert_eq!(bytes, 3750 * 3750 * 3 * 2);
        assert!(ImageAdapter::within_decode_budget(bytes));
        // A progressive file's coefficients are held at the full size
        // whatever the scale: 30000 x 30000 x 3 samples of two bytes.
        let progressive = jpeg_claiming(30000, 30000, true);
        let jpeg = Jpeg::open(&progressive).unwrap();
        let bytes = jpeg.scaled_bytes(JpegScale::Eighth).unwrap();
        assert_eq!(bytes, 3750 * 3750 * 3 * 2 + 30000 * 30000 * 3 * 2);
        assert!(!ImageAdapter::within_decode_budget(bytes));
        // So are those of a baseline file with a scan for each channel, in
        // four bytes: here the first scan names one of the three.
        let mut separate = baseline;
        let scan = [0xFF, 0xDA, 0, 12, 3, 1];
        let sos = separate.windows(6).position(|m| m == scan).unwrap();
        separate.splice(sos + 3..sos + 11, [8, 1, 1, 0]);
        let jpeg = Jpeg::open(&separate).unwrap();
        let bytes = jpeg.scaled_bytes(JpegScale::Eighth).unwrap();
        assert_eq!(bytes, 3750 * 3750 * 3 * 2 + 30000 * 30000 * 3 * 4);
        assert!(!ImageAdapter::within_decode_budget(bytes));
    }

    /// Coefficients kept for the whole image can pass the budget where the
    /// full image is within it (12000 x 9000: 648 MB of them, 324 MB of
    /// pixels). The full decode keeps them too, so the reduced one is never
    /// given up for it.
    #[test]
    fn a_reduced_decode_is_not_swapped_for_a_larger_full_one() {
        let bytes = jpeg_claiming(12000, 9000, true);
        let jpeg = Jpeg::open(&bytes).unwrap();
        assert!(jpeg.full_size_within_budget());
        let held = jpeg.scaled_bytes(JpegScale::Eighth).unwrap();
        assert!(!ImageAdapter::within_decode_budget(held));
        let decoded = decode_jpeg_reduced(jpeg, Some(ScaleRule::LongSide(1500)), false);
        assert_eq!(
            decoded.expect("the reduced decode").shape(),
            [1125, 1500, 3]
        );
    }

    /// `decode_from_plan` covers the target on *both* sides.
    #[test]
    fn a_cover_scale_keeps_both_sides_at_least_the_target() {
        let scale = |full, width, height| ScaleRule::Cover { width, height }.scale(full);
        // 1600x1200 -> 224x224: 1/4 (400x300); 1/8 (200x150) is too small.
        assert_eq!(scale((1600, 1200), 224, 224), Some(JpegScale::Quarter));
        // A wide target the long side alone would accept at 1/8 (200 >= 150)
        // but whose short side then falls short (150 < 160): 1/4.
        assert_eq!(scale((1600, 1200), 150, 160), Some(JpegScale::Quarter));
        // Odd sizes round up, as the decoder does: 1001/8 is 126.
        assert_eq!(scale((1001, 1001), 126, 126), Some(JpegScale::Eighth));
        assert_eq!(scale((1001, 1001), 127, 126), Some(JpegScale::Quarter));
        // Nothing smaller than full size covers it.
        assert_eq!(scale((400, 300), 224, 224), None);
    }

    /// `decode_max_size` keeps only the long side at least its size.
    #[test]
    fn a_long_side_scale_keeps_the_long_side_at_least_the_size() {
        let scale = |full, max_size| ScaleRule::LongSide(max_size).scale(full);
        assert_eq!(scale((1600, 1200), 200), Some(JpegScale::Eighth));
        assert_eq!(scale((1200, 1600), 201), Some(JpegScale::Quarter));
        assert_eq!(scale((1600, 1200), 800), Some(JpegScale::Half));
        assert_eq!(scale((1001, 10), 501), Some(JpegScale::Half));
        // Less than twice the size, or smaller than it: the full decode.
        assert_eq!(scale((1600, 1200), 801), None);
        assert_eq!(scale((1600, 1200), 5000), None);
    }
}
