//! Image crate interoperability.
//!
//! This module provides:
//! - Zero-copy image views via [`ImageView`] and [`ImageViewAdapter`]
//! - Image I/O via [`ImageAdapter`]

use crate::core::buffer::{BufferError, ViewBuffer};
use crate::core::dtype::{DType, PlannedDType, ViewType};
use crate::core::layout::ExternalLayout;
use crate::interop::jpeg::{Alone, Jpeg, Team};
use crate::interop::{exr, validate_layout, ExternalView};
use crate::kernels::jpeg_encode;
use image::{DynamicImage, GenericImageView, ImageBuffer, Luma, LumaA, Pixel, Rgb, Rgba};
use std::marker::PhantomData;
use std::ops::Range;
use std::path::Path;

// --- Image codec support ---

/// The image codecs a buffer can be encoded to.
///
/// Each carries a restriction on the buffer's dtype and channel count that has
/// nothing to do with the pixels: JPEG is an 8-bit format, PNG carries 8- or
/// 16-bit samples, TIFF has a fixed table of colour types. Those facts are
/// knowable from a buffer's *description* — they never require looking at the
/// data — which is why [`ImageCodec::check_support`] exists and why the query
/// planner can call it before a byte moves.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImageCodec {
    Png,
    Jpeg,
    WebP,
    Tiff,
}

/// The resolution a JPEG stores colour at. Its brightness is always stored in
/// full, and a gray image has no colour to store.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChromaResolution {
    /// One sample for each pixel (4:4:4).
    Full,
    /// One for each 2x2 pixels (4:2:0).
    Half,
}

crate::naming::named_variants!(ChromaResolution: "The resolution a JPEG stores colour at; its brightness is always stored in full.\n\n- FULL: a colour for each pixel (4:4:4; the default).\n- HALF: one for each 2x2 pixels, their mean (4:2:0), as OpenCV and Pillow write by default. Files are smaller and written faster. Photos look the same; thin coloured lines and coloured text blur." {
    "full" => Full,
    "half" => Half,
});

impl ImageCodec {
    /// The codec's name, for error messages.
    pub fn name(self) -> &'static str {
        match self {
            Self::Png => "PNG",
            Self::Jpeg => "JPEG",
            Self::WebP => "WebP",
            Self::Tiff => "TIFF",
        }
    }

    /// Can this codec encode a buffer with the given description?
    ///
    /// **This is the single authority for every image-codec precondition.** The
    /// encoders below call it, and so does the plugin's planner, so a query
    /// that cannot possibly encode is refused while it is still being planned
    /// rather than part-way through `collect()`. A second copy of this table
    /// would be a second answer to "can this be a JPEG".
    ///
    /// Every argument is optional because the planner does not always know:
    /// `dtype` is unknown while a source's decode dtype is still `"auto"`, and
    /// `channels` is unknown whenever the shape hints are incomplete. **An
    /// unknown is never a rejection** — this returns `Err` only for a
    /// combination that could not encode under any completion of the unknowns,
    /// so a plan-time caller passing less information can only be more
    /// permissive, never wrong.
    pub fn check_support(
        self,
        dtype: Option<DType>,
        rank: Option<usize>,
        channels: Option<usize>,
    ) -> Result<(), String> {
        self.check_planned(
            dtype.map_or(PlannedDType::Unknown, PlannedDType::Known),
            rank,
            channels,
        )
    }

    /// The channel count an image-shaped buffer of this `shape` carries.
    ///
    /// `[H, W, C]` carries `C`; `[H, W]` is single-channel; any other rank has
    /// no channel count, which is *unknown* rather than zero — the rank check
    /// is what rejects it, and reporting `Some(0)` here would misattribute
    /// that to the channel range.
    ///
    /// Private on purpose. This mapping was written out twice, character for
    /// character, at the two sites that call into this check — one on the
    /// planning side and one on the executing side of the same contract — so
    /// [`check_shape`](Self::check_shape) takes the shape and applies it here
    /// rather than leaving each caller to derive it and pass it in.
    fn channels_from_shape(shape: &[usize]) -> Option<usize> {
        match shape.len() {
            3 => Some(shape[2]),
            2 => Some(1),
            _ => None,
        }
    }

    /// [`check_planned`](Self::check_planned) against a *shape*, deriving the
    /// rank and channel count instead of trusting a caller to.
    ///
    /// This is the entry point for both halves of the sink contract: the
    /// planner checks a shape it expects, and the encoder re-checks the shape
    /// it actually got. Neither computes channels, so neither can compute them
    /// differently.
    ///
    /// `shape` is what the caller knows of the buffer's dimensions, and
    /// `rank_hint` covers the planner's case of knowing the rank without the
    /// shape (an `expected_ndim` with no `expected_shape`). A known `shape`
    /// wins, since its length *is* the rank.
    pub fn check_shape(
        self,
        dtype: PlannedDType,
        shape: Option<&[usize]>,
        rank_hint: Option<usize>,
    ) -> Result<(), String> {
        self.check_planned(
            dtype,
            shape.map(<[usize]>::len).or(rank_hint),
            shape.and_then(Self::channels_from_shape),
        )
    }

    /// [`check_support`](Self::check_support) for a dtype the planner has only
    /// partially resolved.
    ///
    /// Rejects only when *every* dtype the input could still turn out to be is
    /// unsupported, so a less-resolved state is always more permissive. This is
    /// what lets the planner refuse `scale(...)` into a JPEG sink over a source
    /// whose decode dtype is unknown: the op promotes to a float, and no float
    /// is an 8-bit sample, whichever float it is.
    pub fn check_planned(
        self,
        dtype: PlannedDType,
        rank: Option<usize>,
        channels: Option<usize>,
    ) -> Result<(), String> {
        if let Some(rank) = rank {
            if rank != 2 && rank != 3 {
                return Err(format!(
                    "{} encoding needs an image-shaped buffer ([H, W] or [H, W, C]), \
                     but this is {rank}-dimensional. Reshape before the sink, or use \
                     a `tensor`/`list`/`array` sink for non-image data.",
                    self.name()
                ));
            }
        }
        if let Some(channels) = channels {
            if !(1..=4).contains(&channels) {
                return Err(format!(
                    "{} encoding supports 1 to 4 channels, but this buffer has \
                     {channels}.",
                    self.name()
                ));
            }
        }

        let candidates = dtype.candidates();
        if candidates.is_empty() {
            return Ok(());
        }
        // Every candidate must fail before this is a refusal.
        let mut last_err = None;
        for &candidate in candidates {
            match self.check_one_dtype(candidate, channels) {
                Ok(()) => return Ok(()),
                Err(msg) => last_err = Some(msg),
            }
        }
        // For a partially-resolved dtype, naming one candidate would be
        // arbitrary — the user's pipeline does not say "F64", it says "some
        // float". Describe the constraint that actually rules the sink out.
        if !dtype.is_concrete() {
            return Err(format!(
                "{} cannot encode this pipeline's output. The source's decode \
                 dtype is not known at planning time, but the operations \
                 promote it to floating point, and no floating-point buffer is \
                 encodable here{}. Cast before the sink (e.g. `.cast(\"u8\")`), \
                 or sink to a format that carries float data.",
                self.name(),
                match (self, channels) {
                    (Self::Tiff, Some(c)) if c != 1 =>
                        format!(" at {c} channels (TIFF stores floats greyscale-only)"),
                    _ => String::new(),
                }
            ));
        }
        Err(last_err.expect("candidates is non-empty"))
    }

    /// The dtype half of the table, for one concrete dtype.
    fn check_one_dtype(self, dtype: DType, channels: Option<usize>) -> Result<(), String> {
        match self {
            // Both go through `to_dynamic_image`, which carries 8- and 16-bit
            // samples only; WebP is additionally 8-bit.
            Self::Png => {
                if !matches!(dtype, DType::U8 | DType::U16) {
                    return Err(format!(
                        "Image export requires U8 or U16 dtype, got {dtype:?}. \
                         Cast to an integer dtype first (e.g. `.cast(\"u8\")` or \
                         `.cast(\"u16\")`), or sink to TIFF to preserve float data."
                    ));
                }
            }
            Self::Jpeg | Self::WebP => {
                if dtype != DType::U8 {
                    return Err(format!(
                        "{} is an 8-bit format but the image is {dtype:?}; cast to u8 \
                         first (.cast(\"u8\")) or sink to PNG/TIFF to preserve higher \
                         bit depth.",
                        self.name()
                    ));
                }
            }
            // The tiff crate has a colour type per (dtype, channels) pair, and
            // the float ones are greyscale only.
            Self::Tiff => {
                let ok = match dtype {
                    DType::U8 | DType::U16 => true,
                    DType::F32 | DType::F64 => channels.is_none_or(|c| c == 1),
                    _ => false,
                };
                if !ok {
                    return Err(match (dtype, channels) {
                        (DType::F32 | DType::F64, Some(c)) => format!(
                            "TIFF stores floating-point samples as greyscale only, but \
                             this buffer is {dtype:?} with {c} channels; reduce to one \
                             channel or cast to u8/u16."
                        ),
                        _ => format!(
                            "TIFF encoding does not support {dtype:?}; cast to u8, u16, \
                             or a single-channel f32/f64."
                        ),
                    });
                }
            }
        }
        Ok(())
    }
}

// --- Image View Types ---

/// A zero-copy view over a ViewBuffer interpreted as an image.
#[derive(Debug, Clone)]
pub struct ImageView<'a, P: Pixel> {
    pub data: &'a [P::Subpixel],
    pub width: u32,
    pub height: u32,
    pub row_stride: usize,
    _marker: PhantomData<P>,
}

impl<'a, P> ImageView<'a, P>
where
    P: Pixel,
    P::Subpixel: ViewType + 'static,
{
    /// Returns the pixel data at the given coordinates.
    ///
    /// Kept despite having no caller inside this workspace: it is the only
    /// accessor on [`ImageView`], which `AsImageView` hands to downstream users
    /// of the crate. Deleting it would leave the view type with no way to read
    /// what it borrows.
    pub fn get_pixel(&self, x: u32, y: u32) -> &[P::Subpixel] {
        let start = (y as usize * self.row_stride) + (x as usize * P::CHANNEL_COUNT as usize);
        &self.data[start..start + P::CHANNEL_COUNT as usize]
    }
}

// --- Image Adapter ---

/// Adapter for zero-copy image views.
pub struct ImageViewAdapter<P>(PhantomData<P>);

impl<'a, P> ExternalView<'a> for ImageViewAdapter<P>
where
    P: Pixel,
    P::Subpixel: ViewType + 'static,
{
    type View = ImageView<'a, P>;
    const LAYOUT: ExternalLayout = ExternalLayout::ImageCrate;

    fn try_view(buf: &'a ViewBuffer) -> Result<Self::View, BufferError> {
        validate_layout(buf, Self::LAYOUT)?;

        if buf.dtype() != P::Subpixel::DTYPE {
            return Err(BufferError::TypeMismatch {
                expected: P::Subpixel::DTYPE,
                got: buf.dtype(),
            });
        }

        let shape = buf.shape();
        let (h, w) = (shape[0], shape[1]);
        let stride_bytes = buf.strides_bytes()[0];
        let elem_size = std::mem::size_of::<P::Subpixel>() as isize;
        let row_stride_elems = (stride_bytes / elem_size) as usize;

        // The last row is not followed by a stride's padding: for a crop the
        // storage ends with it, and `row_stride * h` would run past the end.
        let row_len = w * shape.get(2).copied().unwrap_or(1);
        let total_elems = if h == 0 {
            0
        } else {
            row_stride_elems * (h - 1) + row_len
        };
        // SAFETY: `validate_layout(ImageCrate)` above guarantees dense rows with
        // a positive row stride, so rows `0..h` start `row_stride` elements
        // apart and each holds `row_len` packed elements inside the storage;
        // `total_elems` ends exactly at the last row's last element. The dtype is
        // `P::Subpixel` (checked above) and `as_ptr` panics if misaligned.
        let ptr = unsafe { buf.as_ptr::<P::Subpixel>() };

        // SAFETY: `total_elems` elements from `ptr` are in bounds and initialised
        // (above); the slice borrows `buf` for `'a`, which nothing writes.
        let data = unsafe { std::slice::from_raw_parts(ptr, total_elems) };

        Ok(ImageView {
            data,
            width: w as u32,
            height: h as u32,
            row_stride: row_stride_elems,
            _marker: PhantomData,
        })
    }
}

// --- Convenience Trait ---

/// Trait for converting ViewBuffer to image view.
pub trait AsImageView {
    /// Attempts to create a zero-copy image view.
    fn as_image_view<P>(&self) -> Result<ImageView<'_, P>, BufferError>
    where
        P: Pixel,
        P::Subpixel: ViewType + 'static;
}

impl AsImageView for ViewBuffer {
    fn as_image_view<P>(&self) -> Result<ImageView<'_, P>, BufferError>
    where
        P: Pixel,
        P::Subpixel: ViewType + 'static,
    {
        ImageViewAdapter::try_view(self)
    }
}

// --- Image I/O Adapter ---

/// The bytes end inside an image's EXIF block, so they do not tell its tag.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExifCutOff;

/// Adapter for image file I/O operations.
pub struct ImageAdapter;

impl ImageAdapter {
    /// Whether the bytes are a TIFF file, by its magic (either byte order).
    pub fn is_tiff(encoded_bytes: &[u8]) -> bool {
        encoded_bytes.len() >= 4
            && (&encoded_bytes[0..4] == b"II*\x00" || &encoded_bytes[0..4] == b"MM\x00*")
    }

    /// The orientation tag (1..=8) an opened decoder's EXIF block carries.
    /// `None` when there is no block, no tag in it, a tag outside 1..=8, or a
    /// block that does not parse: a malformed block is an absent tag, never a
    /// failed decode. One that is cut off is [`ExifCutOff`], as only the
    /// caller knows whether there is more of the file. Not for TIFF, whose tag
    /// is its own ([`tiff_orientation`](Self::tiff_orientation)).
    pub fn exif_orientation_of(
        decoder: &mut impl image::ImageDecoder,
    ) -> Result<Option<u8>, ExifCutOff> {
        let block = match decoder.exif_metadata() {
            Ok(block) => block,
            Err(image::ImageError::IoError(e)) if e.kind() == std::io::ErrorKind::UnexpectedEof => {
                return Err(ExifCutOff)
            }
            Err(_) => None,
        };
        Ok(block.and_then(|block| {
            // The name that a JPEG's segment begins with. libvips and sharp
            // write it into a WebP as well, where it is not part of the block.
            let block = block.strip_prefix(b"Exif\0\0").unwrap_or(&block);
            image::metadata::Orientation::from_exif_chunk(block).map(|tag| tag.to_exif())
        }))
    }

    /// A TIFF file's `Orientation` tag (1..=8), read from its first
    /// directory; `None` when absent, out of range or unreadable.
    pub fn tiff_orientation(encoded_bytes: &[u8]) -> Option<u8> {
        let mut decoder = tiff::decoder::Decoder::new(std::io::Cursor::new(encoded_bytes)).ok()?;
        let tag = decoder
            .find_tag(tiff::tags::Tag::Orientation)
            .ok()??
            .into_u16()
            .ok()?;
        (1..=8).contains(&tag).then_some(tag as u8)
    }

    /// **The one orientation reader**: the orientation tag (1..=8) of encoded
    /// image bytes, from the header alone (no pixel is decoded). `None` for
    /// bytes with no tag, an invalid one, or no recognisable format.
    pub fn orientation(encoded_bytes: &[u8]) -> Option<u8> {
        if Self::is_tiff(encoded_bytes) {
            return Self::tiff_orientation(encoded_bytes);
        }
        if Jpeg::is_jpeg(encoded_bytes) {
            return Jpeg::open(encoded_bytes).ok()?.orientation();
        }
        let reader = image::ImageReader::new(std::io::Cursor::new(encoded_bytes))
            .with_guessed_format()
            .ok()?;
        let mut decoder = reader.into_decoder().ok()?;
        Self::exif_orientation_of(&mut decoder).unwrap_or_default()
    }

    /// A decoded `[H, W, C]` image turned for display under orientation tag
    /// `tag`, as `PIL.ImageOps.exif_transpose` turns it. Every orientation
    /// is flips and a transpose, which are views here: no pixel is copied.
    /// A tag outside 1..=8 changes nothing.
    pub fn oriented(buf: ViewBuffer, tag: u8) -> ViewBuffer {
        let (transposed, flipped) = Self::turn(tag);
        let buf = match transposed {
            true => buf.permute(&[1, 0, 2]),
            false => buf,
        };
        match flipped {
            [] => buf,
            axes => buf.flip(axes),
        }
    }

    /// What an orientation tag does to the stored image: whether it swaps rows
    /// and columns, then the axes it flips.
    fn turn(tag: u8) -> (bool, &'static [usize]) {
        match tag {
            2 => (false, &[1]),
            3 => (false, &[0, 1]),
            4 => (false, &[0]),
            5 => (true, &[]),
            6 => (true, &[1]),
            7 => (true, &[0, 1]),
            8 => (true, &[0]),
            _ => (false, &[]),
        }
    }

    /// The height and width of a stored `[height, width]` image once it is
    /// [`oriented`](Self::oriented).
    pub fn oriented_size(size: [usize; 2], tag: u8) -> [usize; 2] {
        let [height, width] = size;
        match Self::turn(tag).0 {
            true => [width, height],
            false => size,
        }
    }

    /// The rows and columns of a stored `[height, width]` image that are
    /// `window`, rows and columns too, once it is [`oriented`](Self::oriented).
    pub fn stored_window(
        window: [Range<usize>; 2],
        size: [usize; 2],
        tag: u8,
    ) -> [Range<usize>; 2] {
        let (transposed, flipped) = Self::turn(tag);
        let oriented = Self::oriented_size(size, tag);
        let mut stored = window;
        for &axis in flipped {
            let Range { start, end } = stored[axis];
            stored[axis] = oriented[axis] - end..oriented[axis] - start;
        }
        if transposed {
            stored.swap(0, 1);
        }
        stored
    }

    /// A decoded `[H, W, C]` image as `[H, W, 3]` RGB in its own dtype, as
    /// `PIL.Image.convert("RGB")` and torchvision's `ImageReadMode.RGB` give
    /// it: a gray channel is repeated in all three, as `convert_color` gray → rgb
    /// does it, and an alpha channel is dropped, not composited. RGB is returned
    /// as it is and RGBA as a view of its colour channels, so neither copies. Any
    /// other channel count is refused, and a gray image that there is no memory
    /// for three times.
    pub fn to_rgb(buf: ViewBuffer) -> Result<ViewBuffer, String> {
        use crate::kernels::channel::try_channel_merge;
        use crate::ops::color::color_channels;
        let &[h, w, c] = buf.shape() else {
            return Err(format!(
                "a decoded image is [H, W, C], not {:?}",
                buf.shape()
            ));
        };
        let color = color_channels(c);
        let buf = match color == c {
            true => buf,
            false => buf.slice(&[0, 0, 0], &[h, w, color]),
        };
        match color {
            3 => Ok(buf),
            // Once, not for each of the three.
            1 => (buf.try_to_contiguous())
                .and_then(|gray| try_channel_merge(&[&gray; 3]))
                .map_err(|e| format!("a gray image of {h}x{w} as RGB: {e}")),
            _ => Err(format!(
                "a {c}-channel image is neither gray nor RGB (with or without alpha)"
            )),
        }
    }

    /// Decodes raw image bytes (PNG, JPEG, etc.) into a ViewBuffer [H, W, C].
    pub fn decode(encoded_bytes: &[u8]) -> Result<ViewBuffer, image::ImageError> {
        Self::decode_with(encoded_bytes, &Alone)
    }

    /// [`decode`](Self::decode), where the threads of `team` may share the work on an
    /// image, if its format has pieces that can be decoded apart.
    pub fn decode_with(
        encoded_bytes: &[u8],
        team: &dyn Team,
    ) -> Result<ViewBuffer, image::ImageError> {
        if Self::is_tiff(encoded_bytes) {
            // Use our custom TIFF decoder for floating-point support
            Self::decode_tiff(encoded_bytes)
        } else if Jpeg::is_jpeg(encoded_bytes) {
            Jpeg::open(encoded_bytes)?.decode(team)
        } else if exr::is_exr(encoded_bytes) {
            // Held to the budget on the way as well, not only in what comes out
            exr::decode(encoded_bytes, team)
        } else {
            // Use image crate for other formats
            let img = image::load_from_memory(encoded_bytes)?;
            Ok(Self::from_dynamic_image(img))
        }
    }

    /// Whether a decode to `bytes` of pixels fits the allocation budget
    /// [`decode`](Self::decode) holds every image to (`image`'s default
    /// `Limits`). A shortcut decode that skips part of an image checks the
    /// *full* image against it and declines what the full decode refuses, so
    /// the full decode runs and reports that error, as it would without the
    /// shortcut.
    pub fn within_decode_budget(bytes: u64) -> bool {
        Self::decode_budget().is_none_or(|max| bytes <= max)
    }

    /// The allocation budget itself, in bytes: `image`'s default `Limits`.
    /// The one number a decode and an op that grows its input
    /// ([`check_output_size`](crate::ops::validation::check_output_size))
    /// are both held to.
    pub fn decode_budget() -> Option<u64> {
        image::Limits::default().max_alloc
    }

    /// The first rows of a PNG, as [`decode`](Self::decode) would produce
    /// them, without inflating the rest of the image: what a pipeline needs
    /// whose first step is a crop. `rows` says how many, given the image's
    /// `[height, width, channels]`, or `None` for all.
    ///
    /// `None` when this is not a PNG this path reproduces exactly (interlaced,
    /// animated, palette, transparency key, or not a PNG at all), when `rows`
    /// says none, 0 or no fewer than the image has, when the full image is over
    /// [`within_decode_budget`](Self::within_decode_budget), or on any decode
    /// error: the caller then decodes in full, so it reports the error the
    /// full decode does. The rows after the last one asked for are never read,
    /// so damage there no longer fails the decode.
    pub fn decode_png_rows(
        encoded_bytes: &[u8],
        rows: impl FnOnce([usize; 3]) -> Option<usize>,
    ) -> Option<ViewBuffer> {
        const SIGNATURE: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
        if !encoded_bytes.starts_with(&SIGNATURE) {
            return None;
        }
        // `image`'s chunk limit, as its PNG decoder sets it.
        let max = image::Limits::default().max_alloc.unwrap_or(u64::MAX);
        let limits = png::Limits {
            bytes: usize::try_from(max).unwrap_or(usize::MAX),
        };
        let mut decoder =
            png::Decoder::new_with_limits(std::io::Cursor::new(encoded_bytes), limits);
        // As `image`'s PNG decoder: no 16 → 8-bit scaling.
        decoder.set_transformations(png::Transformations::EXPAND);
        let mut reader = decoder.read_info().ok()?;
        let info = reader.info();
        let (width, height) = (info.width as usize, info.height as usize);
        if info.interlaced || info.animation_control.is_some() || info.trns.is_some() {
            return None;
        }
        let channels = match info.color_type {
            png::ColorType::Grayscale => 1,
            png::ColorType::GrayscaleAlpha => 2,
            png::ColorType::Rgb => 3,
            png::ColorType::Rgba => 4,
            png::ColorType::Indexed => return None,
        };
        let rows = rows([height, width, channels]).filter(|rows| (1..height).contains(rows))?;
        let line = reader.output_line_size(info.width)?;
        if !Self::within_decode_budget((height as u64).saturating_mul(line as u64)) {
            return None;
        }
        let mut data = vec![0u8; rows * line];
        for row in data.chunks_exact_mut(line) {
            reader.read_row(row).ok()??;
        }
        let shape = vec![rows, width, channels];
        match reader.output_color_type().1 {
            png::BitDepth::Eight => Some(ViewBuffer::from_vec_with_shape(data, shape)),
            // Stored big-endian, as `image` converts them: native u16s.
            png::BitDepth::Sixteen => {
                let values: Vec<u16> = data
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|&b| u16::from_be_bytes(b))
                    .collect();
                Some(ViewBuffer::from_vec_with_shape(values, shape))
            }
            _ => None,
        }
    }

    /// Opens an image from disk and decodes it into a ViewBuffer.
    /// Routes through `decode()` to use the custom TIFF decoder for float TIFF support.
    pub fn open(path: impl AsRef<Path>) -> Result<ViewBuffer, image::ImageError> {
        let bytes = std::fs::read(path.as_ref()).map_err(image::ImageError::IoError)?;
        Self::decode(&bytes)
    }

    /// Converts a loaded DynamicImage into a ViewBuffer.
    ///
    /// Preserves native dtype (u8, u16, f32) and always produces 3D `[H, W, C]`.
    /// Alpha channels are preserved: RGBA produces `[H, W, 4]`, LumaA produces `[H, W, 2]`.
    pub fn from_dynamic_image(img: DynamicImage) -> ViewBuffer {
        let (w, h) = img.dimensions();
        let (h, w) = (h as usize, w as usize);
        // Each native variant moves its pixel `Vec` into the buffer. The
        // `to_*` conversions would allocate and copy the whole image again
        // even when the variant already matches.
        match img {
            DynamicImage::ImageRgba16(b) => {
                ViewBuffer::from_vec(b.into_raw()).reshape(vec![h, w, 4])
            }
            DynamicImage::ImageRgb16(b) => {
                ViewBuffer::from_vec(b.into_raw()).reshape(vec![h, w, 3])
            }
            DynamicImage::ImageLumaA16(b) => {
                ViewBuffer::from_vec(b.into_raw()).reshape(vec![h, w, 2])
            }
            DynamicImage::ImageLuma16(b) => {
                ViewBuffer::from_vec(b.into_raw()).reshape(vec![h, w, 1])
            }
            DynamicImage::ImageLumaA8(b) => {
                ViewBuffer::from_vec(b.into_raw()).reshape(vec![h, w, 2])
            }
            DynamicImage::ImageLuma8(b) => {
                ViewBuffer::from_vec(b.into_raw()).reshape(vec![h, w, 1])
            }
            DynamicImage::ImageRgb32F(b) => {
                ViewBuffer::from_vec(b.into_raw()).reshape(vec![h, w, 3])
            }
            DynamicImage::ImageRgba32F(b) => {
                ViewBuffer::from_vec(b.into_raw()).reshape(vec![h, w, 4])
            }
            DynamicImage::ImageRgba8(b) => {
                ViewBuffer::from_vec(b.into_raw()).reshape(vec![h, w, 4])
            }
            DynamicImage::ImageRgb8(b) => ViewBuffer::from_vec(b.into_raw()).reshape(vec![h, w, 3]),
            // `DynamicImage` is non-exhaustive: a variant added upstream
            // converts to 8-bit RGB, as every unknown variant did before.
            other => ViewBuffer::from_vec(other.into_rgb8().into_raw()).reshape(vec![h, w, 3]),
        }
    }

    /// Encodes a ViewBuffer into bytes (PNG/JPEG/etc).
    ///
    /// JPEG is written at quality 75, `image`'s default; `encode_jpeg` takes
    /// another.
    pub fn encode(
        buffer: &ViewBuffer,
        format: image::ImageFormat,
    ) -> Result<Vec<u8>, image::ImageError> {
        if format == image::ImageFormat::Jpeg {
            return Self::encode_jpeg(buffer, 75, ChromaResolution::Full);
        }
        Self::encode_in_place(
            buffer,
            |pixels, w, h, color| {
                let mut bytes = Vec::new();
                image::write_buffer_with_format(
                    &mut std::io::Cursor::new(&mut bytes),
                    pixels,
                    w,
                    h,
                    color,
                    format,
                )?;
                Ok(bytes)
            },
            |image| {
                let mut bytes = Vec::new();
                image.write_to(&mut std::io::Cursor::new(&mut bytes), format)?;
                Ok(bytes)
            },
        )
    }

    /// Encodes a ViewBuffer as JPEG with specified quality (1-100) and colour
    /// resolution.
    ///
    /// With colour in full the file is byte for byte the one `image`'s encoder
    /// writes, from a kernel of our own (`kernels::jpeg_encode`) that reads a
    /// view's packed rows where they lie. JPEG has neither alpha nor 16-bit
    /// samples: alpha is dropped, and 16-bit samples are first scaled to 8 by
    /// the image crate's conversion.
    pub fn encode_jpeg(
        buffer: &ViewBuffer,
        quality: u8,
        chroma: ChromaResolution,
    ) -> Result<Vec<u8>, image::ImageError> {
        let channels = Self::check_encodable(ImageCodec::Png, buffer)?;
        if buffer.dtype() == DType::U16 {
            let wide = Self::to_dynamic_image(buffer)?;
            let narrow = match channels {
                1 | 2 => wide.into_luma8().into(),
                _ => wide.into_rgb8().into(),
            };
            return Self::encode_jpeg(&Self::from_dynamic_image(narrow), quality, chroma);
        }
        let (h, w) = (buffer.shape()[0], buffer.shape()[1]);
        let (Ok(width @ 1..), Ok(height @ 1..)) = (u16::try_from(w), u16::try_from(h)) else {
            let message = format!(
                "Invalid image size ({w} x {h}) to encode as JPEG: \
                 width and height must be >= 1 and <= 65535"
            );
            return Err(image::ImageError::Encoding(
                image::error::EncodingError::new(image::ImageFormat::Jpeg.into(), message),
            ));
        };
        let rows_buf = buffer.to_dense_rows();
        let rows = rows_buf
            .dense_rows::<u8>()
            .expect("a rank-2 or rank-3 buffer has packed rows after to_dense_rows");
        Ok(jpeg_encode::encode(
            &rows,
            (width, height),
            channels,
            quality,
            chroma,
        ))
    }

    /// Encode `buffer`'s pixels where they lie, with `native`, whenever the
    /// encoder takes the buffer's colour type as it is.
    ///
    /// Going through a `DynamicImage` would copy every pixel into a new image
    /// first. That copy is only worth paying when the encoder needs a
    /// conversion (WebP has no 16-bit samples, so a `u16` buffer loses bits):
    /// the encoder refuses such a colour type with
    /// `UnsupportedErrorKind::Color`, and only then does `converted` run on
    /// the `DynamicImage`, whose conversion rules are the image crate's own.
    /// Whether a colour type needs converting is the encoder's answer, not a
    /// table kept here.
    fn encode_in_place(
        buffer: &ViewBuffer,
        native: impl FnOnce(&[u8], u32, u32, image::ExtendedColorType) -> image::ImageResult<Vec<u8>>,
        converted: impl FnOnce(&DynamicImage) -> image::ImageResult<Vec<u8>>,
    ) -> Result<Vec<u8>, image::ImageError> {
        use image::error::UnsupportedErrorKind;
        use image::ExtendedColorType as C;

        let channels = Self::check_encodable(ImageCodec::Png, buffer)?;
        let (h, w) = (buffer.shape()[0] as u32, buffer.shape()[1] as u32);
        let contiguous = buffer.to_contiguous();
        let (pixels, color): (&[u8], C) = match contiguous.dtype() {
            DType::U8 => (
                contiguous.as_slice::<u8>(),
                [C::L8, C::La8, C::Rgb8, C::Rgba8][channels - 1],
            ),
            DType::U16 => {
                let samples = contiguous.as_slice::<u16>();
                // SAFETY: a `u16` slice is readable as twice as many bytes,
                // and every byte pattern is a valid `u8`. The encoders take
                // 16-bit samples in native byte order, as they are held here.
                let bytes = unsafe {
                    std::slice::from_raw_parts(samples.as_ptr().cast::<u8>(), samples.len() * 2)
                };
                (bytes, [C::L16, C::La16, C::Rgb16, C::Rgba16][channels - 1])
            }
            other => unreachable!("check_encodable admits U8 and U16 only, not {other:?}"),
        };
        match native(pixels, w, h, color) {
            Err(image::ImageError::Unsupported(e))
                if matches!(e.kind(), UnsupportedErrorKind::Color(_)) =>
            {
                converted(&Self::to_dynamic_image(buffer)?)
            }
            result => result,
        }
    }

    /// Encodes a ViewBuffer as TIFF, integers and floats alike, losslessly
    /// (`interop::tiff`).
    pub fn encode_tiff(buffer: &ViewBuffer) -> Result<Vec<u8>, image::ImageError> {
        let channels = Self::check_encodable(ImageCodec::Tiff, buffer)?;
        crate::interop::tiff::encode(buffer, channels).map_err(|e| {
            image::ImageError::IoError(std::io::Error::other(format!("TIFF encoding failed: {e}")))
        })
    }

    /// Decodes TIFF bytes with native support for floating-point data.
    ///
    /// This method supports both integer and floating-point TIFF files,
    /// making it suitable for reading medical imaging and scientific data.
    /// Uses the tiff crate directly for native floating-point support.
    pub fn decode_tiff(encoded_bytes: &[u8]) -> Result<ViewBuffer, image::ImageError> {
        use std::io::Cursor;
        use tiff::decoder::{Decoder, DecodingResult};

        let mut decoder = Decoder::new(Cursor::new(encoded_bytes)).map_err(|e| {
            image::ImageError::IoError(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("TIFF decoder creation failed: {e}"),
            ))
        })?;

        // Get image dimensions and format info
        let (width, height) = decoder.dimensions().map_err(|e| {
            image::ImageError::IoError(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("Failed to get TIFF dimensions: {e}"),
            ))
        })?;

        let colortype = decoder.colortype().map_err(|e| {
            image::ImageError::IoError(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("Failed to get TIFF color type: {e}"),
            ))
        })?;

        // Decode the image data
        let decoding_result = crate::interop::tiff::read_image(&mut decoder, encoded_bytes)
            .map_err(|e| {
                image::ImageError::IoError(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!("TIFF decoding failed: {e}"),
                ))
            })?;

        // Helper: determine channel count from TIFF color type
        let channels_for =
            |ct: &tiff::ColorType, allow_alpha: bool| -> Result<usize, image::ImageError> {
                match ct {
                    tiff::ColorType::Gray(_) => Ok(1),
                    tiff::ColorType::RGB(_) => Ok(3),
                    tiff::ColorType::Palette(_) if allow_alpha => Ok(3),
                    tiff::ColorType::GrayA(_) if allow_alpha => Ok(2),
                    // A gray image with one extra sample is gray + alpha:
                    // the tiff crate reports a BlackIsZero image of two
                    // samples as `Multiband` (it never reports `GrayA`).
                    tiff::ColorType::Multiband { num_samples: 2, .. } if allow_alpha => Ok(2),
                    tiff::ColorType::RGBA(_) if allow_alpha => Ok(4),
                    _ => Err(image::ImageError::IoError(std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        format!("Unsupported TIFF color type: {ct:?}"),
                    ))),
                }
            };

        // Helper: the [H, W, C] shape of `len` decoded values — always 3D,
        // for consistency with PNG/JPEG decoding. The values must be one
        // sample per channel per pixel: a planar file decodes only its first
        // plane (`read_image`), which would otherwise reach `reshape` (an
        // assertion) a plane short.
        let shape_of = |len: usize, c: usize| -> Result<Vec<usize>, image::ImageError> {
            let shape = vec![height as usize, width as usize, c];
            if shape.iter().product::<usize>() == len {
                Ok(shape)
            } else {
                Err(image::ImageError::IoError(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!(
                        "Unsupported TIFF sample layout: decoded {len} values for a \
                         {height}x{width} image of {c} channels (planar TIFFs are not supported)"
                    ),
                )))
            }
        };

        // Convert the decoded data to ViewBuffer based on the data type
        match decoding_result {
            DecodingResult::U8(data) => {
                let channels = channels_for(&colortype, true)?;
                let shape = shape_of(data.len(), channels)?;
                Ok(ViewBuffer::from_vec(data).reshape(shape))
            }
            DecodingResult::U16(data) => {
                let channels = channels_for(&colortype, true)?;
                let shape = shape_of(data.len(), channels)?;
                Ok(ViewBuffer::from_vec(data).reshape(shape))
            }
            DecodingResult::F32(data) => {
                let channels = channels_for(&colortype, false)?;
                let shape = shape_of(data.len(), channels)?;
                Ok(ViewBuffer::from_vec(data).reshape(shape))
            }
            DecodingResult::F64(data) => {
                let channels = channels_for(&colortype, false)?;
                let shape = shape_of(data.len(), channels)?;
                Ok(ViewBuffer::from_vec(data).reshape(shape))
            }
            _ => Err(image::ImageError::IoError(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "Unsupported TIFF data type",
            ))),
        }
    }

    /// Saves a ViewBuffer to a file.
    pub fn save(buffer: &ViewBuffer, path: impl AsRef<Path>) -> Result<(), image::ImageError> {
        let dynamic_image = Self::to_dynamic_image(buffer)?;
        dynamic_image.save(path)
    }

    /// The gate every image encode passes, returning the buffer's channel
    /// count (1 to 4).
    ///
    /// The dtype/channel rule is ImageCodec's, not this function's: the
    /// planner refuses unencodable queries from the same table, and a second
    /// copy here is how the two would come to disagree. PNG is the widest of
    /// the 8/16-bit codecs, so it is the right gate for the path they share;
    /// JPEG and WebP narrow it further at their own entry points.
    fn check_encodable(codec: ImageCodec, buffer: &ViewBuffer) -> Result<usize, image::ImageError> {
        codec
            .check_shape(
                PlannedDType::Known(buffer.dtype()),
                Some(buffer.shape()),
                None,
            )
            .map_err(|msg| {
                image::ImageError::Parameter(image::error::ParameterError::from_kind(
                    image::error::ParameterErrorKind::Generic(msg),
                ))
            })?;
        let shape = buffer.shape();
        let channels = if shape.len() == 3 { shape[2] } else { 1 };
        if !matches!(channels, 1..=4) {
            return Err(image::ImageError::Parameter(
                image::error::ParameterError::from_kind(
                    image::error::ParameterErrorKind::DimensionMismatch,
                ),
            ));
        }
        Ok(channels)
    }

    /// Convert ViewBuffer -> DynamicImage.
    ///
    /// This is useful for interoperating with the image crate's APIs.
    /// The buffer must have U8 or U16 dtype and be in `[H, W, C]` where C is 1,
    /// 2, 3, or 4, or `[H, W]` (treated as single-channel). U8 buffers produce
    /// 8-bit `DynamicImage` variants; U16 buffers produce 16-bit variants (so a
    /// 16-bit buffer round-trips to a 16-bit PNG).
    pub fn to_dynamic_image(buffer: &ViewBuffer) -> Result<DynamicImage, image::ImageError> {
        let dtype = buffer.dtype();
        let channels = Self::check_encodable(ImageCodec::Png, buffer)?;
        let shape = buffer.shape();
        let (h, w) = (shape[0] as u32, shape[1] as u32);
        let contiguous = buffer.to_contiguous();

        let make_err = |label: &str| {
            image::ImageError::Parameter(image::error::ParameterError::from_kind(
                image::error::ParameterErrorKind::Generic(format!(
                    "Failed to create {label} ImageBuffer"
                )),
            ))
        };

        match dtype {
            DType::U8 => {
                let slice = contiguous.as_slice::<u8>();
                match channels {
                    4 => {
                        let img_buf =
                            ImageBuffer::<Rgba<u8>, Vec<u8>>::from_raw(w, h, slice.to_vec())
                                .ok_or_else(|| make_err("RGBA"))?;
                        Ok(DynamicImage::ImageRgba8(img_buf))
                    }
                    3 => {
                        let img_buf =
                            ImageBuffer::<Rgb<u8>, Vec<u8>>::from_raw(w, h, slice.to_vec())
                                .ok_or_else(|| make_err("RGB"))?;
                        Ok(DynamicImage::ImageRgb8(img_buf))
                    }
                    2 => {
                        let img_buf =
                            ImageBuffer::<LumaA<u8>, Vec<u8>>::from_raw(w, h, slice.to_vec())
                                .ok_or_else(|| make_err("LumaA"))?;
                        Ok(DynamicImage::ImageLumaA8(img_buf))
                    }
                    _ => {
                        let img_buf =
                            ImageBuffer::<Luma<u8>, Vec<u8>>::from_raw(w, h, slice.to_vec())
                                .ok_or_else(|| make_err("Luma"))?;
                        Ok(DynamicImage::ImageLuma8(img_buf))
                    }
                }
            }
            _ => {
                let slice = contiguous.as_slice::<u16>();
                match channels {
                    4 => {
                        let img_buf =
                            ImageBuffer::<Rgba<u16>, Vec<u16>>::from_raw(w, h, slice.to_vec())
                                .ok_or_else(|| make_err("RGBA16"))?;
                        Ok(DynamicImage::ImageRgba16(img_buf))
                    }
                    3 => {
                        let img_buf =
                            ImageBuffer::<Rgb<u16>, Vec<u16>>::from_raw(w, h, slice.to_vec())
                                .ok_or_else(|| make_err("RGB16"))?;
                        Ok(DynamicImage::ImageRgb16(img_buf))
                    }
                    2 => {
                        let img_buf =
                            ImageBuffer::<LumaA<u16>, Vec<u16>>::from_raw(w, h, slice.to_vec())
                                .ok_or_else(|| make_err("LumaA16"))?;
                        Ok(DynamicImage::ImageLumaA16(img_buf))
                    }
                    _ => {
                        let img_buf =
                            ImageBuffer::<Luma<u16>, Vec<u16>>::from_raw(w, h, slice.to_vec())
                                .ok_or_else(|| make_err("Luma16"))?;
                        Ok(DynamicImage::ImageLuma16(img_buf))
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every layout `to_rgb` reads: RGB unchanged, gray repeated, alpha
    /// dropped, in the input's dtype; anything else refused.
    #[test]
    fn to_rgb_repeats_gray_and_drops_alpha() {
        let image = |c: usize, px: &[u16]| {
            ViewBuffer::from_vec_with_shape(px.to_vec(), vec![1, px.len() / c, c])
        };
        let rgb = |buf: ViewBuffer| {
            let out = ImageAdapter::to_rgb(buf).unwrap().to_contiguous();
            assert_eq!(out.dtype(), DType::U16);
            (out.shape().to_vec(), out.as_slice::<u16>().to_vec())
        };
        let want = |px: &[u16]| (vec![1, px.len() / 3, 3], px.to_vec());
        assert_eq!(rgb(image(1, &[7, 900])), want(&[7, 7, 7, 900, 900, 900]));
        assert_eq!(
            rgb(image(2, &[7, 1, 900, 2])),
            want(&[7, 7, 7, 900, 900, 900])
        );
        assert_eq!(
            rgb(image(3, &[1, 2, 3, 4, 5, 6])),
            want(&[1, 2, 3, 4, 5, 6])
        );
        assert_eq!(
            rgb(image(4, &[1, 2, 3, 9, 4, 5, 6, 9])),
            want(&[1, 2, 3, 4, 5, 6])
        );
        let err = ImageAdapter::to_rgb(image(5, &[0; 5])).unwrap_err();
        assert!(err.contains("5-channel"), "{err}");
        let err = ImageAdapter::to_rgb(ViewBuffer::from_vec(vec![0u8; 3])).unwrap_err();
        assert!(err.contains("[H, W, C]"), "{err}");
    }

    /// A cropped image view ends at its last row's last pixel. The slice
    /// spanned `row_stride * height` elements, so a crop that stops short of
    /// the full width ran its slice past the end of the storage.
    #[test]
    fn a_cropped_view_does_not_reach_past_its_last_row() {
        use image::Luma;
        let full = ViewBuffer::from_vec_with_shape((0..24u8).collect::<Vec<_>>(), vec![4, 6]);
        // Rows 0..3, columns 0..4 of a 4 x 6 image: the stride stays 6.
        let crop = full.slice(&[0, 0], &[3, 4]);
        let view = crop
            .as_image_view::<Luma<u8>>()
            .expect("a crop has dense rows");
        assert_eq!((view.width, view.height, view.row_stride), (4, 3, 6));
        assert_eq!(view.data.len(), 6 * 2 + 4, "stride * (h - 1) + row length");
        assert_eq!(view.get_pixel(3, 2), &[(2 * 6 + 3) as u8]);
    }

    /// A gray + alpha image round-trips through TIFF as its two channels,
    /// stored as two samples per pixel (a BlackIsZero image with one extra,
    /// alpha, sample). The encoder expanded it to RGBA, which decoded as four
    /// channels; and a two-sample TIFF from another writer was refused.
    #[test]
    fn gray_alpha_tiff_round_trips_as_two_channels() {
        let u8_image: Vec<u8> = (0..24).map(|i| (i * 11 % 256) as u8).collect();
        let u16_image: Vec<u16> = (0..24).map(|i| (i * 2711 % 65536) as u16).collect();
        let cases = [
            ViewBuffer::from_vec_with_shape(u8_image, vec![3, 4, 2]),
            ViewBuffer::from_vec_with_shape(u16_image, vec![3, 4, 2]),
        ];
        for image in cases {
            let bytes = ImageAdapter::encode_tiff(&image).unwrap();
            let mut decoder = tiff::decoder::Decoder::new(std::io::Cursor::new(&bytes)).unwrap();
            let samples = match decoder.colortype().unwrap() {
                tiff::ColorType::GrayA(_) => 2,
                tiff::ColorType::Multiband { num_samples, .. } => num_samples,
                other => panic!("{:?} stored as {other:?}", image.dtype()),
            };
            assert_eq!(samples, 2, "{:?}", image.dtype());
            let back = ImageAdapter::decode_tiff(&bytes).unwrap();
            assert_eq!(back.shape(), &[3, 4, 2]);
            assert_eq!(back.dtype(), image.dtype());
            let (a, b) = (back.to_contiguous(), image.to_contiguous());
            let same = match image.dtype() {
                DType::U8 => a.as_slice::<u8>() == b.as_slice::<u8>(),
                _ => a.as_slice::<u16>() == b.as_slice::<u16>(),
            };
            assert!(same, "{:?} values changed", image.dtype());
        }
    }

    /// Every codec, every dtype, at the channel counts an image can have.
    const ALL_DTYPES: &[DType] = &[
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
    const ALL_CODECS: &[ImageCodec] = &[
        ImageCodec::Png,
        ImageCodec::Jpeg,
        ImageCodec::WebP,
        ImageCodec::Tiff,
    ];

    #[test]
    fn unknowns_are_never_a_rejection() {
        // The planner calls `check_support` with whatever it knows, which is
        // often less than the encoder will know. That is only sound if adding
        // information can turn an Ok into an Err but never the reverse —
        // otherwise the planner would refuse queries that execute perfectly.
        for &codec in ALL_CODECS {
            assert!(
                codec.check_support(None, None, None).is_ok(),
                "{codec:?} rejected a fully-unknown buffer"
            );
            for &dtype in ALL_DTYPES {
                for channels in 1..=4usize {
                    if codec
                        .check_support(Some(dtype), Some(3), Some(channels))
                        .is_ok()
                    {
                        // Every less-informed call must also be Ok.
                        assert!(codec.check_support(Some(dtype), Some(3), None).is_ok());
                        assert!(codec.check_support(None, Some(3), Some(channels)).is_ok());
                        assert!(codec.check_support(None, None, None).is_ok());
                    }
                }
            }
        }
    }

    /// Cells where the table is deliberately stricter than the raw encoder.
    ///
    /// `image`'s JPEG and WebP writers accept a 16-bit `DynamicImage` and
    /// quietly downconvert it to 8 bits. Silently halving a user's bit depth is
    /// worse than refusing, so the plugin has always rejected u16 into those
    /// two — see `test_jpeg_rejects_u16_with_actionable_error`. The table
    /// carries that product decision, which is why it says "no" where the
    /// adapter would have said "yes".
    const DELIBERATELY_STRICTER: &[(ImageCodec, DType)] = &[
        (ImageCodec::Jpeg, DType::U16),
        (ImageCodec::WebP, DType::U16),
    ];

    #[test]
    fn the_table_never_promises_what_an_encoder_cannot_deliver() {
        // The direction that matters. A table that admits something the
        // encoder then rejects is precisely the plan-then-fail bug this whole
        // mechanism exists to prevent: the planner would publish a schema and
        // `collect()` would die. The reverse (table stricter than the encoder)
        // is safe, and where it is intentional it is listed above.
        for &codec in ALL_CODECS {
            for &dtype in ALL_DTYPES {
                for channels in 1..=4usize {
                    let buf = ViewBuffer::from_vec_with_shape(
                        vec![0u8; 4 * channels],
                        vec![2, 2, channels],
                    )
                    .cast_to(dtype);
                    let permitted = codec
                        .check_support(Some(dtype), Some(3), Some(channels))
                        .is_ok();
                    let encodes = match codec {
                        ImageCodec::Png => {
                            ImageAdapter::encode(&buf, image::ImageFormat::Png).is_ok()
                        }
                        ImageCodec::Jpeg => {
                            ImageAdapter::encode_jpeg(&buf, 85, ChromaResolution::Full).is_ok()
                        }
                        ImageCodec::WebP => {
                            ImageAdapter::encode(&buf, image::ImageFormat::WebP).is_ok()
                        }
                        ImageCodec::Tiff => ImageAdapter::encode_tiff(&buf).is_ok(),
                    };
                    if permitted {
                        assert!(
                            encodes,
                            "{codec:?} with {dtype:?} x {channels}ch: the table \
                             permits it but the encoder rejects it — a query \
                             would plan and then fail at collect()"
                        );
                    } else if encodes {
                        assert!(
                            DELIBERATELY_STRICTER.contains(&(codec, dtype)),
                            "{codec:?} with {dtype:?} x {channels}ch: the table \
                             refuses something the encoder handles. If that is \
                             intended, add it to DELIBERATELY_STRICTER with the \
                             reason; otherwise the table is over-rejecting."
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn the_deliberate_narrowings_are_still_narrowings() {
        // Guards the exemption list itself: if `image` ever starts rejecting
        // 16-bit JPEG on its own, the entry becomes dead and should go, and if
        // the plugin ever stops refusing it the entry is actively wrong.
        for &(codec, dtype) in DELIBERATELY_STRICTER {
            assert!(
                codec.check_support(Some(dtype), Some(3), Some(1)).is_err(),
                "{codec:?}/{dtype:?} is listed as deliberately refused but the \
                 table admits it"
            );
        }
    }

    #[test]
    fn rank_one_is_not_an_image_for_any_codec() {
        for &codec in ALL_CODECS {
            assert!(codec.check_support(Some(DType::U8), Some(1), None).is_err());
            assert!(codec.check_support(Some(DType::U8), Some(4), None).is_err());
            assert!(codec.check_support(Some(DType::U8), Some(2), None).is_ok());
            assert!(codec.check_support(Some(DType::U8), Some(3), None).is_ok());
        }
    }

    #[test]
    fn test_image_roundtrip() {
        let data: Vec<u8> = vec![255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 0];
        let tb = ViewBuffer::from_vec(data).reshape(vec![2, 2, 3]);

        let encoded = ImageAdapter::encode(&tb, image::ImageFormat::Png).unwrap();
        assert!(!encoded.is_empty());

        let decoded = ImageAdapter::decode(&encoded).unwrap();
        assert_eq!(decoded.shape(), &[2, 2, 3]);
    }

    #[test]
    fn test_u16_png_round_trip_gray() {
        // 16-bit grayscale values that would be clipped/lost at 8 bits.
        let original_data: Vec<u16> = vec![65535, 30000, 12345, 1];
        let tb = ViewBuffer::from_vec(original_data.clone()).reshape(vec![2, 2, 1]);

        let encoded = ImageAdapter::encode(&tb, image::ImageFormat::Png).unwrap();
        assert!(!encoded.is_empty());

        let decoded = ImageAdapter::decode(&encoded).unwrap();
        assert_eq!(decoded.shape(), &[2, 2, 1]);
        assert_eq!(decoded.dtype(), DType::U16);
        assert_eq!(decoded.as_slice::<u16>(), &original_data);
    }

    #[test]
    fn test_u16_png_round_trip_rgb() {
        // Distinct 16-bit values across an RGB image.
        let original_data: Vec<u16> = vec![
            65535, 0, 30000, // px (0,0)
            12345, 54321, 100, // px (0,1)
            1, 2, 3, // px (1,0)
            40000, 41000, 42000, // px (1,1)
        ];
        let tb = ViewBuffer::from_vec(original_data.clone()).reshape(vec![2, 2, 3]);

        let encoded = ImageAdapter::encode(&tb, image::ImageFormat::Png).unwrap();
        assert!(!encoded.is_empty());

        let decoded = ImageAdapter::decode(&encoded).unwrap();
        assert_eq!(decoded.shape(), &[2, 2, 3]);
        assert_eq!(decoded.dtype(), DType::U16);
        assert_eq!(decoded.as_slice::<u16>(), &original_data);
    }

    #[test]
    fn test_to_dynamic_image_rejects_float_with_actionable_error() {
        let data: Vec<f32> = vec![1.0, 0.5, 0.25, 0.125];
        let tb = ViewBuffer::from_vec(data).reshape(vec![2, 2, 1]);

        let err = ImageAdapter::to_dynamic_image(&tb).unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("U8 or U16") && msg.contains("cast"),
            "unexpected error message: {msg}"
        );
    }

    #[test]
    fn test_jpeg_roundtrip() {
        let data: Vec<u8> = vec![255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 0];
        let tb = ViewBuffer::from_vec(data).reshape(vec![2, 2, 3]);

        let encoded = ImageAdapter::encode_jpeg(&tb, 85, ChromaResolution::Full).unwrap();
        assert!(!encoded.is_empty());

        let decoded = ImageAdapter::decode(&encoded).unwrap();
        assert_eq!(decoded.shape(), &[2, 2, 3]);
    }

    /// The JPEG `image` writes for `buf`: the whole encode, conversions
    /// included, as it was done before `kernels::jpeg_encode`.
    fn image_jpeg(buf: &ViewBuffer, quality: u8) -> Result<Vec<u8>, image::ImageError> {
        let mut bytes = Vec::new();
        let encoder = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut bytes, quality);
        ImageAdapter::to_dynamic_image(buf)?.write_with_encoder(encoder)?;
        Ok(bytes)
    }

    #[test]
    fn a_jpeg_is_the_image_crates_for_every_layout_and_dtype() {
        let (h, w) = (37, 75);
        for c in 1..=4 {
            let samples: Vec<u16> = (0..h * w * c).map(|i| (i * i * 977) as u16).collect();
            let narrow: Vec<u8> = samples.iter().map(|&v| (v >> 8) as u8).collect();
            for base in [ViewBuffer::from_vec(narrow), ViewBuffer::from_vec(samples)] {
                let base = base.reshape(vec![h, w, c]);
                let views = [
                    ("contiguous", base.clone()),
                    ("crop", base.slice(&[3, 5, 0], &[30, 70, c])),
                    ("flip_v", base.flip(&[0])),
                    ("flip_h", base.flip(&[1])),
                    ("transpose", base.permute(&[1, 0, 2])),
                    (
                        "rank 2",
                        base.slice(&[0, 0, 0], &[h, w, 1])
                            .to_contiguous()
                            .reshape(vec![h, w]),
                    ),
                ];
                for (layout, view) in views {
                    let what = format!("{layout} x{c} {:?}", view.dtype());
                    let encoded =
                        ImageAdapter::encode_jpeg(&view, 85, ChromaResolution::Full).unwrap();
                    assert!(encoded == image_jpeg(&view, 85).unwrap(), "{what}");
                    let default = ImageAdapter::encode(&view, image::ImageFormat::Jpeg).unwrap();
                    assert!(
                        default == image_jpeg(&view, 75).unwrap(),
                        "{what}, default quality"
                    );
                    // Half chroma: of 16-bit samples by way of the same conversion,
                    // and another file if there is any colour.
                    let half = |view| ImageAdapter::encode_jpeg(view, 85, ChromaResolution::Half);
                    let is_gray = view.shape().get(2).is_none_or(|&c| c < 3);
                    let narrow = ImageAdapter::to_dynamic_image(&view).unwrap();
                    let narrow = if is_gray {
                        narrow.into_luma8().into()
                    } else {
                        narrow.into_rgb8().into()
                    };
                    let narrow = ImageAdapter::from_dynamic_image(narrow);
                    let file = half(&view).unwrap();
                    assert!(file == half(&narrow).unwrap(), "{what}, half");
                    assert_eq!(file == encoded, is_gray, "{what}, half");
                }
            }
        }
    }

    #[test]
    fn a_jpeg_of_a_size_it_cannot_store_is_the_image_crates_error() {
        for shape in [
            [0, 5, 3],
            [5, 0, 3],
            [65536, 1, 3],
            [1, 65536, 1],
            [1, 70000, 4],
        ] {
            let buf =
                ViewBuffer::from_vec(vec![9u8; shape.iter().product()]).reshape(shape.to_vec());
            let error = ImageAdapter::encode_jpeg(&buf, 85, ChromaResolution::Full).unwrap_err();
            assert!(matches!(error, image::ImageError::Encoding(_)), "{error:?}");
            assert_eq!(
                error.to_string(),
                image_jpeg(&buf, 85).unwrap_err().to_string()
            );
        }
        let buf = ViewBuffer::from_vec(vec![9u8; 65535]).reshape(vec![1, 65535, 1]);
        assert!(
            ImageAdapter::encode_jpeg(&buf, 85, ChromaResolution::Full).unwrap()
                == image_jpeg(&buf, 85).unwrap()
        );
    }

    #[test]
    fn test_tiff_u8_encoding() {
        let data: Vec<u8> = vec![255, 128, 64, 32];
        let tb = ViewBuffer::from_vec(data).reshape(vec![2, 2]);

        let encoded = ImageAdapter::encode_tiff(&tb).unwrap();
        assert!(!encoded.is_empty());

        // Verify TIFF magic bytes
        assert_eq!(&encoded[0..4], b"II*\0"); // Little-endian TIFF header
    }

    #[test]
    fn test_tiff_f32_encoding() {
        let data: Vec<f32> = vec![1.0, 0.5, 0.25, 0.125];
        let tb = ViewBuffer::from_vec(data).reshape(vec![2, 2]);

        let encoded = ImageAdapter::encode_tiff(&tb).unwrap();
        assert!(!encoded.is_empty());

        // Verify TIFF magic bytes
        assert_eq!(&encoded[0..4], b"II*\0"); // Little-endian TIFF header
    }

    #[test]
    fn test_tiff_f32_round_trip() {
        let original_data: Vec<f32> = vec![1.0, 0.5, 0.25, 0.125];
        let original_buffer = ViewBuffer::from_vec(original_data.clone()).reshape(vec![2, 2]);

        // Encode to TIFF
        let encoded = ImageAdapter::encode_tiff(&original_buffer).unwrap();
        assert!(!encoded.is_empty());
        assert_eq!(&encoded[0..4], b"II*\0");

        // Decode back from TIFF
        let decoded_buffer = ImageAdapter::decode_tiff(&encoded).unwrap();

        // decode_tiff always returns 3D [H, W, C] (consistent with PNG/JPEG decode);
        // a 2x2 grayscale image decodes to [2, 2, 1].
        assert_eq!(decoded_buffer.shape(), &[2, 2, 1]);
        assert_eq!(decoded_buffer.dtype(), crate::core::dtype::DType::F32);

        // Verify data is preserved (floating-point precision)
        let decoded_data = decoded_buffer.as_slice::<f32>();
        assert_eq!(decoded_data.len(), original_data.len());

        for (original, decoded) in original_data.iter().zip(decoded_data.iter()) {
            assert!(
                (original - decoded).abs() < f32::EPSILON,
                "Original: {original}, Decoded: {decoded}"
            );
        }
    }

    #[test]
    fn test_tiff_u8_round_trip() {
        let original_data: Vec<u8> = vec![255, 128, 64, 32];
        let original_buffer = ViewBuffer::from_vec(original_data.clone()).reshape(vec![2, 2]);

        // Encode to TIFF
        let encoded = ImageAdapter::encode_tiff(&original_buffer).unwrap();
        assert!(!encoded.is_empty());
        assert_eq!(&encoded[0..4], b"II*\0");

        // Decode back from TIFF
        let decoded_buffer = ImageAdapter::decode_tiff(&encoded).unwrap();

        // decode_tiff always returns 3D [H, W, C] (consistent with PNG/JPEG decode);
        // a 2x2 grayscale image decodes to [2, 2, 1].
        assert_eq!(decoded_buffer.shape(), &[2, 2, 1]);
        assert_eq!(decoded_buffer.dtype(), crate::core::dtype::DType::U8);

        // Verify data is preserved exactly
        let decoded_data = decoded_buffer.as_slice::<u8>();
        assert_eq!(decoded_data, &original_data);
    }

    /// A decoded image's pixels become the buffer: every native variant hands
    /// its allocation over, so decoding costs the codec's one write and no
    /// second full-image copy.
    #[test]
    fn from_dynamic_image_takes_the_decoded_allocation() {
        use image::{ImageBuffer, Luma, LumaA, Rgb, Rgba};
        let (w, h) = (3u32, 2u32);
        let cases: Vec<(&str, DynamicImage, *const u8)> = {
            let mut v: Vec<(&str, DynamicImage, *const u8)> = Vec::new();
            macro_rules! case {
                ($name:literal, $px:ty, $t:ty, $variant:ident) => {{
                    let img = ImageBuffer::<$px, Vec<$t>>::new(w, h);
                    let ptr = img.as_raw().as_ptr() as *const u8;
                    v.push(($name, DynamicImage::$variant(img), ptr));
                }};
            }
            case!("luma8", Luma<u8>, u8, ImageLuma8);
            case!("lumaa8", LumaA<u8>, u8, ImageLumaA8);
            case!("rgb8", Rgb<u8>, u8, ImageRgb8);
            case!("rgba8", Rgba<u8>, u8, ImageRgba8);
            case!("luma16", Luma<u16>, u16, ImageLuma16);
            case!("lumaa16", LumaA<u16>, u16, ImageLumaA16);
            case!("rgb16", Rgb<u16>, u16, ImageRgb16);
            case!("rgba16", Rgba<u16>, u16, ImageRgba16);
            case!("rgb32f", Rgb<f32>, f32, ImageRgb32F);
            case!("rgba32f", Rgba<f32>, f32, ImageRgba32F);
            v
        };
        for (name, img, ptr) in cases {
            let buf = ImageAdapter::from_dynamic_image(img);
            assert_eq!(buf.data.as_ptr(), ptr, "{name}: decoded pixels were copied");
        }
    }

    /// A little-endian, uncompressed 8-bit TIFF of one strip per plane,
    /// written by hand so a test can describe the layouts other writers
    /// produce and this crate's encoder never does: planar files, extra
    /// samples. `photometric` is 1 (BlackIsZero) or 2 (RGB); `extra` is the
    /// ExtraSamples tag (0 unspecified, 1 associated alpha, 2 unassociated).
    fn hand_tiff(
        width: u32,
        height: u32,
        photometric: u16,
        planar: bool,
        extra: &[u16],
        strips: &[Vec<u8>],
    ) -> Vec<u8> {
        const SHORT: u16 = 3;
        const LONG: u16 = 4;
        let samples = if photometric == 2 { 3 } else { 1 } + extra.len() as u16;
        let mut data_end = 8 + strips.iter().map(|s| s.len() as u32).sum::<u32>();
        data_end += data_end % 2;
        let mut out = b"II\x2a\x00".to_vec();
        out.extend_from_slice(&data_end.to_le_bytes());
        let mut offsets = Vec::new();
        for strip in strips {
            offsets.push(out.len() as u32);
            out.extend_from_slice(strip);
        }
        out.resize(data_end as usize, 0);
        let shorts = |v: &[u16]| {
            (
                SHORT,
                v.len() as u32,
                v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>(),
            )
        };
        let longs = |v: &[u32]| {
            (
                LONG,
                v.len() as u32,
                v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>(),
            )
        };
        let counts: Vec<u32> = strips.iter().map(|s| s.len() as u32).collect();
        let mut entries = vec![
            (256u16, longs(&[width])),
            (257, longs(&[height])),
            (258, shorts(&vec![8; samples as usize])),
            (259, shorts(&[1])),
            (262, shorts(&[photometric])),
            (273, longs(&offsets)),
            (277, shorts(&[samples])),
            (278, longs(&[height])),
            (279, longs(&counts)),
            (284, shorts(&[if planar { 2 } else { 1 }])),
        ];
        if !extra.is_empty() {
            entries.push((338, shorts(extra)));
        }
        // Values wider than four bytes follow the directory.
        let ifd_len = 2 + 12 * entries.len() as u32 + 4;
        let mut spill = Vec::new();
        out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        for (tag, (ty, count, bytes)) in entries {
            out.extend_from_slice(&tag.to_le_bytes());
            out.extend_from_slice(&ty.to_le_bytes());
            out.extend_from_slice(&count.to_le_bytes());
            if bytes.len() <= 4 {
                let mut inline = bytes;
                inline.resize(4, 0);
                out.extend_from_slice(&inline);
            } else {
                let at = data_end + ifd_len + spill.len() as u32;
                out.extend_from_slice(&at.to_le_bytes());
                spill.extend_from_slice(&bytes);
            }
        }
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&spill);
        out
    }

    fn decoded(tiff: &[u8]) -> (Vec<usize>, Vec<u8>) {
        let buf = ImageAdapter::decode_tiff(tiff).expect("decodes");
        (
            buf.shape().to_vec(),
            buf.to_contiguous().as_slice::<u8>().to_vec(),
        )
    }

    /// The hand-written file is read as written: a plain chunky RGB image.
    #[test]
    fn a_hand_written_rgb_tiff_decodes_as_written() {
        let pixels: Vec<u8> = (0..12).collect();
        let tiff = hand_tiff(2, 2, 2, false, &[], std::slice::from_ref(&pixels));
        assert_eq!(decoded(&tiff), (vec![2, 2, 3], pixels));
    }

    /// An alpha extra sample is a fourth channel.
    #[test]
    fn an_rgb_tiff_with_an_alpha_sample_decodes_as_rgba() {
        let pixels: Vec<u8> = (0..16).collect();
        for alpha in [1, 2] {
            let tiff = hand_tiff(2, 2, 2, false, &[alpha], std::slice::from_ref(&pixels));
            assert_eq!(
                decoded(&tiff),
                (vec![2, 2, 4], pixels.clone()),
                "ExtraSamples={alpha}"
            );
        }
    }

    /// An unspecified extra sample is not alpha: the tiff crate (0.11) drops
    /// it, and the image is its three colour channels.
    #[test]
    fn an_unspecified_extra_sample_is_dropped() {
        let pixels: Vec<u8> = (0..16).collect();
        let tiff = hand_tiff(2, 2, 2, false, &[0], std::slice::from_ref(&pixels));
        let rgb: Vec<u8> = pixels.chunks(4).flat_map(|p| p[..3].to_vec()).collect();
        assert_eq!(decoded(&tiff), (vec![2, 2, 3], rgb));
    }

    /// A planar file is refused with an error. The tiff crate's `read_image`
    /// decodes only its first plane, which used to reach `reshape` a plane
    /// short and panic there.
    #[test]
    fn a_planar_tiff_is_an_error_not_a_panic() {
        let planes: Vec<Vec<u8>> = (0..3u8).map(|c| vec![c * 10; 4]).collect();
        let tiff = hand_tiff(2, 2, 2, true, &[], &planes);
        let err = ImageAdapter::decode_tiff(&tiff).expect_err("a planar TIFF is refused");
        assert!(err.to_string().contains("planar"), "{err}");
    }
}
