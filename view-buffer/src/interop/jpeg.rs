//! JPEG decoding: the one way a JPEG's bytes become pixels.
//!
//! [`Jpeg`] is a file whose headers are parsed, once: its size, colour and
//! orientation tag are read from that parse, and so is every decode of it, at
//! full size or at an IDCT scale, in colour or luma alone. The decoder is
//! zune-jpeg (`vendor/zune-jpeg/VENDORED.md`), whose pixels are
//! libjpeg-turbo's. `image` wraps the same decoder, but copies the file first
//! and parses its headers again for each thing asked of it.

use std::ops::Range;

use image::error::{DecodingError, ImageFormatHint, LimitError, LimitErrorKind};
use image::{ImageError, ImageFormat};
use zune_jpeg::zune_core::bytestream::ZCursor;
use zune_jpeg::zune_core::colorspace::ColorSpace;
use zune_jpeg::zune_core::options::DecoderOptions;
use zune_jpeg::JpegDecoder;

pub use zune_jpeg::{JpegScale, Team};

use super::image::ImageAdapter;
use crate::core::buffer::ViewBuffer;

/// The calling thread by itself.
pub struct Alone;

impl Team for Alone {
    fn size(&self) -> usize {
        1
    }

    fn run(&self, pieces: usize, work: &(dyn Fn(usize) + Sync)) {
        (0..pieces).for_each(work);
    }
}

/// A JPEG file with its headers parsed, ready to decode.
pub struct Jpeg<'a> {
    decoder: JpegDecoder<ZCursor<&'a [u8]>>,
    width: usize,
    height: usize,
    stored: ColorSpace,
    /// Whether the faster decode has left the file to `decode`: it would again.
    left: bool,
}

fn error(e: impl Into<Box<dyn std::error::Error + Send + Sync>>) -> ImageError {
    ImageError::Decoding(DecodingError::new(
        ImageFormatHint::Exact(ImageFormat::Jpeg),
        e,
    ))
}

/// What the frame header of a JPEG states.
#[derive(Debug, PartialEq)]
pub(super) struct Frame {
    pub(super) height: usize,
    pub(super) width: usize,
    pub(super) components: usize,
    /// Of a sample.
    pub(super) bits: usize,
}

/// The JPEGs of a file whose tables are apart from them, as in a TIFF, or are not.
pub(super) struct Jpegs<'t> {
    /// A file of tables, for those that have them there.
    tables: Option<&'t [u8]>,
    /// Whether they are that and nothing else, so that a frame header is the first one of
    /// its JPEG.
    is_plain: bool,
}

/// What comes after a run of whole segments that are neither a frame nor a scan.
fn after_segments(mut bytes: &[u8]) -> &[u8] {
    // Tables, the restart interval, what applications add, and comments.
    while let [0xff, 0xc4 | 0xdb | 0xdd | 0xe0..=0xef | 0xfe, high, low, ..] = bytes {
        let length = usize::from(u16::from_be_bytes([*high, *low]));
        match bytes.get(2 + length..) {
            Some(after) if length >= 2 => bytes = after,
            _ => break,
        }
    }
    bytes
}

impl<'t> Jpegs<'t> {
    pub(super) fn new(tables: Option<&'t [u8]>) -> Self {
        // Without its start marker, and as far as the end marker that is left out.
        let rest = tables.map(|tables| {
            let tables = &tables[..tables.len().saturating_sub(2)];
            after_segments(tables.get(2..).unwrap_or_default())
        });
        Self {
            tables,
            is_plain: rest.is_none_or(<[u8]>::is_empty),
        }
    }

    /// The frame header of one of them, also of one that [`Jpeg::open`] refuses: for a
    /// decoder that is not this one.
    pub(super) fn frame(&self, bytes: &[u8]) -> Option<Frame> {
        // In a sound file nothing but whole segments comes before it: a hundredth of the
        // time that it takes to read the tables in them.
        let rest = after_segments(bytes.get(2..).unwrap_or_default());
        if let (true, [0xff, kind, high, low, bits, h1, h0, w1, w0, components, ..]) =
            (self.is_plain, rest)
        {
            // The kinds that zune reads, with the length that it asks for.
            let is_read = matches!(kind, 0xc0..=0xc3 | 0xc9..=0xcb);
            let length = u16::from_be_bytes([*high, *low]);
            if is_read && length == 8 + 3 * u16::from(*components) {
                return Some(Frame {
                    height: usize::from(u16::from_be_bytes([*h1, *h0])),
                    width: usize::from(u16::from_be_bytes([*w1, *w0])),
                    components: usize::from(*components),
                    bits: usize::from(*bits),
                });
            }
        }
        // Without the end marker of the tables and the start marker after them.
        let joined = self.tables.map(|tables| {
            let tables = &tables[..tables.len().saturating_sub(2)];
            [tables, bytes.get(2..).unwrap_or_default()].concat()
        });
        let decoder = Jpeg::parse(joined.as_deref().unwrap_or(bytes)).ok()?;
        let (width, height) = decoder.dimensions()?;
        let info = decoder.info()?;
        Some(Frame {
            height,
            width,
            components: usize::from(info.components),
            // zune's name for it.
            bits: usize::from(info.pixel_density),
        })
    }
}

impl<'a> Jpeg<'a> {
    /// Whether `bytes` start as a JPEG does.
    pub fn is_jpeg(bytes: &[u8]) -> bool {
        bytes.starts_with(&[0xFF, 0xD8, 0xFF])
    }

    /// Parse the headers. Damage further on shows only in a decode; a file
    /// no decode takes is refused here, so that nothing is said of its
    /// pixels: one of 12- or 16-bit samples, or of no height (it is stored
    /// after the pixels, or missing).
    pub fn open(bytes: &'a [u8]) -> Result<Self, ImageError> {
        let decoder = Self::parse(bytes)?;
        // zune's name for the samples' precision.
        let bits = decoder.info().map_or(8, |info| info.pixel_density);
        if bits != 8 {
            return Err(error(format!(
                "{bits}-bit samples; only 8-bit ones are decoded"
            )));
        }
        match (decoder.dimensions(), decoder.input_colorspace()) {
            (Some((_, 0)), _) => Err(error("no height in the frame header")),
            (Some((width, height)), Some(stored)) => Ok(Self {
                decoder,
                width,
                height,
                stored,
                left: false,
            }),
            _ => Err(error("no frame header")),
        }
    }

    #[allow(
        clippy::disallowed_methods,
        reason = "the one place that decodes a JPEG"
    )]
    fn parse(bytes: &'a [u8]) -> Result<JpegDecoder<ZCursor<&'a [u8]>>, ImageError> {
        // The size limit is `decode`'s budget, not zune's own; damaged data
        // decodes as far as it goes, as libjpeg's does.
        let options = DecoderOptions::default()
            .set_strict_mode(false)
            .set_max_width(usize::MAX)
            .set_max_height(usize::MAX);
        let mut decoder = JpegDecoder::new_with_options(ZCursor::new(bytes), options);
        decoder.decode_headers().map_err(error)?;
        Ok(decoder)
    }

    /// The stored `(width, height)`.
    pub fn size(&self) -> (usize, usize) {
        (self.width, self.height)
    }

    /// The channels a full decode gives: 1 for a grayscale file, 3 (RGB) for
    /// every other.
    pub fn channels(&self) -> usize {
        self.output().num_components()
    }

    /// The EXIF orientation tag (1..=8), as
    /// [`ImageAdapter::orientation`] reads it.
    pub fn orientation(&self) -> Option<u8> {
        let tag = image::metadata::Orientation::from_exif_chunk(self.decoder.exif()?)?;
        Some(tag.to_exif())
    }

    /// Whether the file's luma can be decoded alone: it stores colour as luma
    /// and chroma, the luma at full size.
    pub fn has_plain_luma(&self) -> bool {
        self.stored == ColorSpace::YCbCr
            && self.decoder.first_component_is_full_size() == Some(true)
    }

    fn output(&self) -> ColorSpace {
        match self.stored {
            ColorSpace::Luma => ColorSpace::Luma,
            _ => ColorSpace::RGB,
        }
    }

    /// The whole image, `[H, W, 1]` for a grayscale file and `[H, W, 3]` RGB
    /// for every other; refused when that is over
    /// [`ImageAdapter::within_decode_budget`]. The threads of `team` may share
    /// a large one.
    pub fn decode(self, team: &dyn Team) -> Result<ViewBuffer, ImageError> {
        if !self.full_size_within_budget() {
            return Err(ImageError::Limits(LimitError::from_kind(
                LimitErrorKind::InsufficientMemory,
            )));
        }
        let output = self.output();
        self.decode_as(None, output, team)
    }

    /// Whether [`decode`](Self::decode) would allocate no more than the
    /// decode budget.
    pub fn full_size_within_budget(&self) -> bool {
        let pixels = self.width as u64 * self.height as u64;
        ImageAdapter::within_decode_budget(pixels * self.channels() as u64)
    }

    /// The image at `scale` of its size, each side rounded up, as libjpeg's
    /// scaled decode gives it, and with `luma` a file's Y channel alone
    /// (`[H, W, 1]`) where it [has a plain one](Self::has_plain_luma): in one
    /// decode that skips the work the result does not need. `None` as `scale`
    /// is the full size.
    ///
    /// Holds itself to no budget: see
    /// [`full_size_within_budget`](Self::full_size_within_budget) and
    /// [`scaled_bytes`](Self::scaled_bytes).
    pub fn decode_reduced(
        self,
        scale: Option<JpegScale>,
        luma: bool,
        team: &dyn Team,
    ) -> Result<ViewBuffer, ImageError> {
        let output = self.reduced_output(luma);
        self.decode_as(scale, output, team)
    }

    fn reduced_output(&self, luma: bool) -> ColorSpace {
        match luma && self.has_plain_luma() {
            true => ColorSpace::Luma,
            false => self.output(),
        }
    }

    fn set_output(&mut self, scale: Option<JpegScale>, output: ColorSpace) {
        let options = self.decoder.options();
        let options = options
            .jpeg_set_out_colorspace(output)
            .jpeg_set_scale(scale);
        self.decoder.set_options(options);
    }

    /// Whether [`decode_window`](Self::decode_window) gives anything on this
    /// machine.
    pub fn decodes_windows() -> bool {
        #[cfg(any(
            all(target_vendor = "apple", target_arch = "aarch64"),
            target_arch = "x86_64"
        ))]
        return zune_jpeg::has_sound_kernels();
        #[cfg(not(any(
            all(target_vendor = "apple", target_arch = "aarch64"),
            target_arch = "x86_64"
        )))]
        false
    }

    /// The part of [`decode_reduced`](Self::decode_reduced)'s image that is in
    /// `window`, rows and columns of it, and nothing else: `[h, w, C]`, in less
    /// time. `None` where only a decode of the whole image gives it (a damaged
    /// file, an unusual one, a processor that [`decodes_windows`](Self::decodes_windows)
    /// says cannot), which `self` can be
    /// asked for next.
    ///
    /// The pixels are those of the whole decode, and a file that gives them is
    /// one that does not fail: damage below the window is not seen, but it is
    /// of the kind that decodes as far as it goes.
    pub fn decode_window(
        &mut self,
        scale: Option<JpegScale>,
        luma: bool,
        window: [Range<usize>; 2],
        team: &dyn Team,
    ) -> Option<ViewBuffer> {
        let output = self.reduced_output(luma);
        let shape = vec![window[0].len(), window[1].len(), output.num_components()];
        self.set_output(scale, output);
        let pixels = self.decode_sound(Some(window), team)?;
        Some(ViewBuffer::from_vec_with_shape(pixels, shape))
    }

    /// The `(width, height)` of a decode at `scale`; `None` for a file that
    /// has no scaled decode (a lossless one).
    pub fn scaled_size(&self, scale: JpegScale) -> Option<(usize, usize)> {
        self.decoder.scaled_dimensions(scale)
    }

    /// About the most bytes a decode at `scale` holds at once: its output,
    /// the channel planes that is put together from, and for a file whose
    /// coefficients are kept until its last scan (a progressive one, or one
    /// with its channels in separate scans) those, at full size whatever the
    /// scale.
    pub fn scaled_bytes(&self, scale: JpegScale) -> Option<u64> {
        let (width, height) = self.scaled_size(scale)?;
        let components = self.stored.num_components() as u64;
        let scaled = width as u64 * height as u64 * components;
        let coefficients = match self.decoder.buffers_all_coefficients()? {
            false => 0,
            true => {
                let bytes = match self.decoder.info()?.sof.is_progressive() {
                    true => size_of::<i16>(),
                    false => size_of::<i32>(),
                };
                self.width as u64 * self.height as u64 * components * bytes as u64
            }
        };
        Some(2 * scaled + coefficients)
    }

    /// The pixels `decode` gives, in two thirds of the time or less, of an undamaged
    /// file, baseline or progressive: most photos (`vendor/zune-jpeg/src/sound.rs`).
    /// `None` for any other. With a `window`, only the pixels in that. It is asked
    /// on x86-64 (where it needs AVX2 and says so itself) and on Apple's cores: on
    /// other ARM cores it has not been measured.
    fn decode_sound(
        &mut self,
        window: Option<[Range<usize>; 2]>,
        team: &dyn Team,
    ) -> Option<Vec<u8>> {
        if self.left {
            return None;
        }
        #[cfg(any(
            all(target_vendor = "apple", target_arch = "aarch64"),
            target_arch = "x86_64"
        ))]
        let pixels = self.decoder.decode_sound(window, team);
        #[cfg(not(any(
            all(target_vendor = "apple", target_arch = "aarch64"),
            target_arch = "x86_64"
        )))]
        let pixels = {
            let _ = (window, team);
            None
        };
        self.left = pixels.is_none();
        pixels
    }

    fn decode_as(
        mut self,
        scale: Option<JpegScale>,
        output: ColorSpace,
        team: &dyn Team,
    ) -> Result<ViewBuffer, ImageError> {
        self.set_output(scale, output);
        let pixels = match self.decode_sound(None, team) {
            Some(pixels) => pixels,
            None => self.decoder.decode().map_err(error)?,
        };
        let (w, h) = self
            .decoder
            .output_dimensions()
            .ok_or_else(|| error("no output size"))?;
        let shape = vec![h, w, output.num_components()];
        if pixels.len() != shape.iter().product::<usize>() {
            return Err(error("the decoded pixels do not fill the image"));
        }
        Ok(ViewBuffer::from_vec_with_shape(pixels, shape))
    }
}
