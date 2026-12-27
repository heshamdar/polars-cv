//! OpenEXR: the decode, with the header reader and the codecs of the exr crate.
//!
//! `image` decodes these files as well, and holds the picture to its limits, but not
//! what it takes to get there. The pixels are stored in chunks, some lines at a time
//! or a tile each. The crate makes room for a chunk as the header describes it, for
//! more of them at once than there are threads, so 400 bytes could ask for terabytes;
//! and an allocation that fails ends the process. So does a panic in one of the threads
//! that it starts for every file.
//!
//! Here a chunk has to be in the file, in its place, and long enough for its pixels
//! before there is room made for them, and those in hand fit the decode budget, unless
//! it is one alone. So only files that cannot be sound are refused for what a chunk takes.

use std::panic::resume_unwind;
use std::sync::{Mutex, OnceLock, PoisonError};
use std::thread;

use exr::block::chunk::{
    Chunk, CompressedBlock, CompressedScanLineBlock, CompressedTileBlock, TileCoordinates,
};
use exr::block::UncompressedBlock;
use exr::math::Vec2;
use exr::meta::attribute::{Compression, IntegerBounds, SampleType};
use exr::meta::header::Header;
use exr::meta::{BlockDescription, MetaData};
use half::f16;
use half::slice::HalfFloatSliceExt;
use image::error::{DecodingError, ImageFormatHint, LimitError, LimitErrorKind};
use image::{ImageError, ImageFormat, ImageResult};

use crate::core::buffer::ViewBuffer;
use crate::interop::image::ImageAdapter;
use crate::interop::jpeg::Team;

/// The most bytes of pixels that one byte of a chunk can hold.
fn most_per_byte(codec: Compression) -> usize {
    match codec {
        Compression::Uncompressed => 1,
        // Two bytes for a run of 128.
        Compression::RLE => 64,
        // Three bytes for 16 halves.
        Compression::B44 | Compression::B44A => 11,
        // Nine bits for 255 times the value before, of two bytes.
        Compression::PIZ => 454,
        // Deflate has two bits for a run of 258.
        Compression::ZIP1 | Compression::ZIP16 => 1032,
        // The same, of three bytes in four.
        Compression::PXR24 => 1376,
        // The crate refuses the others by their name, and makes no room for them.
        _ => usize::MAX,
    }
}

/// The pixels of a layer that are worth sharing with another thread: half a millisecond's
/// work with ZIP, and one and a half with PIZ.
const PIXELS_IN_A_PIECE: usize = 1 << 14;

/// The most bytes of pixels to unpack on a thread that lives on: with ZIP and RLE the
/// crate keeps a buffer of the largest chunk so far for each.
const MOST_KEPT: usize = 16 << 20;

fn error(message: impl ToString) -> ImageError {
    let format = ImageFormatHint::Exact(ImageFormat::OpenExr);
    ImageError::Decoding(DecodingError::new(format, message.to_string()))
}

/// Whether `bytes` start as an OpenEXR file does.
pub(super) fn is_exr(bytes: &[u8]) -> bool {
    bytes.starts_with(&exr::meta::magic_number::BYTES)
}

/// The first layer with the channels R, G and B, as `[H, W, 3]` of `f32`, or as
/// `[H, W, 4]` if it has an A: what the display window shows of it, and zero where the
/// layer has no pixels. The threads of `team` may share the work.
pub(super) fn decode(file: &[u8], team: &dyn Team) -> ImageResult<ViewBuffer> {
    // As `exr::block::read` does it, which does not say where the tables are.
    let mut tables = file;
    let meta = MetaData::read_from_buffered(&mut tables, true).map_err(error)?;
    MetaData::validate(&meta.headers, false).map_err(error)?;
    let layer = (0..meta.headers.len())
        .find_map(|index| Layer::with_colors(&meta, index))
        .ok_or_else(|| error("image does not contain non-deep rgb channels"))?;

    let Vec2(width, height) = layer.shown().size;
    let shape = vec![height, width, layer.colors.len()];
    let bytes = (shape.iter()).fold(size_of::<f32>() as u64, |bytes, &size| {
        bytes.saturating_mul(size as u64)
    });
    if !ImageAdapter::within_decode_budget(bytes) {
        let kind = LimitErrorKind::InsufficientMemory;
        return Err(ImageError::Limits(LimitError::from_kind(kind)));
    }
    let chunks = layer.chunks(file, tables).map_err(error)?;
    let mut picture = vec![0.0; shape.iter().product()];
    let bands = layer.bands(&chunks, &mut picture);
    let pieces = layer.pieces(&chunks);
    let failed = OnceLock::new();
    let work = |piece: usize| {
        for chunk in &chunks[piece * chunks.len() / pieces..(piece + 1) * chunks.len() / pieces] {
            let block = layer.unpack(chunk);
            if failed.get().is_some() {
                return;
            }
            match block {
                Ok(block) => {
                    // Shared by the tiles that are side by side.
                    let band = &bands[chunk.place.tile_index.1];
                    let mut band = band.lock().unwrap_or_else(PoisonError::into_inner);
                    layer.show(&block, &mut band);
                }
                Err(error) => {
                    failed.get_or_init(|| error);
                    return;
                }
            }
        }
    };
    match pieces {
        1 => work(0),
        _ => team.run(pieces, &work),
    }
    match failed.into_inner() {
        Some(failure) => Err(error(failure)),
        None => Ok(ViewBuffer::from_vec_with_shape(picture, shape)),
    }
}

/// A channel of a layer: the bytes that a pixel has before it, and its type.
struct Channel {
    offset: usize,
    kind: SampleType,
}

/// A chunk of a layer: which it is, its pixels in the layer, and what they are packed in.
struct Stored<'f> {
    place: TileCoordinates,
    pixels: IntegerBounds,
    bytes: &'f [u8],
}

/// The rows of the picture, from `top` on, that lines stored together or tiles side by
/// side have pixels for.
struct Band<'a> {
    top: usize,
    rows: &'a mut [f32],
}

/// The layer of a file that is the picture.
struct Layer<'m> {
    meta: &'m MetaData,
    index: usize,
    header: &'m Header,
    /// R, G and B, and A if there is one.
    colors: Vec<Channel>,
}

impl<'m> Layer<'m> {
    fn with_colors(meta: &'m MetaData, index: usize) -> Option<Self> {
        let header = &meta.headers[index];
        let find = |name: &[u8]| {
            let mut channels = header.channels.channels_with_byte_offset();
            let found = channels.find(|(_, channel)| channel.name.as_slice() == name);
            found.map(|(offset, channel)| Channel {
                offset,
                kind: channel.sample_type,
            })
        };
        let mut colors = vec![find(b"R")?, find(b"G")?, find(b"B")?];
        colors.extend(find(b"A"));
        Some(Self {
            meta,
            index,
            header,
            colors,
        })
    }

    /// What the picture shows, in the coordinates that a file has for all its layers.
    fn shown(&self) -> IntegerBounds {
        self.header.shared_attributes.display_window
    }

    /// Where a pixel of the layer is in the picture, which may be outside of it.
    fn in_picture(&self, Vec2(x, y): Vec2<i32>) -> (i64, i64) {
        let Vec2(right, down) = self.header.own_attributes.layer_position;
        let Vec2(left, top) = self.shown().position;
        let place = |at, from, to| i64::from(at) + i64::from(from) - i64::from(to);
        (place(x, right, left), place(y, down, top))
    }

    fn unpacked_size(&self, chunk: &Stored) -> usize {
        let Vec2(columns, lines) = chunk.pixels.size;
        let pixels = columns.saturating_mul(lines);
        pixels.saturating_mul(self.header.channels.bytes_per_pixel)
    }

    /// The chunks of the layer at its full size. `tables` is the file from its chunk
    /// tables on: 8 bytes for each chunk, one layer after the other.
    fn chunks<'f>(&self, file: &'f [u8], tables: &[u8]) -> Result<Vec<Stored<'f>>, &'static str> {
        let before = self.meta.headers[..self.index].iter();
        let before = before.fold(0, |sum: usize, layer| sum.saturating_add(layer.chunk_count));
        let table = (tables.as_chunks::<8>().0.get(before..))
            .and_then(|table| table.get(..self.header.chunk_count))
            .ok_or("the chunk table is cut off")?;
        // As the crate has it: a chunk that would not get smaller is stored as it is.
        let Vec2(columns, lines) = self.header.max_block_pixel_size();
        let longest = columns.saturating_mul(lines);
        let longest = longest.saturating_mul(self.header.channels.bytes_per_pixel);
        let most = most_per_byte(self.header.compression);
        (table.iter().zip(self.header.blocks_increasing_y_order()))
            .filter(|(_, tile)| tile.location.is_largest_resolution_level())
            .map(|(offset, tile)| {
                let place = tile.location;
                let pixels = self.header.get_absolute_block_pixel_coordinates(place);
                let pixels = pixels.map_err(|_| "a chunk is outside of its layer")?;
                let bytes = usize::try_from(u64::from_le_bytes(*offset)).ok();
                let bytes = bytes
                    .and_then(|offset| self.chunk_at(file.get(offset..)?, place, pixels))
                    .ok_or("a chunk is not where the table has it")?;
                let chunk = Stored {
                    place,
                    pixels,
                    bytes,
                };
                if self.unpacked_size(&chunk) > bytes.len().saturating_mul(most) {
                    return Err("a chunk is too short for its pixels");
                }
                match bytes.len() > longest {
                    true => Err("a chunk is too long for its pixels"),
                    false => Ok(chunk),
                }
            })
            .collect()
    }

    /// The bytes of the chunk that `file` begins with, if it is the one of that place.
    fn chunk_at<'f>(
        &self,
        file: &'f [u8],
        place: TileCoordinates,
        pixels: IntegerBounds,
    ) -> Option<&'f [u8]> {
        // It says which it is, first of which layer if there may be several.
        let (index, Vec2(x, y)) = (self.index as i64, place.tile_index);
        let line = i64::from(self.header.own_attributes.layer_position.1 + pixels.position.1);
        let numbers: &[i64] = match self.header.blocks {
            BlockDescription::Tiles(_) => &[index, x as i64, y as i64, 0, 0],
            BlockDescription::ScanLines => &[index, line],
        };
        let mut rest = file;
        let mut next = || {
            let (number, after) = rest.split_first_chunk()?;
            rest = after;
            Some(i64::from(i32::from_le_bytes(*number)))
        };
        let numbers = &numbers[usize::from(!self.meta.requirements.is_multilayer())..];
        if !numbers.iter().all(|&number| next() == Some(number)) {
            return None;
        }
        let length = usize::try_from(next()?).ok()?;
        rest.get(..length)
    }

    /// The picture in bands of rows, from the top down: one for each index that a tile or
    /// a block of lines can have from there.
    fn bands<'a>(&self, chunks: &[Stored], picture: &'a mut [f32]) -> Vec<Mutex<Band<'a>>> {
        let Vec2(width, height) = self.shown().size;
        let (mut top, mut rest) = (0, picture);
        (chunks.chunk_by(|a, b| a.place.tile_index.1 == b.place.tile_index.1))
            .map(|chunks| {
                let (_, end) = self.in_picture(chunks[0].pixels.end());
                let end = end.clamp(top as i64, height as i64) as usize;
                let rows = (end - top) * width * self.colors.len();
                let (rows, below) = std::mem::take(&mut rest).split_at_mut(rows);
                rest = below;
                let top = std::mem::replace(&mut top, end);
                Mutex::new(Band { top, rows })
            })
            .collect()
    }

    /// How many pieces to unpack the chunks in, of which as many are in hand as there are
    /// threads: ones that are worth sharing, and that all have room in the decode budget
    /// for the largest chunk.
    fn pieces(&self, chunks: &[Stored]) -> usize {
        let largest = chunks.iter().map(|chunk| self.unpacked_size(chunk)).max();
        let largest = largest.unwrap_or(0).max(1) as u64;
        let room = ImageAdapter::decode_budget().map_or(u64::MAX, |budget| budget / largest);
        let Vec2(columns, lines) = self.header.layer_size;
        let worth = columns.saturating_mul(lines) / PIXELS_IN_A_PIECE;
        (chunks.len().min(worth) as u64).min(room).max(1) as usize
    }

    fn unpack(&self, chunk: &Stored) -> exr::error::Result<UncompressedBlock> {
        if self.unpacked_size(chunk) <= MOST_KEPT {
            return self.unpack_here(chunk);
        }
        thread::scope(|scope| {
            let short_lived = thread::Builder::new();
            match short_lived.spawn_scoped(scope, || self.unpack_here(chunk)) {
                Ok(thread) => thread.join().unwrap_or_else(|panic| resume_unwind(panic)),
                Err(_) => self.unpack_here(chunk),
            }
        })
    }

    fn unpack_here(&self, chunk: &Stored) -> exr::error::Result<UncompressedBlock> {
        let compressed_pixels_le = chunk.bytes.to_vec();
        let line = self.header.own_attributes.layer_position.1 + chunk.pixels.position.1;
        let compressed_block = match self.header.blocks {
            BlockDescription::Tiles(_) => CompressedBlock::Tile(CompressedTileBlock {
                coordinates: chunk.place,
                compressed_pixels_le,
            }),
            BlockDescription::ScanLines => CompressedBlock::ScanLine(CompressedScanLineBlock {
                y_coordinate: line,
                compressed_pixels_le,
            }),
        };
        let chunk = Chunk {
            layer_index: self.index,
            compressed_block,
        };
        UncompressedBlock::decompress_chunk(chunk, self.meta, false)
    }

    /// Copies the pixels of a block to the rows of its band, as far as the picture shows
    /// them.
    fn show(&self, block: &UncompressedBlock, band: &mut Band) {
        let Vec2(columns, _) = block.index.pixel_size;
        let (x, y) = self.in_picture(block.index.pixel_position.to_i32());
        let inside = |x: i64| x.clamp(0, columns as i64) as usize;
        let width = self.shown().size.0;
        let (first, last) = (inside(-x), inside(width as i64 - x));
        if first >= last {
            return;
        }
        let depth = self.colors.len();
        let left = (x + first as i64) as usize * depth;
        let mut floats = vec![0.0; last - first];
        let lines = (block.data).chunks_exact(columns * self.header.channels.bytes_per_pixel);
        for (y, line) in (y - band.top as i64..).zip(lines) {
            let mut rows = band.rows.chunks_exact_mut(width * depth);
            let Some(row) = usize::try_from(y).ok().and_then(|y| rows.nth(y)) else {
                continue;
            };
            for (color, Channel { offset, kind }) in self.colors.iter().enumerate() {
                let size = kind.bytes_per_sample();
                let samples = &line[offset * columns..][first * size..last * size];
                to_floats(*kind, samples, &mut floats);
                match depth {
                    3 => interleave::<3>(&floats, &mut row[left..], color),
                    _ => interleave::<4>(&floats, &mut row[left..], color),
                }
            }
        }
    }
}

/// Writes one color of pixels that have `N`.
fn interleave<const N: usize>(floats: &[f32], pixels: &mut [f32], color: usize) {
    for (pixel, &float) in pixels.as_chunks_mut::<N>().0.iter_mut().zip(floats) {
        pixel[color] = float;
    }
}

/// Samples of a kind as the floats that are nearest to them.
fn to_floats(kind: SampleType, samples: &[u8], floats: &mut [f32]) {
    match kind {
        SampleType::F16 => {
            for (samples, floats) in samples.chunks(2 * 64).zip(floats.chunks_mut(64)) {
                let mut halves = [f16::ZERO; 64];
                for (half, sample) in halves.iter_mut().zip(samples.as_chunks().0) {
                    *half = f16::from_ne_bytes(*sample);
                }
                halves[..floats.len()].convert_to_f32_slice(floats);
            }
        }
        SampleType::F32 => {
            for (float, sample) in floats.iter_mut().zip(samples.as_chunks().0) {
                *float = f32::from_ne_bytes(*sample);
            }
        }
        SampleType::U32 => {
            for (float, sample) in floats.iter_mut().zip(samples.as_chunks().0) {
                *float = u32::from_ne_bytes(*sample) as f32;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use exr::image::Layer as Written;
    use exr::math::RoundingMode;
    use exr::prelude::{
        AnyChannel, AnyChannels, Blocks, Compression, Encoding, FlatSamples, Image,
        ImageAttributes, LayerAttributes, Levels, LineOrder, WritableImage,
    };
    use std::io::Cursor;
    use std::panic::{catch_unwind, AssertUnwindSafe};
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// A small file, and what is unusual about it.
    #[derive(Clone)]
    struct Small {
        size: (usize, usize),
        compression: Compression,
        tile: Option<(usize, usize)>,
        order: LineOrder,
        /// The channels R, G, B, A and more, up to so many.
        channels: usize,
        kinds: [SampleType; 3],
        /// Where the layer is, and what is shown of it: a corner and a size.
        layer: (i32, i32),
        shown: Option<([i32; 2], [usize; 2])>,
        /// The layers without colors before the one that has them.
        before: usize,
        /// Whether there are smaller versions of the image, which are not read.
        has_levels: bool,
    }

    fn small() -> Small {
        Small {
            size: (20, 40),
            compression: Compression::ZIP16,
            tile: None,
            order: LineOrder::Increasing,
            channels: 4,
            kinds: [SampleType::F16, SampleType::F32, SampleType::U32],
            layer: (0, 0),
            shown: None,
            before: 0,
            has_levels: false,
        }
    }

    impl Small {
        fn samples(&self, Vec2(width, height): Vec2<usize>, channel: usize) -> FlatSamples {
            let values = (0..width * height).map(|k| (k * (channel + 3) % 251) as f32 * 0.37);
            match self.kinds[channel % 3] {
                SampleType::F16 => FlatSamples::F16(values.map(f16::from_f32).collect()),
                SampleType::F32 => FlatSamples::F32(values.collect()),
                SampleType::U32 => FlatSamples::U32(values.map(|v| v as u32 * 9_999_999).collect()),
            }
        }

        fn write(&self) -> Vec<u8> {
            let encoding = Encoding {
                compression: self.compression,
                blocks: match self.tile {
                    Some((width, height)) => Blocks::Tiles(Vec2(width, height)),
                    None => Blocks::ScanLines,
                },
                line_order: self.order,
            };
            let layer = |index: usize| {
                let colors = ["R", "G", "B", "A"].map(String::from);
                let others = (index * 10..).map(|k| format!("Other{k}"));
                let names: Vec<_> = match index == self.before {
                    true => colors
                        .into_iter()
                        .chain(others)
                        .take(self.channels)
                        .collect(),
                    false => others.take(2).collect(),
                };
                let channels = (names.iter().enumerate()).map(|(k, name)| {
                    let rounding_mode = RoundingMode::Down;
                    let levels = exr::meta::mip_map_levels(rounding_mode, self.size.into());
                    let samples = match self.has_levels {
                        true => Levels::Mip {
                            rounding_mode,
                            level_data: levels.map(|(_, size)| self.samples(size, k)).collect(),
                        },
                        false => Levels::Singular(self.samples(self.size.into(), k)),
                    };
                    AnyChannel::new(name.as_str(), samples)
                });
                let attributes = LayerAttributes {
                    layer_position: self.layer.into(),
                    ..LayerAttributes::named(format!("{index}").as_str())
                };
                let channels = AnyChannels::sort(channels.collect());
                Written::new(self.size, attributes, encoding, channels)
            };
            let shown = match self.shown {
                Some(([x, y], [width, height])) => IntegerBounds::new((x, y), (width, height)),
                None => IntegerBounds::new(self.layer, self.size),
            };
            let layers: Vec<_> = (0..=self.before).map(layer).collect();
            let image = Image::from_layers(ImageAttributes::new(shown), layers);
            let mut file = Cursor::new(Vec::new());
            image.write().to_buffered(&mut file).expect("it is written");
            file.into_inner()
        }
    }

    /// `file` as `image` decodes it.
    fn reference(file: &[u8]) -> ViewBuffer {
        let image = image::load_from_memory_with_format(file, ImageFormat::OpenExr);
        ImageAdapter::from_dynamic_image(image.expect("a sound file"))
    }

    /// Three threads, whether there is work for them or not.
    struct Three;

    impl Team for Three {
        fn size(&self) -> usize {
            3
        }

        fn run(&self, pieces: usize, work: &(dyn Fn(usize) + Sync)) {
            let next = AtomicUsize::new(0);
            let work = || loop {
                match next.fetch_add(1, Ordering::Relaxed) {
                    piece if piece < pieces => work(piece),
                    _ => return,
                }
            };
            thread::scope(|scope| {
                for thread in [(); 3].map(|()| scope.spawn(work)) {
                    thread.join().unwrap_or_else(|panic| resume_unwind(panic));
                }
            });
        }
    }

    fn decode(file: &[u8]) -> ImageResult<ViewBuffer> {
        super::decode(file, &Three)
    }

    fn assert_as_the_reference(file: &[u8], what: &str) {
        let (ours, theirs) = (decode(file).expect(what), reference(file));
        assert_eq!(ours.shape(), theirs.shape(), "{what}");
        let bits = |image: &ViewBuffer| -> Vec<u32> {
            image
                .as_slice::<f32>()
                .iter()
                .map(|v| v.to_bits())
                .collect()
        };
        assert!(bits(&ours) == bits(&theirs), "{what}");
    }

    const METHODS: [Compression; 8] = [
        Compression::Uncompressed,
        Compression::RLE,
        Compression::ZIP1,
        Compression::ZIP16,
        Compression::PIZ,
        Compression::PXR24,
        Compression::B44,
        Compression::B44A,
    ];

    #[test]
    fn sound_files_decode_as_image_decodes_them() {
        for compression in METHODS {
            // Tiles that fit the image, that do not, and that are far larger than it.
            for tile in [None, Some((16, 8)), Some((7, 11)), Some((1 << 20, 1 << 20))] {
                for (size, channels) in [((20, 40), 3), ((1, 1), 4), ((33, 70), 4), ((90, 4), 9)] {
                    let file = Small {
                        size,
                        compression,
                        tile,
                        channels,
                        ..small()
                    };
                    assert_as_the_reference(
                        &file.write(),
                        &format!("{compression} {tile:?} {size:?}"),
                    );
                }
                let of_kind = |kind| Small {
                    compression,
                    tile,
                    kinds: [kind; 3],
                    ..small()
                };
                for kind in [SampleType::F16, SampleType::F32, SampleType::U32] {
                    assert_as_the_reference(
                        &of_kind(kind).write(),
                        &format!("{compression} {kind:?}"),
                    );
                }
            }
            let last = Small {
                compression,
                before: 2,
                tile: Some((16, 16)),
                ..small()
            };
            assert_as_the_reference(&last.write(), "the third layer");
            let levels = Small {
                has_levels: true,
                ..last
            };
            assert_as_the_reference(&levels.write(), "smaller versions");
            let upward = Small {
                compression,
                order: LineOrder::Decreasing,
                ..small()
            };
            assert_as_the_reference(&upward.write(), "from the bottom up");
        }
    }

    /// Later versions of the crate read DWA, and trust the sizes in it.
    #[test]
    fn a_codec_that_the_crate_does_not_have_is_refused_by_its_name() {
        // One chunk with any of them, and one that ZIP makes smaller: one that is as long
        // as its pixels is read as they are.
        let sound = Small {
            size: (2000, 1),
            ..small()
        }
        .write();
        for (codec, name) in [(8, "dwaa"), (9, "dwab")] {
            let file = with_attribute(&sound, b"compression\0compression\0", 0, &[codec]);
            assert!(refusal(&file).contains(name), "{}", refusal(&file));
        }
    }

    /// A chunk that is longer than what it holds would be stored as it is. Else it could
    /// take in the rest of the file, as could each of many.
    #[test]
    fn a_chunk_too_long_for_its_pixels_is_refused() {
        for (tile, longest) in [(Some((7, 11)), 7 * 11 * 12), (None, 20 * 16 * 12)] {
            let mut file = Small { tile, ..small() }.write();
            let table = table_of(&file);
            let chunks = u64::from_le_bytes(file[table..table + 8].try_into().unwrap());
            let length = chunks as usize + if tile.is_some() { 16 } else { 4 };
            file.extend([0; 20 * 16 * 12]);
            for (size, is_too_long) in [(longest, false), (longest + 1, true)] {
                file[length..length + 4].copy_from_slice(&i32::to_le_bytes(size));
                let answer = answer(&file);
                assert_eq!(answer.contains("too long"), is_too_long, "{answer}");
                assert!(!answer.contains(MISPLACED), "{answer}");
            }
        }
    }

    /// What the crate lets pass is read, and what it does not is refused, as `image` has it:
    /// bytes left over in a chunk, an attribute that cannot be read, a wrong number of
    /// chunks.
    #[test]
    fn unusual_files_are_read_or_refused_as_by_image() {
        for (compression, extra) in [
            (Compression::RLE, 3),
            (Compression::PXR24, 5),
            (Compression::ZIP16, 7),
            (Compression::PIZ, 2),
            (Compression::Uncompressed, 1),
        ] {
            // One chunk, which ends the file.
            let mut file = Small {
                size: (20, 1),
                compression,
                ..small()
            }
            .write();
            let at = table_of(&file) + 8 + 4;
            let length = i32::from_le_bytes(file[at..at + 4].try_into().unwrap());
            file[at..at + 4].copy_from_slice(&(length + extra).to_le_bytes());
            file.extend(vec![9; extra as usize]);
            assert_same_answer(&file, &format!("{compression} with {extra} bytes more"));
        }
        let sound = small().write();
        // Where the attributes end, a zero byte before the table.
        let end = table_of(&sound) - 1;
        let with = |attribute: &[u8]| {
            let mut file = [&sound[..end], attribute, &sound[end..]].concat();
            let table = end + attribute.len() + 1;
            for place in 0..40_usize.div_ceil(16) {
                let at = table + 8 * place;
                let offset = u64::from_le_bytes(file[at..at + 8].try_into().unwrap());
                let moved = offset + attribute.len() as u64;
                file[at..at + 8].copy_from_slice(&moved.to_le_bytes());
            }
            file
        };
        for (attribute, what) in [
            (&b"mine\0int\0\x04\0\0\0\x01\0\0\0"[..], "an attribute"),
            (b"mine\0int\0\x03\0\0\0\x01\0\0", "a number of three bytes"),
            (b"mine\0what\0\x03\0\0\0\x01\0\0", "an unknown type"),
            (
                b"chunkCount\0int\0\x04\0\0\0\x03\0\0\0",
                "the number of chunks",
            ),
            (b"chunkCount\0int\0\x04\0\0\0\x07\0\0\0", "another number"),
        ] {
            assert_same_answer(&with(attribute), what);
        }
    }

    fn assert_same_answer(file: &[u8], what: &str) {
        match image::load_from_memory_with_format(file, ImageFormat::OpenExr) {
            Ok(_) => assert_as_the_reference(file, what),
            Err(_) => assert!(decode(file).is_err(), "{what}"),
        }
    }

    /// The window shown need not be the layer's: what is outside of either is cut off or
    /// zero.
    #[test]
    fn a_layer_beside_the_window_decodes_as_image_decodes_it() {
        for tile in [None, Some((16, 8)), Some((100, 100))] {
            for shown in [
                ([5, 7], [10, 20]),
                ([-5, -7], [30, 60]),
                ([-5, 7], [10, 60]),
                ([15, 35], [30, 30]),
                ([20, 40], [5, 5]),
                ([-8, -9], [8, 9]),
                ([500, 0], [3, 40]),
            ] {
                for layer in [(0, 0), (-11, -300), (40, 1000)] {
                    let shown = ([shown.0[0] + layer.0, shown.0[1] + layer.1], shown.1);
                    let file = Small {
                        tile,
                        layer,
                        shown: Some(shown),
                        ..small()
                    };
                    assert_as_the_reference(
                        &file.write(),
                        &format!("{tile:?} {shown:?} {layer:?}"),
                    );
                }
            }
        }
    }

    /// Large enough for threads.
    #[test]
    fn large_files_decode_as_image_decodes_them() {
        for compression in METHODS {
            for tile in [None, Some((100, 60)), Some((1000, 1000))] {
                let file = Small {
                    size: (400, 330),
                    compression,
                    tile,
                    ..small()
                };
                assert_as_the_reference(&file.write(), &format!("{compression} {tile:?}"));
            }
        }
    }

    /// The file with other bytes `skip` bytes into the value of an attribute, in the last
    /// layer.
    fn with_attribute(file: &[u8], name_and_type: &[u8], skip: usize, value: &[u8]) -> Vec<u8> {
        let mut file = file.to_vec();
        let mut places = file.windows(name_and_type.len());
        let at = places
            .rposition(|at| at == name_and_type)
            .expect("it is there");
        // The size of the value comes first.
        let at = at + name_and_type.len() + 4 + skip;
        file[at..at + value.len()].copy_from_slice(value);
        file
    }

    /// The file with a layer of so many columns and lines.
    fn with_size(file: &[u8], columns: i32, lines: i32) -> Vec<u8> {
        let last = [(columns - 1).to_le_bytes(), (lines - 1).to_le_bytes()].concat();
        with_attribute(file, b"dataWindow\0box2i\0", 8, &last)
    }

    /// What is wrong with a file, or nothing.
    fn answer(file: &[u8]) -> String {
        decode(file).map_or_else(|error| error.to_string(), |_| String::new())
    }

    fn refusal(file: &[u8]) -> String {
        decode(file).expect_err("it is refused").to_string()
    }

    /// Where the chunk table of a file with one layer is.
    fn table_of(file: &[u8]) -> usize {
        let mut tables = file;
        MetaData::read_from_buffered(&mut tables, true).expect("a sound header");
        file.len() - tables.len()
    }

    const TOO_SHORT: &str = "a chunk is too short for its pixels";
    const MISPLACED: &str = "a chunk is not where the table has it";

    /// There is room made for the pixels of a chunk as the header says, if its bytes can
    /// hold as many, which are in the file.
    #[test]
    fn a_chunk_too_short_for_its_pixels_is_refused() {
        // One chunk each.
        for (compression, tile) in [
            (Compression::ZIP16, None),
            (Compression::PIZ, Some((64, 64))),
            (Compression::Uncompressed, Some((64, 64))),
        ] {
            let sound = Small {
                size: (20, 1),
                compression,
                tile,
                ..small()
            }
            .write();
            assert_as_the_reference(&sound, "sound");
            let shown = |file: &[u8]| with_attribute(file, b"displayWindow\0box2i\0", 0, &[0; 16]);
            let length = sound.len() - table_of(&sound) - 8 - if tile.is_some() { 20 } else { 8 };
            // The layer has the types f16, f32, u32 and f16.
            let most = length * most_per_byte(compression) / 12;
            for (columns, is_long_enough) in [
                (21, compression != Compression::Uncompressed),
                (most, true),
                (most + 1, false),
                (1 << 29, false),
            ] {
                let mut file = shown(&with_size(&sound, columns as i32, 1));
                if tile.is_some() {
                    let tile = (columns as u32).to_le_bytes();
                    file = with_attribute(&file, b"tiles\0tiledesc\0", 0, &tile);
                }
                let answer = answer(&file);
                assert_eq!(
                    !answer.contains(TOO_SHORT),
                    is_long_enough,
                    "{columns}: {answer}"
                );
                assert!(!answer.contains(MISPLACED), "{answer}");
            }
        }
        // 2^58 pixels of 64 bytes, which are 0 in 64 bits, in the second of two layers.
        let sound = Small {
            size: (1, 1),
            tile: Some((1, 1)),
            channels: 16,
            kinds: [SampleType::F32; 3],
            before: 1,
            ..small()
        };
        let side = 1 << 29;
        let sides = [(side as u32).to_le_bytes(); 2].concat();
        let file = with_attribute(&sound.write(), b"tiles\0tiledesc\0", 0, &sides);
        assert!(refusal(&with_size(&file, side, side)).contains(TOO_SHORT));
    }

    /// The most that a codec can pack is not taken for damage.
    #[test]
    fn a_chunk_of_equal_pixels_is_long_enough() {
        for (compression, kind) in [
            (Compression::Uncompressed, SampleType::F32),
            (Compression::RLE, SampleType::F32),
            (Compression::ZIP1, SampleType::F16),
            (Compression::ZIP16, SampleType::U32),
            (Compression::PIZ, SampleType::F16),
            (Compression::PXR24, SampleType::F32),
            (Compression::B44, SampleType::F16),
            (Compression::B44A, SampleType::F16),
        ] {
            let size = (512, 512);
            let samples = || match kind {
                SampleType::F16 => FlatSamples::F16(vec![f16::ZERO; size.0 * size.1]),
                SampleType::F32 => FlatSamples::F32(vec![0.0; size.0 * size.1]),
                SampleType::U32 => FlatSamples::U32(vec![0; size.0 * size.1]),
            };
            let channels = ["R", "G", "B"].map(|name| AnyChannel::new(name, samples()));
            let encoding = Encoding {
                compression,
                blocks: Blocks::Tiles(size.into()),
                line_order: LineOrder::Increasing,
            };
            let channels = AnyChannels::sort(channels.into_iter().collect());
            let layer = Written::new(size, LayerAttributes::named("flat"), encoding, channels);
            let mut file = Cursor::new(Vec::new());
            let image = Image::from_layer(layer);
            image.write().to_buffered(&mut file).expect("it is written");
            let file = file.into_inner();
            assert_eq!(decode(&file).expect("sound").shape(), [512, 512, 3]);
            // Nor is more allowed than there can be, but for a few percent. (B44 packs 16
            // equal halves in 14 bytes, and only B44A in 3.)
            let length = file.len() - table_of(&file) - 8 - 20;
            let per_byte = size.0 * size.1 * 3 * kind.bytes_per_sample() / length;
            let is_near = per_byte * 100 >= most_per_byte(compression) * 85;
            assert_eq!(
                is_near,
                compression != Compression::B44,
                "{compression} {per_byte}"
            );
        }
    }

    /// Each entry of the table is of one chunk, which says that it is that one.
    #[test]
    fn a_chunk_that_is_not_in_its_place_is_refused() {
        for (tile, before) in [(None, 0), (Some((16, 8)), 0), (None, 1), (Some((16, 8)), 1)] {
            let sound = Small {
                tile,
                before,
                ..small()
            }
            .write();
            assert_as_the_reference(&sound, "sound");
            // The entries of the last layer end where the first chunk begins.
            let places = table_of(&sound);
            let start = u64::from_le_bytes(sound[places..places + 8].try_into().unwrap());
            let place = |back: usize| {
                let at = start as usize - 8 * (back + 1);
                at..at + 8
            };
            let with = |range: std::ops::Range<usize>, bytes: &[u8]| {
                let mut file = sound.clone();
                file[range].copy_from_slice(bytes);
                file
            };
            let of_another = with(place(0), &sound[place(1)]);
            assert!(refusal(&of_another).contains(MISPLACED));
            let last = u64::from_le_bytes(sound[place(0)].try_into().unwrap());
            for offset in [
                0,
                last + 1,
                sound.len() as u64 - 3,
                sound.len() as u64,
                u64::MAX,
            ] {
                let file = with(place(0), &offset.to_le_bytes());
                assert!(refusal(&file).contains(MISPLACED), "{offset}");
            }
            // The numbers that a chunk begins with, down to its length, which goes on to
            // the end of the file.
            let numbers = usize::from(before > 0) + if tile.is_some() { 5 } else { 2 };
            for number in 0..numbers {
                let at = last as usize + 4 * number;
                for change in [1, -5, i32::MAX / 2] {
                    let value = i32::from_le_bytes(sound[at..at + 4].try_into().unwrap());
                    if number + 1 == numbers && change < 0 {
                        continue;
                    }
                    let file = with(at..at + 4, &(value + change).to_le_bytes());
                    assert!(refusal(&file).contains(MISPLACED), "{number} {change}");
                }
            }
            for length in 0..sound.len() {
                refusal(&sound[..length]);
            }
        }
    }

    /// The picture is held to the budget of every decode, to the byte, before a chunk is
    /// looked for.
    #[test]
    fn a_picture_over_the_decode_budget_is_refused() {
        assert_eq!(ImageAdapter::decode_budget(), Some(1 << 29));
        for (channels, most) in [(3, (1 << 29) / 12), (4, 1 << 25)] {
            let sound = Small {
                size: (20, 40),
                channels,
                ..small()
            }
            .write();
            let shown = |width: i32| {
                let window = [0, 0, width - 1, 0].map(i32::to_le_bytes).concat();
                with_attribute(&sound, b"displayWindow\0box2i\0", 0, &window)
            };
            assert_eq!(
                decode(&shown(most)).unwrap().shape(),
                [1, most as usize, channels]
            );
            for width in [most + 1, i32::MAX / 4] {
                let error = decode(&shown(width)).expect_err("too large");
                assert!(matches!(error, ImageError::Limits(_)), "{error}");
            }
        }
    }

    /// A large file is offered to the team, in pieces that can be taken in any order, and a
    /// small one is not.
    #[test]
    fn a_large_file_is_shared() {
        struct Backwards(AtomicUsize);

        impl Team for Backwards {
            fn size(&self) -> usize {
                1
            }

            fn run(&self, pieces: usize, work: &(dyn Fn(usize) + Sync)) {
                self.0.store(pieces, Ordering::Relaxed);
                (0..pieces).rev().for_each(work);
            }
        }

        for (size, tile, expected) in [
            ((100, 100), None, 0),
            ((1000, 250), None, 15),
            ((1000, 250), Some((100, 100)), 15),
            ((1000, 1000), None, 61),
            ((1000, 1000), Some((250, 1000)), 4),
            ((1000, 1000), Some((3000, 3000)), 0),
        ] {
            let team = Backwards(AtomicUsize::new(0));
            let file = Small {
                size,
                tile,
                ..small()
            }
            .write();
            let picture = super::decode(&file, &team).expect("sound");
            assert!(picture.as_slice::<f32>() == reference(&file).as_slice::<f32>());
            assert_eq!(team.0.into_inner(), expected, "{size:?} {tile:?}");
        }
    }

    /// A thread has a piece of the work in hand, and of that a chunk: as many pieces as
    /// are worth it, and as there is room for.
    #[test]
    fn as_many_pieces_as_there_is_room_for() {
        let mut file = &small().write()[..];
        let mut meta = MetaData::read_from_buffered(&mut file, true).unwrap();
        for (size, lines, count, expected) in [
            // 12 bytes a pixel.
            ((256, 127), 16, 8, 1),
            ((256, 128), 16, 8, 2),
            ((1 << 12, 1 << 12), 16, 256, 256),
            ((1 << 12, 1 << 12), 16, 3, 3),
            ((1 << 20, 1 << 10), 16, 64, 2),
            ((1 << 20, 1 << 10), 8, 64, 5),
            ((1 << 20, 1 << 10), 1024, 1, 1),
            ((1 << 30, 1 << 10), 16, 64, 1),
        ] {
            meta.headers[0].layer_size = size.into();
            let layer = Layer::with_colors(&meta, 0).unwrap();
            // The largest counts, wherever it is.
            let chunk = |index| Stored {
                place: TileCoordinates {
                    tile_index: Vec2(0, index),
                    level_index: Vec2(0, 0),
                },
                pixels: IntegerBounds::new(
                    (0, 0),
                    (size.0, if index == count / 2 { lines } else { 1 }),
                ),
                bytes: &[],
            };
            let chunks: Vec<_> = (0..count).map(chunk).collect();
            assert_eq!(layer.pieces(&chunks), expected, "{size:?}");
        }
    }

    /// Whichever thread finds it.
    #[test]
    fn an_error_in_any_chunk_is_the_files() {
        let sound = Small {
            size: (400, 330),
            ..small()
        }
        .write();
        let table = table_of(&sound);
        let places = sound[table..].as_chunks::<8>().0;
        for place in &places[..330_usize.div_ceil(16)] {
            // The first bytes of its zlib stream.
            let at = u64::from_le_bytes(*place) as usize + 8;
            let mut file = sound.clone();
            file[at..at + 2].copy_from_slice(&[0, 0]);
            assert!(refusal(&file).contains("zlib"), "{at}");
        }
    }

    /// A panic in a codec comes to the caller, who can catch it: in one of the threads
    /// of the crate's own decode it ends the process. (For some damaged B44 blocks, whose
    /// arithmetic wraps in a release and panics in a debug build.)
    #[test]
    fn a_panic_in_another_thread_comes_to_the_caller() {
        let compression = Compression::B44;
        let kinds = [SampleType::F16; 3];
        let sound = Small {
            size: (400, 330),
            compression,
            kinds,
            ..small()
        }
        .write();
        let start = table_of(&sound) + 8 * 330_usize.div_ceil(32);
        for seed in 1..20_u64 {
            let mut file = sound.clone();
            let mut random = seed;
            for byte in &mut file[start + 8..] {
                random = (random.wrapping_mul(6_364_136_223_846_793_005)).wrapping_add(1);
                if random >> 57 == 0 {
                    *byte ^= (random >> 40) as u8;
                }
            }
            // One chunk after another, to know what is wrong with any.
            let mut tables = &file[..];
            let meta = MetaData::read_from_buffered(&mut tables, true).unwrap();
            let layer = Layer::with_colors(&meta, 0).unwrap();
            let Ok(chunks) = layer.chunks(&file, tables) else {
                continue;
            };
            let unpack = |chunk| catch_unwind(AssertUnwindSafe(|| layer.unpack(chunk).is_ok()));
            let each: Vec<_> = chunks.iter().map(unpack).collect();
            let is_sound = each.iter().all(|unpacked| matches!(unpacked, Ok(true)));
            let has_error = each.iter().any(|unpacked| matches!(unpacked, Ok(false)));
            match catch_unwind(|| decode(&file).is_ok()) {
                Ok(is_decoded) => assert!(is_decoded == is_sound && (is_sound || has_error)),
                Err(_) => assert!(each.iter().any(Result::is_err)),
            }
        }
    }
}
