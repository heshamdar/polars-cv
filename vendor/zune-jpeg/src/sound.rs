//! A sound file, from its scans to its pixels (polars-cv vendoring).
//!
//! [`JpegDecoder::decode_sound`] gives the pixels [`JpegDecoder::decode`] does in
//! half the time, or less, of the files most photos are: undamaged ones, baseline
//! or progressive. [`lanes`] decode the scan of a baseline file, and [`scans`]
//! those of a [`progressive`] one, a few hundred or thousand blocks at a time.
//! Each row of MCUs that completes is transformed ([`idct`]), upsampled and
//! converted while it is in the cache. A large baseline image is shared between
//! threads.
//!
//! **A window** of the image takes less of all that: only the rows of MCUs down to
//! its last are decoded, and only the blocks it shows are transformed, upsampled and
//! converted. The pixels are those of `decode` for a file that is damaged below it
//! too. A baseline one that decodes from top to bottom, and damage changes nothing
//! above it. A progressive one it decodes scan by scan, and leaves out all that come
//! after a damaged one: there every scan but the last is decoded to its end.
//!
//! It changes nothing of the decoder it is asked of, so that a file it gives up
//! on, in the middle if need be, is decoded by the release's loop as if never
//! tried.

use alloc::vec::Vec;
use core::mem::MaybeUninit;
use core::ops::Range;
use std::sync::Mutex;

use zune_core::bytestream::ZByteReaderTrait;
use zune_core::colorspace::ColorSpace;

use crate::color_convert::ycbcr_to_grayscale;
use crate::components::Components;
use crate::misc::SOFMarkers;
use crate::team::Team;
use crate::{JpegDecoder, JpegScale};

mod colour;
mod idct;
#[cfg(target_arch = "aarch64")]
mod idct_reduced;
mod lanes;
mod progressive;
mod scans;

use idct::{Layout, Lists, Plane, Size, Spot, Strip, COMPONENTS};
use lanes::{collect, with_room, Blocks, Count, Room, Scan, Source, Stored, Tables};

/// Blocks with fewer of which the lanes take longer to start than they save: of a
/// gray image, of a colour one, and of one whose two pairs of tables are not those
/// of the last file, and so are to be built first.
const FEWEST_OF_GRAY: usize = 65;
const FEWEST_OF_COLOUR: usize = 180;
const FEWEST_WITH_NEW_TABLES: usize = 300;
/// Bits to a block, on average, with which an image is too flat for the lanes:
/// where the same few bits come over and over, a guess never falls into step.
const FEWEST_BITS: usize = 8;
/// Blocks to a restart interval with fewer of which its start costs more than the
/// lanes save.
const FEWEST_BLOCKS: usize = 4;
/// Bytes a block can take: 64 codes of 16 bits, and as many bits of its values.
const MOST_BYTES_A_BLOCK: usize = 256;
/// How many blocks are worth sharing between threads, and how many an image may have
/// for it. A decode of fewer, about a megapixel's, is over in a millisecond. The
/// coefficients of more, which are then held all at once, would take over 256 MB, and
/// those held for a window can be most of the image's: where it ends in the scan is a
/// guess, and rows of plain sky take few bytes.
const LARGE: Range<usize> = 24_000..2 << 20;

/// A file [`JpegDecoder::decode_sound`] is for, as its headers have it, and what
/// is asked of it.
struct Frame {
    /// Lines of the output.
    height: usize,
    /// The lines that are asked for.
    lines: Range<usize>,
    /// The pixels that are made of a line, whole MCUs and no fewer than [`TOGETHER`],
    /// and those of them that are asked for.
    width: usize,
    asked: Range<usize>,
    /// Rows of MCUs.
    rows: usize,
    /// The components that the output takes, one for each of its channels. The
    /// first has a sample for every pixel.
    components: Vec<Component>,
    /// The blocks of a row of MCUs, in the order of the file.
    strips: Vec<Strip<Block>>
}

struct Component {
    /// What a block becomes.
    size: Size,
    /// Pixels to a sample, across and down. Where there are two the samples are
    /// upsampled, the way the release does.
    pixels: (usize, usize),
    /// Samples of the image itself in a line that is made, without what pads its last
    /// blocks, and its lines.
    width: usize,
    height: usize,
    /// Samples from one line to the next, and lines to a row of MCUs.
    stride: usize,
    lines: usize,
    /// In natural order.
    quantization: [i32; 64]
}

/// A block of a [`Strip`]: its component, its place among that one's in the MCU, and
/// how many columns further on it is the next time.
#[derive(Clone, Copy)]
struct Block {
    component: usize,
    column: usize,
    row: usize,
    step: usize
}

/// Whether the processor has the instructions that the loops and the kernels of
/// [`JpegDecoder::decode_sound`] are built for, without which it gives `None`: on x86-64
/// AVX2, BMI1, BMI2 and LZCNT, as nearly all have since 2013 (Intel) and 2015 (AMD).
#[must_use]
pub fn has_kernels() -> bool {
    // NEON is part of every ARM target this is built for.
    #[cfg(target_arch = "aarch64")]
    return true;
    #[cfg(target_arch = "x86_64")]
    return std::is_x86_feature_detected!("avx2")
        && std::is_x86_feature_detected!("bmi1")
        && std::is_x86_feature_detected!("bmi2")
        && std::is_x86_feature_detected!("lzcnt");
}

impl<T: ZByteReaderTrait> JpegDecoder<T> {
    /// What [`decode`](Self::decode) gives, sooner, or `None` where that has to
    /// be asked: the file is damaged, or of a kind that is left to it, or its
    /// headers have not been decoded yet. The decoder is as it was before.
    ///
    /// With a `window`, rows and columns of the output, it gives only the pixels in
    /// that, which takes less time. `None` if it is empty or not inside the image.
    ///
    /// A large image is shared out between the threads of `team`.
    pub fn decode_sound(
        &mut self, window: Option<[Range<usize>; 2]>, team: &dyn Team
    ) -> Option<Vec<u8>> {
        // A decode leaves the stream and the tables at the last scan it came to.
        let has_kernels = has_kernels() && (cfg!(target_arch = "aarch64") || self.options.use_avx2());
        if !self.headers_decoded || self.scan_decode_attempted || !has_kernels {
            return None;
        }
        let frame = self.sound_frame(window)?;
        let start = self.stream.position().ok()?;
        let pixels = match self.is_progressive {
            true => self.decode_scans(&frame),
            false => with_room(|room| self.decode_frame(&frame, room, team))
        };
        self.stream.set_position(start as usize).ok()?;
        pixels
    }

    /// The frame, if the file is one for the lanes as far as its headers say.
    fn sound_frame(&self, window: Option<[Range<usize>; 2]>) -> Option<Frame> {
        let (width, height) = (usize::from(self.info.width), usize::from(self.info.height));
        let output = self.options.jpeg_get_out_colorspace();
        let needed = match (self.input_colorspace, output) {
            (ColorSpace::YCbCr | ColorSpace::Luma, ColorSpace::Luma) => 1,
            (ColorSpace::YCbCr, ColorSpace::RGB) => 3,
            _ => return None
        };
        let sof = &self.info.sof;
        let baseline =
            matches!(sof, SOFMarkers::BaselineDct | SOFMarkers::ExtendedSequentialHuffman)
                && usize::from(self.num_scans) == self.components.len();
        let progressive =
            matches!(sof, SOFMarkers::ProgressiveDctHuffman) && self.restart_interval == 0;
        let huffman = (baseline || progressive)
            && self.info.pixel_density == 8
            && !self.is_arithmetic;
        // What the release's loop does besides decoding.
        let watched = self.options.strict_mode()
            || self.incremental_mode()
            || self.cancel.is_some()
            || self.scan_starts_with_unknown_height();
        if !huffman || watched {
            return None;
        }

        // A lone component's sampling factors say nothing: its scan is one
        // block after another.
        let alone = self.components.len() == 1;
        let sampling = |component: &Components| match alone {
            true => (1, 1),
            false => (component.horizontal_sample, component.vertical_sample)
        };
        let (luma, chroma) = self.components.split_first()?;
        let (most_across, most_down) = sampling(luma);
        let full_or_half = most_across <= 2 && most_down <= 2;
        if !full_or_half || chroma.iter().any(|chroma| sampling(chroma) != (1, 1)) {
            return None;
        }
        // The release asks for that of a component it does not output too.
        let quantization = |component: &Components| {
            *self.qt_tables.get(usize::from(component.quantization_table_number))?
        };
        if !self.components.iter().all(|component| quantization(component).is_some()) {
            return None;
        }
        let (rows, mcus) = (height.div_ceil(8 * most_down), width.div_ceil(8 * most_across));
        // Blocks in a line of a component's, without those that pad the image.
        let columns = move |across: usize| (width * across).div_ceil(8 * most_across);

        // Samples to a side of a block of luma.
        let side = match self.options.jpeg_get_scale() {
            None => 8,
            Some(JpegScale::Half) => 4,
            Some(JpegScale::Quarter) => 2,
            Some(JpegScale::Eighth) => 1,
            Some(_) => return None
        };
        let (line, height) = ((width * side).div_ceil(8), (height * side).div_ceil(8));
        let [lines, asked] = window.unwrap_or([0..height, 0..line]);
        if lines.is_empty() || asked.is_empty() || lines.end > height || asked.end > line {
            return None;
        }
        // The MCUs of a row that are made. Upsampling takes in one pixel more on each
        // side.
        let to_an_mcu = side * most_across;
        let made = asked.start.saturating_sub(1) / to_an_mcu
            ..(asked.end + 1).min(line).div_ceil(to_an_mcu);
        let start = made.start * to_an_mcu;
        let width = line.min(made.end * to_an_mcu) - start;

        let mut components = Vec::with_capacity(needed);
        for component in self.components.get(..needed)? {
            let (across, down) = sampling(component);
            let pixels = (most_across / across, most_down / down);
            // At a reduced size the release does as libjpeg: the blocks of chroma
            // that is subsampled both ways become twice as large, and it is not
            // upsampled. At an eighth other subsampled chroma is only repeated.
            let (size, pixels) = match (side, pixels) {
                (1 | 2 | 4, (2, 2)) => ((2 * side, 2 * side), (1, 1)),
                (1, _) => (pixels, (1, 1)),
                _ => ((side, side), pixels)
            };
            // With less than three samples to a line it interpolates nowhere.
            if pixels.0 == 2 && line < 5 {
                return None;
            }
            components.push(Component {
                size,
                pixels,
                width: width.div_ceil(pixels.0),
                height: height.div_ceil(pixels.1),
                stride: (made.len() * across * size.0).next_multiple_of(TOGETHER),
                lines: down * size.1,
                quantization: quantization(component)?
            });
        }

        let mut strips = Vec::new();
        if self.is_progressive {
            // Its blocks come component by component, line by line.
            for (at, component) in self.components.iter().enumerate().take(needed) {
                let (across, down) = sampling(component);
                let count = columns(across);
                for row in 0..down {
                    strips.push(Strip {
                        blocks: alloc::vec![Block { component: at, column: 0, row, step: 1 }],
                        count,
                        wanted: made.start * across..count.min(made.end * across)
                    });
                }
            }
        } else {
            let mut blocks = Vec::new();
            for &component in &self.z_order[..self.components.len()] {
                let (across, down) = sampling(self.components.get(component)?);
                for row in 0..down {
                    let step = across;
                    blocks.extend((0..across).map(|column| Block { component, column, row, step }));
                }
            }
            strips.push(Strip { blocks, count: mcus, wanted: made });
        }
        Some(Frame {
            height,
            lines,
            width: width.max(TOGETHER),
            asked: asked.start - start..asked.end - start,
            rows,
            components,
            strips
        })
    }

    /// Decode a progressive file.
    fn decode_scans(&mut self, frame: &Frame) -> Option<Vec<u8>> {
        // At an eighth all but chroma that becomes twice as large is DC values.
        let reads_ac = |component: &Component| !matches!(component.size, (1, _) | (_, 1));
        let reads_ac: Vec<_> = frame.components.iter().map(reads_ac).collect();
        self.with_progressive(&reads_ac, |_, blocks| {
            let pixels = frame.decode(blocks)?;
            blocks.finish_all_but_last()?;
            Some(pixels)
        })
    }

    fn decode_frame(
        &mut self, frame: &Frame, room: &mut Room, team: &dyn Team
    ) -> Option<Vec<u8>> {
        let mcu = &frame.strips.first()?.blocks;
        let mut blocks = Vec::with_capacity(mcu.len());
        for block in mcu {
            let component = &self.components[block.component];
            let dc = self.entropy_tables.dc_huffman.get(component.dc_huff_table)?;
            let ac = self.entropy_tables.ac_huffman.get(component.ac_huff_table)?;
            blocks.push((dc.as_ref()?, ac.as_ref()?));
        }
        let to_a_row = frame.blocks_to_a_row();
        let total = frame.rows * to_a_row;
        let interval = match self.restart_interval {
            0 => total,
            mcus => mcus * mcu.len()
        };
        let is_gray = self.components.len() == 1;
        let fewest = if is_gray { FEWEST_OF_GRAY } else { FEWEST_OF_COLOUR };
        if total < fewest || interval < FEWEST_BLOCKS {
            return None;
        }
        if !is_gray && total < FEWEST_WITH_NEW_TABLES && !room.expects(&blocks) {
            return None;
        }
        let stream = &mut self.stream;
        let most = (total * MOST_BYTES_A_BLOCK, total.div_ceil(interval));
        room.take(most, |buffer| stream.read_bytes(buffer).unwrap_or(0))?;
        if room.data.len() * 8 < total * FEWEST_BITS {
            return None;
        }
        // Those of the rows that the lines asked for take.
        let count = Count { total, wanted: frame.last_row() * to_a_row, interval };
        // Not for an output of reduced size, which is asked for to save memory.
        let is_whole = frame.components[0].size == (8, 8);
        let is_large = count.wanted >= LARGE.start && total < LARGE.end;
        if is_whole && is_large && team.size() > 1 {
            if let Some(stored) = Stored::decode(team, room, &blocks, count) {
                return frame.decode_stored(team, &stored.ok()?);
            }
        }
        let Room { data, ends, tables, lanes, .. } = room;
        let tables = Tables::new(tables, &blocks)?;
        frame.decode(&mut Scan::new(data, (0, ends), &tables, lanes, count)?)
    }
}

/// Pixels that the colour kernels convert at a time, and the fewest they can.
const TOGETHER: usize = 16;

impl Frame {
    /// Lines of luma to one of chroma that is upsampled, else 1.
    fn pairing(&self) -> usize {
        self.components.last().map_or(1, |component| component.pixels.1)
    }

    /// The last lines of a row of MCUs, which wait for the next row: see
    /// `Rows::kept`.
    fn waiting(&self) -> usize {
        if self.pairing() == 1 { 0 } else { self.pairing() }
    }

    /// Bytes of the pixels asked for in a line.
    fn bytes_to_a_line(&self) -> usize {
        self.asked.len() * self.components.len()
    }

    fn blocks_to_a_row(&self) -> usize {
        self.strips.iter().map(|strip| strip.count * strip.blocks.len()).sum()
    }

    /// The first row of MCUs whose blocks it takes to render the lines from `line` on.
    fn first_row(&self, line: usize) -> usize {
        line.saturating_sub(self.waiting()) / self.components[0].lines
    }

    /// The row after the last whose blocks it takes to render the lines asked for.
    fn last_row(&self) -> usize {
        (self.lines.end + self.waiting()).div_ceil(self.components[0].lines).min(self.rows)
    }

    fn decode(&self, source: &mut impl Source) -> Option<Vec<u8>> {
        let mut prediction = [0; COMPONENTS];
        let above = self.first_row(self.lines.start);
        if above > 0 {
            let owners = self.owners();
            for _ in 0..above {
                Sums::of_a_row(source, &owners)?.add_to(&mut prediction);
            }
        }
        let bytes = self.bytes_to_a_line() * self.lines.len();
        // SAFETY: `render` writes all of what it is given if it gives something.
        unsafe {
            written(bytes, |pixels| {
                self.render(self.lines.clone(), source, &prediction, pixels)
            })
        }
    }

    /// Write the pixels asked for of some lines, which are all of `pixels` or it gives
    /// `None`. `source` gives blocks from the row of MCUs on that [`Frame::first_row`]
    /// says, before which `prediction` are the DC values.
    ///
    /// The pixels are cleared a row of MCUs at a time, and written while they are still in
    /// the cache. Cleared all at once they go out to memory and come back, which costs
    /// nothing on one core, but does where all are at work and wait for the memory.
    fn render(
        &self, lines: Range<usize>, source: &mut impl Source, prediction: &[i32; COMPONENTS],
        mut pixels: &mut [MaybeUninit<u8>]
    ) -> Option<()> {
        let mut rows = Rows::new(self, lines, prediction)?;
        while !rows.left.is_empty() {
            let lines = rows.next(source)?;
            let own = pixels.split_off_mut(..self.bytes_to_a_line() * lines.len())?;
            own.fill(MaybeUninit::new(0));
            // SAFETY: all of them were written just now.
            rows.write(lines, unsafe { own.assume_init_mut() });
        }
        pixels.is_empty().then_some(())
    }

    /// Have `team` render a scan it has decoded.
    fn decode_stored(&self, team: &dyn Team, stored: &Stored) -> Option<Vec<u8>> {
        // What each row of MCUs does to the DC values.
        let (owners, last) = (self.owners(), self.last_row());
        let to_a_row = owners.len();
        let each = last.div_ceil(stored.pieces);
        let sums = collect(team, last.div_ceil(each), |band| {
            let rows = band * each..last.min((band + 1) * each);
            let sums = rows.map(|row| Sums::of_a_row(&mut stored.from(row * to_a_row), &owners));
            sums.collect::<Option<Vec<_>>>()
        })?;
        let mut predictions = Vec::with_capacity(last);
        let mut prediction = [0; COMPONENTS];
        for sums in sums.into_iter().flatten() {
            predictions.push(prediction);
            sums.add_to(&mut prediction);
        }

        let lines_to_a_row = self.components[0].lines;
        let each = self.lines.len().div_ceil(stored.pieces).next_multiple_of(lines_to_a_row);
        let bytes = self.bytes_to_a_line();
        let bands = |pixels: &mut [MaybeUninit<u8>]| {
            let parts: Vec<_> = pixels.chunks_mut(bytes * each).map(Mutex::new).collect();
            collect(team, parts.len(), |band| {
                let start = self.lines.start + band * each;
                let lines = start..self.lines.end.min(start + each);
                let row = self.first_row(lines.start);
                let mut source = stored.from(row * to_a_row);
                let mut pixels = parts[band].lock().ok()?;
                self.render(lines, &mut source, predictions.get(row)?, &mut pixels)
            })?;
            Some(())
        };
        // SAFETY: the parts are all there is, and `collect` gives something only if
        // `render` did for each, which then has written all of it.
        unsafe { written(bytes * self.lines.len(), bands) }
    }

    /// The component of each block of a row of MCUs.
    fn owners(&self) -> Vec<u8> {
        let owners = self.strips.iter().flat_map(|Strip { blocks, count, .. }| {
            let owners = blocks.iter().map(|block| block.component as u8);
            owners.cycle().take(count * blocks.len())
        });
        owners.collect()
    }
}

/// `len` bytes, as `write` writes them. `None` if that is what it gives.
///
/// # Safety
///
/// If `write` gives something it has to have written all of them.
unsafe fn written(
    len: usize, write: impl FnOnce(&mut [MaybeUninit<u8>]) -> Option<()>
) -> Option<Vec<u8>> {
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(len).ok()?;
    write(bytes.spare_capacity_mut().get_mut(..len)?)?;
    // SAFETY: there is room for `len`, and they are all written.
    unsafe { bytes.set_len(len) };
    Some(bytes)
}

/// What a row of MCUs does to the DC values: the sums of its differences, or of those
/// since the last restart marker in it.
struct Sums {
    restarted: bool,
    of: [i32; COMPONENTS]
}

impl Sums {
    /// Those of the next row that `source` has, whose blocks are of these components.
    fn of_a_row(source: &mut impl Source, mut owners: &[u8]) -> Option<Sums> {
        let mut sums = Sums { restarted: false, of: [0; COMPONENTS] };
        while !owners.is_empty() {
            let Blocks { values, restart } = source.blocks(owners.len())?;
            if restart {
                sums = Sums { restarted: true, of: [0; COMPONENTS] };
            }
            let (own, others) = owners.split_at(values.len());
            for (block, &component) in values.iter().zip(own) {
                let sum = &mut sums.of[usize::from(component)];
                *sum = sum.wrapping_add(i32::from(block[0]));
            }
            owners = others;
        }
        Some(sums)
    }

    fn add_to(&self, prediction: &mut [i32; COMPONENTS]) {
        for (value, sum) in prediction.iter_mut().zip(self.of) {
            *value = if self.restarted { sum } else { value.wrapping_add(sum) };
        }
    }
}

/// A frame being decoded: a row of MCUs at a time.
struct Rows<'a> {
    frame: &'a Frame,
    strips: Vec<Strip<Option<Spot>>>,
    strides: [usize; COMPONENTS],
    layout: Layout,
    lists: Lists,
    /// The samples of each component.
    planes: Vec<Plane>,
    /// Lines in the planes before those of the row. Vertically subsampled chroma
    /// is upsampled from the lines above and below too, so that its last line,
    /// and the luma that goes with it, waits for the next row.
    kept: usize,
    /// Rows of MCUs before the one in the planes.
    row: usize,
    /// The lines still to be written.
    left: Range<usize>,
    /// Room for a line, or a pair of them, where not all that is made is asked for.
    made: Vec<u8>
}

impl<'a> Rows<'a> {
    /// The rows that some lines are in. `predictions` are the DC values before the
    /// first of them, which [`Frame::first_row`] says.
    fn new(
        frame: &'a Frame, left: Range<usize>, predictions: &[i32; COMPONENTS]
    ) -> Option<Rows<'a>> {
        let row = frame.first_row(left.start);
        let mut strides = [0; COMPONENTS];
        let mut planes = Vec::with_capacity(frame.components.len());
        let kept = if frame.pairing() > 1 { 2 } else { 0 };
        for (at, component) in frame.components.iter().enumerate() {
            let Component { size, stride, lines, ref quantization, .. } = *component;
            let samples = alloc::vec![0; stride * (kept + lines)];
            planes.push(Plane::new(samples, stride, size, quantization, predictions[at])?);
            strides[at] = stride;
        }
        let spot = |&Block { component, column, row, step }: &Block| {
            let Component { size, stride, .. } = *frame.components.get(component)?;
            let start = (kept + row * size.1) * stride + column * size.0;
            Some(Spot { component, size, start, step: step * size.0 })
        };
        let strips = frame.strips.iter().map(|Strip { blocks, count, wanted }| Strip {
            blocks: blocks.iter().map(spot).collect(),
            count: *count,
            wanted: wanted.clone()
        });
        let strips: Vec<_> = strips.collect();
        let layout = Layout::new(&strips, strides, None)?;
        let (lists, made) = (Lists::new(), Vec::new());
        Some(Rows { frame, strips, strides, layout, lists, planes, kept, row, left, made })
    }

    /// Take in a row of MCUs from `source`, and say which lines it completes, to be
    /// [written](Rows::write) next.
    fn next(&mut self, source: &mut impl Source) -> Option<Range<usize>> {
        let frame = self.frame;
        let to_a_row = frame.components[0].lines;
        let own = self.row * to_a_row..(self.row + 1) * to_a_row;
        // Of the rows before and after them only the chroma is wanted.
        self.fill(source, own.start < self.left.end && self.left.start < own.end)?;
        let ready = match self.row + 1 == frame.rows {
            true => frame.height,
            false => own.end - frame.waiting()
        };
        let lines = self.left.start..ready.clamp(self.left.start, self.left.end);
        self.left.start = lines.end;
        Some(lines)
    }

    /// Write the pixels asked for of the lines that are complete, and make room for
    /// the next row of MCUs.
    fn write(&mut self, lines: Range<usize>, pixels: &mut [u8]) {
        let Frame { width, ref asked, .. } = *self.frame;
        let (pairing, channels) = (self.frame.pairing(), self.frame.components.len());
        let (all, bytes) = (width * channels, asked.len() * channels);
        if *asked == (0..width) && lines.start % pairing == 0 {
            for (at, pixels) in (lines.start / pairing..).zip(pixels.chunks_mut(pairing * bytes)) {
                self.convert(at, pixels);
            }
        } else {
            let mut made = core::mem::take(&mut self.made);
            made.resize(pairing * all, 0);
            let mut converted = None;
            for (line, pixels) in lines.zip(pixels.chunks_exact_mut(bytes)) {
                let at = line / pairing;
                if converted.replace(at) != Some(at) {
                    self.convert(at, &mut made);
                }
                let made = &made[line % pairing * all + asked.start * channels..];
                pixels.copy_from_slice(&made[..bytes]);
            }
            self.made = made;
        }
        self.advance();
    }

    /// Transform the next row of MCUs into the planes, without `luma` only its
    /// chroma.
    fn fill(&mut self, source: &mut impl Source, luma: bool) -> Option<()> {
        let chroma = match luma {
            true => None,
            false => Some(Layout::new(&self.strips, self.strides, Some(0))?)
        };
        let layout = chroma.as_ref().unwrap_or(&self.layout);
        let (mut done, all) = (0, layout.blocks());
        while done < all {
            let Blocks { values, restart } = source.blocks(all - done)?;
            if restart {
                self.planes.iter_mut().for_each(|plane| plane.prediction = 0);
            }
            if !layout.transform(values, done, &mut self.planes, &mut self.lists) {
                return None;
            }
            done += values.len();
        }
        // Upsampling takes in what is past the end of a line: its last sample.
        for (component, plane) in self.frame.components.iter().zip(&mut self.planes) {
            if component.pixels.0 > 1 {
                for line in plane.samples.chunks_exact_mut(component.stride).skip(self.kept) {
                    let last = line[component.width - 1];
                    line[component.width..].fill(last);
                }
            }
        }
        Some(())
    }

    /// Line `at` of a component, or its last.
    #[inline(always)]
    fn line(&self, component: usize, at: usize) -> &[i16] {
        let Component { height, stride, lines, .. } = self.frame.components[component];
        let at = self.kept + at.min(height - 1) - self.row * lines;
        &self.planes[component].samples[at * stride..][..stride]
    }

    /// Write line `at` of the chroma, with the one or two of luma that go with
    /// it: one is missing at the end of an image of odd height.
    fn convert(&self, at: usize, pixels: &mut [u8]) {
        let Frame { width, ref components, .. } = *self.frame;
        if components.len() == 1 {
            return ycbcr_to_grayscale(self.line(0, at), width, components[0].stride, pixels);
        }
        let (top, bottom) = pixels.split_at_mut(width * 3);
        let (cb, cr) = (self.line(1, at), self.line(2, at));
        let near = |component| [at.saturating_sub(1), at + 1].map(|at| self.line(component, at));
        let pair = match components[1].pixels {
            (1, 1) => return colour::row(self.line(0, at), cb, cr, top, width),
            (_, 1) => return colour::h2v1_row(self.line(0, at), cb, cr, top, width),
            (1, _) => colour::h1v2_pair,
            _ => colour::h2v2_pair
        };
        let ([cb_above, cb_below], [cr_above, cr_below]) = (near(1), near(2));
        let (luma, luma_below) = (self.line(0, at * 2), self.line(0, at * 2 + 1));
        pair(
            luma, luma_below, cb, cb_above, cb_below, cr, cr_above, cr_below, top,
            (!bottom.is_empty()).then_some(bottom), width
        );
    }

    /// Make room for the next row.
    fn advance(&mut self) {
        for (component, plane) in self.frame.components.iter().zip(&mut self.planes) {
            plane.samples.copy_within(component.lines * component.stride.., 0);
        }
        self.row += 1;
    }
}
