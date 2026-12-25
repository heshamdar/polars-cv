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
//! It changes nothing of the decoder it is asked of, so that a file it gives up
//! on, in the middle if need be, is decoded by the release's loop as if never
//! tried.

use alloc::vec::Vec;
use core::ops::Range;
use std::sync::Mutex;

use zune_core::bytestream::ZByteReaderTrait;
use zune_core::colorspace::ColorSpace;

use crate::color_convert::neon64::{
    ycbcr_h1v2_pair_neon, ycbcr_h2v1_row_neon, ycbcr_h2v2_pair_neon, ycbcr_to_rgb_row_neon
};
use crate::color_convert::ycbcr_to_grayscale;
use crate::components::Components;
use crate::misc::SOFMarkers;
use crate::team::Team;
use crate::{JpegDecoder, JpegScale};

mod idct;
mod idct_reduced;
mod lanes;
mod progressive;
mod scans;

use idct::{Layout, Lists, Plane, Size, Spot, COMPONENTS};
use lanes::{collect, with_room, Blocks, Room, Scan, Source, Stored, Tables};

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
/// The blocks of an image that is shared between threads. With fewer, about a
/// megapixel's, a decode is over in a millisecond. With more the coefficients,
/// which are then held all at once, would take over 256 MB.
const LARGE: Range<usize> = 24_000..2 << 20;
/// The same where the output is smaller than the image, and so are the pixels
/// beside which the coefficients are held.
const LARGE_REDUCED: Range<usize> = 24_000..2 << 18;

/// A file [`JpegDecoder::decode_sound`] is for, as its headers have it, and what
/// is asked of it.
struct Frame {
    /// Pixels of the output, if no fewer to a line than [`TOGETHER`].
    width: usize,
    height: usize,
    /// Rows of MCUs, and MCUs in one.
    rows: usize,
    mcus: usize,
    /// The components that the output takes, one for each of its channels. The
    /// first has a sample for every pixel.
    components: Vec<Component>,
    /// The blocks of an MCU, in the order of the file.
    mcu: Vec<Block>,
    /// MCUs from one restart marker to the next: all if there are none.
    interval: usize
}

struct Component {
    /// Blocks to an MCU, across.
    across: usize,
    /// What a block becomes.
    size: Size,
    /// Pixels to a sample, across and down. Where there are two the samples are
    /// upsampled, the way the release does.
    pixels: (usize, usize),
    /// Samples of the image itself, without what pads its last blocks.
    width: usize,
    height: usize,
    /// Samples from one line to the next, and lines to a row of MCUs.
    stride: usize,
    lines: usize,
    /// In natural order.
    quantization: [i32; 64]
}

/// One of an MCU's blocks: its component, and its place among that one's.
#[derive(Clone, Copy)]
struct Block {
    component: usize,
    column: usize,
    row: usize
}

impl<T: ZByteReaderTrait> JpegDecoder<T> {
    /// What [`decode`](Self::decode) gives, sooner, or `None` where that has to
    /// be asked: the file is damaged, or of a kind that is left to it, or its
    /// headers have not been decoded yet. The decoder is as it was before.
    ///
    /// A large image is shared out between the threads of `team`.
    pub fn decode_sound(&mut self, team: &dyn Team) -> Option<Vec<u8>> {
        // A decode leaves the stream and the tables at the last scan it came to.
        if !self.headers_decoded || self.scan_decode_attempted {
            return None;
        }
        let frame = self.sound_frame()?;
        let start = self.stream.position().ok()?;
        let pixels = match self.is_progressive {
            true => self.decode_scans(&frame),
            false => with_room(|room| self.decode_frame(&frame, room, team))
        };
        self.stream.set_position(start as usize).ok()?;
        pixels
    }

    /// The frame, if the file is one for the lanes as far as its headers say.
    fn sound_frame(&self) -> Option<Frame> {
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
        let mut mcu = Vec::new();
        if self.is_progressive {
            // Its blocks come component by component, as if a row of MCUs were one.
            for (at, component) in self.components.iter().enumerate().take(needed) {
                let (across, down) = sampling(component);
                for row in 0..down {
                    let columns = 0..(width * across).div_ceil(8 * most_across);
                    mcu.extend(columns.map(|column| Block { component: at, column, row }));
                }
            }
        } else {
            for &component in &self.z_order[..self.components.len()] {
                let (across, down) = sampling(self.components.get(component)?);
                for row in 0..down {
                    mcu.extend((0..across).map(|column| Block { component, column, row }));
                }
            }
        }

        // Samples to a side of a block of luma.
        let side = match self.options.jpeg_get_scale() {
            None => 8,
            Some(JpegScale::Half) => 4,
            Some(JpegScale::Quarter) => 2,
            Some(JpegScale::Eighth) => 1,
            Some(_) => return None
        };
        let (width, height) = ((width * side).div_ceil(8), (height * side).div_ceil(8));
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
            if pixels.0 == 2 && width < 5 {
                return None;
            }
            components.push(Component {
                across,
                size,
                pixels,
                width: width.div_ceil(pixels.0),
                height: height.div_ceil(pixels.1),
                stride: (mcus * across * size.0).next_multiple_of(TOGETHER),
                lines: down * size.1,
                quantization: quantization(component)?
            });
        }
        let interval = match self.restart_interval {
            0 => rows * mcus,
            interval => interval
        };
        let width = width.max(TOGETHER);
        let mcus = if self.is_progressive { 1 } else { mcus };
        Some(Frame { width, height, rows, mcus, components, mcu, interval })
    }

    /// Decode a progressive file.
    fn decode_scans(&mut self, frame: &Frame) -> Option<Vec<u8>> {
        // At an eighth all but chroma that becomes twice as large is DC values.
        let reads_ac = |component: &Component| !matches!(component.size, (1, _) | (_, 1));
        let reads_ac: Vec<_> = frame.components.iter().map(reads_ac).collect();
        self.with_progressive(&reads_ac, |_, blocks| frame.decode(blocks))
    }

    fn decode_frame(
        &mut self, frame: &Frame, room: &mut Room, team: &dyn Team
    ) -> Option<Vec<u8>> {
        let mut blocks = Vec::with_capacity(frame.mcu.len());
        for block in &frame.mcu {
            let component = &self.components[block.component];
            let dc = self.entropy_tables.dc_huffman.get(component.dc_huff_table)?;
            let ac = self.entropy_tables.ac_huffman.get(component.ac_huff_table)?;
            blocks.push((dc.as_ref()?, ac.as_ref()?));
        }
        let to_blocks = |mcus: usize| mcus * frame.mcu.len();
        let (total, interval) = (to_blocks(frame.rows * frame.mcus), to_blocks(frame.interval));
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
        let is_whole = frame.components[0].size == (8, 8);
        let large = if is_whole { LARGE } else { LARGE_REDUCED };
        if large.contains(&total) && team.size() > 1 {
            if let Some(stored) = Stored::decode(team, room, &blocks, total, interval) {
                return frame.decode_stored(team, &stored.ok()?);
            }
        }
        let Room { data, ends, tables, lanes, .. } = room;
        let tables = Tables::new(tables, &blocks)?;
        frame.decode(&mut Scan::new(data, (0, ends), &tables, lanes, total, interval)?)
    }
}

/// Pixels that the colour kernels convert at a time, and the fewest they can.
const TOGETHER: usize = 16;

impl Frame {
    /// Lines of luma to one of chroma that is upsampled, else 1.
    fn pairing(&self) -> usize {
        self.components.last().map_or(1, |component| component.pixels.1)
    }

    fn bytes_to_a_line(&self) -> usize {
        self.width * self.components.len()
    }

    fn decode(&self, source: &mut impl Source) -> Option<Vec<u8>> {
        let mut pixels = alloc::vec![0; self.bytes_to_a_line() * self.height];
        self.render(0..self.rows, source, &[[0; COMPONENTS]], &mut pixels)?;
        Some(self.trim(pixels))
    }

    /// The first row of MCUs whose blocks it takes to render those from `row` on.
    fn from(&self, row: usize) -> usize {
        if self.pairing() == 1 { row } else { row.saturating_sub(1) }
    }

    /// Write the lines of some rows of MCUs to `pixels`. `source` gives blocks
    /// from [`Frame::from`] on. `predictions` are the DC values before each row,
    /// from the image's first on.
    fn render(
        &self, range: Range<usize>, source: &mut impl Source,
        predictions: &[[i32; COMPONENTS]], pixels: &mut [u8]
    ) -> Option<()> {
        let (pairing, lines_to_a_row) = (self.pairing(), self.components[0].lines);
        // Lines that wait for the next row: see `Rows::kept`.
        let waiting = if pairing == 1 { 0 } else { pairing };
        let from = self.from(range.start);
        let mut rows = Rows::new(self, from, predictions.get(from)?)?;
        if from < range.start {
            rows.fill(source, false)?;
            rows.advance();
            rows.planes[0].prediction = predictions.get(range.start)?[0];
        }
        let mut lines = pixels.chunks_mut(pairing * self.bytes_to_a_line());
        let mut done = range.start * lines_to_a_row / pairing;
        let mut write = |rows: &Rows, end: usize| {
            let end = end.div_ceil(pairing);
            for (at, lines) in (done..end).zip(&mut lines) {
                rows.convert(at, lines);
            }
            done = end;
        };
        for row in range.start + 1..=range.end {
            rows.fill(source, true)?;
            write(&rows, match row == self.rows {
                true => self.height,
                false => row * lines_to_a_row - waiting
            });
            rows.advance();
        }
        if waiting > 0 && range.end < self.rows {
            rows.fill(source, false)?;
            write(&rows, range.end * lines_to_a_row);
        }
        Some(())
    }

    /// Have `team` render a scan it has decoded.
    fn decode_stored(&self, team: &dyn Team, stored: &Stored) -> Option<Vec<u8>> {
        // What each row of MCUs does to the DC values: the sum of its
        // differences, or of those since the last restart marker in it.
        let to_a_row = self.mcus * self.mcu.len();
        let each = self.rows.div_ceil(stored.pieces);
        let bands = self.rows.div_ceil(each);
        let sums = collect(team, bands, |band| {
            let rows = band * each..self.rows.min((band + 1) * each);
            let sums = rows.map(|row| self.sums(&mut stored.from(row * to_a_row), to_a_row));
            sums.collect::<Option<Vec<_>>>()
        })?;
        let mut predictions = Vec::with_capacity(self.rows);
        let mut last = [0_i32; COMPONENTS];
        for (restart, sums) in sums.into_iter().flatten() {
            predictions.push(last);
            for (last, sum) in last.iter_mut().zip(sums) {
                *last = if restart { sum } else { last.wrapping_add(sum) };
            }
        }

        let bytes = self.bytes_to_a_line() * self.components[0].lines * each;
        let mut pixels = alloc::vec![0; self.bytes_to_a_line() * self.height];
        let parts: Vec<_> = pixels.chunks_mut(bytes).map(Mutex::new).collect();
        collect(team, bands, |band| {
            let rows = band * each..self.rows.min((band + 1) * each);
            let from = self.from(rows.start);
            let mut source = stored.from(from * to_a_row);
            let mut pixels = parts[band].lock().ok()?;
            self.render(rows, &mut source, &predictions, &mut pixels)
        })?;
        drop(parts);
        Some(self.trim(pixels))
    }

    /// The sums of the DC differences of the next `count` blocks, a row of MCUs,
    /// since the last restart marker if there is one.
    fn sums(&self, source: &mut impl Source, count: usize) -> Option<(bool, [i32; COMPONENTS])> {
        let mut mcu = self.mcu.iter().cycle();
        let (mut restarted, mut sums) = (false, [0_i32; COMPONENTS]);
        let mut left = count;
        while left > 0 {
            let Blocks { values, restart } = source.blocks(left)?;
            if restart {
                (restarted, sums) = (true, [0; COMPONENTS]);
            }
            for (block, place) in values.iter().zip(&mut mcu) {
                let sum = &mut sums[place.component];
                *sum = sum.wrapping_add(i32::from(block[0]));
            }
            left -= values.len();
        }
        Some((restarted, sums))
    }

    /// The image can be narrower than what was converted.
    fn trim(&self, mut pixels: Vec<u8>) -> Vec<u8> {
        let converted = self.bytes_to_a_line();
        let image = self.components[0].width * self.components.len();
        if image < converted {
            for line in 1..self.height {
                pixels.copy_within(line * converted..line * converted + image, line * image);
            }
            pixels.truncate(image * self.height);
        }
        pixels
    }
}

/// A frame being decoded: a row of MCUs at a time.
struct Rows<'a> {
    frame: &'a Frame,
    layout: Layout,
    lists: Lists,
    /// The samples of each component.
    planes: Vec<Plane>,
    /// Lines in the planes before those of the row. Vertically subsampled chroma
    /// is upsampled from the lines above and below too, so that its last line,
    /// and the luma that goes with it, waits for the next row.
    kept: usize,
    /// Rows of MCUs before the one in the planes.
    row: usize
}

impl<'a> Rows<'a> {
    /// `predictions` are the DC values before the row numbered `row`.
    fn new(
        frame: &'a Frame, row: usize, predictions: &[i32; COMPONENTS]
    ) -> Option<Rows<'a>> {
        let mut strides = [0; COMPONENTS];
        let mut planes = Vec::with_capacity(frame.components.len());
        let kept = if frame.pairing() > 1 { 2 } else { 0 };
        for (at, component) in frame.components.iter().enumerate() {
            let Component { size, stride, lines, ref quantization, .. } = *component;
            let samples = alloc::vec![0; stride * (kept + lines)];
            planes.push(Plane::new(samples, stride, size, quantization, predictions[at])?);
            strides[at] = stride;
        }
        let spot = |&Block { component, column, row }: &Block| {
            let Component { across, size, stride, .. } = *frame.components.get(component)?;
            let start = (kept + row * size.1) * stride + column * size.0;
            Some(Spot { component, size, start, step: across * size.0 })
        };
        let mcu: Vec<_> = frame.mcu.iter().map(spot).collect();
        let layout = Layout::new(&mcu, frame.mcus, strides)?;
        Some(Rows { frame, layout, lists: Lists::new(), planes, kept, row })
    }

    /// Transform the next row of MCUs into the planes, without `luma` only its
    /// chroma: the DC value of the luma is then lost.
    fn fill(&mut self, source: &mut impl Source, luma: bool) -> Option<()> {
        let chroma = if luma { None } else { Some(self.layout.without(0)) };
        let layout = chroma.as_ref().unwrap_or(&self.layout);
        let all = self.frame.mcus * self.frame.mcu.len();
        let mut done = 0;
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
        let bottom = (!bottom.is_empty()).then_some(bottom);
        let (cb, cr) = (self.line(1, at), self.line(2, at));
        let near = |component| [at.saturating_sub(1), at + 1].map(|at| self.line(component, at));
        let pair = match components[1].pixels {
            (1, 1) => return ycbcr_to_rgb_row_neon::<false>(self.line(0, at), cb, cr, top, width),
            (_, 1) => return ycbcr_h2v1_row_neon::<3, false>(self.line(0, at), cb, cr, top, width),
            (1, _) => ycbcr_h1v2_pair_neon::<3, false>,
            _ => ycbcr_h2v2_pair_neon::<3, false>
        };
        let ([cb_above, cb_below], [cr_above, cr_below]) = (near(1), near(2));
        let (luma, luma_below) = (self.line(0, at * 2), self.line(0, at * 2 + 1));
        pair(
            luma, luma_below, cb, cb_above, cb_below, cr, cr_above, cr_below, top, bottom, width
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
