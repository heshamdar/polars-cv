//! A sound baseline file, from its scan to its pixels (polars-cv vendoring).
//!
//! [`JpegDecoder::decode_sound`] gives the pixels [`JpegDecoder::decode`] does in
//! about half the time: [`lanes`](crate::lanes) decode the scan a few thousand
//! blocks at a time, and each row of MCUs that completes is transformed,
//! upsampled and converted while it is in the cache.
//!
//! It keeps to the files most photos are, and to undamaged ones. It changes
//! nothing of the decoder it is asked of, so that a file it gives up on, in the
//! middle if need be, is decoded by the release's loop as if never tried.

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
use crate::idct::neon_rows::{Layout, Plane, Spot, COMPONENTS};
use crate::lanes::{collect, with_room, Blocks, Room, Scan, Source, Stored, Tables};
use crate::misc::{SOFMarkers, UN_ZIGZAG};
use crate::scaled::ScaledOutput;
use crate::team::Team;
use crate::{JpegDecoder, JpegScale};

/// Pixels up to which building the lanes' tables takes as long as they save.
const WORTHWHILE_PIXELS: usize = 64 * 64;
/// Pixels from which on a decode takes long enough, a millisecond, to be worth
/// waking other threads for.
const LARGE: usize = 1 << 20;

/// A file [`JpegDecoder::decode_sound`] is for, as its headers have it.
struct Frame {
    width: usize,
    height: usize,
    /// Rows of MCUs, and MCUs in one.
    rows: usize,
    mcus: usize,
    /// The components. The first is as large as the image.
    components: Vec<Component>,
    /// How many of them the output takes, which is how many channels it has.
    needed: usize,
    /// The blocks of an MCU, in the order of the file.
    mcu: Vec<Block>,
    /// MCUs from one restart marker to the next: all if there are none.
    interval: usize
}

struct Component {
    /// Blocks to an MCU.
    across: usize,
    down: usize,
    /// Samples of the image itself, without what pads its last blocks.
    width: usize,
    height: usize,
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
    /// be asked: the file is damaged, or of a kind that is left to it. The
    /// decoder is as it was before.
    ///
    /// A large image is shared out between the threads of `team`.
    pub fn decode_sound(&mut self, team: &dyn Team) -> Option<Vec<u8>> {
        self.decode_headers().ok()?;
        let frame = self.sound_frame()?;
        let start = self.stream.position().ok()?;
        let pixels = with_room(|room| self.decode_frame(&frame, room, team));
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
        let baseline = self.info.pixel_density == 8
            && !self.is_arithmetic
            && matches!(sof, SOFMarkers::BaselineDct | SOFMarkers::ExtendedSequentialHuffman);
        // What the release's loop does besides decoding.
        let watched = self.options.strict_mode()
            || self.incremental_mode()
            || self.cancel.is_some()
            || self.scan_starts_with_unknown_height();
        if !baseline
            || watched
            || usize::from(self.num_scans) != self.components.len()
            || width * height <= WORTHWHILE_PIXELS
        {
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
        let mut components = Vec::with_capacity(self.components.len());
        for component in &self.components {
            let (across, down) = sampling(component);
            let table = usize::from(component.quantization_table_number);
            components.push(Component {
                across,
                down,
                width: (width * across).div_ceil(most_across),
                height: (height * down).div_ceil(most_down),
                quantization: (*self.qt_tables.get(table)?)?
            });
        }
        let mut mcu = Vec::new();
        for &component in &self.z_order[..components.len()] {
            let Component { across, down, .. } = *components.get(component)?;
            for row in 0..down {
                mcu.extend((0..across).map(|column| Block { component, column, row }));
            }
        }
        let (rows, mcus) = (height.div_ceil(8 * most_down), width.div_ceil(8 * most_across));
        let interval = match self.restart_interval {
            0 => rows * mcus,
            interval => interval
        };
        Some(Frame { width, height, rows, mcus, components, needed, mcu, interval })
    }

    fn decode_frame(
        &mut self, frame: &Frame, room: &mut Room, team: &dyn Team
    ) -> Option<Vec<u8>> {
        let stream = &mut self.stream;
        room.take(|buffer| stream.read_bytes(buffer).unwrap_or(0))?;
        let mut blocks = Vec::with_capacity(frame.mcu.len());
        for block in &frame.mcu {
            let component = &self.components[block.component];
            let dc = self.entropy_tables.dc_huffman.get(component.dc_huff_table)?;
            let ac = self.entropy_tables.ac_huffman.get(component.ac_huff_table)?;
            blocks.push((dc.as_ref()?, ac.as_ref()?));
        }
        let to_blocks = |mcus: usize| mcus * frame.mcu.len();
        let (total, interval) = (to_blocks(frame.rows * frame.mcus), to_blocks(frame.interval));
        let scale = self.options.jpeg_get_scale();
        if scale.is_none() && frame.width * frame.height >= LARGE && team.size() > 1 {
            if let Some(stored) = Stored::decode(team, room, &blocks, total, interval) {
                return frame.decode_stored(team, &stored);
            }
        }
        let Room { data, ends, tables, lanes } = room;
        let tables = Tables::new(tables, &blocks)?;
        let mut scan = Scan::new(data, (0, ends), &tables, lanes, total, interval)?;
        match scale {
            None => frame.decode(&mut scan),
            Some(scale) => self.decode_reduced(scale, frame, scan)
        }
    }

    fn decode_reduced(&self, scale: JpegScale, frame: &Frame, mut scan: Scan) -> Option<Vec<u8>> {
        let mut output = ScaledOutput::new(self, scale).ok()?;
        let dc_only: Vec<_> =
            (0..frame.components.len()).map(|component| output.reads_dc_only(component)).collect();
        let mut predictions: Vec<_> = frame.components.iter().map(|_| 0_i32).collect();
        for row in 0..frame.rows {
            let mut places = (0..frame.mcus).flat_map(|at| frame.mcu.iter().map(move |block| (at, block)));
            let mut left = frame.mcus * frame.mcu.len();
            while left > 0 {
                let blocks = scan.blocks(left)?;
                left -= blocks.values.len();
                if blocks.restart {
                    predictions.fill(0);
                }
                for (values, (at, &Block { component, column, row: line })) in blocks.values.iter().zip(&mut places) {
                    if component >= frame.needed {
                        continue;
                    }
                    let Component { across, down, quantization, .. } = &frame.components[component];
                    let prediction = &mut predictions[component];
                    *prediction = prediction.wrapping_add(i32::from(values[0]));
                    let (mut coefficients, count) = match dc_only[component] {
                        true => ([0; 64], 1),
                        false => dequantize(values, quantization)
                    };
                    coefficients[0] = prediction.wrapping_mul(quantization[0]);
                    let (column, line) = (at * across + column, row * down + line);
                    output.write_block(component, column, line, &mut coefficients, count).ok()?;
                }
            }
        }
        let mut pixels = alloc::vec![0; self.scaled_output_buffer_size(scale)?];
        output.pack(self, &mut pixels).ok()?;
        Some(pixels)
    }
}

/// A block's coefficients in natural order, dequantized, and a bound on how many
/// of the file's order there are: 1, 10 or all, which is what kernels go by.
fn dequantize(block: &[i16; 64], quantization: &[i32; 64]) -> ([i32; 64], u16) {
    let mut coefficients = [0; 64];
    for (&value, &to) in block.iter().zip(&UN_ZIGZAG) {
        coefficients[to] = i32::from(value) * quantization[to];
    }
    let any = |values: &[i16]| values.iter().fold(0, |any, value| any | value) != 0;
    let count = match (any(&block[1..10]), any(&block[10..])) {
        (_, true) => 64,
        (true, _) => 10,
        _ => 1
    };
    (coefficients, count)
}

/// Lines of a component kept from one row of MCUs for the next. Vertically
/// subsampled chroma is upsampled from the lines above and below too, so that
/// its last line, and the luma that goes with it, waits for the next row.
const KEPT: usize = 2;

/// A frame being decoded at full size: a row of MCUs at a time.
struct Rows<'a> {
    frame: &'a Frame,
    layout: Layout,
    /// The samples of each component, those of the row under the [`KEPT`] lines.
    planes: Vec<Plane>,
    /// Rows of MCUs before the one in the planes.
    row: usize
}

impl Frame {
    fn stride(&self, component: usize) -> usize {
        self.mcus * self.components[component].across * 8
    }

    /// Lines of luma to one of chroma, for output that takes both.
    fn pairing(&self) -> usize {
        if self.needed == 1 { 1 } else { self.components[0].down }
    }

    /// The lines of the image in a row of MCUs.
    fn lines(&self) -> usize {
        self.components[0].down * 8
    }

    fn decode(&self, source: &mut impl Source) -> Option<Vec<u8>> {
        let mut pixels = alloc::vec![0; self.width * self.needed * self.height];
        self.render(0..self.rows, source, [0; COMPONENTS], &mut pixels)?;
        Some(pixels)
    }

    /// The first row of MCUs whose blocks it takes to render those from `row` on.
    fn from(&self, row: usize) -> usize {
        if self.pairing() == 1 { row } else { row.saturating_sub(1) }
    }

    /// Write the lines of some rows of MCUs to `pixels`. `source` gives blocks
    /// from [`Frame::from`] on, where the last DC values were `predictions`.
    fn render(
        &self, range: Range<usize>, source: &mut impl Source, predictions: [i32; COMPONENTS],
        pixels: &mut [u8]
    ) -> Option<()> {
        let pairing = self.pairing();
        // Lines that wait for the next row: see `KEPT`.
        let waiting = if pairing == 1 { 0 } else { pairing };
        let mut rows = Rows::new(self, self.from(range.start), predictions)?;
        if rows.row < range.start {
            rows.fill(source, false)?;
            rows.advance();
        }
        let first = range.start * self.lines() / pairing;
        let mut lines = pixels.chunks_mut(pairing * self.width * self.needed);
        let mut write = |rows: &Rows, end: usize, first: &mut usize| {
            for (at, lines) in (*first..end.div_ceil(pairing)).zip(&mut lines) {
                rows.convert(at, lines);
            }
            *first = end.div_ceil(pairing);
        };
        let mut done = first;
        for row in range.start + 1..=range.end {
            rows.fill(source, true)?;
            let end = if row == self.rows { self.height } else { row * self.lines() - waiting };
            write(&rows, end, &mut done);
            rows.advance();
        }
        if waiting > 0 && range.end < self.rows {
            rows.fill(source, false)?;
            write(&rows, range.end * self.lines(), &mut done);
        }
        Some(())
    }

    /// Have `team` render a scan it has decoded.
    fn decode_stored(&self, team: &dyn Team, stored: &Stored) -> Option<Vec<u8>> {
        // What each row of MCUs does to the DC values: the sum of its
        // differences, or of those since the last restart marker in it.
        let to_a_row = self.mcus * self.mcu.len();
        let each = self.rows.div_ceil(team.size() * 3);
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

        let bytes = self.width * self.needed * self.lines() * each;
        let mut pixels = alloc::vec![0; self.width * self.needed * self.height];
        let parts: Vec<_> = pixels.chunks_mut(bytes).map(Mutex::new).collect();
        collect(team, bands, |band| {
            let rows = band * each..self.rows.min((band + 1) * each);
            let from = self.from(rows.start);
            let mut source = stored.from(from * to_a_row);
            let mut pixels = parts[band].lock().ok()?;
            self.render(rows, &mut source, predictions[from], &mut pixels)
        })?;
        drop(parts);
        Some(pixels)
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
}

impl<'a> Rows<'a> {
    fn new(frame: &'a Frame, row: usize, predictions: [i32; COMPONENTS]) -> Option<Rows<'a>> {
        let mut strides = [0; COMPONENTS];
        let mut planes = Vec::with_capacity(frame.components.len());
        for (at, component) in frame.components.iter().enumerate() {
            strides[at] = frame.stride(at);
            let lines = if at < frame.needed { KEPT + component.down * 8 } else { 0 };
            let samples = alloc::vec![0; strides[at] * lines];
            planes.push(Plane::new(samples, &component.quantization, predictions[at]));
        }
        let spot = |&Block { component, column, row }: &Block| Spot {
            component,
            start: (KEPT + row * 8) * strides[component] + column * 8,
            step: frame.components[component].across * 8
        };
        let mcu: Vec<_> = frame.mcu.iter().map(spot).collect();
        let layout = Layout::new(&mcu, frame.mcus, strides)?;
        Some(Rows { frame, layout, planes, row })
    }

    /// Transform the next row of MCUs into the planes, without `luma` only its
    /// chroma.
    fn fill(&mut self, source: &mut impl Source, luma: bool) -> Option<()> {
        // A plane without samples is passed over.
        let kept = if luma { Vec::new() } else { core::mem::take(&mut self.planes[0].samples) };
        let all = self.frame.mcus * self.frame.mcu.len();
        let mut done = 0;
        while done < all {
            let Blocks { values, restart } = source.blocks(all - done)?;
            if restart {
                self.planes.iter_mut().for_each(Plane::restart);
            }
            if !self.layout.transform(values, done, &mut self.planes) {
                return None;
            }
            done += values.len();
        }
        if !luma {
            self.planes[0].samples = kept;
        }
        // Repeat the image's last column over what pads its last blocks.
        for (at, component) in self.frame.components[..self.frame.needed].iter().enumerate() {
            let stride = self.frame.stride(at);
            for line in self.planes[at].samples.chunks_exact_mut(stride).skip(KEPT) {
                let last = line[component.width - 1];
                line[component.width..].fill(last);
            }
        }
        Some(())
    }

    /// Line `at` of a component, or its last.
    fn line(&self, component: usize, at: usize) -> &[i16] {
        let Component { down, height, .. } = self.frame.components[component];
        let at = KEPT + at.min(height - 1) - self.row * down * 8;
        let stride = self.frame.stride(component);
        &self.planes[component].samples[at * stride..][..stride]
    }

    /// Write line `at` of the chroma, with the one or two of luma that go with
    /// it: one is missing at the end of an image of odd height.
    fn convert(&self, at: usize, pixels: &mut [u8]) {
        let Frame { width, needed, ref components, .. } = *self.frame;
        let (top, bottom) = pixels.split_at_mut(width * needed);
        let bottom = (!bottom.is_empty()).then_some(bottom);
        if needed == 1 {
            return ycbcr_to_grayscale(self.line(0, at), width, self.frame.stride(0), top);
        }
        let (cb, cr) = (self.line(1, at), self.line(2, at));
        let near = |component| [at.saturating_sub(1), at + 1].map(|at| self.line(component, at));
        let pair = match (components[0].across, components[0].down) {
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
        for (at, plane) in self.planes[..self.frame.needed].iter_mut().enumerate() {
            let kept = plane.samples.len() - KEPT * self.frame.stride(at);
            plane.samples.copy_within(kept.., 0);
        }
        self.row += 1;
    }
}
