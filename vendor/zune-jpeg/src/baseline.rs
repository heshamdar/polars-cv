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
use core::cell::RefCell;

use zune_core::bytestream::ZByteReaderTrait;
use zune_core::colorspace::ColorSpace;

use crate::color_convert::neon64::{
    ycbcr_h1v2_pair_neon, ycbcr_h2v1_row_neon, ycbcr_h2v2_pair_neon, ycbcr_to_rgb_row_neon
};
use crate::color_convert::ycbcr_to_grayscale;
use crate::components::Components;
use crate::idct::neon_rows::{Layout, Plane, Spot};
use crate::lanes::{Blocks, Room, Scan};
use crate::misc::{SOFMarkers, UN_ZIGZAG};
use crate::scaled::ScaledOutput;
use crate::{JpegDecoder, JpegScale};

/// Pixels up to which building the lanes' tables takes as long as they save.
const WORTHWHILE_PIXELS: usize = 64 * 64;

std::thread_local! {
    /// What the last scan was decoded in.
    static ROOM: RefCell<Option<Room>> = const { RefCell::new(None) };
}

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
    pub fn decode_sound(&mut self) -> Option<Vec<u8>> {
        self.decode_headers().ok()?;
        let frame = self.sound_frame()?;
        let start = self.stream.position().ok()?;
        let pixels = ROOM.with_borrow_mut(|kept| {
            let mut room = kept.take().unwrap_or_else(Room::new);
            let pixels = self.decode_frame(&frame, &mut room);
            *kept = room.is_small().then_some(room);
            pixels
        });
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

    fn decode_frame(&mut self, frame: &Frame, room: &mut Room) -> Option<Vec<u8>> {
        let stream = &mut self.stream;
        room.take(|buffer| stream.read_bytes(buffer).unwrap_or(0))?;
        let mut tables = Vec::with_capacity(frame.mcu.len());
        for block in &frame.mcu {
            let component = &self.components[block.component];
            let dc = self.entropy_tables.dc_huffman.get(component.dc_huff_table)?;
            let ac = self.entropy_tables.ac_huffman.get(component.ac_huff_table)?;
            tables.push((dc.as_ref()?, ac.as_ref()?));
        }
        let to_blocks = |mcus: usize| mcus * frame.mcu.len();
        let (total, interval) = (to_blocks(frame.rows * frame.mcus), to_blocks(frame.interval));
        let scan = Scan::new(room, &tables, total, interval)?;
        match self.options.jpeg_get_scale() {
            None => frame.decode(scan),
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
                let blocks = scan.blocks(left).ok()?;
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

    fn decode(&self, mut scan: Scan) -> Option<Vec<u8>> {
        let bytes = self.width * self.needed;
        let mut pixels = alloc::vec![0; bytes * self.height];
        let mut rows = Rows::new(self)?;
        // Lines of luma to a line of chroma, and those that wait: see `KEPT`.
        let down = if self.needed == 1 { 1 } else { self.components[0].down };
        let waiting = if down == 1 { 0 } else { down };
        let mut done = 0;
        for row in 1..=self.rows {
            rows.fill(&mut scan)?;
            let complete = match row == self.rows {
                true => self.height,
                false => row * self.components[0].down * 8 - waiting
            };
            let lines = pixels[done * bytes..complete * bytes].chunks_mut(down * bytes);
            for (at, lines) in (done / down..).zip(lines) {
                rows.convert(at, lines);
            }
            done = complete;
            rows.advance();
        }
        Some(pixels)
    }
}

impl<'a> Rows<'a> {
    fn new(frame: &'a Frame) -> Option<Rows<'a>> {
        let mut strides = [0; 4];
        let mut planes = Vec::with_capacity(frame.components.len());
        for (at, component) in frame.components.iter().enumerate() {
            strides[at] = frame.stride(at);
            let lines = if at < frame.needed { KEPT + component.down * 8 } else { 0 };
            planes.push(Plane::new(alloc::vec![0; strides[at] * lines], &component.quantization));
        }
        let spot = |&Block { component, column, row }: &Block| Spot {
            component,
            start: (KEPT + row * 8) * strides[component] + column * 8,
            step: frame.components[component].across * 8
        };
        let mcu: Vec<_> = frame.mcu.iter().map(spot).collect();
        let layout = Layout::new(&mcu, frame.mcus, strides)?;
        Some(Rows { frame, layout, planes, row: 0 })
    }

    /// Decode the next row of MCUs into the planes.
    fn fill(&mut self, scan: &mut Scan) -> Option<()> {
        let all = self.frame.mcus * self.frame.mcu.len();
        let mut done = 0;
        while done < all {
            let Blocks { values, restart } = scan.blocks(all - done).ok()?;
            if restart {
                self.planes.iter_mut().for_each(Plane::restart);
            }
            if !self.layout.transform(values, done, &mut self.planes) {
                return None;
            }
            done += values.len();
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
