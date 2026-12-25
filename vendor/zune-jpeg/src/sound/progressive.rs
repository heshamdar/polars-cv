//! The blocks of a sound progressive file (polars-cv vendoring).
//!
//! A progressive file has each coefficient in several scans of the whole image,
//! every one of them a bit more precise. The release decodes scan after scan, and
//! goes through all coefficients of the image each time. Here the scans go on
//! together: each decodes a [`PIECE`] of its component at a time, as soon as those
//! that it refines are through with it. So no more than a few pieces of each
//! component are in memory, or rather in the cache, and there are several scans
//! that can go on at any time: the lanes of [`scans`](super::scans).
//!
//! That is for AC coefficients. DC values are few, and read for a row of MCUs
//! when its blocks are complete.
//!
//! **What it takes.** A file whose scans bring every coefficient to its full
//! precision, one bit after another, and end where their data do, with nothing
//! between them but Huffman tables and comments. For anything else, damage in the
//! first place, the caller has to ask the release: it is all or nothing, as only
//! the end of the last scan shows that there was none. Of the last scan alone the
//! rows that nobody wants can be left out ([`Progressive::finish_all_but_last`]).

use alloc::boxed::Box;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::cell::{Cell, RefCell};
use core::ops::Range;

use zune_core::bytestream::ZByteReaderTrait;

use crate::huffman::HuffmanTable;
use super::lanes::{unstuff, Blocks, Source};
use super::scans::{
    self, fetch, fill_first, fill_refinement, Any, Codes, First, Lists, Piece, Reader, Refinement,
    State, Table, AROUND, LANES, PIECE
};
use crate::JpegDecoder;

/// Zeros after the data of a scan, so that no reader has to look out for its end.
const PADDING: usize = 16;

std::thread_local! {
    /// What the last file was decoded in.
    static ROOM: RefCell<Option<Room>> = const { RefCell::new(None) };
}

/// What a file is decoded in. Worth keeping between images: new memory costs a
/// page fault for every few blocks.
struct Room {
    /// The scans without their stuffed bytes.
    data: Vec<u8>,
    tables: Vec<Table>,
    /// The blocks of the pieces in memory, and [`AROUND`] these.
    blocks: Vec<[i16; 64]>,
    lanes: [Lane; LANES]
}

struct Lane {
    lists: Box<Lists>,
    work: Option<Work>
}

impl Lane {
    /// If it is done with its piece: how many blocks after that end with the last
    /// symbol.
    fn over(&self) -> Option<usize> {
        self.work.as_ref()?.state.over()
    }
}

/// What a lane is at.
struct Work {
    scan: usize,
    /// Blocks of the component.
    piece: Range<usize>,
    state: State
}

impl Room {
    fn new() -> Room {
        let lanes = core::array::from_fn(|_| Lane { lists: Lists::new(), work: None });
        Room { data: Vec::new(), tables: Vec::new(), blocks: Vec::new(), lanes }
    }

    /// Whether what is kept is small enough to keep.
    fn is_small(&self) -> bool {
        self.data.capacity() <= 4 << 20
    }

    /// Add a table for each of some codes, and say which the first is.
    fn add_tables(&mut self, codes: &[Codes], fill: impl Fn(&mut Table, &Codes)) -> usize {
        let first = self.tables.len();
        self.tables.resize(first + codes.len(), [0; _]);
        self.tables[first..].iter_mut().zip(codes).for_each(|(table, codes)| fill(table, codes));
        first
    }
}

/// Append the scan that `read` fills buffers with to `data`, without its stuffed
/// bytes, and say how long it is.
fn take(mut read: impl FnMut(&mut [u8]) -> usize, data: &mut Vec<u8>) -> Option<usize> {
    let mut buffer = [0; 1 << 13];
    let (mut length, mut kept) = (0, 0);
    loop {
        let new = read(&mut buffer[kept..]);
        let bytes = &buffer[..kept + new];
        let used = unstuff(bytes, data);
        length += used;
        match bytes[used..] {
            // A marker.
            [_, _, ..] => return Some(length),
            // The 0xFF at the end belongs to the byte after it.
            [last] if new > 0 => (buffer[0], kept) = (last, 1),
            [] if new > 0 => kept = 0,
            _ => return None
        }
    }
}

/// The last tables of a file, DC and AC, by their numbers.
type Slots = [[Option<Codes>; 4]; 2];

/// Take in the tables of a DHT segment.
fn read_tables(mut body: &[u8], slots: &mut Slots) -> Option<()> {
    while !body.is_empty() {
        let (&[number, ref counts @ ..], rest) = body.split_first_chunk::<17>()?;
        let count = counts.iter().map(|&count| usize::from(count)).sum();
        let (symbols, rest) = rest.split_at_checked(count)?;
        // The release takes no larger ones either.
        if number >> 4 == 0 && symbols.iter().any(|&symbol| symbol > 15) {
            return None;
        }
        let slot = slots.get_mut(usize::from(number >> 4))?.get_mut(usize::from(number & 15))?;
        *slot = Some(Codes::new(counts, symbols)?);
        body = rest;
    }
    Some(())
}

/// How a scan's header describes it.
struct Header {
    parts: Vec<Part>,
    band: Range<usize>,
    /// The bits below which coefficients are missing before the scan, or 0
    /// if all of them are, and after it.
    high: u8,
    low: u8
}

/// A component of a scan, with the numbers of its tables.
struct Part {
    component: usize,
    dc_table: usize,
    ac_table: usize
}

impl Header {
    /// `ids` are those of the image's components.
    fn new(body: &[u8], ids: &[u8]) -> Option<Header> {
        let (&count, rest) = body.split_first()?;
        let (pairs, &[first, last, bits]) = rest.split_last_chunk()?;
        if pairs.len() != 2 * usize::from(count) {
            return None;
        }
        let mut parts: Vec<Part> = Vec::new();
        for &[id, tables] in pairs.as_chunks().0 {
            let component = ids.iter().position(|&other| other == id)?;
            if parts.iter().any(|part| part.component == component) {
                return None;
            }
            let (dc_table, ac_table) = (usize::from(tables >> 4), usize::from(tables & 15));
            parts.push(Part { component, dc_table, ac_table });
        }
        let band = usize::from(first)..usize::from(last) + 1;
        Some(Header { parts, band, high: bits >> 4, low: bits & 15 })
    }

    /// Whether it describes a scan as they are in sound files.
    fn is_sound(&self) -> bool {
        let Header { ref parts, ref band, high, low } = *self;
        let dc = *band == (0..1) && !parts.is_empty();
        let ac = band.start > 0 && !band.is_empty() && band.end <= 64 && parts.len() == 1;
        (dc || ac) && low <= 13 && (high == 0 || high == low + 1)
    }
}

/// What the scans so far bring: for each coefficient of each component the bits
/// that are missing, or [`NOTHING`], and the last scan that had it, if that is one
/// of [`Progressive::ac_scans`].
struct Known(Vec<[(u8, Option<usize>); 64]>);

/// All bits are missing.
const NOTHING: u8 = u8::MAX;

impl Known {
    fn new(components: usize) -> Known {
        Known(alloc::vec![[(NOTHING, None); 64]; components])
    }

    /// Whether no bit is missing.
    fn is_all(&self) -> bool {
        self.0.iter().flatten().all(|&(missing, _)| missing == 0)
    }

    /// Take in what a scan brings, `scan` being its number: which scans it follows,
    /// or `None` if it does not go on from where these left off.
    fn add(&mut self, header: &Header, scan: Option<usize>) -> Option<Vec<usize>> {
        let missing = if header.high == 0 { NOTHING } else { header.high };
        let mut after = Vec::new();
        for part in &header.parts {
            for known in &mut self.0[part.component][header.band.clone()] {
                if known.0 != missing {
                    return None;
                }
                after.extend(known.1.filter(|last| !after.contains(last)));
                *known = (header.low, scan);
            }
        }
        Some(after)
    }
}

/// The blocks of a component.
struct Component {
    /// To an MCU.
    across: usize,
    down: usize,
    /// In the image, without those that pad it.
    columns: usize,
    lines: usize,
    /// In [`Room::blocks`]: the first, and for how many there is room. A block's
    /// place is taken by the one that comes so many after it.
    first: usize,
    room: usize,
    /// How many were handed out.
    given: usize,
    /// The place of the first in the DC values of a row of MCUs, and the DC value of
    /// the last that was handed out.
    first_dc: usize,
    last_dc: i16
}

impl Component {
    /// Blocks to a row of MCUs, without those that pad it.
    fn to_a_row(&self) -> usize {
        self.down * self.columns
    }

    /// Blocks of the image.
    fn blocks(&self) -> usize {
        self.lines * self.columns
    }

    /// Where some blocks of one piece are in memory.
    fn place(&self, blocks: &Range<usize>) -> Range<usize> {
        let start = self.first + blocks.start % self.room;
        start..start + blocks.len()
    }
}

/// A scan of DC values.
struct DcScan {
    refines: bool,
    low: u32,
    codes: Vec<Codes>,
    /// The number of its first table.
    table: usize,
    /// For each block of a row of MCUs, in the order of the scan: its place among the
    /// row's DC values, and which of the scan's components it is of.
    row: Vec<(u32, u8)>,
    /// Blocks not read yet.
    left: usize,
    data: Range<usize>,
    reader: Reader,
    /// The last value of each of its components.
    sums: [i32; 4]
}

impl DcScan {
    /// Read the values of a row of MCUs.
    fn read(&mut self, data: &[u8], tables: &[Table], dc: &mut [i16]) -> Option<()> {
        let row = &self.row[..self.left.min(self.row.len())];
        self.left -= row.len();
        if self.refines {
            for row in row.chunks(56) {
                let mut bits = self.reader.plain(data, row.len())?;
                for &(place, _) in row {
                    dc[place as usize] |= ((bits >> 63) as i16) << self.low;
                    bits <<= 1;
                }
            }
            return Some(());
        }
        let tables = &tables[self.table..][..self.codes.len()];
        tables.iter().for_each(fetch);
        let mut reader = self.reader;
        for &(place, which) in row {
            let which = usize::from(which);
            let difference = reader.difference(data, &tables[which], &self.codes[which])?;
            self.sums[which] = self.sums[which].wrapping_add(difference);
            dc[place as usize] = (self.sums[which] as i16) << self.low;
        }
        self.reader = reader;
        Some(())
    }
}

/// A scan of AC coefficients.
struct AcScan {
    component: usize,
    band: Range<usize>,
    refines: bool,
    low: u32,
    codes: Codes,
    table: usize,
    /// The scans it follows, and how many wait for each other in a row up to it.
    after: Vec<usize>,
    level: usize,
    /// Blocks that it is done with, and those after them that end with its last
    /// symbol.
    done: usize,
    run: usize,
    /// Whether a lane is at it.
    is_running: bool,
    data: Range<usize>,
    reader: Reader
}

#[derive(Clone, Copy)]
enum Kind {
    Dc,
    Ac
}

/// A progressive file being decoded.
pub(crate) struct Progressive<'r> {
    room: &'r mut Room,
    dc_scans: Vec<DcScan>,
    /// Those that the output needs.
    ac_scans: Vec<AcScan>,
    /// Which of these the file's last scan is in, if in any.
    last_scan: Option<Kind>,
    components: Vec<Component>,
    /// How many of them the output needs.
    needed: usize,
    /// Rows of MCUs, and MCUs in one.
    rows: usize,
    mcus: usize,
    /// The DC values of a row of MCUs, and one more place for those not needed.
    dc: Vec<i16>,
    /// The row and the component of the next blocks to hand out, and where the last
    /// were.
    row: usize,
    component: usize,
    last: Range<usize>
}

impl<T: ZByteReaderTrait> JpegDecoder<T> {
    /// Have `render` make something of the blocks of a progressive file. `reads_ac`
    /// says for each component of the output if it takes more of it than its DC
    /// values.
    ///
    /// The stream is left somewhere in the file, the rest of the decoder as it was.
    pub(crate) fn with_progressive<R>(
        &mut self, reads_ac: &[bool], render: impl FnOnce(&Self, &mut Progressive) -> Option<R>
    ) -> Option<R> {
        ROOM.with_borrow_mut(|kept| {
            let mut room = kept.take().unwrap_or_else(Room::new);
            let progressive = self.progressive(reads_ac, &mut room);
            let result = progressive.and_then(|mut progressive| render(self, &mut progressive));
            *kept = room.is_small().then_some(room);
            result
        })
    }

    /// Read the file to its end. `None` if it is not a sound one, as far as the
    /// headers of its scans say.
    fn progressive<'r>(
        &mut self, reads_ac: &[bool], room: &'r mut Room
    ) -> Option<Progressive<'r>> {
        let slots = |tables: &[Option<Arc<HuffmanTable>>; 4]| {
            tables.each_ref().map(|table| table.as_deref().map(Codes::from))
        };
        let tables = &self.entropy_tables;
        let mut codes: Slots = [slots(&tables.dc_huffman), slots(&tables.ac_huffman)];
        let part = |&at: &usize| Part {
            component: at,
            dc_table: self.components[at].dc_huff_table,
            ac_table: self.components[at].ac_huff_table
        };
        let mut header = Header {
            parts: self.z_order[..usize::from(self.num_scans)].iter().map(part).collect(),
            band: usize::from(self.spec_start)..usize::from(self.spec_end) + 1,
            high: self.succ_high,
            low: self.succ_low
        };
        let ids: Vec<_> = self.components.iter().map(|component| component.id).collect();

        let mut progressive = Progressive::new(self, reads_ac.len(), room);
        let mut known = Known::new(ids.len());
        for _ in 0..self.options.jpeg_get_max_scans() {
            let start = progressive.room.data.len();
            let from = usize::try_from(self.stream.position().ok()?).ok()?;
            let stream = &mut self.stream;
            let read = |buffer: &mut [u8]| stream.read_bytes(buffer).unwrap_or(0);
            let length = take(read, &mut progressive.room.data)?;
            self.stream.set_position(from + length).ok()?;
            let end = progressive.room.data.len();
            progressive.room.data.extend([0; PADDING]);
            progressive.add(&header, start..end, &codes, &mut known, reads_ac)?;
            header = loop {
                let [0xff, marker] = self.stream.read_fixed_bytes_or_error().ok()? else {
                    return None;
                };
                if marker == 0xd9 {
                    return known.is_all().then(|| progressive.start());
                }
                let length = usize::from(self.stream.get_u16_be_err().ok()?);
                let mut body = alloc::vec![0; length.checked_sub(2)?];
                self.stream.read_exact_bytes(&mut body).ok()?;
                match marker {
                    0xc4 => read_tables(&body, &mut codes)?,
                    0xda => break Header::new(&body, &ids)?,
                    // A comment.
                    0xfe => {}
                    _ => return None
                }
            };
        }
        None
    }
}

impl<'r> Progressive<'r> {
    /// A file without any scans yet. The output takes the first `needed` of its
    /// components.
    fn new<T: ZByteReaderTrait>(
        decoder: &JpegDecoder<T>, needed: usize, room: &'r mut Room
    ) -> Progressive<'r> {
        room.data.clear();
        room.tables.clear();
        room.lanes.iter_mut().for_each(|lane| lane.work = None);
        // A lone component's sampling factors say nothing: its scans are one block
        // after another.
        let alone = decoder.components.len() == 1;
        let sampling = decoder.components.iter().map(|component| match alone {
            true => (1, 1),
            false => (component.horizontal_sample, component.vertical_sample)
        });
        let (most_across, most_down) = sampling
            .clone()
            .fold((1, 1), |most, sampling| (most.0.max(sampling.0), most.1.max(sampling.1)));
        let (width, height) = (usize::from(decoder.info.width), usize::from(decoder.info.height));
        let mut components = Vec::with_capacity(decoder.components.len());
        let mut values = 0;
        for (across, down) in sampling {
            let component = Component {
                across,
                down,
                columns: (width * across).div_ceil(8 * most_across),
                lines: (height * down).div_ceil(8 * most_down),
                first: 0,
                room: 0,
                given: 0,
                first_dc: values,
                last_dc: 0
            };
            values += if components.len() < needed { component.to_a_row() } else { 0 };
            components.push(component);
        }
        Progressive {
            room,
            dc_scans: Vec::new(),
            ac_scans: Vec::new(),
            last_scan: None,
            components,
            needed,
            rows: height.div_ceil(8 * most_down),
            mcus: width.div_ceil(8 * most_across),
            dc: alloc::vec![0; values + 1],
            row: 0,
            component: 0,
            last: 0..0
        }
    }

    /// Add a scan, if it is as those of a sound file are.
    fn add(
        &mut self, header: &Header, data: Range<usize>, codes: &Slots, known: &mut Known,
        reads_ac: &[bool]
    ) -> Option<()> {
        if !header.is_sound() {
            return None;
        }
        let (refines, low) = (header.high > 0, u32::from(header.low));
        let Part { component, ac_table, .. } = header.parts[0];
        let reader = Reader::new(&self.room.data, data.start);
        if header.band.start == 0 {
            known.add(header, None)?;
            let codes = |part: &Part| codes[0].get(part.dc_table)?.clone();
            let codes = header.parts.iter().map(codes).collect::<Option<Vec<_>>>()?;
            let table = if refines { 0 } else { self.room.add_tables(&codes, fill_first) };
            let (row, left) = self.dc_order(header);
            let sums = [0; 4];
            let scan = DcScan { refines, low, codes, table, row, left, data, reader, sums };
            self.dc_scans.push(scan);
            self.last_scan = Some(Kind::Dc);
            return Some(());
        }
        if reads_ac.get(component) != Some(&true) {
            // The release does not look into it either.
            self.last_scan = None;
            self.room.data.truncate(data.start);
            return known.add(header, None).map(|_| ());
        }
        let after = known.add(header, Some(self.ac_scans.len()))?;
        let codes = codes[1].get(ac_table)?.clone()?;
        let fill = |table: &mut Table, codes: &Codes| match refines {
            true => fill_refinement(table, codes, low),
            false => fill_first(table, codes)
        };
        let table = self.room.add_tables(core::slice::from_ref(&codes), fill);
        let level = after.iter().map(|&scan| self.ac_scans[scan].level + 1).max().unwrap_or(1);
        self.ac_scans.push(AcScan {
            component,
            band: header.band.clone(),
            refines,
            low,
            codes,
            table,
            after,
            level,
            done: 0,
            run: 0,
            is_running: false,
            data,
            reader
        });
        self.last_scan = Some(Kind::Ac);
        Some(())
    }

    /// The blocks of a row of MCUs in a scan of DC values, as [`DcScan::row`] has
    /// them, and how many the scan has in all.
    fn dc_order(&self, header: &Header) -> (Vec<(u32, u8)>, usize) {
        let place = |component: usize, line: usize, column: usize| {
            let Component { first_dc, columns, .. } = self.components[component];
            let place = match component < self.needed && column < columns {
                true => first_dc + line * columns + column,
                false => self.dc.len() - 1
            };
            place as u32
        };
        let mut row = Vec::new();
        if let [Part { component, .. }] = header.parts[..] {
            // One block after another, without any that pad the image.
            let Component { down, columns, .. } = self.components[component];
            for line in 0..down {
                row.extend((0..columns).map(|column| (place(component, line, column), 0)));
            }
            return (row, self.components[component].blocks());
        }
        for mcu in 0..self.mcus {
            for (which, &Part { component, .. }) in (0..).zip(&header.parts) {
                let Component { across, down, .. } = self.components[component];
                for line in 0..down {
                    let columns = mcu * across..(mcu + 1) * across;
                    row.extend(columns.map(|column| (place(component, line, column), which)));
                }
            }
        }
        let left = self.rows * row.len();
        (row, left)
    }

    /// Get ready to decode, once all scans are there.
    fn start(mut self) -> Progressive<'r> {
        let mut first = AROUND.0;
        for (at, component) in self.components[..self.needed].iter_mut().enumerate() {
            // Those that wait for each other are a piece apart. One more is being
            // handed out, and one keeps the lanes busy.
            let scans = self.ac_scans.iter().filter(|scan| scan.component == at);
            let pieces = scans.map(|scan| scan.level).max().unwrap_or(0) + 2;
            component.first = first;
            component.room = (pieces * PIECE).min(self.rows * component.to_a_row());
            first += component.room;
        }
        self.room.blocks.clear();
        self.room.blocks.resize(first + AROUND.1, [0; 64]);
        self
    }

    /// Decode on until the first `blocks` of a component are complete.
    fn finish(&mut self, component: usize, blocks: usize) -> Option<()> {
        let blocks = blocks.min(self.components[component].blocks());
        let waits = |scan: &AcScan| scan.component == component && scan.done < blocks;
        while self.ac_scans.iter().any(waits) {
            for lane in 0..LANES {
                if self.room.lanes[lane].work.is_none() {
                    self.begin(lane)?;
                }
            }
            self.run()?;
            for lane in 0..LANES {
                self.end(lane);
            }
        }
        Some(())
    }

    /// The next scan for a lane, and the piece it is at.
    fn next(&self) -> Option<(usize, Range<usize>)> {
        let ready = self.ac_scans.iter().enumerate().filter_map(|(at, scan)| {
            let component = &self.components[scan.component];
            let end = component.blocks().min(scan.done + PIECE);
            let is_ready = !scan.is_running
                && scan.done < end
                && end <= component.given + component.room
                && scan.after.iter().all(|&other| self.ac_scans[other].done >= end);
            is_ready.then_some((at, scan.done..end))
        });
        // The longest: in the end the others leave the lanes to it alone.
        ready.max_by_key(|&(at, _)| self.ac_scans[at].data.len())
    }

    /// Give an idle lane something to do, if there is anything.
    fn begin(&mut self, lane: usize) -> Option<()> {
        let Some((at, piece)) = self.next() else { return Some(()) };
        let Room { data, tables, blocks, lanes } = &mut *self.room;
        let Lane { lists, work } = &mut lanes[lane];
        let scan = &mut self.ac_scans[at];
        scan.is_running = true;
        fetch(&tables[scan.table]);
        let state = if scan.refines {
            let place = self.components[scan.component].place(&piece);
            lists.fill(&blocks[place], &scan.band);
            Refinement::begin(data, scan.reader, lists, piece.len(), scan.run)?
        } else {
            First::begin(scan.reader, &scan.band, piece.len(), scan.run)
        };
        *work = Some(Work { scan: at, piece, state });
        Some(())
    }

    /// Run the lanes until one of them is done with its piece. `None` if one comes
    /// to the end of the data before.
    fn run(&mut self) -> Option<()> {
        let Room { data, tables, blocks, lanes } = &mut *self.room;
        let is_done = |lane: &Lane| lane.over().is_some();
        // One may be from the start: all blocks of its piece ended before it.
        if !lanes.iter().any(is_done) {
            let places = Cell::from_mut(blocks.as_flattened_mut()).as_slice_of_cells();
            scans::run(data, lanes.each_mut().map(|Lane { lists, work }| {
                let Work { scan, piece, state } = work.as_mut()?;
                let AcScan { component, ref band, refines, low, ref codes, table, .. } =
                    self.ac_scans[*scan];
                let table = &tables[table];
                let place = self.components[component].place(piece);
                let piece = Piece { places, end: place.end * 64, band, low };
                Some(match refines {
                    true => Any::Refinement(Refinement::new(table, codes, lists, &piece)?, state),
                    false => Any::First(First::new(table, codes, &piece)?, state)
                })
            }));
        }
        lanes.iter().any(is_done).then_some(())
    }

    /// Take in what a lane has decoded, if it is done with its piece.
    fn end(&mut self, lane: usize) {
        let lane = &mut self.room.lanes[lane];
        let Some(run) = lane.over() else { return };
        let Some(Work { scan, piece, state }) = lane.work.take() else { return };
        let scan = &mut self.ac_scans[scan];
        if scan.refines {
            let place = self.components[scan.component].place(&piece);
            lane.lists.correct(&mut self.room.blocks[place], scan.low);
        }
        (scan.done, scan.run, scan.reader, scan.is_running) = (piece.end, run, state.reader, false);
    }

    /// Where the next blocks are, which are of one piece. Those of a row of MCUs come
    /// component by component, line by line.
    fn hand_out(&mut self) -> Option<Range<usize>> {
        let at = self.component;
        let Component { given, first_dc, .. } = self.components[at];
        let to_a_row = self.components[at].to_a_row();
        let (start, end) = (self.row * to_a_row, (self.row + 1) * to_a_row);
        if at == 0 && given == start {
            let Room { data, tables, .. } = &*self.room;
            for scan in &mut self.dc_scans {
                scan.read(data, tables, &mut self.dc)?;
            }
        }
        let blocks = given..end.min((given / PIECE + 1) * PIECE);
        self.finish(at, blocks.end)?;

        let component = &mut self.components[at];
        let place = component.place(&blocks);
        let values = &self.dc[first_dc + given - start..];
        for (block, &value) in self.room.blocks[place.clone()].iter_mut().zip(values) {
            let last = core::mem::replace(&mut component.last_dc, value);
            block[0] = i16::try_from(i32::from(value) - i32::from(last)).ok()?;
        }
        component.given = blocks.end;
        if blocks.end == end {
            self.component = (at + 1) % self.needed;
            self.row += usize::from(self.component == 0);
        }
        (self.row < self.rows || self.is_at_end()).then_some(place)
    }

    /// Decode the rows that are left, which nobody wants, for damage to show. `None`
    /// if there is any, in those before them too.
    ///
    /// The release leaves out every scan after a damaged one, for the whole image. So
    /// all of them count but the last: damage in that changes nothing above it, and
    /// it is most often the longest.
    pub(crate) fn finish_all_but_last(&mut self) -> Option<()> {
        if self.row == self.rows {
            return Some(());
        }
        // Where the last scan is shows if it is sound so far.
        let last = match self.last_scan {
            Some(Kind::Dc) => self.dc_scans.pop().map(|scan| (scan.reader, scan.data)),
            Some(Kind::Ac) => self.ac_scans.pop().map(|scan| (scan.reader, scan.data)),
            None => None
        };
        if last.is_some_and(|(reader, data)| !reader.is_at_end(data.end)) {
            return None;
        }
        for Lane { work, .. } in &mut self.room.lanes {
            _ = work.take_if(|work| work.scan == self.ac_scans.len());
        }
        while self.row < self.rows {
            self.blocks(usize::MAX)?;
        }
        Some(())
    }

    /// Whether all scans end where their data do.
    fn is_at_end(&self) -> bool {
        let dc = self.dc_scans.iter().map(|scan| (&scan.reader, &scan.data));
        let ac = self.ac_scans.iter().map(|scan| (&scan.reader, &scan.data));
        dc.chain(ac).all(|(reader, data)| reader.is_at_end(data.end))
            && self.ac_scans.iter().all(|scan| scan.run == 0)
    }
}

impl Source for Progressive<'_> {
    fn blocks(&mut self, _: usize) -> Option<Blocks<'_>> {
        // Those that were handed out last make room for others.
        self.room.blocks[self.last.clone()].fill([0; 64]);
        self.last = self.hand_out()?;
        Some(Blocks { values: &self.room.blocks[self.last.clone()], restart: false })
    }
}
