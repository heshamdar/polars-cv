//! The AC scans of a progressive file, decoded by several lanes on one core
//! (polars-cv vendoring).
//!
//! As in [`lanes`](super::lanes), one loop decodes several things at a time, so
//! that the work of one fills the waits of the others. Here these are different
//! scans, each at some blocks that the scans before it are done with:
//! [`progressive`](super::progressive) sees to that.
//!
//! **A first scan** ([`First`]) has whole values. A lookup gives a symbol's run,
//! its length and what to add to its bits to have its value.
//!
//! **A refinement** ([`Refinement`]) has one bit more of each coefficient. Those
//! that were 0 are coded as runs of zeros, each with a new coefficient after it.
//! For each of the others that a run passes a correction bit follows its symbol,
//! so that where the next symbol starts depends on the coefficients. The step has
//! no time to go through them: [`Lists::fill`] counts beforehand, for each zero of
//! a block, how many others come before it. The step looks that up for the zero
//! at the end of a run, puts the correction bits aside, a byte each, and
//! [`Lists::correct`] applies them to all blocks of the piece after it.
//!
//! **No branch depends on the data**, but for what is rare: symbols that are not
//! in sight of a lookup, ends of several blocks, many corrections. The end of a
//! block is a choice between two values.

use alloc::boxed::Box;
use core::arch::aarch64::*;
use core::cell::Cell;
use core::hint::{black_box, cold_path};
use core::ops::Range;

use crate::huffman::HuffmanTable;
use super::idct::{load, load_bytes};

/// Scans decoded at a time.
pub(crate) const LANES: usize = 3;
/// Bits a lookup is made with.
const LOOKAHEAD: u32 = 10;
/// Blocks a lane is given at a time, at most.
pub(crate) const PIECE: usize = 128;
/// The places of their coefficients. A smaller piece has the last of them, so
/// that where a piece ends is a constant.
const SPACE: usize = PIECE * 64;

/// The codes of a Huffman table.
#[derive(Clone)]
pub(crate) struct Codes {
    /// For each length, where the codes of up to that length end among those of
    /// 16 bits, or -1 if there are none of it.
    ends: [i32; 17],
    /// For each length, what to add to a code to have its symbol's place.
    offsets: [i32; 17],
    symbols: [u8; 256]
}

impl From<&HuffmanTable> for Codes {
    fn from(table: &HuffmanTable) -> Codes {
        Codes {
            ends: core::array::from_fn(|length| table.maxcode[length]),
            offsets: core::array::from_fn(|length| table.offset[length]),
            symbols: table.values
        }
    }
}

impl Codes {
    /// `counts` says how many codes there are of each length, from 1 on. `None`
    /// if they are more than fit.
    pub(crate) fn new(counts: &[u8; 16], symbols: &[u8]) -> Option<Codes> {
        let mut codes = Codes { ends: [-1; 17], offsets: [0; 17], symbols: [0; 256] };
        codes.symbols.get_mut(..symbols.len())?.copy_from_slice(symbols);
        let (mut code, mut place) = (0, 0);
        for (length, &count) in (1..).zip(counts) {
            code <<= 1;
            if count > 0 {
                codes.offsets[length] = place - code;
                (code, place) = (code + i32::from(count), place + i32::from(count));
                // A code of all ones is not allowed.
                if code >= 1 << length {
                    return None;
                }
                codes.ends[length] = code << (16 - length);
            }
        }
        Some(codes)
    }

    fn symbol(&self, code: i32, length: usize) -> u8 {
        self.symbols[(code + self.offsets[length]) as usize & 0xff]
    }

    /// The length and the symbol of the code that `bits` start with.
    pub(crate) fn find(&self, bits: u64) -> Option<(u32, u8)> {
        let bits = (bits >> 48) as i32;
        let length = (1..=16).find(|&length| bits < self.ends[length])?;
        Some((length as u32, self.symbol(bits >> (16 - length), length)))
    }

    /// The codes that lookups with `lookahead` bits have in sight, in order: the
    /// first lookahead that starts with each, its length and its symbol.
    pub(crate) fn in_sight(
        &self, lookahead: u32
    ) -> impl Iterator<Item = (usize, u32, u8)> + '_ {
        let mut end = 0;
        (1..=lookahead).flat_map(move |length| {
            let (first, left) = (end, lookahead - length);
            end = first.max(self.ends[length as usize] >> (16 - lookahead));
            (first..end)
                .step_by(1 << left)
                .map(move |at| (at as usize, length, self.symbol(at >> left, length as usize)))
        })
    }
}

/// What the next [`LOOKAHEAD`] bits of a scan are.
pub(crate) type Table = [u32; 1 << LOOKAHEAD];

/// Entries of a first scan. From the lowest bit:
/// - 8 bits: the length of the code and of what follows it;
/// - 7 at 8: the run, or [`FAR`](first::FAR) for a symbol that is not in sight, or
///   ends several blocks;
/// - 1 at 15: whether the block ends;
/// - 16 at 16: what to add to the symbol's bits to have its value, or how many
///   blocks end.
mod first {
    /// Leaves any block.
    pub(super) const FAR: u32 = 64 << 8;
    pub(super) const ENDS: u32 = 1 << 15;
}

/// Entries of a refinement. From the lowest bit:
/// - 6 bits: 8 times the run, or that less 7, or 56 for the end of a block;
/// - 1 at 6: whether a block ends;
/// - 1 at 7: whether it is slow: 16 zeros, the end of several blocks, or not in sight;
/// - 4 at 8: the length of the code and of what follows it, or 0 if not in sight;
/// - 4 at 12: the run and one, or 0 for 16 zeros. The highest bit says that it is a
///   run of 7 or more;
/// - 16 at 16: the value, or how many blocks end if they are several.
mod refinement {
    pub(super) const ENDS: u32 = 1 << 6;
    pub(super) const SLOW: u32 = 1 << 7;
    pub(super) const FAR: u32 = 8 << 12;
}

/// The most bits of a value of 8-bit samples. After two of them with symbols in
/// sight there are still enough of 57 bits for a lookup.
const MOST_BITS: u32 = 11;
const _: () = assert!(2 * (LOOKAHEAD - 1 + MOST_BITS) + LOOKAHEAD <= 57);

/// Fill in the entries for a value after a run.
fn fill_values(entries: &mut [u32], code: u32, length: u32, run: u32, size: u32) {
    if size > MOST_BITS || (size > 0 && length == LOOKAHEAD) {
        return;
    }
    let entry = |below: u32| {
        let add = 0_u32.wrapping_sub(code << size).wrapping_sub(below);
        (length + size) | run << 8 | add << 16
    };
    // A value's first bit is its sign, and parts the entries in two.
    let (negative, positive) = entries.split_at_mut(if size > 0 { entries.len() / 2 } else { 0 });
    negative.fill(entry((1 << size) - 1));
    positive.fill(entry(0));
}

/// Fill in the entries for the end of `1 << run` blocks, and as many more as the
/// bits after the code say.
fn fill_ends(entries: &mut [u32], length: u32, run: u32, entry: u32) {
    if length + run <= LOOKAHEAD {
        let same = entries.len() >> run;
        for (blocks, entries) in (1 << run..).zip(entries.chunks_exact_mut(same)) {
            entries.fill(entry | blocks << 16);
        }
    }
}

/// Fill in the table of a first scan, or of a scan of DC differences: these have
/// no runs, and what ends a block there is a difference of 0.
pub(crate) fn fill_first(table: &mut Table, codes: &Codes) {
    use first::{ENDS, FAR};
    table.fill(FAR);
    for (at, length, symbol) in codes.in_sight(LOOKAHEAD) {
        let left = LOOKAHEAD - length;
        let (entries, code) = (&mut table[at..at + (1 << left)], (at >> left) as u32);
        let (run, size) = (u32::from(symbol >> 4), u32::from(symbol & 15));
        match (run, size) {
            (0, 0) => entries.fill(length | ENDS | 0_u32.wrapping_sub(code) << 16),
            (1..=14, 0) => fill_ends(entries, length, run, (length + run) | FAR | ENDS),
            _ => fill_values(entries, code, length, run, size)
        }
    }
}

/// Fill in the table of a refinement by bit `low`.
pub(crate) fn fill_refinement(table: &mut Table, codes: &Codes, low: u32) {
    use refinement::{ENDS, SLOW};
    table.fill(SLOW);
    for (at, length, symbol) in codes.in_sight(LOOKAHEAD) {
        let entries = &mut table[at..at + (1 << (LOOKAHEAD - length))];
        match (u32::from(symbol >> 4), symbol & 15) {
            (15, 0) => entries.fill(SLOW | length << 8),
            (0, 0) => entries.fill(56 | ENDS | length << 8),
            (run, 0) => fill_ends(entries, length, run, SLOW | ENDS | (length + run) << 8),
            (run @ 0..=14, 1) if length < LOOKAHEAD => {
                let near = if run < 7 { run } else { run - 7 };
                let entry = (near * 8) | (length + 1) << 8 | (run + 1) << 12;
                let (negative, positive) = entries.split_at_mut(entries.len() / 2);
                negative.fill(entry | u32::MAX << (low + 16));
                positive.fill(entry | 1 << (low + 16));
            }
            _ => {}
        }
    }
}

/// Have a table in the cache, and not fetched line by line as lookups come to it.
pub(crate) fn fetch(table: &Table) {
    black_box(table.iter().step_by(16).fold(0, |all, entry| all | entry));
}

/// Where a scan is in the data.
#[derive(Clone, Copy)]
pub(crate) struct Reader {
    /// The next bits, from the top, then zeros.
    bits: u64,
    /// The place of the first of them.
    at: usize
}

impl Reader {
    /// The start of a scan at a byte of the data.
    pub(crate) fn new(data: &[u8], byte: usize) -> Reader {
        let mut reader = Reader { bits: 0, at: byte * 8 };
        reader.fill(data);
        reader
    }

    /// Read on: at least 57 bits, or `false` at the end of the data.
    #[inline(always)]
    fn fill(&mut self, data: &[u8]) -> bool {
        let from = self.at / 8;
        let Some(bytes) = data.get(from..from + 8).and_then(|bytes| bytes.first_chunk()) else {
            return false;
        };
        self.bits = u64::from_be_bytes(*bytes) << (self.at % 8);
        true
    }

    /// The bits a lookup is made with.
    #[inline(always)]
    fn ahead(&self) -> usize {
        (self.bits >> (64 - LOOKAHEAD)) as usize
    }

    #[inline(always)]
    fn take(&mut self, count: u32) {
        self.bits <<= count & 63;
        self.at += count as usize;
    }

    /// The next `count` bits, 15 at most, as a number.
    fn number(&mut self, count: u32) -> usize {
        let number = (self.bits >> 48 >> (16 - count)) as usize;
        self.take(count);
        number
    }

    /// The next `size` bits, 15 at most, as a value: its first bit is its sign.
    fn value(&mut self, size: u32) -> i32 {
        let below = if self.bits >> 63 == 0 { (1 << size) - 1 } else { 0 };
        self.number(size) as i32 - below
    }

    /// The value of a symbol of a first scan that is in sight.
    #[inline(always)]
    fn value_of(&mut self, entry: u32) -> i16 {
        let value = (self.bits >> (entry.wrapping_neg() & 63)) as u32;
        self.take(entry & 255);
        value.wrapping_add(entry >> 16) as i16
    }

    /// The next difference of a scan of DC values.
    #[inline(always)]
    pub(crate) fn difference(&mut self, data: &[u8], table: &Table, codes: &Codes) -> Option<i32> {
        let entry = table[self.ahead()];
        // After the lookup, which has bits enough and does not wait for this then.
        self.fill(data).then_some(())?;
        if entry == first::FAR {
            cold_path();
            let (length, size) = codes.find(self.bits)?;
            self.take(length);
            return (size < 16).then(|| self.value(size.into()));
        }
        Some(self.value_of(entry).into())
    }

    /// The next `count` bits of a refinement of DC values, 57 at most, from the
    /// top.
    pub(crate) fn plain(&mut self, data: &[u8], count: usize) -> Option<u64> {
        self.fill(data).then_some(())?;
        let bits = self.bits;
        self.take(count as u32);
        Some(bits)
    }

    /// Whether less than a byte is left before byte `end` of the data.
    pub(crate) fn is_at_end(&self, end: usize) -> bool {
        self.at <= end * 8
    }
}

/// How far a lane is.
#[derive(Clone, Copy)]
pub(crate) struct State {
    pub(crate) reader: Reader,
    /// The place of its next symbol, 64 to a block and the last at [`SPACE`]. Those
    /// of a refinement are the zeros of the blocks. Past the last it says how many
    /// blocks after the piece end with the last symbol.
    place: usize,
    /// For a refinement: how many others of the block it has passed,
    others: u32,
    /// and where the next correction goes.
    passed: usize
}

impl State {
    /// Done with its piece, and nowhere in the data: the scan is damaged.
    const DAMAGED: State = State {
        reader: Reader { bits: 0, at: usize::MAX / 2 },
        place: SPACE,
        others: 0,
        passed: 0
    };

    /// At the first place of a piece of some blocks.
    fn new(reader: Reader, blocks: usize) -> State {
        State { reader, place: SPACE - blocks * 64, others: 0, passed: CORRECTIONS }
    }

    /// If the lane is done with its piece: how many blocks after that end with the
    /// last symbol.
    pub(crate) fn over(&self) -> Option<usize> {
        self.place.checked_sub(SPACE).map(|places| places / 64)
    }
}

/// The coefficients of a piece, those of its blocks in the last of [`SPACE`]
/// places, and some more. Lanes may share them, each with places of its own.
type Window = [Cell<i16>; SPACE + 128];

/// Blocks that have to be in memory before those of a piece, and after them, for
/// its window.
pub(crate) const AROUND: (usize, usize) = (PIECE, 3);

/// What a scan is to have of a piece.
pub(crate) struct Piece<'a> {
    /// The coefficients of all blocks in memory.
    pub(crate) places: &'a [Cell<i16>],
    /// The place after the last of the piece.
    pub(crate) end: usize,
    pub(crate) band: &'a Range<usize>,
    pub(crate) low: u32
}

impl<'a> Piece<'a> {
    /// The window whose place [`SPACE`] is `after` places after the piece.
    fn window(&self, after: isize) -> Option<&'a Window> {
        let from = (self.end - SPACE).checked_add_signed(after)?;
        self.places.get(from..)?.first_chunk()
    }
}

/// A scan as it does not change while a piece is decoded. How far it is, is apart,
/// for the compiler to have both in registers.
trait Lane {
    /// Decode a symbol, and with `FILL` read on first: every other call has to.
    /// `true` if there is none, at the end of the piece or of the data.
    fn step<const FILL: bool>(&self, data: &[u8], state: &mut State) -> bool;
}

/// A first scan of AC coefficients.
pub(crate) struct First<'a> {
    table: &'a Table,
    codes: &'a Codes,
    /// So that the last place of the band is the last of a block.
    window: &'a Window,
    /// The first place of the band.
    start: usize,
    low: u32
}

impl<'a> First<'a> {
    pub(crate) fn new(table: &'a Table, codes: &'a Codes, piece: &Piece<'a>) -> Option<First<'a>> {
        let window = piece.window(piece.band.end as isize - 64)?;
        Some(First { table, codes, window, start: 64 - piece.band.len(), low: piece.low })
    }

    /// At the start of a piece, whose first `run` blocks have ended.
    pub(crate) fn begin(reader: Reader, band: &Range<usize>, blocks: usize, run: usize) -> State {
        let mut state = State::new(reader, blocks);
        state.place += run * 64 + 64 - band.len();
        state
    }

    /// Decode a symbol that is not in sight.
    #[cold]
    #[inline(never)]
    fn rare(&self, data: &[u8], mut state: State) -> State {
        if self.any(data, &mut state).is_some() { state } else { State::DAMAGED }
    }

    fn any(&self, data: &[u8], state: &mut State) -> Option<()> {
        let State { reader, place, .. } = state;
        let (length, symbol) = self.codes.find(reader.bits)?;
        reader.take(length);
        let (run, size) = (symbol >> 4, u32::from(symbol & 15));
        if size == 0 && run < 15 {
            let blocks = (1 << run) + reader.number(run.into());
            *place = (*place | 63) + 1 + (blocks - 1) * 64 + self.start;
        } else {
            let to = *place + usize::from(run);
            if to > *place | 63 {
                return None;
            }
            self.window[to].set((reader.value(size) << self.low) as i16);
            *place = self.after(to);
        }
        reader.fill(data).then_some(())
    }

    /// The place after one.
    #[inline(always)]
    fn after(&self, place: usize) -> usize {
        let next = place + 1;
        next + if next % 64 == 0 { self.start } else { 0 }
    }
}

impl Lane for First<'_> {
    #[inline(always)]
    fn step<const FILL: bool>(&self, data: &[u8], state: &mut State) -> bool {
        let State { reader, place, .. } = state;
        let from = *place;
        if from >= SPACE {
            return true;
        }
        let entry = self.table[reader.ahead()];
        // After the lookup, which has bits enough and does not wait for this then.
        if FILL && !reader.fill(data) {
            return true;
        }
        let (on, end) = (from + (entry >> 8 & 127) as usize, from | 63);
        if on > end {
            cold_path();
            if entry & first::ENDS != 0 {
                reader.take(entry & 255);
                *place = end + 1 + ((entry >> 16) as usize - 1) * 64 + self.start;
            } else {
                *state = self.rare(data, *state);
            }
            return false;
        }
        // At the end of a block, 0 for its last place: that is no harm.
        let to = if entry & first::ENDS != 0 { end } else { on };
        self.window[to].set(reader.value_of(entry) << (self.low & 15));
        *place = self.after(to);
        false
    }
}

/// A one in each byte.
const ONES: u64 = u64::MAX / 255;

/// For the coefficients that are not 0 among eight: how many of them come before
/// each of the others, a byte each, and in the last byte how many they are.
static BEFORE: [u64; 256] = {
    let mut table = [0; 256];
    let mut bits = 0;
    while bits < 256 {
        let (mut at, mut zeros) = (0, 0);
        while at < 8 {
            if bits >> at & 1 == 0 {
                table[bits] |= (at - zeros) << (8 * zeros);
                zeros += 1;
            }
            at += 1;
        }
        if zeros < 8 {
            table[bits] |= (8 - zeros) << 56;
        }
        bits += 1;
    }
    table
};

/// The numbers of the bits that are set, a byte each.
static SET: [u64; 256] = {
    let mut table = [0; 256];
    let mut bits = 0;
    while bits < 256 {
        let (mut at, mut count) = (0, 0);
        while at < 8 {
            if bits >> at & 1 == 1 {
                table[bits] |= at << (8 * count);
                count += 1;
            }
            at += 1;
        }
        bits += 1;
    }
    table
};

/// How many bits are set.
static COUNT: [u8; 256] = {
    let mut table = [0; 256];
    let mut bits = 0;
    while bits < 256 {
        table[bits] = (bits as u32).count_ones() as u8;
        bits += 1;
    }
    table
};

/// For each bit that is set how many are set below it, in two bytes, and 255 in
/// those of the others.
static RANKS: [[u8; 16]; 256] = {
    let mut table = [[255; 16]; 256];
    let mut bits = 0;
    while bits < 256 {
        let (mut at, mut rank) = (0, 0);
        while at < 8 {
            if bits >> at & 1 == 1 {
                table[bits][2 * at] = rank;
                table[bits][2 * at + 1] = rank;
                rank += 1;
            }
            at += 1;
        }
        bits += 1;
    }
    table
};

/// Set in a count that is not for the step.
const SLOW: u8 = 0x80;
/// In place of a count after the last zero.
const NONE: u8 = 0xff;
/// Where the corrections start among the bytes of [`Lists`].
const CORRECTIONS: usize = 2 * SPACE;

/// What a refinement knows of the blocks of a piece beforehand, and what it puts
/// aside for them.
pub(crate) struct Lists {
    /// First 64 bytes to a block: for each of its zeros how many others, that is
    /// coefficients which are not 0, come before it, and in the last byte how many
    /// there are. From [`CORRECTIONS`] on, the correction bit of each other
    /// coefficient, as 0 or 255.
    bytes: [Cell<u8>; 2 * CORRECTIONS + 32],
    /// Where the corrections of each block end.
    ends: [u16; PIECE],
    /// Which coefficients of the band are not 0.
    maps: [[u8; 8]; PIECE],
    /// The numbers of the bytes of `maps` that are not 0, and how many these are.
    groups: [u16; PIECE * 8 + 8],
    group_count: usize
}

impl Lists {
    pub(crate) fn new() -> Box<Lists> {
        Box::new(Lists {
            bytes: [const { Cell::new(0) }; 2 * CORRECTIONS + 32],
            ends: [0; PIECE],
            maps: [[0; 8]; PIECE],
            groups: [0; PIECE * 8 + 8],
            group_count: 0
        })
    }

    /// Get ready for the blocks of a piece.
    pub(crate) fn fill(&mut self, blocks: &[[i16; 64]], band: &Range<usize>) {
        // SAFETY: NEON is part of every target this is built for.
        unsafe { self.list(blocks, band) };
    }

    #[target_feature(enable = "neon")]
    fn list(&mut self, blocks: &[[i16; 64]], band: &Range<usize>) {
        // Hidden from the compiler, which makes much more of the pairwise sums if it
        // knows what they are of.
        let weights = vreinterpretq_u8_u64(vdupq_n_u64(black_box(0x8040_2010_0804_0201)));
        let inside = vcreate_u8(u64::MAX << band.start & u64::MAX >> (64 - band.end));
        // Places after the band, once its first is place 0, count as others.
        let after = !(u64::MAX >> (64 - band.len()));
        let [extra, extra_above] = [after, after >> 32].map(|bits| u64::from(bits.count_ones()));

        let first = PIECE - blocks.len();
        let (mut groups, mut total) = (0, CORRECTIONS as u64);
        // The counts of a block, and some more: up to 16 bytes after them are written,
        // which the next block's then replace.
        let own = self.bytes[first * 64..].windows(136).step_by(64);
        let known = own.zip(&mut self.maps[first..]).zip(&mut self.ends[first..]);
        for ((block, at), ((own, own_map), own_end)) in blocks.iter().zip(first..).zip(known) {
            let Some(own) = own.first_chunk::<136>() else { return };
            let two = |at: usize| {
                let (a, b) = (load(block, at), load(block, at + 8));
                let (a, b) = (vtstq_s16(a, a), vtstq_s16(b, b));
                vandq_u8(vuzp1q_u8(vreinterpretq_u8_u16(a), vreinterpretq_u8_u16(b)), weights)
            };
            let map = vpaddq_u8(vpaddq_u8(two(0), two(16)), vpaddq_u8(two(32), two(48)));
            let map = vand_u8(vpadd_u8(vget_low_u8(map), vget_high_u8(map)), inside);
            let set = vand_u8(vtst_u8(map, map), vget_low_u8(weights));
            let set = usize::from(vaddv_u8(set));
            if let Some(to) = self.groups[groups..].first_chunk_mut::<8>() {
                let numbers = vaddw_u8(vdupq_n_u16(at as u16 * 8), vcreate_u8(SET[set]));
                // SAFETY: eight numbers are written, which `to` has room for.
                unsafe { vst1q_u16(to.as_mut_ptr(), numbers) };
            }
            groups += usize::from(COUNT[set]);
            let map = vget_lane_u64::<0>(vreinterpret_u64_u8(map));
            *own_map = map.to_le_bytes();

            let taken = map >> band.start | after;
            let put = |place: u64, counts: u64| {
                // No more than 72: the mask is for the compiler to see that it fits.
                if let Some(to) = own[place as usize & 127..].first_chunk::<8>() {
                    to.iter().zip(counts.to_le_bytes()).for_each(|(to, count)| to.set(count));
                }
            };
            let list = |before: u64, byte: u64| {
                let eight = BEFORE[(taken >> (8 * byte) & 0xff) as usize] + before * ONES;
                put(8 * byte - before, eight);
                eight >> 56
            };
            let mut before = (0..4).fold(0, list);
            if taken >> 32 == after >> 32 {
                // Most blocks have only zeros there.
                (4..8).for_each(|byte| put(8 * byte - before, before * ONES));
                before += extra_above;
            } else {
                before = (4..8).fold(before, list);
            }
            // The step looks up to 15 zeros on, and has to find out if there are fewer.
            let (zeros, others) = (64 - before, before - extra);
            put(zeros, u64::MAX);
            put(zeros + 8, u64::MAX);
            // A zero in the last place ends the block.
            let ends = taken >> (band.len() - 1) & 1 == 0;
            let last = &own[(zeros as usize).wrapping_sub(usize::from(ends)) & 127];
            last.set(if ends { others as u8 | SLOW } else { NONE });
            own[63].set(others as u8);
            total += others;
            *own_end = total as u16;
        }
        self.group_count = groups;
    }

    /// Apply the corrections to the blocks of the piece: by bit `low`, away from 0.
    pub(crate) fn correct(&self, blocks: &mut [[i16; 64]], low: u32) {
        // SAFETY: NEON is part of every target this is built for.
        unsafe { self.apply(blocks, 1 << low) };
    }

    #[target_feature(enable = "neon")]
    fn apply(&self, blocks: &mut [[i16; 64]], bit: i16) {
        let first = (PIECE - blocks.len()) * 64;
        let (maps, values) = (self.maps.as_flattened(), blocks.as_flattened_mut());
        let bit = vdupq_n_s16(bit);
        let mut at = CORRECTIONS;
        for &group in &self.groups[..self.group_count] {
            let map = usize::from(maps[usize::from(group)]);
            let corrections = vreinterpretq_u8_u64(vdupq_n_u64(eight(&self.bytes, at)));
            let place = usize::from(group) * 8 - first;
            let place = values[place..place + 8].as_mut_ptr();
            // SAFETY: eight values are read, which there are.
            let values = unsafe { vld1q_s16(place) };
            let hit = vqtbl1q_u8(corrections, load_bytes(&RANKS[map]));
            let add = vandq_s16(vreinterpretq_s16_u8(hit), bit);
            let sign = vshrq_n_s16::<15>(values);
            let values = vaddq_s16(values, vsubq_s16(veorq_s16(add, sign), sign));
            // SAFETY: and written.
            unsafe { vst1q_s16(place, values) };
            at += usize::from(COUNT[map]);
        }
    }

    /// Put some corrections aside.
    fn pass(&self, data: &[u8], state: &mut State, count: usize) -> Option<()> {
        let end = state.passed + count;
        while state.passed < end {
            state.reader.fill(data).then_some(())?;
            let to = self.bytes.get(state.passed..)?.first_chunk::<32>()?;
            let (first, second) = (to.first_chunk()?, to.last_chunk()?);
            // SAFETY: NEON is part of every target this is built for.
            unsafe {
                spread(state.reader.bits, first);
                spread(state.reader.bits << 16, second);
            }
            let some = (end - state.passed).min(32);
            state.reader.take(some as u32);
            state.passed += some;
        }
        Some(())
    }

    /// End some blocks, from the one the scan is in on. The last of them may come
    /// after the piece.
    fn end(&self, data: &[u8], state: &mut State, blocks: usize) -> Option<()> {
        let end = state.place / 64 + blocks;
        let corrections = usize::from(self.ends[end.min(PIECE) - 1]);
        self.pass(data, state, corrections - state.passed)?;
        (state.place, state.others) = (end * 64, 0);
        state.reader.fill(data).then_some(())
    }
}

/// Write the first sixteen bits as bytes of 0 or 255.
#[inline]
#[target_feature(enable = "neon")]
fn spread(bits: u64, to: &[Cell<u8>; 16]) {
    let bytes = vreinterpretq_u8_u64(vdupq_n_u64(bits));
    let halves = vcombine_u8(vdup_n_u8(7), vdup_n_u8(6));
    let weights = vreinterpretq_u8_u64(vdupq_n_u64(0x0102_0408_1020_4080));
    let bytes = vtstq_u8(vqtbl1q_u8(bytes, halves), weights);
    // SAFETY: sixteen bytes, which a `Cell` lets be written.
    unsafe { vst1q_u8(to.as_ptr().cast::<u8>().cast_mut(), bytes) };
}

/// Eight counts, or eight corrections, from `at` on.
#[inline(always)]
fn eight(bytes: &[Cell<u8>; 2 * CORRECTIONS + 32], at: usize) -> u64 {
    let bytes = &bytes[at..at + 8];
    u64::from_le_bytes(core::array::from_fn(|at| bytes[at].get()))
}

/// Corrections that a step takes in. After two with symbols in sight there are
/// still enough of 57 bits for a lookup.
const MOST_PASSED: u32 = (57 - LOOKAHEAD) / 2 - LOOKAHEAD;

/// A refinement of AC coefficients.
pub(crate) struct Refinement<'a> {
    table: &'a Table,
    codes: &'a Codes,
    lists: &'a Lists,
    /// So that the place before the band is the first of a block.
    window: &'a Window,
    /// Places of the band.
    length: usize,
    low: u32
}

impl<'a> Refinement<'a> {
    /// `lists` are those that were filled for the piece.
    pub(crate) fn new(
        table: &'a Table, codes: &'a Codes, lists: &'a Lists, piece: &Piece<'a>
    ) -> Option<Refinement<'a>> {
        let window = piece.window(piece.band.start as isize - 1)?;
        let (length, low) = (piece.band.len(), piece.low);
        Some(Refinement { table, codes, lists, window, length, low })
    }

    /// At the start of a piece that `lists` are filled for, whose first `run`
    /// blocks have ended.
    pub(crate) fn begin(
        data: &[u8], reader: Reader, lists: &Lists, blocks: usize, run: usize
    ) -> Option<State> {
        let mut state = State::new(reader, blocks);
        if run > 0 {
            lists.end(data, &mut state, run)?;
        }
        Some(state)
    }

    /// Decode a symbol that is not for the step. `entry` is what the lookup gave.
    #[cold]
    #[inline(never)]
    fn slow(&self, data: &[u8], mut state: State, entry: u32) -> State {
        if self.any(data, &mut state, entry).is_some() { state } else { State::DAMAGED }
    }

    fn any(&self, data: &[u8], state: &mut State, entry: u32) -> Option<()> {
        state.reader.fill(data).then_some(())?;
        let length = entry >> 8 & 15;
        let (run, value) = if length > 0 {
            state.reader.take(length);
            if entry & refinement::ENDS != 0 {
                return self.lists.end(data, state, (entry >> 16).max(1) as usize);
            }
            ((entry >> 12).wrapping_sub(1) & 15, (entry >> 16) as i16)
        } else {
            let (length, symbol) = self.codes.find(state.reader.bits)?;
            state.reader.take(length);
            match (u32::from(symbol >> 4), symbol & 15) {
                (15, 0) => (15, 0),
                (run, 0) => {
                    let blocks = (1 << run) + state.reader.number(run);
                    return self.lists.end(data, state, blocks);
                }
                (run, 1) => (run, (state.reader.value(1) << self.low) as i16),
                _ => return None
            }
        };
        let (zero, end) = (state.place + run as usize, state.place | 63);
        let count = self.lists.bytes[zero].get();
        if zero >= end || count == NONE {
            return None;
        }
        let others = u32::from(count) & 63;
        self.lists.pass(data, state, (others - state.others) as usize)?;
        self.add(zero + 1 + others as usize, value);
        (state.place, state.others) = (zero + 1, others);
        if zero % 64 + others as usize + 1 == self.length {
            // That was the last place.
            (state.place, state.others) = (end + 1, 0);
        }
        state.reader.fill(data).then_some(())
    }

    /// Give a zero a value, or leave it be with one of 0.
    #[inline(always)]
    fn add(&self, place: usize, value: i16) {
        let place = &self.window[place];
        place.set(place.get() | value);
    }
}

impl Lane for Refinement<'_> {
    #[inline(always)]
    fn step<const FILL: bool>(&self, data: &[u8], state: &mut State) -> bool {
        let State { reader, place, others, passed } = state;
        let from = *place;
        if from >= SPACE {
            return true;
        }
        let entry = self.table[reader.ahead()];
        // After the lookup, which has bits enough and does not wait for this then.
        if FILL && !reader.fill(data) {
            return true;
        }

        // The counts of the zeros that runs up to 6 come to, with that of the
        // block's end, and those of longer runs. One is turned, not shifted, for the
        // compiler to choose after that: before, all would wait for the choice.
        let (bytes, end) = (&self.lists.bytes, from | 63);
        let near = eight(bytes, from) & u64::MAX >> 8 | u64::from(bytes[end].get()) << 56;
        let far = eight(bytes, from + 7);
        let (near, far) = (near >> (entry & 63), far.rotate_right(entry & 63));
        let count = if entry & refinement::FAR != 0 { far } else { near } as u32;
        let passes = (count & 63).wrapping_sub(*others);
        let next = from + (entry >> 12 & 15) as usize;
        if (entry | count) & refinement::SLOW != 0 || passes > MOST_PASSED || next > end {
            cold_path();
            *state = self.slow(data, *state, entry);
            return false;
        }

        let length = entry >> 8 & 15;
        let bits = reader.bits << length;
        if let Some(to) = bytes[*passed & (2 * CORRECTIONS - 1)..].first_chunk() {
            // SAFETY: NEON is part of every target this is built for.
            unsafe { spread(bits, to) };
        }
        *reader = Reader { bits: bits << passes, at: reader.at + (length + passes) as usize };
        *passed += passes as usize;
        // At the end of a block, 0 for the place before the next one's band.
        let ends = entry & refinement::ENDS != 0;
        *place = if ends { end + 1 } else { next };
        *others = if ends { 0 } else { count & 63 };
        self.add(*place + *others as usize, (entry >> 16) as i16);
        false
    }
}

/// A lane of any kind.
pub(crate) enum Any<'a> {
    Refinement(Refinement<'a>, &'a mut State),
    First(First<'a>, &'a mut State)
}

#[inline(never)]
fn one<A: Lane>(data: &[u8], a: (A, &mut State)) {
    let mut x = *a.1;
    while !(a.0.step::<true>(data, &mut x) || a.0.step::<false>(data, &mut x)) {}
    *a.1 = x;
}

#[inline(never)]
fn two<A: Lane, B: Lane>(data: &[u8], a: (A, &mut State), b: (B, &mut State)) {
    let (mut x, mut y) = (*a.1, *b.1);
    while !(a.0.step::<true>(data, &mut x)
        || b.0.step::<true>(data, &mut y)
        || a.0.step::<false>(data, &mut x)
        || b.0.step::<false>(data, &mut y))
    {}
    (*a.1, *b.1) = (x, y);
}

#[inline(never)]
fn three<A: Lane, B: Lane, C: Lane>(
    data: &[u8], a: (A, &mut State), b: (B, &mut State), c: (C, &mut State)
) {
    let (mut x, mut y, mut z) = (*a.1, *b.1, *c.1);
    while !(a.0.step::<true>(data, &mut x)
        || b.0.step::<true>(data, &mut y)
        || c.0.step::<true>(data, &mut z)
        || a.0.step::<false>(data, &mut x)
        || b.0.step::<false>(data, &mut y)
        || c.0.step::<false>(data, &mut z))
    {}
    (*a.1, *b.1, *c.1) = (x, y, z);
}

/// Run some lanes until one of them is at the end of its piece, or of the data.
pub(crate) fn run(data: &[u8], mut lanes: [Option<Any>; LANES]) {
    use Any::{First as F, Refinement as R};
    lanes.sort_unstable_by_key(|lane| match lane {
        Some(R(..)) => 0,
        Some(F(..)) => 1,
        None => 2
    });
    match lanes {
        [Some(R(a, x)), Some(R(b, y)), Some(R(c, z))] => three(data, (a, x), (b, y), (c, z)),
        [Some(R(a, x)), Some(R(b, y)), Some(F(c, z))] => three(data, (a, x), (b, y), (c, z)),
        [Some(R(a, x)), Some(F(b, y)), Some(F(c, z))] => three(data, (a, x), (b, y), (c, z)),
        [Some(F(a, x)), Some(F(b, y)), Some(F(c, z))] => three(data, (a, x), (b, y), (c, z)),
        [Some(R(a, x)), Some(R(b, y)), None] => two(data, (a, x), (b, y)),
        [Some(R(a, x)), Some(F(b, y)), None] => two(data, (a, x), (b, y)),
        [Some(F(a, x)), Some(F(b, y)), None] => two(data, (a, x), (b, y)),
        [Some(R(a, x)), None, None] => one(data, (a, x)),
        [Some(F(a, x)), None, None] => one(data, (a, x)),
        _ => {}
    }
}
