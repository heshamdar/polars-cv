//! A baseline scan decoded by several lanes on one core (polars-cv vendoring).
//!
//! Entropy decoding is most of a JPEG decode, and a core spends most of it
//! waiting: where a symbol starts depends on the one before it. A [`Scan`] is
//! decoded in [`LANES`] parts at a time, by one loop, so that the work of one
//! lane fills the waits of the others.
//!
//! **Where a lane starts.** Only the first lane knows where a block starts. The
//! others start at a guess, the first bit of a later byte. A Huffman decoder
//! started at a wrong bit soon falls into step with the right one (Klein and
//! Wiseman, "Parallel Huffman Decoding with Applications to JPEG Files", 2003):
//! after 2 to 12 blocks of a photo on average. So a lane keeps where its first
//! blocks start, and the lane before it runs on until it comes to one of them
//! at the same place in an MCU. From there on the two would decode the same, and
//! what the later lane has is right. What it decoded before that is dropped. A
//! guess that never falls into step costs time, never a wrong result.
//!
//! **What a lookup does.** [`Entry`] holds what the next [`LOOKAHEAD`] bits
//! decode to, one or two symbols, so that a step has no branch that depends on
//! the data: the end of a block is a mask, and the sign of a value is part of a
//! constant that is added to its bits.
//!
//! **What it takes.** A scan that is all there: as many blocks as the image has,
//! ending in the last byte before the end of image marker, with no marker before
//! that but restart markers where they belong. Anything else is [`Unsound`], and
//! the caller decodes the file as the release does. What is unsafe here is x86-64's:
//! the calls of loops that are built for BMI2, whose shifts take a third of the
//! others' time, a table entry read as its bytes, and a search for a marker.

use alloc::boxed::Box;
use alloc::collections::VecDeque;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::cell::RefCell;
use core::ops::Range;

use super::scans::Codes;
use crate::huffman::HuffmanTable;

mod shared;

pub(crate) use shared::{collect, Stored};

/// Parts of the scan decoded at a time. An x86-64 core has half as many registers as
/// an ARM one: the state of more than three lanes it would mostly keep in memory.
const LANES: usize = if cfg!(target_arch = "x86_64") { 3 } else { 5 };
/// Bits a lookup is made with.
const LOOKAHEAD: u32 = 11;
const ENTRIES: usize = 1 << LOOKAHEAD;
/// Blocks each lane is given to decode at a time, about. On x86-64 they are fewer, as two
/// threads share the second-level cache of a core: with 800 a decode is 1% faster on one
/// core, and up to 6% slower where both threads work and other steps want the cache too.
const SHARE: usize = if cfg!(target_arch = "x86_64") { 400 } else { 800 };
/// Blocks after which a lane is stopped: its part can hold more than the others.
const MOST_BLOCKS: usize = 2048;
/// Blocks a lane has room for. A power of two, so that no index into its values
/// needs a check; memory for values that no lane gets to is never touched.
const ROOM: usize = 2 * MOST_BLOCKS;
/// Blocks a lane keeps the starts of. 99 of 100 guesses are in step by then.
const KEPT: usize = 96;
/// Bytes under which a part is not worth a lane.
const SMALLEST_PART: usize = 320;
/// Bytes at the end of the data that no part takes in. A lane is up to 8 bytes
/// past its stop when it does stop, and any block it is in then is one of the
/// scan's: only the end of the last byte is not.
const TAIL: usize = 16;
/// Values before the first block's, for the same: a line of the cache on x86-64, where a
/// place comes one too high ([`Found::second_at`]).
const FRONT: usize = if cfg!(target_arch = "x86_64") { 32 } else { 0 };
/// Values past the last block's: with them no index into the values needs a check.
const SPILL: usize = if cfg!(target_arch = "x86_64") { 256 } else { 32 };

/// The scan is not one the lanes can answer for: it is damaged, or holds
/// something a sound photo does not.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Unsound;

/// What some lookahead bits decode to: a coefficient, two of them, or either
/// with the end of the block, or the end alone.
///
/// From the lowest bit:
/// - 6 bits: the length of all the symbols, values included;
/// - 6 at 8: 64 less the length of the first;
/// - 4 at 16 and 5 at 20: how far on in the block the two values go. With one
///   value both are its place, and the first is written last;
/// - 7 at 25: how far the block's place moves;
/// - 8 at 32: the second value;
/// - 16 at 40: what to add to the first symbol's bits to have its value. It
///   takes away the code, and `2^size - 1` where the value is negative, which
///   its first bit says;
/// - 7 at 57: a mask for the place, its sign bit first: all ones, or six zeros,
///   which take the place to the next block.
///
/// On x86-64 each field has bytes of its own ([`Found`]). So there how far the place
/// moves is at 24, where the second value goes is not said, and the mask is at 56.
type Entry = u64;

#[cfg(not(target_arch = "x86_64"))]
const ADVANCE: u32 = 25;
#[cfg(target_arch = "x86_64")]
const ADVANCE: u32 = 24;
/// The place of the mask, and the mask where the block ends.
const MASK: u32 = 32 + ADVANCE;
const ENDS: u64 = u64::MAX << MASK & u64::MAX << (MASK + 6);

const fn entry(
    length: u32, first: u32, at: u32, second_at: u32, advance: u32, ends: bool, second: i32,
    add: u32
) -> Entry {
    length as u64
        | ((64 - first) as u64) << 8
        | (at as u64) << 16
        | second_place(second_at as u64)
        | (advance as u64) << ADVANCE
        | (second as u8 as u64) << 32
        | (add as u16 as u64) << 40
        | if ends { ENDS } else { u64::MAX << MASK }
}

/// The field that says where the second value goes.
const fn second_place(at: u64) -> u64 {
    if cfg!(target_arch = "x86_64") { 0 } else { at << 20 }
}

/// An entry that was looked up.
///
/// An ARM core has it in a register, and takes a field out of that with one instruction.
#[cfg(not(target_arch = "x86_64"))]
#[derive(Clone, Copy)]
struct Found(Entry);

#[cfg(not(target_arch = "x86_64"))]
impl Found {
    #[inline(always)]
    fn of(entry: &Entry) -> Found {
        Found(*entry)
    }

    /// Shifts take the lowest six bits.
    #[inline(always)]
    fn length(self) -> u64 {
        self.0 & 63
    }

    #[inline(always)]
    fn past_first(self) -> u64 {
        self.0 >> 8 & 63
    }

    #[inline(always)]
    fn at(self) -> usize {
        (self.0 >> 16 & 15) as usize
    }

    #[inline(always)]
    fn second_at(self) -> usize {
        (self.0 >> 20 & 31) as usize
    }

    #[inline(always)]
    fn second(self) -> i16 {
        (self.0 >> 32) as i8 as i16
    }

    #[inline(always)]
    fn add(self) -> u64 {
        self.0 >> 40
    }

    /// The place after the entry's symbols.
    #[inline(always)]
    fn moved(self, place: usize) -> usize {
        (place + (self.0 >> 25 & 127) as usize) & (self.0 as i64 >> 57) as usize
    }
}

/// An entry that was looked up.
///
/// An x86-64 core takes two or three instructions to have a field out of a register, and
/// one to load it: so it is left in memory.
#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
struct Found<'e>(&'e [u8; 8]);

#[cfg(target_arch = "x86_64")]
impl<'e> Found<'e> {
    #[inline(always)]
    fn of(entry: &'e Entry) -> Found<'e> {
        // SAFETY: a `u64` is eight bytes, any of which is a `u8`.
        Found(unsafe { &*core::ptr::from_ref(entry).cast() })
    }

    #[inline(always)]
    fn length(self) -> u64 {
        u64::from(self.0[0]) & 63
    }

    #[inline(always)]
    fn past_first(self) -> u64 {
        u64::from(self.0[1]) & 63
    }

    #[inline(always)]
    fn at(self) -> usize {
        self.0[2].into()
    }

    /// The last place that the symbols move on by. If the block ends with them that is
    /// one of the next block, where nothing is written yet, and the second value is 0.
    #[inline(always)]
    fn second_at(self) -> usize {
        usize::from(self.0[3]).wrapping_sub(1)
    }

    #[inline(always)]
    fn second(self) -> i16 {
        (self.0[4] as i8).into()
    }

    #[inline(always)]
    fn add(self) -> u64 {
        u16::from_le_bytes([self.0[5], self.0[6]]).into()
    }

    /// The place after the entry's symbols.
    #[inline(always)]
    fn moved(self, place: usize) -> usize {
        (place + usize::from(self.0[3])) & self.0[7] as i8 as usize
    }
}

/// Bits no entry holds: a long code, one whose sign is out of sight, or no code
/// at all. Its advance leaves any block, which is how [`Tables::rare`] gets it.
const NONE: Entry = entry(1, 1, 0, 0, 65, false, 0, 0);

/// The symbol whose code is the first `length` bits of `bits` (from the top),
/// alone. `symbol` is a run of zeros and a value's size, for DC the size only.
fn single(length: u32, symbol: u8, dc: bool, bits: u64) -> Entry {
    let run = if dc { 0 } else { u32::from(symbol >> 4) };
    let size = u32::from(if dc { symbol } else { symbol & 15 });
    let code = (bits >> (64 - length)) as u32;
    if size > 0 {
        let positive = (bits << length) >> 63 == 1;
        let below = if positive { 0 } else { (1 << size) - 1 };
        let add = 0_u32.wrapping_sub(code << size).wrapping_sub(below);
        return entry(length + size, length + size, run, run, run + 1, false, 0, add);
    }
    let add = 0_u32.wrapping_sub(code);
    match (dc, run) {
        (true, _) => entry(length, length, 0, 0, 1, false, 0, add),
        (false, 15) => entry(length, length, 15, 15, 16, false, 0, add),
        (false, _) => entry(length, length, 0, 0, 64, true, 0, add)
    }
}

/// The largest size of a value in an 8-bit baseline file: DC, then AC. A larger
/// one is left to the release's decoder.
const MOST_BITS: [u32; 2] = [11, 10];

/// The most bits that can follow a first symbol in sight.
const MOST_LEFT: u32 = LOOKAHEAD - 1;

/// What an AC symbol adds to the entry of the symbol before it, by the bits in
/// sight after that one: for `n` bits, 2^n of them from place 2^n. The fields
/// add up without carrying into each other.
fn seconds(ac: &Codes) -> [u64; 2 << MOST_LEFT] {
    let mut seconds = [0; 2 << MOST_LEFT];
    for (at, length, symbol) in ac.in_sight(LOOKAHEAD) {
        let (run, size) = (u32::from(symbol >> 4), u32::from(symbol & 15));
        let all = length + size;
        // An entry has eight bits for the value, and none for 16 zeros.
        if all > MOST_LEFT || size > 7 || symbol == 0xf0 {
            continue;
        }
        let same = 1 << (MOST_LEFT - all);
        let seconds = seconds[(1 << MOST_LEFT) + (at >> 1)..].chunks_exact_mut(same);
        for (magnitude, seconds) in (0..1 << size).zip(seconds) {
            let add = if size == 0 {
                // The mask's ones and this are the mask of an end, and a carry.
                u64::from(length) | 64 << ADVANCE | (ENDS >> MASK | 1) << MASK
            } else {
                let below = if magnitude < 1 << (size - 1) { (1 << size) - 1 } else { 0 };
                let (value, on) = ((magnitude - below) as u8, u64::from(run + 1));
                u64::from(all) | second_place(on) | on << ADVANCE | u64::from(value) << 32
            };
            seconds.fill(add);
        }
    }
    for at in (1..1_usize << MOST_LEFT).rev() {
        let (left, add) = (at.ilog2(), seconds[2 * at]);
        seconds[at] = if add & 63 <= u64::from(left) { add } else { 0 };
    }
    seconds
}

/// The entries of one Huffman table, whose symbols are followed by AC symbols
/// that add `seconds`.
fn fill(
    entries: &mut [Entry; ENTRIES], codes: &Codes, dc: bool, seconds: &[u64; 2 << MOST_LEFT]
) {
    entries.fill(NONE);
    for (at, length, symbol) in codes.in_sight(LOOKAHEAD) {
        let size = u32::from(if dc { symbol } else { symbol & 15 });
        if size > MOST_BITS[usize::from(!dc)] || (size > 0 && length == LOOKAHEAD) {
            continue;
        }
        let bits = |at: usize| (at as u64) << (64 - LOOKAHEAD);
        let run = 1 << (LOOKAHEAD - length);
        let left = LOOKAHEAD.saturating_sub(length + size);
        let ends = !dc && size == 0;
        // A value's first bit is its sign, and parts the entries in two.
        let part = if size > 0 { run / 2 } else { run };
        for at in [at, at + part].into_iter().take(run / part) {
            let one = single(length, symbol, dc, bits(at));
            let entries = &mut entries[at..at + part];
            if ends || left == 0 {
                entries.fill(one);
                continue;
            }
            let seconds = &seconds[1 << left..2 << left];
            for entries in entries.chunks_exact_mut(seconds.len()) {
                for (entry, second) in entries.iter_mut().zip(seconds) {
                    *entry = one.wrapping_add(*second);
                }
            }
        }
    }
}

/// An array made on the heap: these are too large for a stack.
fn heap<T, const N: usize>(values: Vec<T>) -> Box<[T; N]> {
    match values.into_boxed_slice().try_into() {
        Ok(values) => values,
        Err(_) => unreachable!("an array is made of as many values")
    }
}

/// The Huffman tables of a block, with the entries made of them: DC and AC.
pub(crate) struct Pair {
    dc: Arc<HuffmanTable>,
    ac: Arc<HuffmanTable>,
    codes: [Codes; 2],
    entries: Box<[[Entry; ENTRIES]; 2]>
}

impl Pair {
    fn new(dc: &Arc<HuffmanTable>, ac: &Arc<HuffmanTable>) -> Pair {
        let mut entries = heap(alloc::vec![[NONE; ENTRIES]; 2]);
        let codes = [dc, ac].map(|table| Codes::from(&**table));
        let seconds = seconds(&codes[1]);
        fill(&mut entries[0], &codes[0], true, &seconds);
        fill(&mut entries[1], &codes[1], false, &seconds);
        Pair { dc: Arc::clone(dc), ac: Arc::clone(ac), codes, entries }
    }

    fn is_of(&self, dc: &Arc<HuffmanTable>, ac: &Arc<HuffmanTable>) -> bool {
        Arc::ptr_eq(&self.dc, dc) && Arc::ptr_eq(&self.ac, ac)
    }
}

/// The tables of a scan, by its blocks.
pub(crate) struct Tables<'t> {
    /// For each block of an MCU, its tables.
    mcu: Vec<&'t Pair>,
    /// For each block a lane has room for, the entries that follow it.
    order: Vec<Next<'t>>
}

/// What a lookup is made in after one in some block.
#[derive(Clone, Copy)]
struct Next<'t> {
    /// In the same block: the block's AC table.
    same: &'t [Entry; ENTRIES],
    /// At the start of the block after it: that one's DC table.
    after: &'t [Entry; ENTRIES]
}

/// The DC and the AC table of a block.
pub(crate) type BlockTables<'a> = (&'a Arc<HuffmanTable>, &'a Arc<HuffmanTable>);

impl<'t> Tables<'t> {
    /// The tables of an MCU's blocks, `kept` being those of the last scan.
    pub(crate) fn new(kept: &'t mut Vec<Pair>, blocks: &[BlockTables]) -> Option<Tables<'t>> {
        let place = |kept: &[Pair], (dc, ac): &BlockTables| {
            kept.iter().position(|pair| pair.is_of(dc, ac))
        };
        if blocks.iter().any(|block| place(kept, block).is_none()) {
            kept.clear();
        }
        for block in blocks {
            if place(kept, block).is_none() {
                kept.push(Pair::new(block.0, block.1));
            }
        }
        let kept: &'t [Pair] = kept;
        let mcu = blocks.iter().map(|block| Some(&kept[place(kept, block)?]));
        let mcu = mcu.collect::<Option<Vec<_>>>()?;
        let after = mcu.iter().cycle().skip(1);
        let next = mcu.iter().zip(after).map(|(block, after)| Next {
            same: &block.entries[1],
            after: &after.entries[0]
        });
        let order = next.collect::<Vec<_>>().repeat(ROOM.div_ceil(mcu.len().max(1)));
        (order.len() >= ROOM).then_some(Tables { mcu, order })
    }

    fn order(&self) -> &[Next<'t>; ROOM] {
        self.order.first_chunk().expect("`new` made as many")
    }

    /// The entries a lane at `place` looks up.
    fn at(&self, place: usize) -> &'t [Entry; ENTRIES] {
        let block = place / 64;
        match place % 64 {
            0 => self.order[block + self.mcu.len() - 1].after,
            _ => self.order[block].same
        }
    }

    /// What the entries leave out: a long code, a value that fills its block or
    /// would run past it, and damage, which is noted and passed over.
    #[cold]
    #[inline(never)]
    fn rare(&self, bits: u64, place: usize, entry: Entry, damaged: &mut usize) -> Entry {
        let (block, at) = (place / 64, place % 64);
        let dc = at == 0;
        let mut damage = || {
            *damaged = block + 1;
            single(1, 0, dc, bits)
        };
        let mut entry = entry;
        if entry == NONE {
            let codes = &self.mcu[block % self.mcu.len()].codes[usize::from(!dc)];
            let Some((length, symbol)) = codes.find(bits) else {
                return damage();
            };
            let size = if dc { symbol } else { symbol & 15 };
            if u32::from(size) > MOST_BITS[usize::from(!dc)] {
                return damage();
            }
            entry = single(length, symbol, dc, bits);
            if dc || (size == 0 && symbol != 0xf0) {
                return entry;
            }
        }
        // The first symbol alone, whatever comes after it.
        let first = 64 - (entry >> 8 & 63) as u32;
        let run = (entry >> 16 & 15) as u32;
        if at + run as usize > 63 {
            return damage();
        }
        self::entry(first, first, run, run, run + 1, false, 0, (entry >> 40) as u32)
    }
}

/// Where a lane is in the data: the bits it has read and not used, and the byte
/// they were read from.
///
/// The bits are at the top, with a 1 below the last of them. Bits are used up by
/// shifting them out, so the zeros below that 1 say how many are gone.
#[derive(Clone, Copy, Default)]
struct Reader {
    bits: u64,
    from: u64
}

impl Reader {
    fn new(data: &[u8], bit: usize) -> Reader {
        let mut reader = Reader { bits: 1 << (bit % 8), from: (bit / 8) as u64 };
        reader.fill(data);
        reader
    }

    fn bit(self) -> usize {
        self.from as usize * 8 + self.bits.trailing_zeros() as usize
    }

    /// Read on: at least 56 bits, zeros past the end of the data.
    #[inline(always)]
    fn fill(&mut self, data: &[u8]) {
        let used = self.bits.trailing_zeros();
        self.from += u64::from(used >> 3);
        let from = usize::try_from(self.from).unwrap_or(usize::MAX);
        let bytes = data.get(from..).and_then(|data| data.first_chunk::<8>());
        self.bits = (bytes.map_or(0, |bytes| u64::from_be_bytes(*bytes)) | 1) << (used & 7);
    }
}

/// One lookup of a lane, whose state is in locals.
macro_rules! step {
    (
        $tables:expr, $order:expr, $record:expr, $bits:ident, $from:ident, $place:ident,
        $entries:ident, $damaged:ident, $values:expr, $after:expr
    ) => {
        let other;
        let entry = &$entries[($bits >> (64 - LOOKAHEAD)) as usize];
        let mut found = Found::of(entry);
        let mut next = found.moved($place);
        if (next.wrapping_sub(1) ^ $place) & 64 != 0 {
            other = $tables.rare($bits, $place, *entry, &mut $damaged);
            found = Found::of(&other);
            next = found.moved($place);
        }
        let at = FRONT + ($place & (ROOM * 64 - 1));
        $values[at.wrapping_add(found.second_at())] = found.second();
        $values[at + found.at()] =
            ($bits >> found.past_first()).wrapping_add(found.add()) as i16;
        $bits <<= found.length();
        let block = $place >> 6 & (ROOM - 1);
        if $record {
            $after[block] = Reader { bits: $bits, from: $from };
        }
        let follow = $order[block];
        $entries = if next % 64 == 0 { follow.after } else { follow.same };
        $place = next;
    };
}

pub(crate) struct Lane {
    reader: Reader,
    /// Where its next value goes, 64 places to a block.
    place: usize,
    /// One more than the last block with damage in it, 0 if there is none.
    damaged: usize,
    /// The byte from which on it does not go on by itself.
    stop: usize,
    /// 64 to a block, in the file's (zigzag) order, a DC value being the
    /// difference to the one before.
    values: Box<[i16; FRONT + ROOM * 64 + SPILL]>,
    /// Where the block after each of its first [`KEPT`] blocks starts.
    after: Box<[Reader; ROOM]>
}

impl Lane {
    fn new() -> Lane {
        let reader = Reader::default();
        let values = heap(alloc::vec![0; FRONT + ROOM * 64 + SPILL]);
        let after = heap(alloc::vec![reader; ROOM]);
        Lane { reader, place: 0, damaged: 0, stop: 0, values, after }
    }

    fn block(&self) -> usize {
        self.place / 64
    }

    /// The values of the blocks it has room for.
    fn blocks(&self) -> &[[i16; 64]] {
        self.values[FRONT..].as_chunks().0
    }

    /// Clear what the last blocks wrote, and go to the start of block `block`.
    fn clear(&mut self, block: usize) {
        self.values[..FRONT + self.place.next_multiple_of(64) + SPILL].fill(0);
        self.place = block * 64;
        self.damaged = 0;
        self.stop = 0;
    }

    /// Go to bit `bit` of the data, to run up to byte `stop`.
    fn start(&mut self, data: &[u8], bit: usize, stop: usize) {
        self.reader = Reader::new(data, bit);
        self.stop = stop;
    }

    /// Whether it has not come to its stop, nor has as many blocks as it may.
    fn is_going(&self) -> bool {
        self.reader.bit() / 8 < self.stop && self.block() < MOST_BLOCKS
    }

    /// One lookup.
    fn step(&mut self, data: &[u8], tables: &Tables) {
        self.reader.fill(data);
        let Reader { mut bits, from } = self.reader;
        let (mut place, mut damaged) = (self.place, self.damaged);
        let mut entries = tables.at(place);
        let (values, after) = (&mut *self.values, &mut *self.after);
        step!(tables, tables.order(), true, bits, from, place, entries, damaged, values, after);
        let _ = entries;
        (self.reader, self.place, self.damaged) = (Reader { bits, from }, place, damaged);
    }

    /// Finish the block it is in.
    fn finish_block(&mut self, data: &[u8], tables: &Tables) {
        while self.place % 64 != 0 {
            self.step(data, tables);
        }
    }

    /// Decode the last of some blocks that end at `end`. Those of sound data
    /// leave less than a byte over.
    fn finish(
        &mut self, blocks: &Range<usize>, end: usize, data: &[u8], tables: &Tables
    ) -> Result<(), Unsound> {
        while self.place < blocks.end * 64 {
            self.step(data, tables);
        }
        let over = (end * 8).checked_sub(self.reader.bit());
        let sound = self.damaged <= blocks.start && self.place == blocks.end * 64;
        let last = end + PADDING == data.len();
        if sound && over.is_some_and(|over| last || over < 8) { Ok(()) } else { Err(Unsound) }
    }

    /// The bits its first `count` blocks start at, `first` being the first one's.
    fn starts(&self, first: usize, count: usize) -> impl Iterator<Item = usize> + '_ {
        let after = self.after[..self.block().min(count).max(1) - 1].iter();
        core::iter::once(first).chain(after.map(|after| after.bit()))
    }

    /// Run on until a block starts where one of a later lane's first does, at
    /// the same place in an MCU: which one, or `None` if there is no such block
    /// among those whose `starts` were kept.
    fn meet(
        &mut self, starts: impl Iterator<Item = usize>, data: &[u8], tables: &Tables
    ) -> Option<usize> {
        let mcu = tables.mcu.len();
        let mut starts = starts.enumerate();
        let (mut block, mut start) = starts.next()?;
        while self.block() < MOST_BLOCKS {
            let bit = self.reader.bit();
            while start < bit {
                (block, start) = starts.next()?;
            }
            if start == bit && block % mcu == self.block() % mcu {
                return Some(block);
            }
            self.step(data, tables);
            self.finish_block(data, tables);
        }
        None
    }
}

/// A function that runs some lanes until one of them comes to its stop or to
/// [`MOST_BLOCKS`], or, with `RECORD`, until all have the starts of `kept`
/// blocks. The state is in locals: arrays of it the compiler keeps in memory.
macro_rules! lanes {
    ($name:ident, $n:literal: $($lane:ident $bits:ident $from:ident $place:ident $entries:ident
        $damaged:ident $data:ident $values:ident $after:ident),+) => {
        #[inline(never)]
        #[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,bmi1,bmi2,lzcnt"))]
        fn $name<const RECORD: bool>(
            data: &[u8], tables: &Tables, lanes: [&mut Lane; $n], kept: usize
        ) {
            let order = tables.order();
            let [$($lane),+] = lanes;
            $(
                let Reader { bits: mut $bits, from: mut $from } = $lane.reader;
                let (mut $place, mut $damaged) = ($lane.place, $lane.damaged);
                let mut $entries = tables.at($place);
                let $data = &data[..$lane.stop + 7];
                let ($values, $after) = (&mut *$lane.values, &mut *$lane.after);
            )+
            'run: loop {
                $(
                    let used = $bits.trailing_zeros();
                    let from = $from as u32 + (used >> 3);
                    let Some(bytes) = $data.get(from as usize..from as usize + 8) else {
                        break 'run;
                    };
                    $from = u64::from(from);
                    let bytes = u64::from_be_bytes(bytes.try_into().unwrap_or_default());
                    $bits = (bytes | 1) << (used & 7);
                )+
                // Two of the longest codes with their values are in reach.
                $(step!(
                    tables, order, RECORD, $bits, $from, $place, $entries, $damaged, $values,
                    $after
                );)+
                $(step!(
                    tables, order, RECORD, $bits, $from, $place, $entries, $damaged, $values,
                    $after
                );)+
                if (0 $(| $place)+) >= MOST_BLOCKS * 64 || (RECORD $(&& $place >= kept * 64)+) {
                    break;
                }
            }
            $(
                $lane.reader = Reader { bits: $bits, from: $from };
                ($lane.place, $lane.damaged) = ($place, $damaged);
                let _ = $entries;
            )+
        }
    };
}

lanes!(one, 1: a ab af ap ae ad aa av ar);
lanes!(two, 2: a ab af ap ae ad aa av ar, b bb bf bp be bd ba bv br);
lanes!(three, 3: a ab af ap ae ad aa av ar, b bb bf bp be bd ba bv br, c cb cf cp ce cd ca cv cr);
#[cfg(not(target_arch = "x86_64"))]
lanes!(four, 4: a ab af ap ae ad aa av ar, b bb bf bp be bd ba bv br, c cb cf cp ce cd ca cv cr,
    d db df dp de dd da dv dr);
#[cfg(not(target_arch = "x86_64"))]
lanes!(five, 5: a ab af ap ae ad aa av ar, b bb bf bp be bd ba bv br, c cb cf cp ce cd ca cv cr,
    d db df dp de dd da dv dr, e eb ef ep ee ed ea ev er);

/// Run the lanes that are going until one of them no longer is. `false` if there
/// are none. Each keeps the starts of its first `kept` blocks.
fn run(data: &[u8], tables: &Tables, lanes: &mut [Lane], kept: usize) -> bool {
    let mut record = false;
    let mut going = Vec::with_capacity(LANES);
    for lane in lanes.iter_mut().filter(|lane| lane.is_going()) {
        record |= lane.block() < kept;
        going.push(lane);
    }
    /// The function for as many lanes as are going.
    macro_rules! run {
        ($($lanes:ident)+) => {
            $(going = match going.try_into() {
                Ok(lanes) => {
                    // SAFETY: the processor has what they are built for, or
                    // `decode_sound` would not go on. (On ARM they are not unsafe.)
                    #[allow(unused_unsafe)]
                    unsafe {
                        match record {
                            true => $lanes::<true>(data, tables, lanes, kept),
                            false => $lanes::<false>(data, tables, lanes, kept)
                        }
                    }
                    return true;
                }
                Err(going) => going
            };)+
        };
    }
    #[cfg(not(target_arch = "x86_64"))]
    run!(five four);
    run!(three two one);
    false
}

std::thread_local! {
    /// What the last scan was decoded in.
    static LAST: RefCell<Option<Room>> = const { RefCell::new(None) };
}

/// Have `work` done in this thread's room. It is kept between images, two to four
/// megabytes: new memory costs a page fault for every few blocks.
pub(crate) fn with_room<R>(work: impl FnOnce(&mut Room) -> R) -> R {
    let mut room = LAST.take().unwrap_or_else(Room::new);
    let result = work(&mut room);
    if room.data.capacity() > 1 << 20 {
        room.data = Vec::new();
    }
    LAST.set(Some(room));
    result
}

/// What a scan is decoded in.
pub(crate) struct Room {
    /// The scan without its stuffed bytes and markers, then zeros.
    pub(crate) data: Vec<u8>,
    /// Where the data of each restart interval end: of the whole scan if there
    /// are no restart markers.
    pub(crate) ends: Vec<usize>,
    /// The tables of the last scan. Many files have the same, a table then being
    /// the same `Arc` (`HuffmanTable::shared`).
    pub(crate) tables: Vec<Pair>,
    /// The tables of the last small file that was left alone for having others.
    seen: Vec<[Arc<HuffmanTable>; 2]>,
    pub(crate) lanes: [Lane; LANES]
}

/// Zeros after the data, so that no lane has to look out for its end.
const PADDING: usize = 64;

impl Room {
    fn new() -> Room {
        let lanes = core::array::from_fn(|_| Lane::new());
        Room { data: Vec::new(), ends: Vec::new(), tables: Vec::new(), seen: Vec::new(), lanes }
    }

    /// Whether the last file had the tables of these blocks too, so that it pays to
    /// have them ready.
    pub(crate) fn expects(&mut self, blocks: &[BlockTables]) -> bool {
        let is_ready = |(dc, ac): &BlockTables| self.tables.iter().any(|pair| pair.is_of(dc, ac));
        let is_seen = |(dc, ac): &BlockTables| {
            self.seen.iter().any(|[seen_dc, seen_ac]| {
                Arc::ptr_eq(seen_dc, dc) && Arc::ptr_eq(seen_ac, ac)
            })
        };
        if blocks.iter().all(is_ready) || blocks.iter().all(is_seen) {
            return true;
        }
        self.seen.clear();
        self.seen.extend(blocks.iter().map(|&(dc, ac)| [dc.clone(), ac.clone()]));
        false
    }

    /// Take in the scan that `read` fills buffers with. `None` if a marker in it
    /// is neither the next restart marker nor the end of the image, or if there is
    /// more than so many bytes and restart intervals.
    pub(crate) fn take(
        &mut self, most: (usize, usize), mut read: impl FnMut(&mut [u8]) -> usize
    ) -> Option<()> {
        self.data.clear();
        self.ends.clear();
        let mut buffer = [0; 1 << 13];
        let mut kept = 0;
        loop {
            let new = read(&mut buffer[kept..]);
            let mut bytes = &buffer[..kept + new];
            // Room for all of them at once: there may be a marker after each few.
            let mut to = self.data.len();
            self.data.resize(to + bytes.len(), 0);
            kept = loop {
                let (used, written) = unstuff_into(bytes, &mut self.data[to..]);
                (bytes, to) = (&bytes[used..], to + written);
                match *bytes {
                    [] => break 0,
                    // The byte after it says what this one is.
                    [_] => break 1,
                    [_, 0xd9, ..] => {
                        self.data.truncate(to);
                        self.ends.push(to);
                        self.data.extend([0; PADDING]);
                        return Some(());
                    }
                    [_, marker, ref rest @ ..] => {
                        let before = self.ends.len();
                        if usize::from(marker) != 0xd0 + before % 8 || before + 1 >= most.1 {
                            return None;
                        }
                        self.ends.push(to);
                        bytes = rest;
                    }
                }
            };
            self.data.truncate(to);
            if new == 0 || to > most.0.min(MOST_BYTES) {
                return None;
            }
            buffer[0] = 0xff;
        }
    }
}

/// The longest scan: the lanes keep the numbers of its bytes in 32 bits.
const MOST_BYTES: usize = 1 << 29;

/// Append `bytes` to `data` without the zero after each 0xFF, up to an 0xFF
/// that has another byte after it, or none: how many bytes that takes in.
pub(crate) fn unstuff(bytes: &[u8], data: &mut Vec<u8>) -> usize {
    let start = data.len();
    data.resize(start + bytes.len(), 0);
    let (used, written) = unstuff_into(bytes, &mut data[start..]);
    data.truncate(start + written);
    used
}

/// The same into as many bytes: how many it takes in, and how many it writes.
fn unstuff_into(bytes: &[u8], out: &mut [u8]) -> (usize, usize) {
    let (mut at, mut to) = (0, 0);
    while let Some(step) = bytes[at..].first_chunk() {
        out[to..to + step.len()].copy_from_slice(step);
        let Some(place) = first_ff(step) else {
            (at, to) = (at + step.len(), to + step.len());
            continue;
        };
        (at, to) = (at + place, to + place);
        if bytes.get(at + 1) != Some(&0) {
            return (at, to);
        }
        (at, to) = (at + 2, to + 1);
    }
    while let Some(&byte) = bytes.get(at) {
        if byte == 0xff {
            if bytes.get(at + 1) != Some(&0) {
                break;
            }
            at += 1;
        }
        out[to] = byte;
        (at, to) = (at + 1, to + 1);
    }
    (at, to)
}

/// Where the first 0xFF is.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn first_ff(bytes: &[u8; 32]) -> Option<usize> {
    use core::arch::x86_64::*;
    let (low, high) = bytes.split_at(16);
    // SAFETY: SSE2 is part of the target, and sixteen bytes are read of either half.
    let found = |half: &[u8]| unsafe {
        let half = _mm_loadu_si128(half.as_ptr().cast());
        _mm_movemask_epi8(_mm_cmpeq_epi8(half, _mm_set1_epi8(-1))) as u32
    };
    let found = found(low) | found(high) << 16;
    (found != 0).then(|| found.trailing_zeros() as usize)
}

/// Where the first 0xFF is.
#[cfg(not(target_arch = "x86_64"))]
fn first_ff(bytes: &[u8; 32]) -> Option<usize> {
    // Most often there is none, and all are looked at together.
    if bytes.iter().fold(0, |most, &byte| byte.max(most)) < 0xff {
        return None;
    }
    bytes.iter().position(|&byte| byte == 0xff)
}

/// How many blocks a scan has, how many of them are wanted, from the first on, and
/// how many there are to a restart interval.
#[derive(Clone, Copy)]
pub(crate) struct Count {
    pub(crate) total: usize,
    pub(crate) wanted: usize,
    pub(crate) interval: usize
}

/// A scan being decoded, a few thousand blocks at a time.
pub(crate) struct Scan<'t> {
    data: &'t [u8],
    tables: &'t Tables<'t>,
    lanes: &'t mut [Lane; LANES],
    /// Where the data of the restart intervals not begun yet end, and how many
    /// blocks there are to one, and in all of them.
    ends: &'t [usize],
    interval: usize,
    waiting: usize,
    /// Where the data of this interval end, and from where on its blocks are
    /// counted, not left to lanes.
    end: usize,
    limit: usize,
    /// Its blocks not decoded yet, the bit the first of them starts at, and its
    /// number in its MCU.
    left: usize,
    bit: usize,
    in_mcu: usize,
    /// Of all blocks not decoded yet, how many are wanted.
    wanted: usize,
    /// About how many bytes make a lane's share.
    share: usize,
    /// How often in a row half of the lanes or more were of no use, and for how many
    /// more parts the first one goes on alone for that.
    missed: u32,
    alone: u32,
    /// The blocks that are decoded and not handed out, in order.
    ready: VecDeque<Ready>
}

#[derive(Clone, Default)]
struct Ready {
    lane: usize,
    blocks: Range<usize>,
    /// See [`Blocks::restart`].
    restart: bool
}

/// Blocks that follow one another in a scan.
pub(crate) struct Blocks<'a> {
    /// In the file's (zigzag) order, a DC value being the difference to that of
    /// the component's block before.
    pub(crate) values: &'a [[i16; 64]],
    /// Whether a restart interval starts here: there is no block before.
    pub(crate) restart: bool
}

/// What gives the blocks of a scan, in order.
pub(crate) trait Source {
    /// The next blocks, at least one and up to `most`, or `None` if the scan
    /// turns out not to be sound.
    fn blocks(&mut self, most: usize) -> Option<Blocks<'_>>;
}

impl Source for Scan<'_> {
    fn blocks(&mut self, most: usize) -> Option<Blocks<'_>> {
        while self.ready.front().map_or(true, |ready| ready.blocks.is_empty()) {
            if self.ready.pop_front().is_none() {
                let several = self.left == 0 && self.ends.len() > 1;
                let decoded = match several && self.interval <= MOST_BLOCKS {
                    true => self.decode_intervals(),
                    false => self.decode_parts()
                };
                decoded.ok()?;
            }
        }
        let Ready { lane, blocks, restart } = &mut self.ready[0];
        let taken = blocks.start..blocks.end.min(blocks.start + most);
        blocks.start = taken.end;
        let values = &self.lanes[*lane].blocks()[taken];
        Some(Blocks { values, restart: core::mem::take(restart) })
    }
}

impl<'t> Scan<'t> {
    /// The blocks of a scan. Their data are those of [`Room::take`] from byte
    /// `start` on, the restart intervals' having these `ends`.
    pub(crate) fn new(
        data: &'t [u8], (start, ends): (usize, &'t [usize]), tables: &'t Tables<'t>,
        lanes: &'t mut [Lane; LANES], Count { total, wanted, interval }: Count
    ) -> Option<Scan<'t>> {
        let bytes = ends.last()?.checked_sub(start)?;
        (ends.len() == total.div_ceil(interval)).then(|| Scan {
            data,
            tables,
            lanes,
            ends,
            interval,
            waiting: total,
            end: start,
            limit: start,
            left: 0,
            bit: 0,
            in_mcu: 0,
            wanted,
            share: bytes * SHARE / total,
            missed: 0,
            alone: 0,
            ready: VecDeque::new()
        })
    }

    /// Go on to the next restart interval: it starts where the last one ends.
    fn next_interval(&mut self) -> Option<()> {
        let (&end, ends) = self.ends.split_first()?;
        self.ends = ends;
        self.left = self.waiting.min(self.interval);
        self.waiting -= self.left;
        (self.bit, self.in_mcu) = (self.end * 8, 0);
        (self.end, self.limit) = (end, end.saturating_sub(TAIL));
        Some(())
    }

    /// Decode the next few thousand blocks' worth of restart intervals, each in
    /// one lane: where they start is known. A lane that is done with one takes
    /// the next.
    fn decode_intervals(&mut self) -> Result<(), Unsound> {
        let some = (LANES * SHARE).div_ceil(self.interval).max(LANES);
        let count = some.min(self.wanted.div_ceil(self.interval)).clamp(1, self.ends.len());
        self.wanted = self.wanted.saturating_sub(count * self.interval);
        let mut doing: [Option<(usize, usize)>; LANES] = [None; LANES];
        self.lanes.iter_mut().for_each(|lane| lane.clear(0));
        self.ready.resize(count, Ready::default());
        let mut next = 0;
        loop {
            for at in 0..LANES {
                if self.lanes[at].is_going() {
                    continue;
                }
                if let Some((ready, end)) = doing[at].take() {
                    let blocks = &self.ready[ready].blocks;
                    self.lanes[at].finish(blocks, end, self.data, self.tables)?;
                }
                let first = self.lanes[at].block();
                if next < count && first + self.interval <= MOST_BLOCKS {
                    self.next_interval().ok_or(Unsound)?;
                    let blocks = first..first + core::mem::take(&mut self.left);
                    self.ready[next] = Ready { lane: at, blocks, restart: true };
                    self.lanes[at].start(self.data, self.bit, self.limit);
                    doing[at] = Some((next, self.end));
                    next += 1;
                }
            }
            let ran = run(self.data, self.tables, self.lanes, 0);
            if !ran && doing.iter().all(Option::is_none) {
                return if next == count { Ok(()) } else { Err(Unsound) };
            }
        }
    }

    /// Decode the next few thousand blocks of a restart interval, or of a scan
    /// without them, a part in each lane.
    fn decode_parts(&mut self) -> Result<(), Unsound> {
        let restart = self.left == 0;
        if restart {
            self.next_interval().ok_or(Unsound)?;
        }
        let (data, tables, from) = (self.data, self.tables, self.bit / 8);
        let rest = self.limit.saturating_sub(from);
        // Up to where the blocks that are wanted end, if the rest are like them. With
        // fewer than those another part follows.
        let parted = match self.wanted < self.left {
            true => (rest * self.wanted / self.left).max(SMALLEST_PART).min(rest),
            false => rest
        };
        let most = if self.alone > 0 { 1 } else { LANES };
        self.alone = self.alone.saturating_sub(1);
        let count = parted.div_ceil(SMALLEST_PART).min(most);
        if count == 0 {
            // The last blocks, which are counted.
            let blocks = self.in_mcu..self.in_mcu + self.left.min(MOST_BLOCKS);
            let lane = &mut self.lanes[0];
            lane.clear(blocks.start);
            lane.start(data, self.bit, 0);
            lane.finish(&blocks, self.end, data, tables)?;
            self.left -= blocks.len();
            self.wanted = self.wanted.saturating_sub(blocks.len());
            self.ready.push_back(Ready { lane: 0, blocks, restart });
            return if self.left == 0 { Ok(()) } else { Err(Unsound) };
        }
        let lanes = &mut self.lanes[..count];
        let part = self.share.max(SMALLEST_PART).min(parted / count);
        let starts = (from..).step_by(part);
        for (at, (lane, start)) in lanes.iter_mut().zip(starts).enumerate() {
            // A guess is taken for the start of an MCU.
            let (bit, block) = if at == 0 { (self.bit, self.in_mcu) } else { (start * 8, 0) };
            lane.clear(block);
            lane.start(data, bit, start + part);
        }
        while run(data, tables, lanes, KEPT) {}

        // A lane's blocks count from where the lane before met it, up to where
        // it meets the next.
        let mut first = self.in_mcu;
        for at in 0..count {
            let [lane, later @ ..] = &mut lanes[at..] else { break };
            lane.finish_block(data, tables);
            let guess = lane.stop * 8;
            let met = later
                .first()
                .and_then(|later| lane.meet(later.starts(guess, KEPT), data, tables));
            let mut blocks = first..lane.block();
            // What comes after the last block of all is nobody's.
            if self.waiting == 0 {
                blocks.end = blocks.end.min(first.saturating_add(self.left));
            }
            if lane.damaged > first || blocks.len() > self.left {
                return Err(Unsound);
            }
            self.left -= blocks.len();
            self.wanted = self.wanted.saturating_sub(blocks.len());
            (self.bit, self.in_mcu) = (lane.reader.bit(), blocks.end % tables.mcu.len());
            self.ready.push_back(Ready { lane: at, blocks, restart: restart && at == 0 });
            if self.left == 0 && self.waiting == 0 {
                return Ok(());
            }
            let Some(block) = met else { break };
            first = block;
        }
        if count > 1 {
            self.missed = if 2 * self.ready.len() > count { 0 } else { (self.missed + 1).min(6) };
            self.alone = (1 << self.missed.max(1)) - 2;
        }
        let over = (self.end * 8).checked_sub(self.bit);
        let sound = over.is_some_and(|over| self.left > 0 || over < 8);
        if sound { Ok(()) } else { Err(Unsound) }
    }
}
