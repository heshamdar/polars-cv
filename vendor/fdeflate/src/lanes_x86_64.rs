//! The symbols of a block decoded by several lanes on one core, on x86-64 (polars-cv vendoring).
//!
//! `lanes.rs`, which this stands in for, says what lanes are and why: only the first one knows where a
//! symbol starts, the others start at a guess, soon fall into step with the right symbols, and each
//! runs on until it is where the next one has been.
//!
//! What is different comes from the cores. They have few registers, start some four operations at a
//! time, and have no instruction that reverses the bits of a word. So there are three lanes, not eight,
//! tables are looked up with the lowest bits first, as the stream has them, and a lookup is about
//! twelve operations. Two of the BMI2 instructions do much of that, `bzhi` and `shrx`, so without them
//! [`Lanes::start`] declines, and the decompressor's own loops decode all blocks.
//!
//! **What a lane keeps.** After every lookup it writes down a [`Record`]: how far it is in the input,
//! and how many bytes it has written. That is one addition of what the table has. The bytes are the
//! literals, and for a match what its symbols stand for without their extra bits. It does nothing
//! more for a match, so there is no branch in the loop: that is [`Lanes::run`]. [`Lanes::meet`] finds
//! where two lanes have been at the same place by their records, and [`Lanes::write`] all matches.
//!
//! **What they leave alone** is a symbol that is not an ordinary one: no code, a distance too far back,
//! or what goes past the end of the input or the output. It is the decompressor's own loop that then
//! says what is wrong with it. Where there is not enough input or room for the lanes, or little left
//! of the block, symbols are decoded one by one, from the same tables.

use core::arch::x86_64::*;
use std::cell::Cell;
use std::ops::Range;

use crate::tables::{
    DIST_SYM_TO_DIST_BASE, DIST_SYM_TO_DIST_EXTRA, LEN_SYM_TO_LEN_BASE, LEN_SYM_TO_LEN_EXTRA,
};

/// Parts of the input decoded at the same time.
const LANES: usize = 3;
/// Bits a lookup is made with, and the first one for a distance.
const LOOKAHEAD: usize = 11;
const NEAR: usize = 8;
/// Bits that all codes too long for a lookup start with. They are ones: such codes come last, and all
/// but never take up more than a sixteenth of all there could be. The rest fits a lookup.
const PREFIX: usize = 15 - LOOKAHEAD;

/// The tables: of literals and lengths, of distances, and of what is left of long codes of either once
/// their first bits are taken. Each number says where in [`Lanes::entries`] a table starts, and its
/// lowest byte also with how many bits it is looked up, which is all of it that `bzhi` takes.
///
/// 0 stands for the one entry there, which is 0: a lane that comes to it stays.
const LITLEN: u32 = LOOKAHEAD as u32;
const DIST: u32 = 0x0900 + NEAR as u32;
const LONG: u32 = 0x0b00 + LOOKAHEAD as u32;
const FAR: u32 = 0x1400 + LOOKAHEAD as u32;
const ENTRIES: usize = FAR as usize + (1 << LOOKAHEAD);

/// What the bits ahead decode to. From the lowest bit:
/// - 32 bits that are added to the lane's [`Record`]: how many bits the entry takes, extra bits
///   included, at most 24, how the state changes, and how many bytes it writes;
/// - 16: these bytes. One or two literals. For a length what it is without its extra bits, less three,
///   and how many those are. For a distance what comes above its extra bits, and how many those are;
/// - 16: the table of the next lookup.
///
/// 0 if there is no code, and at the end of the block.
type Entry = u64;

/// Where a lane is after a lookup, a running sum: 16 bits for how many it has taken in from the byte
/// that it started in, 2 for its state, and 14 for how many bytes it has written.
type Record = u32;
const STATE: u32 = 16;
const BYTES: u32 = 18;

/// The states. Between two symbols it is 0. The way back to that from another state is up, by a carry
/// that counts as a byte: entries that end a symbol have one less, but for literals of short codes.
const ANY_STATE: Record = 3 << STATE;
const IN_LONG_CODE: Record = 1 << STATE;
const AT_DISTANCE: Record = 2 << STATE;

fn taken(record: Record) -> usize {
    (record & 0xffff) as usize
}

fn is_between(record: Record) -> bool {
    record & ANY_STATE == 0
}

fn written(record: Record) -> usize {
    (record >> BYTES) as usize
}

fn next_table(entry: Entry) -> u32 {
    (entry >> 48) as u32
}

/// For a length or a distance: what comes above its extra bits, and how many those are.
fn base_and_extra(entry: Entry) -> (u32, u32) {
    ((entry >> 32) as u32 & 0xff, (entry >> 40) as u32 & 0xf)
}

/// Bytes of input that a block has to have before it for the lanes to be of any use.
pub(crate) const WORTHWHILE: usize = 1 << 12;
/// Rounds of three lookups that the lanes run at most between two looks at where they are, and at
/// least. More of them would only need more room in the caches.
const MOST_ROUNDS: usize = 250;
const LEAST_ROUNDS: usize = 24;
/// Bits three lookups take at most: a distance, a length and a distance.
const ROUND: usize = 24 + 16 + 24;
/// The input that a lane can get to, and room for a load of eight bytes at its end.
const REACH: usize = (MOST_ROUNDS * ROUND / 8).next_power_of_two();
type Reach = [u8; REACH + 8];
/// Room for the records of a lane, the one of its start and those after each lookup.
const RECORDS: usize = 1 << 10;
/// Room for all bytes that a record can count.
const ROOM: usize = 1 << (32 - BYTES);

/// Bytes that are copied at a time for a match, and for the literals before one. That is all there are
/// of most of them, so that there is little to guess wrong about when to stop.
const STEP: usize = 16;
const LONG_STEP: usize = 32;
/// Bytes of output to a lookup from which on it is copying them that takes the time.
const DENSE: usize = 12;
/// See [`Lanes::doubt`]: 8,192 rounds one by one are about as many symbols as zlib has in a block.
const MOST_DOUBT: u32 = 10;
/// The input that a round of [`Lanes::one_by_one`] can load, twice eight bytes, and what it can write:
/// three pairs of literals and a match, and what is copied too many.
const INPUT_ROUND: usize = 16;
const OUTPUT_ROUND: usize = 3 * 2 + 258 + STEP;

/// Why [`Lanes::decode`] stopped.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Stop {
    /// The block has ended. Its last code is taken.
    End,
    /// The next symbol is not in the input whole.
    Input,
    /// The next symbol is none for this, or the output may have no room for it.
    Symbol,
}

thread_local! {
    /// The lanes of this thread's last stream.
    static LAST: Cell<Option<Box<Lanes>>> = const { Cell::new(None) };
}

/// The lanes of one stream, once it has a use for them: the last one's, as making them takes long.
#[derive(Default)]
pub(crate) struct OnDemand(Option<Box<Lanes>>);

impl OnDemand {
    pub(crate) fn get(&mut self) -> &mut Lanes {
        self.0.get_or_insert_with(|| {
            let mut lanes = LAST.take().unwrap_or_else(Lanes::new);
            (lanes.last_symbols, lanes.pace, lanes.doubt) = (0, Pace::GUESS, 0);
            lanes
        })
    }
}

impl Drop for OnDemand {
    fn drop(&mut self) {
        if let Some(lanes) = self.0.take() {
            // Not if the thread is at its end.
            let _ = LAST.try_with(|last| last.set(Some(lanes)));
        }
    }
}

/// A place in the input, up to which `nbits` bits are in the buffer, and one in the output. There can
/// be more in the buffer above these: then they are the input's next ones.
#[derive(Clone, Copy)]
struct Cursor {
    buffer: u64,
    nbits: u32,
    input: usize,
    output: usize,
}

impl Cursor {
    fn at(bit: usize, input: &[u8], output: usize) -> Cursor {
        let (at, before) = (bit / 8, bit % 8);
        match before {
            0 => Cursor {
                buffer: 0,
                nbits: 0,
                input: at,
                output,
            },
            _ => Cursor {
                buffer: u64::from(input[at] >> before),
                nbits: 8 - before as u32,
                input: at + 1,
                output,
            },
        }
    }

    /// The next bit of the input. Below 0 it is one of the input before this.
    fn bit(&self) -> isize {
        self.input as isize * 8 - self.nbits as isize
    }

    fn take(&mut self, bits: u32) {
        (self.buffer, self.nbits) = (self.buffer >> bits, self.nbits - bits);
    }
}

#[derive(Clone, Copy)]
struct Lane {
    /// The byte of the input from which on its bits are counted.
    base: usize,
    record: Record,
    table: u32,
}

/// What a lookup took and gave on average in the last stretch, 256 times each.
#[derive(Clone, Copy)]
struct Pace {
    bits: usize,
    bytes: usize,
    symbols: usize,
    /// How long the next stretch can be.
    rounds: usize,
}

impl Pace {
    /// Before the first stretch, which is a short one to find out.
    const GUESS: Pace = Pace {
        bits: 8 * 256,
        bytes: 2 * 256,
        symbols: 256,
        rounds: 2 * LEAST_ROUNDS,
    };
}

/// All that is looked up and written is in one place, for which [`Lanes::run`] needs one register.
pub(crate) struct Lanes {
    entries: [Entry; ENTRIES],
    /// While the first table is built, from `1 << bits` on: what a second literal adds to an entry that
    /// has so many bits left, if there is one whose code is that short.
    seconds: [Entry; 1 << LOOKAHEAD],
    /// The entries of a table in the order of their codes.
    ordered: [Entry; 1 << LOOKAHEAD],
    records: [[Record; RECORDS]; LANES],
    /// What each lane writes, from the third byte on: the two bytes of a length are then at the place
    /// that the record after it says.
    bytes: [[u8; ROOM + LONG_STEP]; LANES],

    /// The code that ends the block, its first bit lowest, and its length.
    end: (u64, u32),
    /// The lengths of the literals' codes.
    literals: [u8; 256],
    /// The code lengths that the tables of distances are of.
    distances: Option<[u8; 32]>,

    /// Symbols of the block so far, and of the block before. All of zlib's have the same number.
    symbols: usize,
    last_symbols: usize,
    pace: Pace,
    /// How often the lanes have been of no use, one time after another. After each they pause for twice
    /// as long: 8 rounds of [`Lanes::one_by_one`], doubled so many times.
    doubt: u32,
}

/// Which code: of literals and lengths, or of distances.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Litlen,
    Dist,
}

/// The entry for a symbol of whose code there are `bits` left to take, all of them or, in the second
/// table, those after the first [`PREFIX`].
fn entry(kind: Kind, is_rest: bool, bits: usize, symbol: usize) -> Entry {
    let (extra, count, bytes, state, next) = match (kind, symbol) {
        (Kind::Litlen, 0..=255) => (0, 1, symbol, 0, LITLEN),
        (Kind::Litlen, 257..=285) => {
            let extra = usize::from(LEN_SYM_TO_LEN_EXTRA[symbol - 257]);
            let base = LEN_SYM_TO_LEN_BASE[symbol - 257] - 3;
            (extra, 2, base | extra << 8, AT_DISTANCE, DIST)
        }
        (Kind::Dist, 0..=29) => {
            let extra = usize::from(DIST_SYM_TO_DIST_EXTRA[symbol]);
            let base = usize::from(DIST_SYM_TO_DIST_BASE[symbol] - 1) >> extra;
            (extra, 2, base | extra << 8, 0, LITLEN)
        }
        _ => return 0,
    };
    let before = match kind {
        Kind::Litlen => 0,
        Kind::Dist => AT_DISTANCE,
    } + if is_rest { IN_LONG_CODE } else { 0 };
    let carry = u32::from(state < before);
    let change = state.wrapping_sub(before) & ANY_STATE;
    let add = (bits + extra) as Record + change + ((count - carry) << BYTES);
    Entry::from(add) | (bytes as Entry) << 32 | Entry::from(next) << 48
}

/// All that 15 bits can be.
const ALL: usize = 1 << 15;

/// A Huffman code: its symbols by the lengths of their codes, which is also the order of the codes.
struct Code {
    sorted: [u16; 288],
    /// The place of the first symbol of each length, and the end after 15.
    begin: [usize; 17],
    /// The same for their codes, among all that 15 bits can be.
    first: [usize; 17],
}

impl Code {
    /// `None` if there are more codes than there can be.
    fn new(lengths: &[u8]) -> Option<Code> {
        // In four parts by turns, each with counts of its own: the next symbol's code is often as long
        // as the last one's, and would have to wait for its count.
        let part = lengths.len() / 4;
        let mut parts = lengths.chunks_exact(part);
        let parts: [&[u8]; 4] = std::array::from_fn(|_| parts.next().unwrap());
        let mut counts = [[0; 16]; 4];
        for at in 0..part {
            for (counts, lengths) in counts.iter_mut().zip(parts) {
                counts[usize::from(lengths[at] & 15)] += 1;
            }
        }
        // From here on it is the place of the next symbol. Those without a code come last.
        let (mut begin, mut first) = ([0; 17], [0; 17]);
        let mut place = 0;
        for length in (1..16).chain([0]) {
            let start = place;
            for counts in &mut counts {
                place += std::mem::replace(&mut counts[length], place);
            }
            if length > 0 {
                begin[length + 1] = place;
                first[length + 1] = first[length] + ((place - start) << (15 - length));
            }
        }
        let mut sorted = [0; 288];
        for at in 0..part {
            for (number, (next, lengths)) in counts.iter_mut().zip(parts).enumerate() {
                let next = &mut next[usize::from(lengths[at] & 15)];
                sorted[*next % 288] = (number * part + at) as u16;
                *next += 1;
            }
        }
        (first[16] <= ALL).then_some(Code {
            sorted,
            begin,
            first,
        })
    }

    fn is_whole(&self) -> bool {
        self.first[16] == ALL
    }

    /// Whether there is no code at all, or a single one, of one bit.
    fn is_trivial(&self) -> bool {
        self.begin[16] == 0 || (self.begin[16] == 1 && self.begin[2] == 1)
    }

    fn symbols(&self, length: usize) -> &[u16] {
        &self.sorted[self.begin[length]..self.begin[length + 1]]
    }

    /// The code of the symbol at a place among those of a length, its first bit lowest.
    fn reversed(&self, length: usize, place: usize) -> usize {
        let code = (self.first[length] >> (15 - length)) + place;
        code.reverse_bits() >> (usize::BITS as usize - length)
    }
}

/// The entries of all symbols whose codes have this length, `SIZE` of each. Where the bits left after a
/// literal are the code of another one, the entry is of both.
fn fill<const SIZE: usize>(
    entries: &mut [Entry],
    (kind, code, length): (Kind, &Code, usize),
    seconds: &[Entry; 1 << LOOKAHEAD],
) {
    let seconds: &[Entry; SIZE] = seconds[SIZE..].first_chunk().unwrap();
    for (&symbol, entries) in code.symbols(length).iter().zip(entries.as_chunks_mut().0) {
        let entry = entry(kind, false, length, symbol.into());
        *entries = match kind == Kind::Litlen && symbol < 256 {
            true => seconds.map(|second| entry + second),
            false => [entry; SIZE],
        };
    }
}

/// Bring `1 << BITS` entries from the order of the codes to that of what they are looked up with, the
/// first bit lowest: the bits of their places the other way round.
fn reverse<const BITS: usize>(from: &[Entry; 1 << LOOKAHEAD], to: &mut [Entry]) {
    // The first bit of a place is which half it is in, the last whether it is odd: so the entries go in
    // squares of two by two. The two bits before the last are the four squares here, and only those
    // between are left to be reversed.
    let half = 1 << (BITS - 1);
    let (even, odd) = to[..2 * half].split_at_mut(half);
    let (low, high) = from[..2 * half].split_at(half);
    let eights = low.as_chunks::<8>().0.iter().zip(high.as_chunks::<8>().0);
    for (middle, (low, high)) in eights.enumerate() {
        let to = middle.reverse_bits() >> (usize::BITS as usize - (BITS - 4)) << 1;
        for (at, quarter) in [(0, 0), (2, 2), (4, 1), (6, 3)] {
            let to = to + quarter * half / 4;
            even[to..to + 2].copy_from_slice(&[low[at], high[at]]);
            odd[to..to + 2].copy_from_slice(&[low[at + 1], high[at + 1]]);
        }
    }
}

impl Lanes {
    fn new() -> Box<Lanes> {
        Box::new(Lanes {
            entries: [0; ENTRIES],
            seconds: [0; 1 << LOOKAHEAD],
            ordered: [0; 1 << LOOKAHEAD],
            records: [[0; RECORDS]; LANES],
            bytes: [[0; ROOM + LONG_STEP]; LANES],
            end: (0, 0),
            literals: [0; 256],
            distances: None,
            symbols: 0,
            last_symbols: 0,
            pace: Pace::GUESS,
            doubt: 0,
        })
    }

    /// Get ready for a block with these code lengths: 288 for literals and lengths, 32 for distances.
    /// `false` if the block is one for the decompressor's own loop, which then also says whether they
    /// are any codes, or if the CPU has not what it takes.
    pub(crate) fn start(&mut self, lengths: &[u8; 320]) -> bool {
        if !(is_x86_feature_detected!("bmi1")
            && is_x86_feature_detected!("bmi2")
            && is_x86_feature_detected!("lzcnt")
            && is_x86_feature_detected!("popcnt")
            && is_x86_feature_detected!("ssse3"))
        {
            return false;
        }
        self.symbols = 0;
        let (literals, distances) = lengths.split_at(288);
        self.literals.copy_from_slice(&literals[..256]);
        // Where all matches are runs, blocks often have the same distances.
        if self.distances.is_none_or(|last| last != distances) {
            self.distances = None;
            if !self.build(Kind::Dist, distances) {
                return false;
            }
            self.distances = distances.try_into().ok();
        }
        self.build(Kind::Litlen, literals)
    }

    /// Build the two tables of a code.
    fn build(&mut self, kind: Kind, lengths: &[u8]) -> bool {
        let Some(code) = Code::new(lengths) else {
            return false;
        };
        let (bits, table, rest) = match kind {
            Kind::Litlen => (LOOKAHEAD, LITLEN as usize, LONG),
            Kind::Dist => (NEAR, DIST as usize, FAR),
        };
        // The codes too long for a lookup come after all others.
        let long = code.first[bits + 1];
        let mut entry_of_long = Entry::from(IN_LONG_CODE | PREFIX as u32) | Entry::from(rest) << 48;
        if kind == Kind::Dist && code.is_trivial() {
            // What is not that one code is none.
            entry_of_long = 0;
        } else if !code.is_whole() || ALL - long > ALL >> PREFIX {
            return false;
        }
        if kind == Kind::Litlen {
            let length = usize::from(lengths[256]);
            if length == 0 {
                return false;
            }
            let place = code
                .symbols(length)
                .iter()
                .position(|&symbol| symbol == 256);
            self.end = (code.reversed(length, place.unwrap()) as u64, length as u32);
            self.build_seconds(&code);
        }

        for length in 1..=bits {
            let entries = &mut self.ordered[code.first[length] >> (15 - bits)..];
            // Of a size that is known there are no checks and no loops over what is but a few.
            macro_rules! fill {
                ($($left:literal)*) => {
                    match bits - length {
                        $($left => fill::<{ 1 << $left }>(entries, (kind, &code, length), &self.seconds),)*
                        _ => unreachable!("a lookup has {LOOKAHEAD} bits"),
                    }
                };
            }
            fill!(0 1 2 3 4 5 6 7 8 9 10);
        }
        self.ordered[long >> (15 - bits)..1 << bits].fill(entry_of_long);
        match kind {
            Kind::Litlen => reverse::<LOOKAHEAD>(&self.ordered, &mut self.entries[table..]),
            Kind::Dist => reverse::<NEAR>(&self.ordered, &mut self.entries[table..]),
        }
        let rest = &mut self.entries[rest as usize..][..1 << LOOKAHEAD];
        for length in bits + 1..16 {
            for (place, &symbol) in code.symbols(length).iter().enumerate() {
                let entry = entry(kind, true, length - PREFIX, symbol.into());
                let own = rest[code.reversed(length, place) >> PREFIX..].iter_mut();
                own.step_by(1 << (length - PREFIX))
                    .for_each(|own| *own = entry);
            }
        }
        true
    }

    /// For each number of bits left after a literal, up to all but one of a lookup's: what a second
    /// literal adds to its entry, by those bits, in the order of the codes. 0 if there is none.
    fn build_seconds(&mut self, code: &Code) {
        const MOST: usize = LOOKAHEAD - 1;
        let seconds = &mut self.seconds;
        let mut to = 1 << MOST;
        for length in 1..=MOST {
            for &symbol in code.symbols(length) {
                // Its byte goes above that of the first.
                let second = length as Entry | 1 << BYTES | Entry::from(symbol) << 40;
                let own = &mut seconds[to..to + (1 << (MOST - length))];
                own.fill(if symbol < 256 { second } else { 0 });
                to += own.len();
            }
        }
        seconds[to..].fill(0);
        for bits in (0..MOST).rev() {
            // With one bit fewer it is every other one of them, but for the codes that take that bit,
            // which come after the shorter ones.
            let (fewer, more) = seconds.split_at_mut(2 << bits);
            let shorter = code.first[bits + 1] >> (15 - bits);
            let (short, long) = fewer[1 << bits..].split_at_mut(shorter);
            for (own, more) in short.iter_mut().zip(more.as_chunks::<2>().0) {
                *own = more[0];
            }
            long.fill(0);
        }
    }

    /// Decode symbols and write what they stand for to `output` from `index` on. The input is the
    /// lowest `held` bits of `bits`, then `input`. Gives back how many of its bits that took, and
    /// where the output ends.
    pub(crate) fn decode(
        &mut self,
        (bits, held): (u64, usize),
        input: &[u8],
        output: &mut [u8],
        index: usize,
    ) -> (usize, usize, Stop) {
        let start = Cursor {
            buffer: bits,
            nbits: held as u32,
            input: 0,
            output: index,
        };
        // SAFETY: a block is only decoded here if `start` has found the CPU to have all these.
        #[allow(unsafe_code)]
        let (end, stop) = unsafe { self.decode_with_bmi2(start, input, output) };
        let taken = held + end.input * 8 - end.nbits as usize;
        (taken, end.output, stop)
    }

    #[target_feature(enable = "bmi1,bmi2,lzcnt,popcnt,ssse3")]
    fn decode_with_bmi2(
        &mut self,
        start: Cursor,
        input: &[u8],
        output: &mut [u8],
    ) -> (Cursor, Stop) {
        let mut c = start;
        loop {
            // The symbols left if there are as many as in the last block, or no idea.
            let left = self
                .last_symbols
                .checked_sub(self.symbols)
                .unwrap_or(usize::MAX);
            let room =
                self.rounds_there_is_room_for(input.len() - c.input, output.len() - c.output);
            let rounds = room.min(self.rounds_of(left));
            if rounds >= LEAST_ROUNDS && self.stretch(&mut c, input, output, rounds) {
                continue;
            }
            // Then one by one: what is left, or more each time that the lanes were of no use.
            let most = match (room >= LEAST_ROUNDS, rounds >= LEAST_ROUNDS) {
                (true, true) => 8 << self.doubt,
                (true, false) => left + 1,
                (false, _) => usize::MAX,
            };
            let before = c;
            self.one_by_one(&mut c, input, output, most);
            let (code, length) = self.end;
            if c.nbits >= length && _bzhi_u64(c.buffer, length) == code {
                c.take(length);
                self.last_symbols = self.symbols;
                return (c, Stop::End);
            }
            if most == usize::MAX || c.bit() == before.bit() {
                // It is close to the end of the input or the room, or at a symbol that is none. The
                // next call may have more of either.
                return match c.bit() == start.bit() {
                    true => self.up_to_the_end(c, input, output),
                    false => (c, Stop::Symbol),
                };
            }
        }
    }

    /// How many rounds of the lanes there is input for, and room for what comes of it.
    fn rounds_there_is_room_for(&self, input: usize, output: usize) -> usize {
        let pace = self.pace;
        // The last lane needs all that it could get to.
        let bits = input.saturating_sub(REACH + 8) * 8;
        let by_input = bits * 256 / ((LANES - 1) * 3 * pace.bits);
        let by_output = output.saturating_sub(OUTPUT_ROUND) * 256 / (LANES * 3 * pace.bytes);
        by_input.min(by_output).min(pace.rounds)
    }

    /// How many rounds of the lanes so many symbols take. It is some more, as often enough a few would
    /// be left over.
    fn rounds_of(&self, symbols: usize) -> usize {
        let lookups = symbols.saturating_mul(256) / self.pace.symbols;
        lookups.saturating_mul(17) / 16 / (LANES * 3)
    }

    /// Decode a stretch with all lanes. `false` if they are of no use here: if it was no more than what
    /// one of them does, or most of it copying.
    #[target_feature(enable = "bmi1,bmi2,lzcnt,popcnt,ssse3")]
    fn stretch(&mut self, c: &mut Cursor, input: &[u8], output: &mut [u8], rounds: usize) -> bool {
        let Ok(start) = usize::try_from(c.bit()) else {
            return false;
        };
        let lookups = 3 * rounds;
        // Somewhat less than a lane gets to, or too many would not come to where the next one began.
        let part = lookups * self.pace.bits / 256 * 15 / 16;
        let lanes: [Lane; LANES] = std::array::from_fn(|lane| {
            let bit = start + lane * part;
            Lane {
                base: bit / 8,
                record: (bit % 8) as Record,
                table: LITLEN,
            }
        });
        self.run(lanes, input, rounds);

        let (symbols, index) = (self.symbols, c.output);
        let (mut from, mut used) = (0, 0);
        for (lane, Lane { base, .. }) in lanes.into_iter().enumerate() {
            let next = lanes.get(lane + 1);
            let meet = next.and_then(|next| self.meet(lane, from..lookups, next.base - base));
            let to = meet.map_or(lookups, |(to, _)| to);
            let end;
            (end, c.output) = self.write(lane, from..to, &input[base..], output, c.output);
            *c = Cursor::at(base * 8 + taken(self.records[lane][end]), input, c.output);
            used += end - from;
            match meet {
                Some((_, then)) if end == to => from = then,
                _ => break,
            }
        }
        let mut doubt = match used > lookups {
            true => 0,
            false => self.doubt + 1,
        };
        // Not from next to nothing, as at the end of a block.
        if used >= lookups {
            self.pace = Pace {
                bits: (c.bit() as usize - start) * 256 / used,
                bytes: (c.output - index) * 256 / used,
                symbols: (self.symbols - symbols) * 256 / used,
                rounds: MOST_ROUNDS,
            };
            if self.pace.bytes > DENSE * 256 {
                (self.pace, doubt) = (Pace::GUESS, self.doubt + 4);
            }
        }
        self.doubt = doubt.min(MOST_DOUBT);
        doubt == 0
    }

    /// Look up `rounds` times three entries for each lane.
    #[target_feature(enable = "bmi1,bmi2,lzcnt,popcnt,ssse3")]
    #[inline(never)]
    fn run(&mut self, mut lanes: [Lane; LANES], input: &[u8], rounds: usize) {
        let reaches: [&Reach; LANES] = lanes.map(|lane| input[lane.base..].first_chunk().unwrap());
        for (records, lane) in self.records.iter_mut().zip(&lanes) {
            records[0] = lane.record;
        }
        for round in 0..rounds.min(MOST_ROUNDS) {
            // At least 57 of the bits ahead. Of a round the first two lookups take 40 at most.
            let mut bits: [u64; LANES] =
                std::array::from_fn(|lane| ahead(reaches[lane], lanes[lane].record));
            for lookup in 0..3 {
                for (lane, Lane { record, table, .. }) in lanes.iter_mut().enumerate() {
                    let index = _bzhi_u64(bits[lane], *table) as usize + *table as usize;
                    // SAFETY: `table` is one of the five that there are: `LITLEN` at first, and then
                    // what an entry has, all of which are from `entry` and `build`. The lowest byte
                    // is `LOOKAHEAD` at most, so the index is less than `1 << LOOKAHEAD` further on,
                    // and there are so many entries after `FAR`, the last of them.
                    #[allow(unsafe_code)]
                    let entry = unsafe { *self.entries.get_unchecked(index) };
                    let to = written(*record) + 2;
                    let two = (entry >> 32) as u16;
                    self.bytes[lane][to..to + 2].copy_from_slice(&two.to_le_bytes());
                    *record = record.wrapping_add(entry as Record);
                    self.records[lane][3 * round + lookup + 1] = *record;
                    bits[lane] >>= entry & 63;
                    *table = next_table(entry);
                }
            }
        }
    }

    /// Where the way of a lane in the lookups of `range` first comes to a place between two symbols at
    /// which the next lane, `further` bytes on, has been: after how many lookups of each.
    fn meet(&self, lane: usize, range: Range<usize>, further: usize) -> Option<(usize, usize)> {
        let own = &self.records[lane][..=range.end];
        let next = &self.records[lane + 1][..=range.end];
        let before = own.partition_point(|&record| taken(record) < further * 8);
        let (mut at, mut then) = (before.max(range.start), 0);
        while let (Some(&own), Some(&next)) = (own.get(at), next.get(then)) {
            let (bit, next_bit) = (taken(own), taken(next) + further * 8);
            if bit == next_bit && is_between(own) && is_between(next) {
                return Some((at, then));
            }
            at += usize::from(bit <= next_bit);
            then += usize::from(next_bit <= bit);
        }
        None
    }

    /// Write what the lookups of a lane in `range` stand for: after how many that ends, and where the
    /// output does. It is fewer where a symbol is not whole, a match goes back too far or something may
    /// not fit. `input` is that from the lane's first byte on.
    #[target_feature(enable = "bmi1,bmi2,lzcnt,popcnt,ssse3")]
    #[inline(never)]
    fn write(
        &mut self,
        lane: usize,
        range: Range<usize>,
        input: &[u8],
        output: &mut [u8],
        mut index: usize,
    ) -> (usize, usize) {
        let (records, bytes) = (&self.records[lane], &self.bytes[lane]);
        let reach: &Reach = input.first_chunk().unwrap();
        let Range { start, mut end } = range;
        if end > start && records[end - 1] == records[end] {
            // It has come to a code that is none, or to the end of the block, and stayed there.
            let last = taken(records[end]);
            end = start + records[start..end].partition_point(|&record| taken(record) < last);
        }
        // `from` is where the next literals are, up to `done` all is written.
        let mut from = written(records[start]) + 2;
        let (mut done, mut matches) = (start, 0);
        // What ends before this can be copied in steps.
        let ample = output.len().saturating_sub(LONG_STEP);
        let mut fits = true;
        'all: for group in (start..end).step_by(64) {
            let mut lengths = are_at_distances(records[group..].first_chunk().unwrap());
            if end - group < 64 {
                lengths &= !(!0 << (end - group));
            }
            while lengths != 0 {
                // After this many lookups the lane had a length, and one or two later the distance.
                let at = (group + lengths.trailing_zeros() as usize) % RECORDS;
                lengths &= lengths - 1;
                let mut next = (at + 1) % RECORDS;
                if !is_between(records[next]) {
                    std::hint::cold_path();
                    next = (at + 2) % RECORDS;
                    if next > end || !is_between(records[next]) {
                        break 'all;
                    }
                }
                let (length, distance) = (records[at], records[next]);
                let data = written(length);
                let both: [u8; 4] = bytes[data..data + 4].try_into().unwrap();
                let [base, extra, base_of_back, extra_of_back] = both.map(u32::from);
                // From the first extra bit of the length to the last of the distance it is 33 bits at
                // most: 5, 15 of the code and 13. All that is subtracted here is of the lowest 16.
                let first = length.wrapping_sub(extra);
                let bits = ahead(reach, first);
                let count = (3 + base + _bzhi_u64(bits, extra) as u32) as usize;
                let bits = bits >> (distance.wrapping_sub(extra_of_back).wrapping_sub(first) & 63);
                let above = u64::from(base_of_back) << (extra_of_back & 63);
                let back = (1 + above + _bzhi_u64(bits, extra_of_back)) as usize;

                let literals = data.wrapping_sub(from);
                let match_at = index.wrapping_add(literals);
                fits = literals <= ROOM && match_at + count <= ample && back <= match_at;
                if !fits {
                    break 'all;
                }
                // SAFETY: the literals are `bytes[from..data]`, which has room for `LONG_STEP` more after
                // `data`, as that is less than `ROOM`. The output has room for them, the match and as many
                // bytes more. `back` is 1 at least and, as `count` is, less than `1 << 16`.
                #[allow(unsafe_code)]
                unsafe {
                    let to = output.as_mut_ptr().add(index);
                    copy::<LONG_STEP>(bytes.as_ptr().add(from), to, literals);
                    repeat(output, match_at, back, count);
                }
                index = match_at + count;
                (done, from) = (next, data + 4);
                matches += 1;
            }
        }
        // Then the literals after the last match, up to a place between two symbols.
        if fits {
            while end > done && !is_between(records[end]) {
                end -= 1;
            }
            let literals = &bytes[from..written(records[end]) + 2];
            if let Some(output) = output[index..].get_mut(..literals.len()) {
                output.copy_from_slice(literals);
                (done, index) = (end, index + literals.len());
            }
        }
        // A match has written four bytes and is one symbol.
        let all = written(records[done]) - written(records[start]);
        self.symbols += all - 3 * matches;
        (done, index)
    }

    /// Decode symbols one by one, up to four of them in each of at most so many rounds, while there is
    /// input and room for a whole round. It stops before a symbol that is not an ordinary one.
    #[target_feature(enable = "bmi1,bmi2,lzcnt,popcnt,ssse3")]
    #[inline(never)]
    fn one_by_one(&mut self, c: &mut Cursor, input: &[u8], output: &mut [u8], rounds: usize) {
        let Some(last_input) = input.len().checked_sub(INPUT_ROUND) else {
            return;
        };
        let Some(last_output) = output.len().checked_sub(OUTPUT_ROUND) else {
            return;
        };
        if c.input > last_input || c.output > last_output {
            return;
        }
        // Of `nbits` only the lowest 6 bits count, so that all of an entry can be subtracted.
        let Cursor {
            mut buffer,
            mut nbits,
            input: mut at,
            output: mut index,
        } = *c;
        macro_rules! refill {
            () => {
                let next: [u8; 8] = input[at..at + 8].try_into().unwrap();
                buffer |= u64::from_le_bytes(next) << (nbits & 63);
                at += (!nbits >> 3 & 7) as usize;
                nbits |= 56;
            };
        }
        macro_rules! look_up {
            ($table:ident, $bits:expr) => {
                self.entries[$table as usize + (buffer as usize & ((1 << $bits) - 1))]
            };
        }
        macro_rules! take {
            ($entry:ident) => {
                buffer >>= $entry & 63;
                nbits = nbits.wrapping_sub($entry as u32);
            };
        }
        // Where an entry of 0 is next this changes nothing.
        macro_rules! literals {
            ($entry:ident) => {
                output[index..index + 2].copy_from_slice(&(($entry >> 32) as u16).to_le_bytes());
                index += written($entry as Record);
                take!($entry);
                $entry = look_up!(LITLEN, LOOKAHEAD);
            };
        }

        refill!();
        // Looked up before the buffer is filled, which leaves 64 bits in it: so there are always enough
        // for the next one after a match, which is 48 at most.
        let mut entry = look_up!(LITLEN, LOOKAHEAD);
        // Bytes of matches, less one for each.
        let mut repeated = 0;
        for _ in 0..rounds {
            if at > last_input || index > last_output || entry == 0 {
                break;
            }
            if is_between(entry as Record) {
                literals!(entry);
                if is_between(entry as Record) {
                    literals!(entry);
                    if is_between(entry as Record) {
                        literals!(entry);
                        if is_between(entry as Record) {
                            literals!(entry);
                            refill!();
                            continue;
                        }
                    }
                }
                refill!();
            }
            let before = (buffer, nbits);
            if next_table(entry) == LONG {
                take!(entry);
                entry = look_up!(LONG, LOOKAHEAD);
                if next_table(entry) == LITLEN {
                    output[index] = (entry >> 32) as u8;
                    index += 1;
                    take!(entry);
                    entry = look_up!(LITLEN, LOOKAHEAD);
                    refill!();
                    continue;
                }
            }
            let mut length = 0;
            if entry != 0 {
                let (base, extra) = base_and_extra(entry);
                let bits = buffer >> ((entry as u32 & 63) - extra);
                length = (3 + base + _bzhi_u64(bits, extra) as u32) as usize;
                take!(entry);
                entry = look_up!(DIST, NEAR);
                if next_table(entry) == FAR {
                    take!(entry);
                    entry = look_up!(FAR, LOOKAHEAD);
                }
            }
            let (base, extra) = base_and_extra(entry);
            let bits = buffer >> ((entry as u32 & 63) - extra);
            let back = ((1 + (base << extra)) + _bzhi_u64(bits, extra) as u32) as usize;
            if entry == 0 || back > index {
                (buffer, nbits) = before;
                break;
            }
            take!(entry);
            entry = look_up!(LITLEN, LOOKAHEAD);
            refill!();
            // SAFETY: `index` was `last_output` at most when the round began, which is `OUTPUT_ROUND` before
            // the end, and three pairs of literals further on there is room for the longest match and
            // `STEP` more. `back` is 1 at least, `length` 3.
            #[allow(unsafe_code)]
            unsafe {
                repeat(output, index, back, length);
            }
            index += length;
            repeated += length - 1;
        }
        self.symbols += index - c.output - repeated;
        *c = Cursor {
            buffer,
            nbits: nbits & 63,
            input: at,
            output: index,
        };
    }

    /// Decode symbols one by one up to the end of the input or of the room. It stops before one that is
    /// not an ordinary one, not whole, or has no room.
    fn up_to_the_end(&mut self, mut c: Cursor, input: &[u8], output: &mut [u8]) -> (Cursor, Stop) {
        loop {
            // There are zeros in the buffer after the input's end. No symbol has more than 48 bits, and
            // there are 56 at least if that is not the end.
            let rest = &input[c.input..];
            let mut next = [0; 8];
            let more = rest.len().min(8);
            next[..more].copy_from_slice(&rest[..more]);
            c.buffer |= u64::from_le_bytes(next) << c.nbits;
            let more = more.min((63 - c.nbits as usize) / 8);
            c.input += more;
            c.nbits += 8 * more as u32;
            let no_symbol = match c.input < input.len() {
                true => Stop::Symbol,
                false => Stop::Input,
            };

            let ahead = |taken: u32, count: u32| (c.buffer >> taken) as usize & ((1 << count) - 1);
            let (code, length) = self.end;
            if ahead(0, length) as u64 == code {
                if length > c.nbits {
                    return (c, no_symbol);
                }
                c.take(length);
                self.last_symbols = self.symbols;
                return (c, Stop::End);
            }
            let look_up = |table: u32, taken: &mut u32| {
                let entry = self.entries[table as usize + ahead(*taken, table & 0xff)];
                *taken += entry as u32 & 63;
                entry
            };
            let mut taken = 0;
            let mut entry = look_up(LITLEN, &mut taken);
            if next_table(entry) == LONG {
                entry = look_up(LONG, &mut taken);
            }
            let room = output.len() - c.output;
            if next_table(entry) == LITLEN {
                let two = ((entry >> 32) as u16).to_le_bytes();
                let mut count = written(entry as Record).max(1);
                if count == 2 && (taken > c.nbits || room < 2) {
                    // The first of them alone.
                    (count, taken) = (1, self.literals[usize::from(two[0])].into());
                }
                if taken > c.nbits {
                    return (c, no_symbol);
                }
                if count > room {
                    return (c, Stop::Symbol);
                }
                output[c.output..c.output + count].copy_from_slice(&two[..count]);
                c.output += count;
                self.symbols += count;
            } else {
                let (base, extra) = base_and_extra(entry);
                let length = 3 + base as usize + ahead(taken - extra, extra);
                entry = look_up(DIST, &mut taken);
                if next_table(entry) == FAR {
                    entry = look_up(FAR, &mut taken);
                }
                if entry == 0 || taken > c.nbits {
                    return (c, no_symbol);
                }
                let (base, extra) = base_and_extra(entry);
                let back = 1 + ((base as usize) << extra) + ahead(taken - extra, extra);
                if back > c.output || length > room {
                    return (c, Stop::Symbol);
                }
                for at in c.output..c.output + length {
                    output[at] = output[at - back];
                }
                c.output += length;
                self.symbols += 1;
            }
            c.take(taken);
        }
    }
}

/// The input from the bit on that a lane was at, 57 bits of it at least.
#[inline(always)]
fn ahead(reach: &Reach, record: Record) -> u64 {
    let at = (record >> 3) as usize % REACH;
    u64::from_le_bytes(reach[at..at + 8].try_into().unwrap()) >> (record & 7)
}

/// After which lookups there is a distance to come, a bit for each, the first one lowest.
#[target_feature(enable = "ssse3")]
#[inline]
fn are_at_distances(records: &[Record; 64]) -> u64 {
    let state = _mm_set1_epi32(ANY_STATE as i32);
    let at_distance = _mm_set1_epi32(AT_DISTANCE as i32);
    let mut all = 0;
    for (number, sixteen) in records.as_chunks::<16>().0.iter().enumerate() {
        let four = |at: usize| {
            let [a, b, c, d]: [Record; 4] = sixteen[4 * at..][..4].try_into().unwrap();
            let records = _mm_setr_epi32(a as i32, b as i32, c as i32, d as i32);
            _mm_cmpeq_epi32(_mm_and_si128(records, state), at_distance)
        };
        let low = _mm_packs_epi32(four(0), four(1));
        let high = _mm_packs_epi32(four(2), four(3));
        let bits = _mm_movemask_epi8(_mm_packs_epi16(low, high));
        all |= u64::from(bits as u16) << (16 * number);
    }
    all
}

/// Copy `count` bytes in steps of `N`, so that it can be up to `N` more.
///
/// # Safety
///
/// All of that has to be good for reads at `from` and for writes at `to`. If both overlap, `to` has to
/// be at least `N` bytes after `from`.
#[inline(always)]
#[allow(unsafe_code)]
unsafe fn copy<const N: usize>(from: *const u8, to: *mut u8, count: usize) {
    let mut done = 0;
    loop {
        let bytes = from.add(done).cast::<[u8; N]>().read();
        to.add(done).cast::<[u8; N]>().write(bytes);
        done += N;
        if done >= count {
            break;
        }
    }
}

/// For each distance less than [`STEP`]: which of the bytes from there on come where in the next step,
/// and how many of these are whole repeats.
static REPEATS: [([u8; STEP], usize); STEP] = {
    let mut repeats = [([0; STEP], 0); STEP];
    let mut back = 1;
    while back < STEP {
        let mut at = 0;
        while at < STEP {
            repeats[back].0[at] = (at % back) as u8;
            at += 1;
        }
        repeats[back].1 = STEP / back * back;
        back += 1;
    }
    repeats
};

/// Write `count` bytes at `at` that repeat what is `back` bytes before, and less than [`STEP`] more.
///
/// # Safety
///
/// `back` has to be 1 at least and `at` at most, `count` 1 at least, and the output has to have
/// `count + STEP` bytes from `at` on.
#[target_feature(enable = "ssse3")]
#[inline]
#[allow(unsafe_code)]
unsafe fn repeat(output: &mut [u8], at: usize, back: usize, count: usize) {
    let to = output.as_mut_ptr().add(at);
    let from = to.sub(back).cast_const();
    let Some((places, whole)) = REPEATS.get(back) else {
        return copy::<STEP>(from, to, count);
    };
    let places = _mm_loadu_si128(places.as_ptr().cast());
    let bytes = _mm_shuffle_epi8(_mm_loadu_si128(from.cast()), places);
    let mut done = 0;
    while done < count {
        _mm_storeu_si128(to.add(done).cast(), bytes);
        done += whole;
    }
}
