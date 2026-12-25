//! The symbols of a block decoded by several lanes on one core (polars-cv vendoring).
//!
//! Inflating a photo is one long chain of table lookups: where a symbol starts depends on the one
//! before it, and a core spends most of the time waiting. [`Lanes::decode`] starts at [`LANES`]
//! places at once and goes on from all of them in one loop, so that the lookups of one lane fill
//! the waits of the others.
//!
//! **Where a lane starts.** Only the first lane knows where a symbol starts. The others start at a
//! guess, any bit further on. A decoder of a Huffman code started at a wrong bit soon falls into
//! step with the right one (Klein and Wiseman, "Parallel Huffman Decoding with Applications to JPEG
//! Files", 2003), here after some 20 symbols. So a lane is run on past the start of the next one
//! until both have been at the same bit: from there on they would decode the same.
//!
//! **What a lane keeps.** Its literals, one after another, and two sums for each match, which say
//! how many literals come before it and where its extra bits are. The lane has no use for the
//! matches themselves: only once the output before them is there can they be copied. That is
//! [`Lanes::write`]'s part.
//!
//! **What they leave alone.** They stop before a symbol that is not an ordinary one: no code, a
//! distance too far back, or what goes past the end of the input or the output. It is the
//! decompressor's own loop that then says what is wrong with it.

use std::cell::Cell;

use crate::tables::{
    DIST_SYM_TO_DIST_BASE, DIST_SYM_TO_DIST_EXTRA, LEN_SYM_TO_LEN_BASE, LEN_SYM_TO_LEN_EXTRA,
};

/// Parts of the input decoded at the same time.
const LANES: usize = 8;
/// Bits a lookup is made with.
const LOOKAHEAD: u32 = 11;
const ENTRIES: usize = 1 << LOOKAHEAD;
/// Bits that all codes too long for a lookup start with. They are ones: such codes come last, and all
/// but never take up more than a sixteenth of all there could be. The rest fits a lookup.
const PREFIX: u32 = 15 - LOOKAHEAD;
/// Bytes of input that a block has to have before it for the lanes to be of any use.
pub(crate) const WORTHWHILE: usize = 1 << 11;
/// Bytes of output to a bit of input from which on it is copying them that takes the time.
const DENSE: usize = 6;
/// Bits a lane is given to decode at a time, at most, and at least.
const MOST_BITS: usize = 14_000;
const LEAST_BITS: usize = 1_200;
/// Bits three lookups take at most: a distance, a length and a distance.
const ROUND: usize = 28 + 20 + 28;
/// Rounds in which a lane has to meet the next one. Most do in about ten.
const MOST_TO_MEET: usize = 256;
/// Lookups in which most lanes have met, whether or not they pair the literals alike.
const PAIRED: usize = 64;
/// Bits that lanes start at multiples of: 2, 3, 4, 5, 6, 10 and 12 divide it.
const STRIDE: usize = 60;
/// Symbols of a block with fewer of which building the tables takes longer than they save.
const FEWEST_SYMBOLS: usize = 700;
/// Blocks that are left alone at most after ones that the lanes were of no use for.
const LONGEST_PAUSE: usize = 64;
/// Rounds the lanes run at least between two looks at how far they are.
const LEAST_ROUNDS: usize = 5;

/// What the bits ahead decode to, and at once what a lane adds to its sum for it. From the lowest
/// bit:
/// - 15 bits: how many bits it takes, extra bits included, at most 28;
/// - 2: how far on the next lookup's table is: see [`Lanes::entries`];
/// - 15: how many literals it is, up to two;
/// - 14: how many words, one for a length and one for a distance;
/// - 16 at 48: the literals. For a length the number of its extra bits (4) and what it is without
///   them, less three. For a distance its symbol.
///
/// 0 if there is no code: a lane that comes to it stays where it is. So it does at the end of the
/// block.
type Entry = u64;

const TABLE: Entry = 1 << 15;
const LITERAL: Entry = TABLE << 2;
const WORD: Entry = LITERAL << 15;
/// All of a sum but the 16 bits on top, which are the last entry's.
const COUNTS: Entry = (1 << 48) - 1;
/// What takes a lane to the rest of a long code.
const LONG: Entry = PREFIX as Entry + 2 * TABLE;

fn taken(sum: Entry) -> usize {
    (sum & (TABLE - 1)) as usize
}

fn table(sum: Entry) -> usize {
    (sum / TABLE) as usize & 3
}

fn literals(sum: Entry) -> usize {
    (sum / LITERAL) as usize & (LITERALS - 1)
}

fn words(sum: Entry) -> usize {
    (sum / WORD) as usize & (WORDS - 1)
}

/// Room for the literals and the words of all lanes, each its part, and of one that idles.
const LITERALS: usize = 1 << 15;
const WORDS: usize = 1 << 14;
const LITERALS_EACH: usize = LITERALS / (LANES + 1);
const WORDS_EACH: usize = WORDS / (LANES + 1);
/// Bytes copied at a time.
const STEP: usize = 16;

/// The input that a lane can get to: as many bits as its sum can count.
const REACH: usize = (TABLE as usize >> 3) + 8;
type Reach = [u8; REACH];
/// Bits that the last lane stays away from the end of the input.
const TAIL: usize = LEAST_ROUNDS * ROUND + 64;
/// Bytes of input past those a stretch is meant to take, so that its last lane can go on for long
/// without a look at where it is.
const SPARE: usize = 1 << 11;
/// The input of one stretch: eight bytes for bits taken in before, what the lanes are to decode, and
/// the last one's reach.
const WINDOW: usize = 8 + LANES * MOST_BITS / 8 + SPARE + REACH;

#[derive(Clone, Copy, Default)]
struct Lane {
    /// The byte of the window from which on its bits are counted.
    base: usize,
    sum: Entry,
}

impl Lane {
    /// The lane with this number, at a bit of the window.
    fn new(number: usize, bit: usize) -> Lane {
        let sum = (bit % 8) as Entry
            + (number * LITERALS_EACH) as Entry * LITERAL
            + (number * WORDS_EACH) as Entry * WORD;
        Lane { base: bit / 8, sum }
    }

    fn bit(&self) -> usize {
        self.base * 8 + taken(self.sum)
    }

    /// Whether it is between two symbols: not at a distance, nor in a long code.
    fn is_between(&self) -> bool {
        table(self.sum) == 0
    }

    /// How many rounds it has room for, as the lane with this number.
    fn rounds_left(&self, number: usize) -> usize {
        let literals = (number + 1) * LITERALS_EACH - literals(self.sum);
        let words = (number + 1) * WORDS_EACH - words(self.sum);
        // As many bits as its sum can still count.
        let bits = TABLE as usize - 1 - taken(self.sum);
        (literals.saturating_sub(2) / 6).min(words.saturating_sub(2) / 3).min(bits / ROUND)
    }
}

/// Why [`Lanes::decode`] stopped.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Stop {
    /// The block has ended. Its last code is taken.
    End,
    /// The next symbol is not in the input whole.
    Input,
    /// The next symbol is none for the lanes, or the output has no room for it.
    Symbol,
}

thread_local! {
    /// The lanes of this thread's last stream.
    static LAST: Cell<Option<Box<Lanes>>> = const { Cell::new(None) };
}

/// The lanes of one stream, once it has a use for them: the last one's, as making them takes longer
/// than to decode a small image.
#[derive(Default)]
pub(crate) struct OnDemand(Option<Box<Lanes>>);

impl OnDemand {
    pub(crate) fn get(&mut self) -> &mut Lanes {
        self.0.get_or_insert_with(|| {
            let mut lanes = LAST.take().unwrap_or_else(|| Box::new(Lanes::new()));
            (lanes.last_symbols, lanes.correction) = (0, 256);
            (lanes.trust, lanes.pause, lanes.wait) = (0, 0, 0);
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

/// What the lanes have decoded of a stretch.
#[derive(Default)]
struct Decoded {
    /// Those that are still to be written, the first last, and the sum each is right from.
    lanes: Vec<(Lane, Entry)>,
    /// The bit of the window at which the first of them starts.
    bit: usize,
    /// Why there is nothing more, if there is not.
    stop: Option<Stop>,
    /// Whether the window has all of the input there was.
    is_all: bool,
}

impl Decoded {
    /// How many bits it is.
    fn len(&self) -> usize {
        self.lanes.first().map_or(0, |(last, _)| last.bit() - self.bit)
    }
}

pub(crate) struct Lanes {
    /// Four tables: of literals and lengths, of distances, and of what is left of long codes of
    /// either once their first [`PREFIX`] bits are taken. A length's entry leads from the first to
    /// the second, a distance's back, and the ones of long codes two further and back.
    entries: Box<[Entry; 4 * ENTRIES]>,
    /// While the first table is built: literals that follow another in an entry, by the bits left.
    seconds: Box<[Entry; ENTRIES]>,
    /// The lengths of the literals' codes.
    lengths: [u8; 256],
    /// The code that ends the block, its first bit lowest, and its length.
    end: (u64, u32),
    literals: Box<[u8; LITERALS + 4 * STEP]>,
    /// The sum after each length and after each distance.
    words: Box<[Entry; WORDS]>,
    window: Box<[u8; WINDOW]>,

    /// Symbols of the block so far, and of the last one: zlib gives all blocks the same number.
    symbols: usize,
    last_symbols: usize,
    /// Bits of the block so far.
    bits: usize,
    /// Literals and words of the block so far.
    used: (usize, usize),
    /// Bits a lane is given at most: twice as many each time that most lanes of a stretch have met
    /// the next one, half as many when they have not. Under [`LEAST_BITS`] they are of no use.
    trust: usize,
    /// How many blocks are left alone after one that they are of no use for, twice as many each
    /// time, and how many more are to be now.
    pause: usize,
    wait: usize,
    /// Bits to 256 symbols: what the lengths of the block's codes say, and what it is so far.
    expected: usize,
    bits_to_symbols: usize,
    /// 256 times as many bits as the last block took, to those expected.
    correction: usize,
    decoded: Decoded,
    /// Bits that a lane took in for 16 rounds, the last time.
    bits_to_rounds: usize,
    /// The code lengths that the tables of distances are of.
    distances: [u8; 32],
    has_distances: bool,
}

fn heap<T: Clone + Default, const N: usize>() -> Box<[T; N]> {
    vec![T::default(); N].try_into().ok().unwrap()
}

/// Eight bytes from the one on that a sum has come to.
#[inline(always)]
fn load(reach: &Reach, sum: Entry) -> u64 {
    let at = taken(sum) / 8;
    u64::from_le_bytes(reach[at..at + 8].try_into().unwrap())
}

/// The bits ahead, the next one on top: at least 57.
#[inline(always)]
fn ahead(reach: &Reach, sum: Entry) -> u64 {
    load(reach, sum).reverse_bits() << (sum & 7)
}

/// The lowest `count` bits, fewer than 16.
#[inline(always)]
fn low(bits: u64, count: u32) -> usize {
    bits as usize & !(!0 << (count & 15))
}

impl Lanes {
    pub(crate) fn new() -> Lanes {
        Lanes {
            entries: heap(),
            seconds: heap(),
            lengths: [0; 256],
            end: (0, 0),
            literals: heap(),
            words: heap(),
            window: heap(),
            symbols: 0,
            last_symbols: 0,
            bits: 0,
            used: (0, 0),
            trust: 0,
            pause: 0,
            wait: 0,
            expected: 1,
            bits_to_symbols: 0,
            correction: 256,
            decoded: Decoded::default(),
            bits_to_rounds: 16 * ROUND,
            distances: [0; 32],
            // None, and no entries.
            has_distances: true,
        }
    }

    /// Get ready for a block with these code lengths: 288 for literals and lengths, 32 for
    /// distances. `false` if they do not make up a code of each, or if the lanes would not be any
    /// faster.
    pub(crate) fn start(&mut self, lengths: &[u8; 320]) -> bool {
        (self.symbols, self.bits, self.decoded) = (0, 0, Decoded::default());
        self.used = (0, 0);
        if self.wait > 0 {
            self.wait -= 1;
            return false;
        }
        self.trust = self.trust.max(2 * LEAST_BITS);
        let (literals, distances) = lengths.split_at(288);

        // What a symbol takes in on average, and what comes of it, both in 2^15ths.
        let matches = &literals[257..286];
        let distance_bits = mean(&distances[..30], |symbol, length| {
            length + usize::from(DIST_SYM_TO_DIST_EXTRA[symbol])
        });
        let bits = mean(literals, |_, length| length)
            + mean(matches, |symbol, _| LEN_SYM_TO_LEN_EXTRA[symbol].into())
            + (mean(matches, |_, _| 1) * distance_bits >> 15);
        let bytes = (1 << 15) + mean(matches, |symbol, _| LEN_SYM_TO_LEN_BASE[symbol] - 1);
        if bytes > DENSE * bits {
            return false;
        }
        self.expected = (bits >> 7).max(1);
        self.bits_to_symbols = self.expected * self.correction / 256;

        self.lengths.copy_from_slice(&literals[..256]);
        // Most often all blocks of a stream without matches but runs have the same distances.
        if self.distances != distances {
            self.distances = distances.try_into().unwrap();
            self.has_distances = self.build(1, distances);
        }
        self.has_distances && self.build(0, literals)
    }

    /// Build the tables of literals and lengths (0), or of distances (1).
    fn build(&mut self, kind: usize, lengths: &[u8]) -> bool {
        // The symbols by length, and where the codes of each length begin among all of 15 bits.
        let mut count = [0; 17];
        for &length in lengths {
            count[usize::from(length)] += 1;
        }
        count[0] = 0;
        let (mut begin, mut first) = ([0; 17], [0; 17]);
        for length in 1..16 {
            begin[length + 1] = begin[length] + count[length];
            first[length + 1] = first[length] + (count[length] << (15 - length));
        }
        let mut sorted = [0; 288];
        let mut next = begin;
        for (symbol, &length) in lengths.iter().enumerate().filter(|(_, &length)| length > 0) {
            sorted[next[usize::from(length)]] = symbol;
            next[usize::from(length)] += 1;
        }
        let symbols = |length: usize| &sorted[begin[length]..begin[length + 1]];

        // Where nearly all codes are of one length, as with noise, a guess never falls into step.
        if (1..16).any(|length| count[length] << (15 - length) > (1 << 15) / 16 * 15) && kind == 0 {
            return false;
        }
        // Distances may have no code, or one of one bit.
        let whole = first[16] == 1 << 15;
        let few = kind == 1 && (first[16] == 0 || (count[1] == 1 && begin[16] == 1));
        let long = first[LOOKAHEAD as usize + 1] >> PREFIX;
        if !(whole || few) || (whole && long < ENTRIES - (ENTRIES >> PREFIX)) {
            return false;
        }

        if kind == 0 {
            // The end's symbol is 256.
            let length = usize::from(lengths[256]);
            let Some(place) = symbols(length).iter().position(|&symbol| symbol == 256) else {
                return false;
            };
            let code = (first[length] >> (15 - length)) + place;
            self.end = ((code as u64).reverse_bits() >> (64 - length), length as u32);
            self.build_seconds(symbols, &first);
        }
        let (short, rest) = self.entries.split_at_mut(2 * ENTRIES);
        let short = &mut short[kind * ENTRIES..][..ENTRIES];
        for length in 1..=LOOKAHEAD as usize {
            let size = ENTRIES >> length;
            let entries = &mut short[first[length] >> PREFIX..][..symbols(length).len() * size];
            macro_rules! fill {
                ($($size:literal)+) => {
                    match size {
                        $($size => fill::<$size>(entries, kind, length, symbols(length), &self.seconds),)+
                        _ => unreachable!("a power of two up to half of the entries")
                    }
                };
            }
            fill!(1 2 4 8 16 32 64 128 256 512 1024);
        }
        // The long codes all start with the last entries.
        let end = if whole { ENTRIES } else { long };
        short[long..end].fill(LONG);
        short[end..].fill(0);
        for length in LOOKAHEAD as usize + 1..16 {
            let size = 1 << (15 - length);
            // Without the first bits, which are ones.
            let from = kind * ENTRIES + first[length] % ENTRIES;
            for (&symbol, entries) in symbols(length).iter().zip(rest[from..].chunks_mut(size)) {
                // Back from the rest of long codes, if there is a way on.
                let entry = entry(kind, length - PREFIX as usize, symbol);
                entries.fill(if entry == 0 { 0 } else { entry - 2 * TABLE });
            }
        }
        true
    }

    /// For each number of bits left after a literal, `1 << bits` entries: what a second literal adds
    /// if its code is that short.
    fn build_seconds<'a>(&mut self, symbols: impl Fn(usize) -> &'a [usize], first: &[usize; 17]) {
        const MOST: usize = LOOKAHEAD as usize - 1;
        let seconds = &mut self.seconds;
        let mut to = 1 << MOST;
        for length in 1..=MOST {
            for &symbol in symbols(length) {
                let second = match symbol {
                    // It goes above the first.
                    0..=255 => length as Entry + LITERAL + ((symbol as Entry) << 56),
                    _ => 0,
                };
                seconds[to..to + (1 << (MOST - length))].fill(second);
                to += 1 << (MOST - length);
            }
        }
        seconds[to..].fill(0);
        // With one bit fewer every other is left, but for those of longer codes, which come last.
        for bits in (0..MOST).rev() {
            let (fewer, more) = seconds.split_at_mut(2 << bits);
            let (short, long) = fewer[1 << bits..].split_at_mut(first[bits + 1] >> (15 - bits));
            for (second, more) in short.iter_mut().zip(more.chunks_exact(2)) {
                *second = more[0];
            }
            long.fill(0);
        }
    }

    /// Decode symbols and write what they stand for to `output` from `index` on. The input is the
    /// lowest `held` bits of `bits`, then `input`. Gives back how many of its bits that took, and
    /// where the output ends. What is decoded by then but had no room is kept for the next time,
    /// when the input has to go on from there.
    pub(crate) fn decode(
        &mut self,
        (bits, held): (u64, usize),
        input: &[u8],
        output: &mut [u8],
        mut index: usize,
    ) -> (usize, usize, Stop) {
        let mut position = 0;
        let end = if self.decoded.stop == Some(Stop::End) { self.end.1 as usize } else { 0 };
        if self.decoded.len() + end > held + input.len() * 8 {
            self.decoded = Decoded::default();
        }
        loop {
            // As much of the input as this stretch needs, in the window.
            if self.decoded.lanes.is_empty() {
                if self.trust < LEAST_BITS {
                    return (position, index, Stop::Symbol);
                }
                let (start, bytes) = match position < held {
                    true => {
                        self.window[..8].copy_from_slice(&(bits << (64 - held)).to_le_bytes());
                        (64 - held + position, input)
                    }
                    false => (64 + (position - held) % 8, &input[(position - held) / 8..]),
                };
                let stretch = self.stretch();
                let size = bytes.len().min(stretch / 8 + SPARE);
                self.window[8..8 + size].copy_from_slice(&bytes[..size]);
                self.decoded = self.decode_stretch(start, 64 + size * 8, stretch);
                self.decoded.is_all = size == bytes.len();
            }

            while let Some((lane, from)) = self.decoded.lanes.pop() {
                let (done, new_index) = self.write(lane, from, output, index);
                let bit = lane.base * 8 + taken(done);
                position += bit - self.decoded.bit;
                self.bits += bit - self.decoded.bit;
                self.symbols += literals(done) - literals(from) + (words(done) - words(from)) / 2;
                self.used.0 += literals(done) - literals(from);
                self.used.1 += words(done) - words(from);
                (self.decoded.bit, index) = (bit, new_index);
                if done & COUNTS != lane.sum & COUNTS {
                    self.decoded.lanes.push((lane, done & COUNTS));
                    return (position, index, Stop::Symbol);
                }
            }
            if self.symbols > 0 {
                self.bits_to_symbols = self.bits * 256 / self.symbols;
            }
            match self.decoded.stop {
                Some(Stop::End) => {
                    self.correction = (self.bits_to_symbols * 256 / self.expected).clamp(128, 512);
                    self.last_symbols = self.symbols;
                    match self.symbols < FEWEST_SYMBOLS {
                        true => self.rest(),
                        false => self.pause = 0,
                    }
                    return (position + self.end.1 as usize, index, Stop::End);
                }
                Some(Stop::Input) if !self.decoded.is_all => {}
                Some(stop) => return (position, index, stop),
                None => {}
            }
        }
    }

    /// Leave the next blocks alone.
    fn rest(&mut self) {
        self.pause = (2 * self.pause).clamp(1, LONGEST_PAUSE);
        self.wait = self.pause;
    }

    /// How many bits to decode at once: as many as the lanes have room for, but not more than are
    /// left of the block.
    fn stretch(&self) -> usize {
        let left = match self.last_symbols.checked_sub(self.symbols) {
            // A little more, or as often as not a few would be left over.
            Some(left) if left > 0 => left * self.bits_to_symbols / 256 * 33 / 32 + LEAST_BITS / 4,
            // The first block, or one with more symbols: as many again as were not expected.
            _ => {
                let more = self.symbols - self.last_symbols;
                (more * self.bits_to_symbols / 256).max(LANES * LEAST_BITS)
            }
        };
        // Nor more than a lane has room for, by what the block has been like so far.
        let room = |each: usize, used: usize| match used {
            0 => MOST_BITS,
            _ => each * 7 / 8 * self.bits / used,
        };
        let most = room(LITERALS_EACH, self.used.0).min(room(WORDS_EACH, self.used.1));
        left.clamp(LEAST_BITS, LANES * most.clamp(LEAST_BITS, self.trust))
    }

    /// Decode about as many bits as `stretch`, from bit `start` of the window on, whose input ends
    /// at bit `end`.
    fn decode_stretch(&mut self, start: usize, end: usize, stretch: usize) -> Decoded {
        // The lanes look where they are only now and then, so they stay away from the end.
        let stretch = stretch.min(end.saturating_sub(start + TAIL));
        let count = (stretch / LEAST_BITS).clamp(1, LANES);
        // Where a number divides the lengths of all codes, a lane that does not start at a multiple
        // of it never falls into step.
        let part = (stretch / count + STRIDE / 2) / STRIDE * STRIDE;
        let guesses: [Lane; LANES] = std::array::from_fn(|lane| Lane::new(lane, start + lane * part));
        let mut lanes = guesses;
        if stretch > 0 {
            self.run_to(&mut lanes[..count], |lane| start + (lane + 1) * part, end);
        }

        // Each lane, and the sum from which on its symbols are right.
        let mut decoded = Vec::with_capacity(LANES);
        let mut from = guesses[0].sum;
        for number in 0..count {
            let mut lane = lanes[number];
            let next = match number + 1 < count {
                true => self.meet(&mut lane, number, guesses[number + 1], lanes[number + 1]),
                false => None,
            };
            if next.is_none() {
                self.settle(&mut lane, number, from, end);
            }
            decoded.push((lane, from));
            match next {
                Some(sum) => from = sum,
                None => break,
            }
        }

        let last = decoded[decoded.len() - 1].0;
        let (code, length) = self.end;
        let next = load(self.reach(last.base), last.sum) >> (last.sum & 7);
        let left = end - last.bit();
        let is_end = left >= length as usize && next & ((1 << length) - 1) == code;
        let stop = match self.symbol(Lane::new(LANES, last.bit()), LANES) {
            _ if is_end => Some(Stop::End),
            Some(next) => (next.bit() > end).then_some(Stop::Input),
            // Zeros that are not from the input can be what is wrong with it.
            None if left < 48 => Some(Stop::Input),
            None => Some(Stop::Symbol),
        };
        if stop != Some(Stop::End) && count > 1 {
            self.trust = match 2 * decoded.len() > count {
                true => (2 * self.trust).min(MOST_BITS),
                false => self.trust / 2,
            };
            if self.trust < LEAST_BITS {
                self.rest();
            }
        }
        // The next one comes last.
        decoded.reverse();
        Decoded { lanes: decoded, bit: start, stop, is_all: true }
    }

    /// The part of the window that a lane sees.
    fn reach(&self, base: usize) -> &Reach {
        self.window[base..].first_chunk().unwrap()
    }

    /// Run lanes until each is at its own end or past it, or cannot go on. None goes past bit `end`.
    fn run_to(&mut self, lanes: &mut [Lane], own_end: impl Fn(usize) -> usize, end: usize) {
        let mut going: [bool; LANES] = std::array::from_fn(|lane| lane < lanes.len());
        while going.contains(&true) {
            // The others decode something of no use, which costs next to nothing.
            let mut all = [Lane::new(LANES, 64); LANES];
            let mut rounds = usize::MAX;
            for (number, lane) in lanes.iter().enumerate() {
                if going[number] {
                    all[number] = *lane;
                    // To its end, by what a round has taken so far.
                    let left = (own_end(number) - lane.bit()) * 16 / self.bits_to_rounds;
                    let most = lane.rounds_left(number).min((end - 64 - lane.bit()) / ROUND);
                    rounds = rounds.min(left.max(LEAST_ROUNDS)).min(most);
                }
            }
            self.run(&mut all, rounds);
            let (mut bits, mut count) = (0, 0);
            for (number, lane) in lanes.iter_mut().enumerate() {
                if going[number] {
                    let moved = all[number].bit() - lane.bit();
                    // One that came to no code says nothing about the others.
                    if moved > 2 * rounds {
                        (bits, count) = (bits + moved, count + rounds);
                    }
                    *lane = all[number];
                    let has_room = lane.rounds_left(number) >= LEAST_ROUNDS;
                    going[number] = moved > 0 && has_room && lane.bit() < own_end(number);
                }
            }
            if count > 0 {
                self.bits_to_rounds = bits * 16 / count;
            }
        }
    }

    /// Look up `rounds` times three entries for each lane.
    #[inline(never)]
    fn run(&mut self, lanes: &mut [Lane; LANES], rounds: usize) {
        let reaches = lanes.map(|lane| self.window[lane.base..].first_chunk::<REACH>().unwrap());
        let (entries, literals, words) = (&*self.entries, &mut *self.literals, &mut *self.words);
        let mut sums = lanes.map(|lane| lane.sum);
        for _ in 0..rounds {
            let mut bits: [u64; LANES] = std::array::from_fn(|lane| ahead(reaches[lane], sums[lane]));
            for _ in 0..3 {
                for (sum, bits) in sums.iter_mut().zip(&mut bits) {
                    look_up(entries, literals, words, sum, bits);
                }
            }
        }
        for (lane, sum) in lanes.iter_mut().zip(sums) {
            lane.sum = sum;
        }
    }

    /// One lookup of a lane, which needs room for it. Whether there was a code.
    fn step(&mut self, lane: &mut Lane) -> bool {
        let mut bits = ahead(self.reach(lane.base), lane.sum);
        look_up(&self.entries, &mut self.literals, &mut self.words, &mut lane.sum, &mut bits)
    }

    /// The same, but of two literals only the first: lanes that pair them differently would not meet.
    fn step_one(&mut self, lane: &mut Lane) -> bool {
        let before = lane.sum;
        if !self.step(lane) {
            return false;
        }
        if literals(lane.sum) == literals(before) + 2 {
            let length = self.lengths[usize::from(self.literals[literals(before)])];
            lane.sum = (before & COUNTS) + Entry::from(length) + LITERAL;
        }
        true
    }

    /// Where a lane between two symbols is after the next one, or after two literals.
    fn symbol(&mut self, mut lane: Lane, number: usize) -> Option<Lane> {
        while lane.rounds_left(number) > 0 && self.step(&mut lane) {
            if lane.is_between() {
                return Some(lane);
            }
        }
        None
    }

    /// Run a lane on until it is where the `next` one, which started from a guess and got as far as
    /// `to`, has been: the sum the next one had there.
    fn meet(&mut self, lane: &mut Lane, number: usize, next: Lane, to: Lane) -> Option<Entry> {
        // The next one's way once more, in the idle lane's room.
        let start = Lane::new(LANES, next.bit());
        let mut again = start;
        // Both have room for as many steps.
        let most = lane.rounds_left(number).min(MOST_TO_MEET);
        for lookup in 0..3 * most {
            let (bit, next_bit) = (lane.bit(), again.bit());
            if next_bit > to.bit() {
                return None;
            }
            if bit == next_bit && lane.is_between() && again.is_between() {
                return Some(next.sum + (again.sum & COUNTS) - start.sum);
            }
            let behind = if bit < next_bit { &mut *lane } else { &mut again };
            let has_code = match lookup < PAIRED {
                true => self.step(behind),
                false => self.step_one(behind),
            };
            if !has_code {
                return None;
            }
        }
        None
    }

    /// Have a lane whose symbols are right from the sum `from` on end between two symbols: the
    /// next, or if bit `end` is near the last ones there is input for.
    fn settle(&mut self, lane: &mut Lane, number: usize, from: Entry, end: usize) {
        while !lane.is_between() && lane.rounds_left(number) > 0 && self.step(lane) {}
        if table(lane.sum) == 2 {
            // No code goes on like that but, most often, the one that ends the block.
            lane.sum -= LONG;
        }
        let is_whole = lane.is_between() && lane.bit() <= end;
        if !is_whole {
            // Back to the last match that is, or to where it is right from.
            lane.sum = match (words(lane.sum) - words(from)) / 2 {
                0 => from,
                matches => self.words[words(from) + 2 * matches - 1] & COUNTS,
            };
        }
        if !is_whole || end - lane.bit() < 2 * TAIL {
            while let Some(next) = self.symbol(*lane, number) {
                if next.bit() > end {
                    // If it is two literals the first may still be whole.
                    let literal = usize::from(self.literals[literals(lane.sum)]);
                    let length = Entry::from(self.lengths[literal]);
                    if literals(next.sum) == literals(lane.sum) + 2 && lane.bit() + length as usize <= end {
                        lane.sum = (lane.sum & COUNTS) + length + LITERAL;
                    }
                    break;
                }
                *lane = next;
            }
        }
    }

    /// Write what a lane's symbols from the sum `from` on stand for: the sum after them, and where
    /// the output ends. If a match goes back too far, or something does not fit, it is the sum after
    /// the last match before it.
    fn write(&self, lane: Lane, from: Entry, output: &mut [u8], index: usize) -> (Entry, usize) {
        let matches = (words(lane.sum) - words(from)) / 2;
        // Which of them copies more at a time.
        match literals(lane.sum) - literals(from) > matches * STEP {
            true => self.write_runs::<4>(lane, from, output, index),
            false => self.write_runs::<1>(lane, from, output, index),
        }
    }

    /// The same, where most runs of literals are of up to `STEPS` times [`STEP`].
    #[inline(never)]
    fn write_runs<const STEPS: usize>(
        &self,
        lane: Lane,
        from: Entry,
        output: &mut [u8],
        index: usize,
    ) -> (Entry, usize) {
        let copy = |output: &mut [u8], to: usize, from: usize| {
            output[to..to + STEP].copy_from_slice(&self.literals[from & (LITERALS - 1)..][..STEP]);
        };
        let reach = self.reach(lane.base);
        // Up to here nothing that is written goes past the output's end.
        let ample = output.len().saturating_sub(4 * STEP);
        // The literal with the number `literal` goes to `literal + shift`.
        let mut literal = literals(from);
        let mut shift = index.wrapping_sub(literal);
        let mut done = from;
        for pair in self.words[words(from)..words(lane.sum)].chunks_exact(2) {
            let (length_sum, distance_sum) = (pair[0], pair[1]);
            // From the extra bits of the length to those of the distance it is at most 33 bits.
            let extra = (length_sum >> 48) as u32 & 15;
            let start = length_sum.wrapping_sub(Entry::from(extra));
            let bits = load(reach, start) >> (start & 7);
            // The length less three: an `or`, as the compiler would put sums in an order in which
            // each match waits for the one before.
            let more = (length_sum >> 52) as usize | low(bits, extra);
            let symbol = (distance_sum >> 48) as usize & 31;
            let extra = u32::from(DISTANCES[symbol].1);
            let bits = bits >> (distance_sum.wrapping_sub(Entry::from(extra)).wrapping_sub(start) & 63);
            let distance = usize::from(DISTANCES[symbol].0) + low(bits, extra);

            let (run_start, next) = (shift.wrapping_add(literal), literals(length_sum));
            let (run, at, length) = (next.wrapping_sub(literal), shift.wrapping_add(next), more + 3);
            if distance > at || at + length > ample {
                std::hint::cold_path();
                if distance > at || at + length > output.len() {
                    return (done, run_start);
                }
                output[run_start..at].copy_from_slice(&self.literals[literal..next]);
                for to in at..at + length {
                    output[to] = output[to - distance];
                }
            } else {
                for step in 0..STEPS {
                    copy(output, run_start + step * STEP, literal + step * STEP);
                }
                if run > STEPS * STEP {
                    std::hint::cold_path();
                    for done in (STEPS * STEP..run).step_by(STEP) {
                        copy(output, run_start + done, literal + done);
                    }
                }
                repeat(output, at, distance, length);
            }
            (literal, done) = (next, distance_sum);
            shift = shift.wrapping_add(more).wrapping_add(3);
        }
        let start = shift.wrapping_add(literal);
        let rest = &self.literals[literal..literals(lane.sum)];
        match output[start..].get_mut(..rest.len()) {
            Some(output) => {
                output.copy_from_slice(rest);
                (lane.sum, start + rest.len())
            }
            None => (done, start),
        }
    }
}

/// One lookup: `sum` and `bits` go on by its entry. Whether there was a code.
#[inline(always)]
fn look_up(
    entries: &[Entry; 4 * ENTRIES],
    literals_to: &mut [u8; LITERALS + 4 * STEP],
    words_to: &mut [Entry; WORDS],
    sum: &mut Entry,
    bits: &mut u64,
) -> bool {
    let entry = entries[(*bits >> (64 - LOOKAHEAD)) as usize + table(*sum) * ENTRIES];
    let (literal, word) = (literals(*sum), words(*sum));
    // Both are written whatever the entry is, and count only if the sum says so.
    literals_to[literal..literal + 2].copy_from_slice(&((entry >> 48) as u16).to_le_bytes());
    *sum = (*sum & COUNTS) + entry;
    words_to[word] = *sum;
    *bits <<= entry & 63;
    entry != 0
}

/// Repeat the `length` bytes that are `distance` before `at`, and up to [`STEP`] less one more.
#[inline(always)]
fn repeat(output: &mut [u8], at: usize, distance: usize, length: usize) {
    let load = |output: &[u8], at: usize| -> [u8; STEP] { output[at..at + STEP].try_into().unwrap() };
    let start = at - distance;
    if distance >= STEP {
        let bytes = load(output, start);
        output[at..at + STEP].copy_from_slice(&bytes);
        if length > STEP {
            std::hint::cold_path();
            for done in (STEP..length).step_by(STEP) {
                let bytes = load(output, start + done);
                output[at + done..at + done + STEP].copy_from_slice(&bytes);
            }
        }
    } else if distance == 1 {
        let bytes = [output[start]; STEP];
        for done in (0..length).step_by(STEP) {
            output[at + done..at + done + STEP].copy_from_slice(&bytes);
        }
    } else {
        std::hint::cold_path();
        for to in at..at + length {
            output[to] = output[to - distance];
        }
    }
}

/// The entry of a symbol whose code has `length` bits, of literals and lengths (0) or distances (1).
#[inline(always)]
fn entry(kind: usize, length: usize, symbol: usize) -> Entry {
    let length = length as Entry;
    match (kind, symbol) {
        (0, 0..=255) => length + LITERAL + ((symbol as Entry) << 48),
        (0, 257..=285) => {
            let extra = Entry::from(LEN_SYM_TO_LEN_EXTRA[symbol - 257]);
            let base = LEN_SYM_TO_LEN_BASE[symbol - 257] as Entry - 3;
            length + extra + WORD + TABLE + ((extra | base << 4) << 48)
        }
        (1, 0..=29) => {
            let extra = Entry::from(DIST_SYM_TO_DIST_EXTRA[symbol]);
            // Back to the first table.
            length + extra + WORD - TABLE + ((symbol as Entry) << 48)
        }
        _ => 0,
    }
}

/// Fill `SIZE` entries for each symbol. After a literal, any that the bits left hold a second one
/// for are of both.
fn fill<const SIZE: usize>(
    entries: &mut [Entry],
    kind: usize,
    length: usize,
    symbols: &[usize],
    seconds: &[Entry; ENTRIES],
) {
    // Those for the bits that an entry of this size has left.
    let seconds: &[Entry; SIZE] = seconds[SIZE..].first_chunk().unwrap();
    for (&symbol, entries) in symbols.iter().zip(entries.as_chunks_mut::<SIZE>().0) {
        let first = entry(kind, length, symbol);
        match kind == 0 && symbol < 256 {
            true => *entries = std::array::from_fn(|at| first + seconds[at]),
            false => *entries = [first; SIZE],
        }
    }
}

/// The mean over the symbols of a code of what `of` says for a symbol and the length of its code,
/// times `1 << 15`. One with a code of `n` bits comes about once in `2^n`.
fn mean(lengths: &[u8], of: impl Fn(usize, usize) -> usize) -> usize {
    let used = lengths.iter().enumerate().filter(|(_, &length)| length > 0);
    used.map(|(symbol, &length)| of(symbol, length.into()) << 15 >> length).sum()
}

/// What a distance's symbol stands for without its extra bits, and how many those are.
static DISTANCES: [(u16, u8); 32] = {
    let mut distances = [(0, 0); 32];
    let mut symbol = 0;
    while symbol < 30 {
        distances[symbol] = (DIST_SYM_TO_DIST_BASE[symbol], DIST_SYM_TO_DIST_EXTRA[symbol]);
        symbol += 1;
    }
    distances
};
