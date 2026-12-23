//! AC symbols looked up two at a time (polars-cv vendoring).
//!
//! Entropy decoding is most of a JPEG decode, and a symbol, its magnitude
//! bits included, is about five bits: two often fit in one lookahead. An
//! [`AcPairs`] table holds what a whole lookahead decodes to, so
//! `decode_mcu_block_fast` takes both in one step, with one shift of the bit
//! buffer and one branch.

use alloc::boxed::Box;

use crate::huffman::HUFF_LOOKAHEAD;

const LOOKAHEAD: u8 = HUFF_LOOKAHEAD;

/// The whole AC symbols, one or two, at the start of some lookahead bits: a
/// coefficient, two coefficients, or either an end of block alone or one
/// after a coefficient.
///
/// Positions are relative to the block's current zig-zag position. Without a
/// second coefficient `second` repeats `first`, so storing both needs no
/// branch; without any, they are zeros at the current position, where a
/// zeroed block has one already.
#[derive(Clone, Copy, Default)]
#[repr(C, align(8))]
pub(crate) struct AcPair {
    pub(crate) first:        i8,
    pub(crate) second:       i8,
    pub(crate) first_at:     u8,
    pub(crate) second_at:    u8,
    /// How far the position moves: past the last coefficient.
    pub(crate) advance:      u8,
    /// Bits of the leading coefficient, 0 if there is none.
    pub(crate) first_length: u8,
    /// Bits of all the symbols. 0 if there is no entry: the first symbol is
    /// not whole in the lookahead, is a run of 16 zeros, or is a value
    /// `HuffmanTable::ac_lookup` does not hold either.
    pub(crate) length:       u8,
    /// Whether the last symbol is an end of block.
    pub(crate) ends:         bool
}

/// The [`AcPair`] of every value of the next [`HUFF_LOOKAHEAD`] bits.
#[derive(Clone)]
pub(crate) struct AcPairs(pub(crate) [AcPair; 1 << LOOKAHEAD]);

enum Symbol {
    EndOfBlock,
    Coefficient { run: u8, value: i8 }
}

impl AcPairs {
    /// The image size from which the tables pay for themselves: building the
    /// usual two takes about 5 us, and they save about 0.4 ns a pixel.
    pub(crate) const WORTHWHILE_PIXELS: usize = 128 * 128;

    /// From `HuffmanTable::lookup`: the code each lookahead starts with, as
    /// its length above its symbol.
    pub(crate) fn new(lookup: &[i32; 1 << LOOKAHEAD]) -> Box<AcPairs> {
        // The symbol after the first `skip` bits of a lookahead, and its
        // length, if all of it is there.
        let symbol = |bits: usize, skip: u8| {
            let bits = (bits << skip) & ((1 << LOOKAHEAD) - 1);
            let code_length = (lookup[bits] >> LOOKAHEAD) as u8;
            let (run, size) = ((lookup[bits] >> 4) as u8 & 15, lookup[bits] as u8 & 15);
            let length = code_length + size;
            if code_length > LOOKAHEAD || skip + length > LOOKAHEAD || (run, size) == (15, 0) {
                return None;
            }
            if size == 0 {
                return Some((length, Symbol::EndOfBlock));
            }
            // A leading zero bit marks a negative value (HUFF_EXTEND).
            let mask = (1_i16 << size) - 1;
            let magnitude = (bits >> (LOOKAHEAD - length)) as i16 & mask;
            let value = if magnitude <= mask >> 1 { magnitude - mask } else { magnitude };
            Some((length, Symbol::Coefficient { run, value: i8::try_from(value).ok()? }))
        };

        let mut pairs = Box::new(AcPairs([AcPair::default(); 1 << LOOKAHEAD]));
        for (bits, pair) in pairs.0.iter_mut().enumerate() {
            match symbol(bits, 0) {
                None => continue,
                Some((length, Symbol::EndOfBlock)) => {
                    pair.length = length;
                    pair.ends = true;
                    continue;
                }
                Some((length, Symbol::Coefficient { run, value })) => {
                    (pair.first, pair.second) = (value, value);
                    (pair.first_at, pair.second_at) = (run, run);
                    pair.advance = run + 1;
                    (pair.first_length, pair.length) = (length, length);
                }
            }
            match symbol(bits, pair.length) {
                None => {}
                Some((length, Symbol::EndOfBlock)) => {
                    pair.length += length;
                    pair.ends = true;
                }
                Some((length, Symbol::Coefficient { run, value })) => {
                    pair.second = value;
                    pair.second_at = pair.advance + run;
                    pair.advance = pair.second_at + 1;
                    pair.length += length;
                }
            }
        }
        pairs
    }
}
