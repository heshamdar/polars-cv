/*
 * Copyright (c) 2023.
 *
 * This software is free software;
 *
 * You can redistribute it or modify it under terms of the MIT, Apache License or Zlib license
 */

//! This file contains a single struct `HuffmanTable` that
//! stores Huffman tables needed during `BitStream` decoding.
#![allow(clippy::similar_names, clippy::module_name_repetitions)]

use alloc::boxed::Box;
use alloc::string::ToString;
use alloc::sync::Arc;

use crate::ac_pairs::AcPairs;
use crate::errors::DecodeErrors;

/// Determines how many bits of lookahead we have for our bitstream decoder.
pub const HUFF_LOOKAHEAD: u8 = 10;

/// A struct which contains necessary tables for decoding a JPEG
/// huffman encoded bitstream
#[derive(Clone)]
pub struct HuffmanTable {
    // element `[0]` of each array is unused
    /// largest code of length k
    pub(crate) maxcode: [i32; 18],
    /// offset for codes of length k
    /// Answers the question, where do code-lengths of length k end
    /// Element 0 is unused
    pub(crate) offset:  [i32; 18],
    /// lookup table for fast decoding
    ///
    /// top  bits above HUFF_LOOKAHEAD contain the code length.
    ///
    /// Lower (8) bits contain the symbol in order of increasing code length.
    pub(crate) lookup:  [i32; 1 << HUFF_LOOKAHEAD],

    /// A table which can be used to decode small AC coefficients and
    /// do an equivalent of receive_extend
    pub(crate) ac_lookup: Option<[i16; 1 << HUFF_LOOKAHEAD]>,

    /// `ac_lookup` for two symbols at a time, once
    /// `JpegDecoder::build_ac_pairs` has seen a scan worth building it for
    /// (polars-cv vendoring).
    pub(crate) ac_pairs: Option<Box<AcPairs>>,

    /// Directly represent contents of a JPEG DHT marker
    ///
    /// \# number of symbols with codes of length `k` bits
    // bits[0] is unused
    /// Symbols in order of increasing code length
    pub(crate) values: [u8; 256],

    /// With `values`, all that the table is made of (polars-cv vendoring).
    pub(crate) definition: Definition
}

/// What [`HuffmanTable::shared`] tells tables apart by, besides their values
/// (polars-cv vendoring).
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct Definition {
    codes: [u8; 17],
    is_dc: bool,
    dc_symbol_limit: u8
}

#[cfg(feature = "std")]
std::thread_local! {
    /// The tables of the last files (polars-cv vendoring).
    static RECENT: core::cell::RefCell<alloc::collections::VecDeque<Arc<HuffmanTable>>> =
        const { core::cell::RefCell::new(alloc::collections::VecDeque::new()) };
}

impl HuffmanTable {
    pub fn new(
        codes: &[u8; 17], values: [u8; 256], is_dc: bool, is_progressive: bool
    ) -> Result<HuffmanTable, DecodeErrors> {
        Self::new_with_dc_symbol_limit(codes, values, is_dc, is_progressive, 15)
    }

    pub(crate) fn validate_dc_symbol_limit(&self, limit: u8) -> Result<(), DecodeErrors> {
        if self.values.iter().any(|&symbol| symbol > limit) {
            return Err(DecodeErrors::HuffmanDecode("Bad Huffman Table".to_string()));
        }
        Ok(())
    }

    /// The table of a DHT segment: one of the last files' if that is the same.
    /// Most files have the four tables of the standard's Annex K, and building
    /// those takes most of the time their headers do (polars-cv vendoring).
    pub(crate) fn shared(
        codes: &[u8; 17], values: [u8; 256], is_dc: bool, dc_symbol_limit: u8
    ) -> Result<Arc<HuffmanTable>, DecodeErrors> {
        let build =
            || Self::new_with_dc_symbol_limit(codes, values, is_dc, false, dc_symbol_limit);
        #[cfg(feature = "std")]
        return RECENT.with_borrow_mut(|recent| {
            /// Two files' worth.
            const KEPT: usize = 8;
            let definition = Definition { codes: *codes, is_dc, dc_symbol_limit };
            let same = |table: &&Arc<HuffmanTable>| {
                table.definition == definition && table.values == values
            };
            if let Some(table) = recent.iter().find(same) {
                return Ok(Arc::clone(table));
            }
            let table = Arc::new(build()?);
            recent.truncate(KEPT - 1);
            recent.push_front(Arc::clone(&table));
            Ok(table)
        });
        #[cfg(not(feature = "std"))]
        build().map(Arc::new)
    }

    fn new_with_dc_symbol_limit(
        codes: &[u8; 17], values: [u8; 256], is_dc: bool, is_progressive: bool,
        dc_symbol_limit: u8
    ) -> Result<HuffmanTable, DecodeErrors> {
        let too_long_code = (i32::from(HUFF_LOOKAHEAD) + 1) << HUFF_LOOKAHEAD;
        let mut p = HuffmanTable {
            maxcode: [0; 18],
            offset: [0; 18],
            lookup: [too_long_code; 1 << HUFF_LOOKAHEAD],
            values,
            ac_lookup: None,
            ac_pairs: None,
            definition: Definition { codes: *codes, is_dc, dc_symbol_limit }
        };

        p.make_derived_table(is_dc, is_progressive, codes, dc_symbol_limit)?;

        Ok(p)
    }

    /// Create a new huffman tables with values that aren't fixed
    /// used by fill_mjpeg_tables
    pub fn new_unfilled(
        codes: &[u8; 17], values: &[u8], is_dc: bool, is_progressive: bool
    ) -> Result<HuffmanTable, DecodeErrors> {
        let mut buf = [0; 256];
        buf[..values.len()].copy_from_slice(values);
        HuffmanTable::new(codes, buf, is_dc, is_progressive)
    }

    /// Compute derived values for a Huffman table
    ///
    /// This routine performs some validation checks on the table
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        clippy::cast_sign_loss,
        clippy::too_many_lines,
        clippy::needless_range_loop,
        clippy::explicit_counter_loop,
    )]
    fn make_derived_table(
        &mut self, is_dc: bool, _is_progressive: bool, bits: &[u8; 17], dc_symbol_limit: u8
    ) -> Result<(), DecodeErrors> {
        // build a list of code size
        let mut huff_size = [0; 257];
        // Huffman code lengths
        let mut huff_code: [u32; 257] = [0; 257];
        // figure C.1 make table of Huffman code length for each symbol
        let mut p = 0;

        for l in 1..=16 {
            let mut i = i32::from(bits[l]);
            // table overrun is checked before ,so we dont need to check
            while i != 0 {
                huff_size[p] = l as u8;
                p += 1;
                i -= 1;
            }
        }

        huff_size[p] = 0;

        let num_symbols = p;
        // Generate the codes themselves
        // We also validate that the counts represent a legal Huffman code tree
        let mut code = 0;
        let mut si = i32::from(huff_size[0]);

        p = 0;

        while huff_size[p] != 0 {
            while i32::from(huff_size[p]) == si {
                huff_code[p] = code;
                code += 1;
                p += 1;
            }
            // maximum code of length si, pre-shifted by 16-k bits
            self.maxcode[si as usize] = (code << (16 - si)) as i32;
            // code is now 1 more than the last code used for code-length si; but
            // it must still fit in si bits, since no code is allowed to be all ones.
            if (code as i32) >= (1 << si) {
                return Err(DecodeErrors::HuffmanDecode("Bad Huffman Table".to_string()));
            }

            code <<= 1;
            si += 1;
        }

        // Figure F.15 generate decoding tables for bit-sequential decoding
        p = 0;

        for l in 0..=16 {
            if bits[l] == 0 {
                // -1 if no codes of this length
                self.maxcode[l] = -1;
            } else {
                // offset[l]=codes[index of 1st symbol of code length l
                // minus minimum code of length l]
                self.offset[l] = (p as i32) - (huff_code[p]) as i32;
                p += usize::from(bits[l]);
            }
        }

        self.offset[17] = 0;
        // we ensure that decode terminates
        self.maxcode[17] = 0x000F_FFFF;

        /*
         * Compute lookahead tables to speed up decoding.
         * First we set all the table entries to 0(left justified), indicating "too long";
         * (Note too long was set during initialization)
         * then we iterate through the Huffman codes that are short enough and
         * fill in all the entries that correspond to bit sequences starting
         * with that code.
         */

        p = 0;

        for l in 1..=HUFF_LOOKAHEAD {
            for _ in 1..=i32::from(bits[usize::from(l)]) {
                // l -> Current code length,
                // p => Its index in self.code and self.values
                // Generate left justified code followed by all possible bit sequences
                let mut look_bits = (huff_code[p] as usize) << (HUFF_LOOKAHEAD - l);

                for _ in 0..1 << (HUFF_LOOKAHEAD - l) {
                    self.lookup[look_bits] =
                        (i32::from(l) << HUFF_LOOKAHEAD) | i32::from(self.values[p]);
                    look_bits += 1;
                }

                p += 1;
            }
        }
        // build an ac table that does an equivalent of decode and receive_extend
        if !is_dc {
            // build a table that decodes both magnitude and value of small ACs in
            // one go.
            let mut fast_ac = [0; 1 << HUFF_LOOKAHEAD];

            // polars-cv vendoring: a run of entries at a time, code by code and
            // magnitude by magnitude, not entry by entry.
            for i in 0..num_symbols {
                let size = huff_size[i];
                let run = i16::from(self.values[i] >> 4);
                let mag_bits = self.values[i] & 15;
                let len = size + mag_bits;
                if mag_bits == 0 || len > HUFF_LOOKAHEAD {
                    continue;
                }
                let first = (huff_code[i] as usize) << (HUFF_LOOKAHEAD - size);
                let same = 1 << (HUFF_LOOKAHEAD - len);
                let entries = fast_ac[first..].chunks_exact_mut(same);
                for (magnitude, entries) in (0..1_i16 << mag_bits).zip(entries) {
                    // receive_extend: a leading zero bit marks a negative value
                    let k = if magnitude < 1 << (mag_bits - 1) {
                        magnitude - (1 << mag_bits) + 1
                    } else {
                        magnitude
                    };
                    // if result is small enough fit into fast ac table
                    if (-128..=127).contains(&k) {
                        entries.fill((k << 8) + (run << 4) + i16::from(len));
                    }
                }
            }
            self.ac_lookup = Some(fast_ac);
        }

        // Validate symbols as being reasonable
        // For AC tables, we make no check, but accept all byte values 0..255
        // For DC tables, we require symbols to be in range 0..15
        if is_dc {
            for i in 0..num_symbols {
                let sym = self.values[i];

                if sym > dc_symbol_limit {
                    return Err(DecodeErrors::HuffmanDecode("Bad Huffman Table".to_string()));
                }
            }
        }

        Ok(())
    }
}
