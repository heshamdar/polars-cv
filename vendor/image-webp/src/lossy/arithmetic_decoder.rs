use crate::decoder::DecodingError;

use super::common::*;
use super::MacroBlock;

#[must_use]
#[repr(transparent)]
pub(crate) struct BitResult<T> {
    value_if_not_past_eof: T,
}

#[must_use]
pub(crate) struct BitResultAccumulator;

impl<T> BitResult<T> {
    const fn ok(value: T) -> Self {
        Self {
            value_if_not_past_eof: value,
        }
    }

    /// Instead of checking this result now, accumulate the burden of checking
    /// into an accumulator. This accumulator must be checked in the end.
    #[inline(always)]
    pub(crate) fn or_accumulate(self, acc: &mut BitResultAccumulator) -> T {
        let _ = acc;
        self.value_if_not_past_eof
    }
}

#[cfg_attr(test, derive(Debug))]
pub(crate) struct ArithmeticDecoder {
    /// The data and, for the loads at its end, `PADDING` zeros or more.
    pub(super) chunks: Box<[[u8; 4]]>,
    /// The length of the data in bits.
    end: usize,
    /// From how many bits on the data are to be read by a `Reader` that watches
    /// for their end.
    pub(super) unwatched: usize,
    pub(super) state: State,
    past_eof: bool,
}

/// The probabilities of a plane's tokens, by the position of the coefficient
/// (and not by its band) and by context.
pub(crate) type TokenProbs = [[[Prob; NUM_DCT_TOKENS - 1]; 3]; 16];

/// The probabilities in a macroblock's header that differ between images.
#[derive(Clone, Copy)]
pub(crate) struct HeaderProbs {
    /// Those of the segment's number, if there is one.
    pub(crate) segment: Option<[Prob; 3]>,
    /// That of the flag that no coefficients follow, if there is one.
    pub(crate) skip_false: Option<Prob>,
}

/// How far a partition is read. `value` and `range` are those of section 7.3,
/// but `range` is not moved up to 128..=255 after a bit: it stays where its
/// bits stand in `value`, and what is added to it moves down instead. Each bit
/// waits for the range the last one left, and this way finding out how far to
/// move runs beside the multiplication and not after it.
#[cfg_attr(test, derive(Debug))]
#[derive(Clone, Copy)]
pub(super) struct State {
    /// The number of bytes loaded into `value`.
    pub(super) index: usize,
    /// Less than `range` (but see `init`). Its data reach down to bit 0.
    pub(super) value: u64,
    /// Eight bits from the highest one set, and zeros below them.
    pub(super) range: u64,
}

impl State {
    /// The number of bits of data that lie above the eight of the range.
    #[inline(always)]
    pub(super) fn consumed(&self) -> usize {
        8 * self.index + self.range.leading_zeros() as usize - 64
    }
}

impl ArithmeticDecoder {
    /// A load of 8 bytes that holds any of the data is whole.
    const PADDING: usize = 7;

    pub(crate) fn new() -> ArithmeticDecoder {
        ArithmeticDecoder {
            chunks: Box::new([]),
            end: 0,
            unwatched: 0,
            state: State {
                index: 1,
                value: 0,
                range: 255,
            },
            past_eof: true,
        }
    }

    /// The number of chunks that hold `len` bytes and the padding.
    pub(crate) const fn chunks_for(len: usize) -> usize {
        (len + Self::PADDING).div_ceil(4)
    }

    /// Starts on the first `len` bytes of `buf`, whose others are zero.
    pub(crate) fn init(&mut self, mut buf: Vec<[u8; 4]>, len: usize) -> Result<(), DecodingError> {
        if len > 4 * buf.len() {
            return Err(DecodingError::NotEnoughInitData);
        }
        buf.resize(Self::chunks_for(len), [0; 4]);
        let first = buf[0];
        let state = if len < 4 {
            State {
                index: 1,
                value: first[0].into(),
                range: 255,
            }
        } else {
            State {
                index: 4,
                value: u32::from_be_bytes(first).into(),
                range: 255 << 24,
            }
        };
        // No encoder starts on this byte: it is not below the range, nor is the
        // value ever after, until its highest bits are lost in a shift. Only
        // where the bits are loaded as they always were does that not change
        // what such data decode to.
        let is_out_of_range = first[0] == 255;
        *self = Self {
            end: 8 * len,
            unwatched: if is_out_of_range { 0 } else { 8 * len + 1 },
            state,
            chunks: buf.into_boxed_slice(),
            past_eof: false,
        };
        Ok(())
    }

    /// Start a span of reading operations from the buffer, without stopping
    /// when the buffer runs out. For all valid webp images, the buffer will not
    /// run out prematurely. Conversely if the buffer ends early, the webp image
    /// cannot be correctly decoded and any intermediate results need to be
    /// discarded anyway.
    ///
    /// Each call to `start_accumulated_result` must be followed by a call to
    /// `check` on the *same* `ArithmeticDecoder`.
    #[inline(always)]
    pub(crate) fn start_accumulated_result(&mut self) -> BitResultAccumulator {
        BitResultAccumulator
    }

    /// Check that the read operations done so far were all valid.
    #[inline(always)]
    pub(crate) fn check<T>(
        &self,
        acc: BitResultAccumulator,
        value_if_not_past_eof: T,
    ) -> Result<T, DecodingError> {
        // The accumulator does not store any state because doing so is
        // too computationally expensive. Passing it around is a bit of
        // formality (that is optimized out) to ensure we call `check` .
        // Instead we check whether we have read past the end of the file.
        let BitResultAccumulator = acc;

        if self.past_eof {
            Err(DecodingError::BitStreamError)
        } else {
            Ok(value_if_not_past_eof)
        }
    }

    pub(crate) fn read_bool(&mut self, probability: u8) -> BitResult<bool> {
        self.read_at_end(|r| r.read_bit(probability))
    }

    pub(crate) fn read_flag(&mut self) -> BitResult<bool> {
        self.read_bool(128)
    }

    pub(crate) fn read_literal(&mut self, n: u8) -> BitResult<u8> {
        self.read_at_end(|r| r.read_literal(n))
    }

    pub(crate) fn read_optional_signed_value(&mut self, n: u8) -> BitResult<i32> {
        self.read_at_end(|r| {
            if !r.read_bit(128) {
                // We should not read further bits if the flag is not set.
                return 0;
            }
            let magnitude = i32::from(r.read_literal(n));
            if r.read_bit(128) {
                -magnitude
            } else {
                magnitude
            }
        })
    }

    // A macroblock's modes and its coefficients are read as if the data
    // had no end, which is looked at afterwards: for normal-sized images, the
    // vast majority of them are far from it. Those that may have met it are
    // read again.

    /// See [`Reader::read_macroblock_header`].
    #[cfg_attr(not(target_arch = "x86_64"), inline)]
    #[cfg_attr(target_arch = "x86_64", inline(always))]
    pub(crate) fn read_macroblock_header(
        &mut self,
        probs: HeaderProbs,
        above: [IntraMode; 4],
        left: [IntraMode; 4],
    ) -> BitResult<(MacroBlock, [IntraMode; 4])> {
        let mut reader = self.reader::<false>();
        let read = reader.read_macroblock_header(probs, above, left);
        let state = reader.state;
        if state.consumed() >= self.unwatched {
            return self.read_at_end(|r| r.read_macroblock_header(probs, above, left));
        }
        self.state = state;
        BitResult::ok(read)
    }

    /// See [`Reader::read_residue`].
    #[cfg_attr(not(target_arch = "x86_64"), inline)]
    #[cfg_attr(target_arch = "x86_64", inline(always))]
    pub(crate) fn read_residue(
        &mut self,
        blocks: &mut [i32; 384],
        mut y2: Option<&mut [i32; 16]>,
        probs: &[TokenProbs; 4],
        quantizers: [[i32; 2]; 3],
        contexts: [[u8; 9]; 2],
    ) -> BitResult<(u32, [[u8; 9]; 2])> {
        let mut reader = self.reader::<false>();
        let read = reader.read_residue(blocks, y2.as_deref_mut(), probs, quantizers, contexts);
        let state = reader.state;
        if state.consumed() >= self.unwatched {
            return self.read_at_end(|r| {
                // Data that are out of range may have been read differently.
                blocks.fill(0);
                if let Some(y2) = y2.as_deref_mut() {
                    y2.fill(0);
                }
                r.read_residue(blocks, y2, probs, quantizers, contexts)
            });
        }
        self.state = state;
        BitResult::ok(read)
    }

    #[inline(always)]
    fn reader<const AT_END: bool>(&self) -> Reader<'_, AT_END> {
        Reader {
            data: self.chunks.as_flattened(),
            state: self.state,
            end: self.end,
            past_eof: self.past_eof,
        }
    }

    #[inline(never)]
    fn read_at_end<T>(&mut self, read: impl FnOnce(&mut Reader<'_, true>) -> T) -> BitResult<T> {
        let mut reader = self.reader();
        let value = read(&mut reader);
        (self.state, self.past_eof) = (reader.state, reader.past_eof);
        BitResult::ok(value)
    }
}

/// Reads symbols from a copy of the state, which stays in registers.
struct Reader<'a, const AT_END: bool> {
    data: &'a [u8],
    state: State,
    end: usize,
    /// Whether a bit was read past the end, if `AT_END`.
    past_eof: bool,
}

impl<const AT_END: bool> Reader<'_, AT_END> {
    /// Loads data for `bits` bits, 4 at most, if there may be too few.
    #[inline(always)]
    fn prepare(&mut self, bits: u32) {
        // A bit moves the range down by 7 at most, from 41 or more after a load.
        debug_assert!(bits <= 4);
        if !AT_END && self.state.range < 1 << (7 * bits) {
            let state = &mut self.state;
            let room = (state.range.leading_zeros() & !7) - 8;
            let next = self.data.get(state.index..state.index + 8);
            // Past the padding too, all is zero.
            let next = next.map_or(0, |next| u64::from_be_bytes(next.try_into().unwrap()));
            state.value = (state.value << room) | (next >> (64 - room));
            state.range <<= room;
            state.index += room as usize / 8;
        }
    }

    /// Loads data for the next bit alone, 4 bytes of a whole chunk or 1 byte.
    fn watch_end(&mut self) {
        // libwebp seems to (sometimes?) allow bitstreams that read one byte
        // past the end. This replicates that logic.
        self.past_eof |= self.state.consumed() > self.end;
        let state = &mut self.state;
        if state.range < 1 << 7 {
            let is_whole = state.index < self.end / 32 * 4;
            for _ in 0..if is_whole { 4 } else { 1 } {
                let next = self.data.get(state.index).copied().unwrap_or_default();
                state.value = (state.value << 8) | u64::from(next);
                state.range <<= 8;
                state.index += 1;
            }
        }
    }

    /// The part of the range that stands for a zero bit:
    /// `1 + (((range - 1) * probability) >> 8)`, which is
    /// `(range * probability + 256 - probability) >> 8`, all of it as far up as
    /// the range is.
    #[inline(always)]
    fn split(&mut self, probability: Prob) -> u64 {
        if AT_END {
            self.watch_end();
        }
        let range = self.state.range;
        debug_assert!((1 << 7..1 << 56).contains(&range));
        let shift = range.leading_zeros();
        let probability = u64::from(probability);
        // Both are moved to where the range's bits are, the first by rotations
        // as a shift would need the bits below the range counted first.
        let rounding = (256 - probability).rotate_right(8).rotate_right(shift);
        let bits_in_use = ((-1_i64 << 56) >> shift) as u64;
        ((range * probability + rounding) >> 8) & bits_in_use
    }

    // For a bit that the code branches on, `split`, a branch on `is_above`, and
    // `take_above` or `take_below` in its two arms: the next range is then a
    // prediction and not a selection that waits for `value`.

    /// Whether the bit is a one.
    #[inline(always)]
    fn is_above(&self, split: u64) -> bool {
        self.state.value >= split
    }

    #[inline(always)]
    fn take_above(&mut self, split: u64) {
        self.state.value -= split;
        self.state.range -= split;
    }

    #[inline(always)]
    fn take_below(&mut self, split: u64) {
        self.state.range = split;
    }

    /// A bit that goes into a number, for which nothing need be predicted.
    #[inline(always)]
    fn select_bit(&mut self, probability: Prob) -> bool {
        let split = self.split(probability);
        let State { value, range, .. } = self.state;
        let bit = value >= split;
        self.state.value = if bit { value - split } else { value };
        self.state.range = if bit { range - split } else { split };
        bit
    }

    #[inline(always)]
    fn read_bit(&mut self, probability: Prob) -> bool {
        self.prepare(1);
        self.select_bit(probability)
    }

    #[inline(always)]
    fn read_literal(&mut self, n: u8) -> u8 {
        (0..n).fold(0, |v, _| (v << 1) + u8::from(self.read_bit(128)))
    }

    /// The coefficients of a macroblock, times their quantizers: those of the
    /// Y2 block, if there is one, of the Y ones and of the chroma. `contexts`
    /// are, for the blocks above and to the left, whether they have any. Gives
    /// these for the macroblock, and a bit for each of the 24 `blocks`.
    #[inline(always)]
    fn read_residue(
        &mut self,
        blocks: &mut [i32; 384],
        y2: Option<&mut [i32; 16]>,
        probs: &[TokenProbs; 4],
        [y2_quantizers, y_quantizers, uv_quantizers]: [[i32; 2]; 3],
        [mut above, mut left]: [[u8; 9]; 2],
    ) -> (u32, [[u8; 9]; 2]) {
        let mut plane = Plane::YCoeff0;
        if let Some(y2) = y2 {
            let (a, l) = (&mut above[0], &mut left[0]);
            let context = usize::from(*a + *l);
            let probs = &probs[Plane::Y2 as usize];
            let read = self.read_coefficients(y2, probs, 0, context, y2_quantizers);
            (*a, *l) = (read.into(), read.into());
            plane = Plane::YCoeff1;
        }
        let first_coeff = usize::from(plane == Plane::YCoeff1);
        let mut has_coefficients = 0;
        for (k, block) in blocks.chunks_exact_mut(16).enumerate() {
            // Where the contexts of a block are: after that of Y2 there are
            // four for luma and two each for the chroma planes.
            let (x, y, probs, first_coeff, quantizers) = if k < 16 {
                let probs = &probs[plane as usize];
                (1 + k % 4, 1 + k / 4, probs, first_coeff, y_quantizers)
            } else {
                let first = 5 + (k - 16) / 4 * 2;
                let probs = &probs[Plane::Chroma as usize];
                (first + k % 2, first + k / 2 % 2, probs, 0, uv_quantizers)
            };
            let context = usize::from(above[x] + left[y]);
            let block = block.try_into().unwrap();
            let read = self.read_coefficients(block, probs, first_coeff, context, quantizers);
            (above[x], left[y]) = (read.into(), read.into());
            has_coefficients |= u32::from(read) << k;
        }
        (has_coefficients, [above, left])
    }

    /// The tokens of section 13, without the token tree: the branches of
    /// `DCT_TOKEN_TREE` are the branches here, so that each is predicted from
    /// its own history.
    #[inline(always)]
    fn read_coefficients(
        &mut self,
        block: &mut [i32; 16],
        probs: &TokenProbs,
        first_coeff: usize,
        complexity: usize,
        [dcq, acq]: [i32; 2],
    ) -> bool {
        let mut i = first_coeff;
        let mut nodes = &probs[i][complexity];
        loop {
            // The next three bits and a sign.
            self.prepare(4);
            let end = self.split(nodes[0]);
            if !self.is_above(end) {
                // Nothing is read after the last token: its branch is taken
                // once a block.
                self.take_below(end);
                return i > first_coeff;
            }
            self.take_above(end);
            loop {
                let zero = self.split(nodes[1]);
                if self.is_above(zero) {
                    self.take_above(zero);
                    break;
                }
                self.take_below(zero);
                i += 1;
                if i == 16 {
                    return true;
                }
                nodes = &probs[i][0];
                self.prepare(3);
            }
            let one = self.split(nodes[2]);
            let (value, complexity) = if self.is_above(one) {
                self.take_above(one);
                (self.read_large_value(nodes), 2)
            } else {
                self.take_below(one);
                (1, 1)
            };
            let value = if self.select_bit(128) { -value } else { value };
            block[usize::from(ZIGZAG[i])] = value * if i > 0 { acq } else { dcq };
            i += 1;
            if i == 16 {
                return true;
            }
            nodes = &probs[i][complexity];
        }
    }

    /// The magnitude of a coefficient above 1, with data for a sign after it.
    #[inline(always)]
    fn read_large_value(&mut self, nodes: &[Prob; NUM_DCT_TOKENS - 1]) -> i32 {
        self.prepare(4);
        let category = self.split(nodes[3]);
        if !self.is_above(category) {
            self.take_below(category);
            let two = self.split(nodes[4]);
            if !self.is_above(two) {
                self.take_below(two);
                return 2;
            }
            self.take_above(two);
            return 3 + i32::from(self.select_bit(nodes[5]));
        }
        self.take_above(category);
        let category = if self.select_bit(nodes[6]) {
            let high = usize::from(self.select_bit(nodes[8]));
            2 + 2 * high + usize::from(self.select_bit(nodes[9 + high]))
        } else {
            usize::from(self.select_bit(nodes[7]))
        };
        let mut extra = 0;
        for &prob in PROB_DCT_CAT[category].iter().take_while(|&&prob| prob != 0) {
            self.prepare(2);
            extra = 2 * extra + i32::from(self.select_bit(prob));
        }
        i32::from(DCT_CAT_BASE[category]) + extra
    }

    /// The modes of a macroblock, and those of its four right subblocks, from
    /// those of the subblocks above and to the left. The trees of section 11.2
    /// to 11.4 are the branches here.
    #[inline(always)]
    fn read_macroblock_header(
        &mut self,
        probs: HeaderProbs,
        mut above: [IntraMode; 4],
        mut left: [IntraMode; 4],
    ) -> (MacroBlock, [IntraMode; 4]) {
        let mut mb = MacroBlock::default();
        if let Some(probs) = probs.segment {
            let high = self.read_bit(probs[0]);
            mb.segmentid =
                2 * u8::from(high) + u8::from(self.read_bit(probs[1 + usize::from(high)]));
        }
        mb.coeffs_skipped = probs.skip_false.is_some_and(|prob| self.read_bit(prob));

        let [p0, p1, p2, p3] = KEYFRAME_YMODE_PROBS;
        mb.luma_mode = if !self.branch(p0) {
            LumaMode::B
        } else if !self.branch(p1) {
            if self.read_bit(p2) {
                LumaMode::V
            } else {
                LumaMode::DC
            }
        } else if self.read_bit(p3) {
            LumaMode::TM
        } else {
            LumaMode::H
        };
        match mb.luma_mode.into_intra() {
            // `LumaMode::B` - This is predicted individually
            None => {
                for (row, left) in mb.bpred.chunks_exact_mut(4).zip(&mut left) {
                    for (mode, above) in row.iter_mut().zip(&mut above) {
                        let probs = &KEYFRAME_BPRED_MODE_PROBS[*above as usize][*left as usize];
                        *mode = self.read_subblock_mode(probs);
                        (*above, *left) = (*mode, *mode);
                    }
                }
            }
            Some(mode) => {
                mb.bpred[12..].fill(mode);
                left = [mode; 4];
            }
        }

        let [p0, p1, p2] = KEYFRAME_UV_MODE_PROBS;
        mb.chroma_mode = if !self.branch(p0) {
            ChromaMode::DC
        } else if !self.branch(p1) {
            ChromaMode::V
        } else if self.read_bit(p2) {
            ChromaMode::TM
        } else {
            ChromaMode::H
        };
        (mb, left)
    }

    #[inline(always)]
    fn read_subblock_mode(&mut self, probs: &[Prob; 9]) -> IntraMode {
        if !self.branch(probs[0]) {
            IntraMode::DC
        } else if !self.branch(probs[1]) {
            IntraMode::TM
        } else if !self.branch(probs[2]) {
            IntraMode::VE
        } else if !self.branch(probs[3]) {
            if !self.branch(probs[4]) {
                IntraMode::HE
            } else if !self.branch(probs[5]) {
                IntraMode::RD
            } else {
                IntraMode::VR
            }
        } else if !self.branch(probs[6]) {
            IntraMode::LD
        } else if !self.branch(probs[7]) {
            IntraMode::VL
        } else if !self.branch(probs[8]) {
            IntraMode::HD
        } else {
            IntraMode::HU
        }
    }

    /// Whether a bit of a mode is a one, for the code to branch on.
    #[inline(always)]
    fn branch(&mut self, probability: Prob) -> bool {
        self.prepare(1);
        let split = self.split(probability);
        if self.is_above(split) {
            self.take_above(split);
            true
        } else {
            self.take_below(split);
            false
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_arithmetic_decoder_hello_short() {
        let mut decoder = ArithmeticDecoder::new();
        let data = b"hel";
        let size = data.len();
        let mut buf = vec![[0u8; 4]; 1];
        buf.as_mut_slice().as_flattened_mut()[..size].copy_from_slice(&data[..]);
        decoder.init(buf, size).unwrap();
        let mut res = decoder.start_accumulated_result();
        assert_eq!(false, decoder.read_flag().or_accumulate(&mut res));
        assert_eq!(true, decoder.read_bool(10).or_accumulate(&mut res));
        assert_eq!(false, decoder.read_bool(250).or_accumulate(&mut res));
        assert_eq!(1, decoder.read_literal(1).or_accumulate(&mut res));
        assert_eq!(5, decoder.read_literal(3).or_accumulate(&mut res));
        assert_eq!(64, decoder.read_literal(8).or_accumulate(&mut res));
        assert_eq!(185, decoder.read_literal(8).or_accumulate(&mut res));
        decoder.check(res, ()).unwrap();
    }

    #[test]
    fn test_arithmetic_decoder_hello_long() {
        let mut decoder = ArithmeticDecoder::new();
        let data = b"hello world";
        let size = data.len();
        let mut buf = vec![[0u8; 4]; (size + 3) / 4];
        buf.as_mut_slice().as_flattened_mut()[..size].copy_from_slice(&data[..]);
        decoder.init(buf, size).unwrap();
        let mut res = decoder.start_accumulated_result();
        assert_eq!(false, decoder.read_flag().or_accumulate(&mut res));
        assert_eq!(true, decoder.read_bool(10).or_accumulate(&mut res));
        assert_eq!(false, decoder.read_bool(250).or_accumulate(&mut res));
        assert_eq!(1, decoder.read_literal(1).or_accumulate(&mut res));
        assert_eq!(5, decoder.read_literal(3).or_accumulate(&mut res));
        assert_eq!(64, decoder.read_literal(8).or_accumulate(&mut res));
        assert_eq!(185, decoder.read_literal(8).or_accumulate(&mut res));
        assert_eq!(31, decoder.read_literal(8).or_accumulate(&mut res));
        decoder.check(res, ()).unwrap();
    }

    #[test]
    fn test_arithmetic_decoder_uninit() {
        let mut decoder = ArithmeticDecoder::new();
        let mut res = decoder.start_accumulated_result();
        let _ = decoder.read_flag().or_accumulate(&mut res);
        let result = decoder.check(res, ());
        assert!(result.is_err());
    }
}
