//! The coefficients of a macroblock, read without branching on what a bit is.
//!
//! What the bits of a token are can hardly be guessed. The portable reader branches on each of them,
//! and spends half of its time on wrong guesses. Here all bits are read by the same loop. A step of it
//! splits the range and picks, by conditional moves, the part that the bit stands for and the *node*
//! that it leads to: a place in the token tree (section 13) of one coefficient, with the probability of
//! the next bit. Such a step takes longer than a branch that was guessed right, but the loop only ends
//! with the block, or at a level that there are no nodes for.
use std::hint::select_unpredictable;

use super::super::arithmetic_decoder::{ArithmeticDecoder, State, TokenProbs};
use super::super::common::*;

/// The levels of a macroblock, which are its coefficients before they are multiplied by the quantizers:
/// those of the blocks of luma and of the two chroma planes, and those of the Y2 block.
pub(super) type Levels = [[i16; 16]; 25];

/// The largest level that there are nodes for.
pub(super) const MAX_LEVEL: i16 = 10;

/// Where a bit leads to, all in one word:
/// * bits 0..8: the probability of the node there, and 56..64: 256 less that;
/// * bits 12..24: the node;
/// * bits 32..48: the level that the bit ended, or 0;
/// * bits 48..52: where that is to be written. If no level ended, a place that is still 0;
/// * [`STOP`], [`LARGE`] and [`READ`].
type Step = u64;

/// To no node: the block has ended, or a [`LARGE`] level follows.
const STOP: Step = 1 << 31;
/// A level above [`MAX_LEVEL`] follows. In place of a level is the coefficient, times 3, plus its
/// context.
const LARGE: Step = 1 << 30;
/// The block has ended, and any level was read, be it a 0.
const READ: Step = 1 << 25;

/// The nodes for an image's token probabilities.
pub(super) struct Nodes {
    /// What a zero and a one lead to.
    steps: Box<[[Step; 2]; 4096]>,
    /// The first node of a block, by plane and context.
    first: [[Step; 4]; 4],
    /// The node after a [`LARGE`] level, by plane and coefficient.
    after_large: [[Step; 16]; 4],
}

/// The question that the bit of a node answers. A coefficient has the first eight for each context, and
/// their numbers are those of their probabilities.
#[derive(Clone, Copy)]
enum Question {
    GoesOn,
    IsNotZero,
    IsAboveOne,
    IsAboveFour,
    IsAboveTwo,
    IsFour,
    IsAboveTen,
    IsAboveSix,
    IsSix = 24,
    IsAboveEight,
    IsEight,
    IsTen,
    /// Of the level 1. The nodes of the others follow.
    IsNegative,
}

/// The nodes of a coefficient.
const NODES: usize = 40;

fn step(node: usize, prob: Prob, i: usize, level: i16) -> Step {
    // A probability of 0 splits the range as 1 does.
    let prob = u64::from(prob.max(1));
    (256 - prob) << 56
        | u64::from(ZIGZAG[i]) << 48
        | u64::from(level as u16) << 32
        | (node as u64) << 12
        | prob
}

impl Nodes {
    pub(super) fn new(probs: &[TokenProbs; 4]) -> Self {
        use Question::*;
        let mut nodes = Self {
            steps: vec![[0; 2]; 4096].into_boxed_slice().try_into().unwrap(),
            first: [[0; 4]; 4],
            after_large: [[0; 16]; 4],
        };
        let [[five_or_six, ..], [above_eight, second, ..], ..] = PROB_DCT_CAT;
        for (plane, probs) in probs.iter().enumerate() {
            let node =
                |i, context, question| NODES * (16 * plane + i) + 8 * context + question as usize;
            // To a node of coefficient `i`.
            let to = |i: usize, context: usize, question| {
                let prob = probs[i][context][question as usize];
                step(node(i, context, question), prob, i, 0)
            };
            // To the coefficient after `i`, whose level has just ended.
            let after = |i: usize, level: i16| {
                if i == 15 {
                    return STOP | READ | step(0, 0, i, level);
                }
                let context = if level.abs() == 1 { 1 } else { 2 };
                let prob = probs[i + 1][context][GoesOn as usize];
                step(node(i + 1, context, GoesOn), prob, i, level)
            };
            let begin = usize::from(plane == Plane::YCoeff1 as usize);
            for i in 0..16 {
                let sign = |level| step(node(i, 0, IsNegative) + level - 1, 128, i, 0);
                let of_all = |question, prob| step(node(i, 0, question), prob, i, 0);
                let end = STOP | if i > begin { READ } else { 0 } | step(0, 0, i, 0);
                let after_zero = if i < 15 {
                    to(i + 1, 0, IsNotZero)
                } else {
                    after(i, 0)
                };
                for context in 0..3 {
                    let to = |question| to(i, context, question);
                    let large = STOP | LARGE | step(0, 0, i, (3 * i + context) as i16);
                    for (question, steps) in [
                        (GoesOn, [end, to(IsNotZero)]),
                        (IsNotZero, [after_zero, to(IsAboveOne)]),
                        (IsAboveOne, [sign(1), to(IsAboveFour)]),
                        (IsAboveFour, [to(IsAboveTwo), to(IsAboveTen)]),
                        (IsAboveTwo, [sign(2), to(IsFour)]),
                        (IsFour, [sign(3), sign(4)]),
                        (IsAboveTen, [to(IsAboveSix), large]),
                        (
                            IsAboveSix,
                            [
                                of_all(IsSix, five_or_six),
                                of_all(IsAboveEight, above_eight),
                            ],
                        ),
                    ] {
                        nodes.steps[node(i, context, question)] = steps;
                    }
                }
                for (question, steps) in [
                    (IsSix, [sign(5), sign(6)]),
                    (
                        IsAboveEight,
                        [of_all(IsEight, second), of_all(IsTen, second)],
                    ),
                    (IsEight, [sign(7), sign(8)]),
                    (IsTen, [sign(9), sign(10)]),
                ] {
                    nodes.steps[node(i, 0, question)] = steps;
                }
                for level in 1..=MAX_LEVEL {
                    let node = node(i, 0, IsNegative) + usize::from(level.unsigned_abs()) - 1;
                    nodes.steps[node] = [after(i, level), after(i, -level)];
                }
                nodes.after_large[plane][i] = after(i, MAX_LEVEL);
            }
            nodes.first[plane][..3]
                .copy_from_slice(&[0, 1, 2].map(|context| to(begin, context, GoesOn)));
        }
        nodes
    }
}

impl ArithmeticDecoder {
    /// Reads the levels of a macroblock into `levels`, which are 0. Like
    /// [`ArithmeticDecoder::read_residue`] it gives a bit for each block that has any, and the contexts
    /// for the next macroblocks, but it leaves it to the caller to go on at the state after them.
    /// `None` if that may lie past the end of the data, or if a level is above the limit of its plane,
    /// luma or chroma.
    #[inline]
    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
    pub(super) fn read_levels(
        &self,
        nodes: &Nodes,
        probs: &[TokenProbs; 4],
        levels: &mut Levels,
        has_y2: bool,
        [luma_limit, chroma_limit]: [i16; 2],
        [mut above, mut left]: [[u8; 9]; 2],
    ) -> Option<(u32, [[u8; 9]; 2], State)> {
        let reader = Reader {
            data: self.chunks.as_flattened(),
            nodes,
            probs,
        };
        let (mut state, mut fit) = (self.state, true);
        let mut luma = Plane::YCoeff0;
        if has_y2 {
            let context = above[0] + left[0];
            let (y2, limit) = (&mut levels[24], i16::MAX);
            let read = reader.read_block(&mut state, y2, Plane::Y2, context, limit, &mut fit);
            (above[0], left[0]) = (read, read);
            luma = Plane::YCoeff1;
        }
        let (mut has_levels, mut k) = (0, 0);
        for (first, size, plane, limit) in [
            (1, 4, luma, luma_limit),
            (5, 2, Plane::Chroma, chroma_limit),
            (7, 2, Plane::Chroma, chroma_limit),
        ] {
            for left in &mut left[first..first + size] {
                for above in &mut above[first..first + size] {
                    let (block, context) = (&mut levels[k], *above + *left);
                    let read =
                        reader.read_block(&mut state, block, plane, context, limit, &mut fit);
                    (*above, *left) = (read, read);
                    has_levels |= u32::from(read) << k;
                    k += 1;
                }
            }
        }
        (state.consumed() < self.unwatched && fit).then_some((has_levels, [above, left], state))
    }
}

struct Reader<'a> {
    data: &'a [u8],
    nodes: &'a Nodes,
    probs: &'a [TokenProbs; 4],
}

impl Reader<'_> {
    /// Returns whether the block has any levels, and clears `fit` if one is above the limit.
    #[inline]
    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
    fn read_block(
        &self,
        state: &mut State,
        levels: &mut [i16; 16],
        plane: Plane,
        context: u8,
        limit: i16,
        fit: &mut bool,
    ) -> u8 {
        let mut step = self.nodes.first[plane as usize][usize::from(context) % 4];
        loop {
            (*state, step) = self.follow(*state, step, levels);
            if step & LARGE == 0 {
                break;
            }
            let at = usize::from((step >> 32) as u16);
            let (i, context) = (at / 3 % 16, at % 3);
            let level;
            (*state, level) = self.read_large(*state, &self.probs[plane as usize][i][context]);
            *fit &= level.abs() <= limit;
            levels[usize::from(ZIGZAG[i])] = level;
            step = self.nodes.after_large[plane as usize][i];
            if step & STOP != 0 {
                break;
            }
        }
        u8::from(step & READ != 0)
    }

    /// Reads bits from a node on until a step stops, which it returns.
    #[inline]
    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
    fn follow(&self, mut state: State, mut step: Step, levels: &mut [i16; 16]) -> (State, Step) {
        let nodes = &*self.nodes.steps;
        // Both steps from a node are loaded long before it is known which one it will be.
        let mut next = nodes[(step >> 12) as usize % 4096];
        loop {
            state.load_if_short(self.data);
            // The split of `Reader::split` in the portable module. Of a step only the top byte counts
            // here: the bits after it are worth less than one of the range, and so are dropped.
            let zeros = state.range.leading_zeros() % 64;
            let split = state.split(step & 0xff, step, zeros);

            let is_zero = state.value < split;
            step = select_unpredictable(is_zero, next[0], next[1]);
            state.range = select_unpredictable(is_zero, split, state.range - split);
            state.value -= select_unpredictable(is_zero, 0, split);

            next = nodes[(step >> 12) as usize % 4096];
            levels[(step >> 48) as usize % 16] = (step >> 32) as i16;
            if step & STOP != 0 {
                return (state, step);
            }
        }
    }

    /// A [`LARGE`] level with its sign.
    #[inline(never)]
    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
    fn read_large(&self, mut state: State, probs: &[Prob; NUM_DCT_TOKENS - 1]) -> (State, i16) {
        let mut bit = |prob| state.read_bit(self.data, prob);
        let high = usize::from(bit(probs[8]));
        let category = 2 + 2 * high + usize::from(bit(probs[9 + high]));
        let extra = PROB_DCT_CAT[category].iter().take_while(|&&prob| prob != 0);
        let extra = extra.fold(0, |extra, &prob| 2 * extra + i16::from(bit(prob)));
        let level = i16::from(DCT_CAT_BASE[category]) + extra;
        let level = if bit(128) { -level } else { level };
        (state, level)
    }
}

impl State {
    /// Loads 6 bytes if none may be left for the next bit.
    #[inline(always)]
    fn load_if_short(&mut self, data: &[u8]) {
        if self.range < 1 << 7 {
            let next = data.get(self.index..self.index + 8);
            // Past the padding too, all is zero.
            let next = next.map_or(0, |next| u64::from_be_bytes(next.try_into().unwrap()));
            self.value = self.value << 48 | next >> 16;
            self.range <<= 48;
            self.index += 6;
        }
    }

    /// The part of the range for a zero, given its leading zeros, the probability, and 256 less that in
    /// the top byte of `rounding`.
    #[inline(always)]
    fn split(&self, prob: u64, rounding: u64, zeros: u32) -> u64 {
        let product = self.range * prob + (rounding >> zeros);
        (product >> 8) & ((-1_i64 << 56) >> zeros) as u64
    }

    /// One bit, by the steps of [`Reader::follow`].
    #[inline(always)]
    fn read_bit(&mut self, data: &[u8], prob: Prob) -> bool {
        self.load_if_short(data);
        let prob = u64::from(prob.max(1));
        let split = self.split(prob, (256 - prob) << 56, self.range.leading_zeros() % 64);
        let bit = self.value >= split;
        self.value -= select_unpredictable(bit, split, 0);
        self.range = select_unpredictable(bit, self.range - split, split);
        bit
    }
}
