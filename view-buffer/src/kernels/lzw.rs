//! Unpacking the LZW of TIFF files.
//!
//! A code stands for a word of the dictionary, and each code but the first adds a
//! word: the one before it and the first byte of its own. So a word is a stretch
//! of the output, and most are short. A word's entry has its first eight bytes at
//! hand: these are written whole, whatever its length, and what is not the word's
//! is written over by the next. Codes have a length that depends on their number
//! alone, so four are read from one load.

/// A word of the dictionary.
#[derive(Clone, Copy, Default)]
struct Word {
    /// Its first eight bytes, the first of them lowest.
    head: u64,
    /// Where in the output it stands, if it is longer than that.
    start: u32,
    length: u32,
}

impl Word {
    /// This word and one more byte, the lowest of `next`.
    #[inline(always)]
    fn and(self, next: u64) -> Word {
        let next = (next & 0xFF).checked_shl(8 * self.length).unwrap_or(0);
        Word {
            head: self.head | next,
            length: self.length + 1,
            ..self
        }
    }
}

/// The codes that are no words.
const CLEAR: usize = 256;
const END: usize = 257;

/// The dictionary, to be used for any number of strips.
pub struct Lzw(Box<[Word; 1 << 12]>);

impl Default for Lzw {
    fn default() -> Self {
        let mut words = Box::new([Word::default(); 1 << 12]);
        for (byte, word) in words[..256].iter_mut().enumerate() {
            *word = Word::default().and(byte as u64);
        }
        // Too long to be written like the others.
        words[CLEAR].length = u32::MAX;
        words[END].length = u32::MAX;
        Lzw(words)
    }
}

impl Lzw {
    /// Fills `out` from the start of what `packed` holds. `None` if `packed` holds
    /// less, or is not what an encoder writes.
    pub fn unpack(&mut self, packed: &[u8], out: &mut [u8]) -> Option<()> {
        let words = &mut *self.0;
        let (mut bit, mut at) = (0, 0);
        'cleared: loop {
            // The word before, which the first byte of the next one makes the entry `next`.
            let mut last = Word::default();
            let mut next = END;
            for width in 9.. {
                // Codes get longer one entry early, up to 12 bits. When the dictionary
                // is full they go on, but add no words.
                let longer = match width {
                    12 => usize::MAX,
                    _ => (1 << width) - 1,
                };
                while next < longer {
                    let mut codes = window(packed, bit)?;
                    let count = (longer - next).min(4);
                    bit += count * width;
                    for left in (0..count).rev() {
                        let code = (codes >> (64 - width)) as usize;
                        codes <<= width;
                        let mut word = words[code % words.len()];
                        if code < next && word.length <= 8 && at + 8 <= out.len() {
                            out[at..at + 8].copy_from_slice(&word.head.to_le_bytes());
                        } else if at == out.len() {
                            let read = bit - (left + 1) * width;
                            return (read <= 8 * packed.len()).then_some(());
                        } else if code == CLEAR {
                            bit -= left * width;
                            continue 'cleared;
                        } else if code == END || code > next {
                            return None;
                        } else {
                            if code == next {
                                word = last.and(last.head);
                            }
                            word.length = word.length.min((out.len() - at) as u32);
                            write(word, out, at);
                        }
                        if next > END {
                            if let Some(entry) = words.get_mut(next) {
                                *entry = last.and(word.head);
                            }
                        }
                        next += 1;
                        word.start = at as u32;
                        at += word.length as usize;
                        last = word;
                    }
                }
            }
        }
    }
}

/// Writes a word of any length, and no more than it, to `out` from `at`.
fn write(word: Word, out: &mut [u8], at: usize) {
    let (start, length) = (word.start as usize, word.length as usize);
    if length <= 8 {
        out[at..at + length].copy_from_slice(&word.head.to_le_bytes()[..length]);
    } else {
        // Its last byte may be its own first one, which is not there yet.
        out.copy_within(start..start + length - 1, at);
        out[at + length - 1] = out[start + length - 1];
    }
}

/// The bits from `bit`, at least 57, the first of them highest. Past the end they
/// are zeros.
#[inline(always)]
fn window(bytes: &[u8], bit: usize) -> Option<u64> {
    let bytes = bytes.get(bit / 8..)?;
    let bits = match bytes.first_chunk() {
        Some(bytes) => u64::from_be_bytes(*bytes),
        None => {
            let mut last = [0; 8];
            last[..bytes.len()].copy_from_slice(bytes);
            u64::from_be_bytes(last)
        }
    };
    Some(bits << (bit % 8))
}
