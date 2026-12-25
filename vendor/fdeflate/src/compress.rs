use simd_adler32::Adler32;
use std::io::{self, Seek, SeekFrom, Write};

use crate::tables::{
    BITMASKS, HUFFMAN_CODES, HUFFMAN_LENGTHS, LENGTH_TO_LEN_EXTRA, LENGTH_TO_SYMBOL,
};

/// The code of each literal, and its length from bit 16 on.
static LITERALS: [u32; 256] = {
    let mut literals = [0; 256];
    let mut i = 0;
    while i < 256 {
        literals[i] = HUFFMAN_CODES[i] as u32 | (HUFFMAN_LENGTHS[i] as u32) << 16;
        i += 1;
    }
    literals
};

/// The output is written once it has this many bytes.
const FULL: usize = 4096;
/// The output, with room for what is added between two looks at whether it is [`FULL`].
type Bytes = [u8; FULL + 64];

/// Where the output ends.
#[derive(Clone, Copy)]
struct End {
    /// The number of whole [`Bytes`].
    len: usize,
    /// The bits after them: `count`, fewer than 8.
    waiting: u64,
    count: u32,
}

impl End {
    /// Add `count` bits, 56 at most. The 8 bytes that hold those waiting are stored each time:
    /// whether a word is full cannot be predicted.
    #[inline(always)]
    fn put(&mut self, bytes: &mut Bytes, bits: u64, count: u32) {
        debug_assert!(count <= 56);
        self.waiting |= bits << self.count;
        self.count += count;
        bytes[self.len..][..8].copy_from_slice(&self.waiting.to_le_bytes());
        self.len += self.count as usize / 8;
        self.waiting >>= self.count & 56;
        self.count %= 8;
    }

    /// Write the output out if it is [`FULL`].
    #[inline(always)]
    fn make_room(&mut self, bytes: &Bytes, writer: &mut impl Write) -> io::Result<()> {
        if self.len >= FULL {
            writer.write_all(&bytes[..self.len])?;
            self.len = 0;
        }
        Ok(())
    }

    /// Add the codes of up to four literals, of 12 bits at most each.
    #[inline(always)]
    fn put_literals<const N: usize>(&mut self, bytes: &mut Bytes, literals: [u8; N]) {
        let mut codes = [(0, 0); 4];
        for (code, literal) in codes.iter_mut().zip(literals) {
            let literal = LITERALS[usize::from(literal)];
            *code = (u64::from(literal & 0xFFFF), literal >> 16);
        }
        let join = |(a, a_len): (u64, u32), (b, b_len)| (a | b << a_len, a_len + b_len);
        let [a, b, c, d] = codes;
        let (bits, count) = join(join(a, b), join(c, d));
        self.put(bytes, bits, count);
    }
}

/// The zeros at the end of chunk `at`, if with those at the start of the next there are more than
/// five. So many literal zeros are what a shorter run is coded as.
#[inline(always)]
fn long_run(chunks: &[[u8; 8]], at: usize) -> usize {
    let word = |at: usize| chunks.get(at).map_or(1, |chunk| u64::from_le_bytes(*chunk));
    let run = word(at).leading_zeros() / 8;
    // Not a branch on whether there are any, which one chunk in seven of a photo has.
    if (run > 0) & (run + word(at + 1).trailing_zeros() / 8 > 5) {
        run as usize
    } else {
        0
    }
}

/// Compressor that produces fdeflate compressed streams.
pub struct Compressor<W: Write> {
    checksum: Adler32,
    bytes: Box<Bytes>,
    end: End,
    writer: W,
}
impl<W: Write> Compressor<W> {
    /// Create a new Compressor.
    pub fn new(writer: W) -> io::Result<Self> {
        let mut compressor = Self {
            checksum: Adler32::new(),
            bytes: Box::new([0; FULL + 64]),
            end: End {
                len: 0,
                waiting: 0,
                count: 0,
            },
            writer,
        };
        compressor.write_headers()?;
        Ok(compressor)
    }

    fn write_headers(&mut self) -> io::Result<()> {
        const HEADER: [u8; 54] = [
            120, 1, 237, 192, 3, 160, 36, 89, 150, 198, 241, 255, 119, 238, 141, 200, 204, 167,
            114, 75, 99, 174, 109, 219, 182, 109, 219, 182, 109, 219, 182, 109, 105, 140, 158, 150,
            74, 175, 158, 50, 51, 34, 238, 249, 118, 183, 106, 122, 166, 135, 59, 107, 213, 15,
        ];
        self.writer.write_all(&HEADER[..53]).unwrap();
        self.end.put(&mut self.bytes, HEADER[53] as u64, 5);

        Ok(())
    }

    /// Write data to the compressor.
    pub fn write_data(&mut self, data: &[u8]) -> io::Result<()> {
        self.checksum.write(data);

        let (chunks, remainder) = data.as_chunks::<8>();
        let bytes = &mut *self.bytes;
        // A copy, which stays in registers.
        let mut end = self.end;
        // The first `start` bytes of chunk `at` are part of the run before it.
        let (mut at, mut start) = (0, 0);
        while at < chunks.len() {
            end.make_room(bytes, &mut self.writer)?;
            let chunk = &chunks[at];
            let mut run = long_run(chunks, at);
            at += 1;
            if (run == 0) & (start == 0) {
                let [a, b, c, d, e, f, g, h] = *chunk;
                end.put_literals(bytes, [a, b, c, d]);
                end.put_literals(bytes, [e, f, g, h]);
                continue;
            }

            for &byte in &chunk[start..8 - run] {
                end.put_literals(bytes, [byte]);
            }
            start = 0;
            if run == 0 {
                continue;
            }
            while chunks.get(at) == Some(&[0; 8]) {
                run += 8;
                at += 1;
            }
            if let Some(next) = chunks.get(at) {
                start = u64::from_le_bytes(*next).trailing_zeros() as usize / 8;
                run += start;
            }

            end.put_literals(bytes, [0]);
            run -= 1;
            while run >= 258 {
                end.make_room(bytes, &mut self.writer)?;
                end.put(
                    bytes,
                    HUFFMAN_CODES[285] as u64,
                    HUFFMAN_LENGTHS[285] as u32 + 1,
                );
                run -= 258;
            }
            if run > 4 {
                let sym = LENGTH_TO_SYMBOL[run - 3] as usize;
                end.put(bytes, HUFFMAN_CODES[sym] as u64, HUFFMAN_LENGTHS[sym] as u32);

                let len_extra = LENGTH_TO_LEN_EXTRA[run - 3];
                let extra = ((run as u32 - 3) & BITMASKS[len_extra as usize]) as u64;
                end.put(bytes, extra, len_extra as u32 + 1);
            } else {
                debug_assert_eq!(HUFFMAN_CODES[0], 0);
                end.put(bytes, 0, run as u32 * HUFFMAN_LENGTHS[0] as u32);
            }
        }
        for &byte in remainder {
            end.put_literals(bytes, [byte]);
        }
        // For calls of less than a chunk, which never come past the one above.
        end.make_room(bytes, &mut self.writer)?;
        self.end = end;
        Ok(())
    }

    /// Write the remainder of the stream and return the inner writer.
    pub fn finish(mut self) -> io::Result<W> {
        // Write end of block, and zeros up to a whole byte
        let (bytes, end) = (&mut *self.bytes, &mut self.end);
        end.put(
            bytes,
            HUFFMAN_CODES[256] as u64,
            HUFFMAN_LENGTHS[256] as u32,
        );
        end.put(bytes, 0, (8 - end.count) % 8);
        self.writer.write_all(&bytes[..end.len])?;

        // Write Adler32 checksum
        let checksum: u32 = self.checksum.finish();
        self.writer
            .write_all(checksum.to_be_bytes().as_ref())
            .unwrap();
        Ok(self.writer)
    }
}

/// Compressor that only writes the stored blocks.
///
/// This is useful for writing files that are not compressed, but still need to be wrapped in a
/// zlib stream.
pub struct StoredOnlyCompressor<W> {
    writer: W,
    checksum: Adler32,
    block_bytes: u16,
}
impl<W: Write + Seek> StoredOnlyCompressor<W> {
    /// Creates a new `StoredOnlyCompressor` that writes to the given writer.
    pub fn new(mut writer: W) -> io::Result<Self> {
        writer.write_all(&[0x78, 0x01])?; // zlib header
        writer.write_all(&[0; 5])?; // placeholder stored block header

        Ok(Self {
            writer,
            checksum: Adler32::new(),
            block_bytes: 0,
        })
    }

    fn set_block_header(&mut self, size: u16, last: bool) -> io::Result<()> {
        self.writer.seek(SeekFrom::Current(-(size as i64 + 5)))?;
        self.writer.write_all(&[
            last as u8,
            (size & 0xFF) as u8,
            ((size >> 8) & 0xFF) as u8,
            (!size & 0xFF) as u8,
            ((!size >> 8) & 0xFF) as u8,
        ])?;
        self.writer.seek(SeekFrom::Current(size as i64))?;

        Ok(())
    }

    /// Writes the given data to the underlying writer.
    pub fn write_data(&mut self, mut data: &[u8]) -> io::Result<()> {
        self.checksum.write(data);
        while !data.is_empty() {
            if self.block_bytes == u16::MAX {
                self.set_block_header(u16::MAX, false)?;
                self.writer.write_all(&[0; 5])?; // placeholder stored block header
                self.block_bytes = 0;
            }

            let prefix_bytes = data.len().min((u16::MAX - self.block_bytes) as usize);
            self.writer.write_all(&data[..prefix_bytes])?;
            self.block_bytes += prefix_bytes as u16;
            data = &data[prefix_bytes..];
        }

        Ok(())
    }

    /// Finish writing the final block and return the underlying writer.
    pub fn finish(mut self) -> io::Result<W> {
        self.set_block_header(self.block_bytes, true)?;

        // Write Adler32 checksum
        let checksum: u32 = self.checksum.finish();
        self.writer
            .write_all(checksum.to_be_bytes().as_ref())
            .unwrap();

        Ok(self.writer)
    }
}
impl<W> StoredOnlyCompressor<W> {
    /// Return the number of bytes that will be written to the output stream
    /// for the given input size. Because this compressor only writes stored blocks,
    /// the output size is always slightly *larger* than the input size.
    pub fn compressed_size(raw_size: usize) -> usize {
        (raw_size.saturating_sub(1) / u16::MAX as usize) * (u16::MAX as usize + 5)
            + (raw_size % u16::MAX as usize + 5)
            + 6
    }
}

/// Compresses the given data.
pub fn compress_to_vec(input: &[u8]) -> Vec<u8> {
    let mut compressor = Compressor::new(Vec::with_capacity(input.len() / 4)).unwrap();
    compressor.write_data(input).unwrap();
    compressor.finish().unwrap()
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::Rng;

    fn roundtrip(data: &[u8]) {
        let compressed = compress_to_vec(data);
        let decompressed = miniz_oxide::inflate::decompress_to_vec_zlib(&compressed).unwrap();
        assert_eq!(&decompressed, data);
    }

    #[test]
    fn it_works() {
        roundtrip(b"Hello world!");
    }

    #[test]
    fn constant() {
        roundtrip(&vec![0; 2048]);
        roundtrip(&vec![5; 2048]);
        roundtrip(&vec![128; 2048]);
        roundtrip(&vec![254; 2048]);
    }

    #[test]
    fn random() {
        let mut rng = rand::thread_rng();
        let mut data = vec![0; 2048];
        for _ in 0..10 {
            for byte in &mut data {
                *byte = rng.gen();
            }
            roundtrip(&data);
        }
    }
}
