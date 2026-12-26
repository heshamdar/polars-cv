//! The vendored fdeflate's inflater, which on Apple silicon and on x86-64 with BMI2
//! decodes a block at several places at once (`vendor/fdeflate/src/lanes.rs`,
//! `lanes_x86_64.rs`), on streams written symbol by symbol: with codes of every
//! length, few and many of them, matches near and far, whole, cut short and
//! damaged, and passed on in pieces of any size.

use fdeflate::{DecompressionError, Decompressor};

use crate::random::Random;

/// What a length's symbol, from 257 on, stands for and its extra bits.
const LENGTHS: [(usize, u32); 29] = [
    (3, 0),
    (4, 0),
    (5, 0),
    (6, 0),
    (7, 0),
    (8, 0),
    (9, 0),
    (10, 0),
    (11, 1),
    (13, 1),
    (15, 1),
    (17, 1),
    (19, 2),
    (23, 2),
    (27, 2),
    (31, 2),
    (35, 3),
    (43, 3),
    (51, 3),
    (59, 3),
    (67, 4),
    (83, 4),
    (99, 4),
    (115, 4),
    (131, 5),
    (163, 5),
    (195, 5),
    (227, 5),
    (258, 0),
];

/// The same for a distance.
fn distance(symbol: usize) -> (usize, u32) {
    match symbol {
        0..4 => (symbol + 1, 0),
        _ => {
            let extra = symbol / 2 - 1;
            (((2 + symbol % 2) << extra) + 1, extra as u32)
        }
    }
}

/// The codes of symbols with these code lengths, their first bit lowest, and how
/// long they are.
fn codes(lengths: &[u8]) -> Vec<(usize, u32)> {
    let mut codes = vec![(0, 0); lengths.len()];
    let mut next = 0_usize;
    for length in 1..16 {
        next <<= 1;
        for (code, _) in codes
            .iter_mut()
            .zip(lengths)
            .filter(|(_, &own)| u32::from(own) == length)
        {
            *code = (next.reverse_bits() >> (usize::BITS - length), length);
            next += 1;
        }
    }
    codes
}

/// A zlib stream, what it inflates to, and how far both are after each symbol: a
/// literal, a match, or a block's end.
#[derive(Default)]
struct Stream {
    bits: u64,
    count: u32,
    bytes: Vec<u8>,
    output: Vec<u8>,
    ends: Vec<(usize, usize)>,
}

impl Stream {
    fn put(&mut self, bits: usize, count: u32) {
        self.bits |= (bits as u64) << self.count;
        self.count += count;
        while self.count >= 8 {
            self.bytes.push(self.bits as u8);
            (self.bits, self.count) = (self.bits >> 8, self.count - 8);
        }
    }

    /// The next symbol by its code, which it has to have.
    fn symbol(&mut self, codes: &[(usize, u32)], symbol: usize) {
        let (code, length) = codes[symbol];
        assert!(length > 0, "{symbol}");
        self.put(code, length);
    }

    /// Bytes of output of the first `symbols`.
    fn written(&self, symbols: usize) -> usize {
        symbols.checked_sub(1).map_or(0, |last| self.ends[last].1)
    }

    fn end_symbol(&mut self) {
        let bits = self.bytes.len() * 8 + self.count as usize;
        self.ends.push((bits, self.output.len()));
    }

    /// The header of a block with codes of these lengths.
    fn header(&mut self, lengths: &[u8; 320], last: bool) {
        self.put(last.into(), 1);
        self.put(0b10, 2);
        self.put(286 - 257, 5);
        self.put(30 - 1, 5);
        // The code lengths have codes of 5 bits, but for some that make it whole.
        self.put(19 - 4, 4);
        let of_lengths = [4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5];
        for symbol in [
            16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
        ] {
            self.put(of_lengths[symbol].into(), 3);
        }
        let of_lengths = codes(&of_lengths);
        for at in (0..286).chain(288..318) {
            self.symbol(&of_lengths, lengths[at].into());
        }
    }

    /// A match by the symbols of its length and distance, both as far on as it happens.
    fn a_match(
        &mut self,
        random: &mut Random,
        codes: [&[(usize, u32)]; 2],
        symbol: usize,
        far: usize,
    ) {
        let ((length, extra), distance) = (LENGTHS[symbol - 257], distance(far));
        self.symbol(codes[0], symbol);
        let more = random.below(1 << extra);
        self.put(more, extra);
        self.symbol(codes[1], far);
        let most = (self.output.len() - distance.0).min((1 << distance.1) - 1);
        let further = random.below(most + 1);
        self.put(further, distance.1);
        for _ in 0..length + more {
            self.output
                .push(self.output[self.output.len() - distance.0 - further]);
        }
        self.end_symbol();
    }

    /// A block with codes of its own and about `count` symbols.
    fn block(&mut self, random: &mut Random, count: usize, last: bool) {
        let mut lengths = [0; 288 + 32];
        let (literals, distances) = lengths.split_at_mut(288);
        // Some literals, the end, and some lengths and distances side by side.
        let mut symbols: Vec<_> = (0..256).collect();
        random.shuffle(&mut symbols);
        symbols.truncate(random.pick(&[1, 2, 10, 100, 256]));
        let (first, some) = (random.below(20), random.pick(&[0, 1, 9]));
        symbols.extend(257 + first..257 + first + some);
        symbols.push(256);
        random.shuffle(&mut symbols);
        let (most, skew) = (random.pick(&[10, 12, 15]), random.pick(&[0, 50, 90, 99]));
        for (&symbol, length) in symbols
            .iter()
            .zip(random.code_lengths(symbols.len(), most, skew))
        {
            literals[symbol] = length;
        }
        let used = random.pick(&[1, 2, 7, 30]);
        let skew = random.pick(&[0, 90]);
        let of_distances = random.code_lengths(used, 15, skew);
        for (to, length) in distances.iter_mut().zip(of_distances) {
            *to = length.max(1);
        }

        self.header(&lengths, last);
        let (literal_codes, distance_codes) = (codes(&lengths[..288]), codes(&lengths[288..]));
        let share = random.pick(&[0, 1, 30, 90]);
        for _ in 0..count {
            // Short codes come more often.
            let mut symbol = random.pick(&symbols);
            while symbol == 256 || random.below(1 << lengths[symbol].min(12)) > 40 {
                symbol = random.pick(&symbols);
                if symbols.len() == 2 && symbol != 256 {
                    break;
                }
            }
            let far = random.below(used);
            let is_match = symbol > 256 && distance(far).0 <= self.output.len();
            if !is_match || random.below(100) >= share {
                if symbol < 256 {
                    self.symbol(&literal_codes, symbol);
                    self.output.push(symbol as u8);
                    self.end_symbol();
                }
                continue;
            }
            self.a_match(random, [&literal_codes, &distance_codes], symbol, far);
        }
        self.symbol(&literal_codes, 256);
        self.end_symbol();
    }

    /// A block with the fixed codes, all literals: often the last of a stream.
    fn fixed_block(&mut self, random: &mut Random, count: usize, last: bool) {
        let lengths: [u8; 288] = std::array::from_fn(|symbol| match symbol {
            144..256 => 9,
            256..280 => 7,
            _ => 8,
        });
        let codes = codes(&lengths);
        self.put(last.into(), 1);
        self.put(0b01, 2);
        for _ in 0..count {
            let literal = random.below(256);
            self.symbol(&codes, literal);
            self.output.push(literal as u8);
            self.end_symbol();
        }
        self.symbol(&codes, 256);
        self.end_symbol();
    }

    /// The end of the stream after its last block. The checksum is not looked at.
    fn end(&mut self) {
        self.put(0, 7);
        self.bytes.extend([0; 4]);
    }

    fn random(random: &mut Random) -> Stream {
        let mut stream = Stream::default();
        stream.put(0x78, 8);
        stream.put(0x9c, 8);
        // As zlib's, often all blocks have as many symbols.
        let (blocks, count) = (1 + random.below(4), 100 + random.below(12_000));
        for block in 0..blocks {
            let count = random.pick(&[count, count, count / 3]);
            let last = block + 1 == blocks;
            match random.below(4) {
                0 => stream.fixed_block(random, 1 + count / 100, last),
                _ => stream.block(random, count, last),
            }
        }
        stream.end();
        stream
    }
}

/// Inflate `bytes`, passed on in pieces of some size and with room for some more
/// output each time: all there is, and the error after it.
fn inflate(bytes: &[u8], random: &mut Random) -> (Vec<u8>, Option<DecompressionError>) {
    let mut decompressor = Decompressor::new();
    decompressor.ignore_adler32();
    let (mut output, mut read, mut written) = (Vec::new(), 0, 0);
    let (mut piece, mut room, often) = (0, 0, random.pick(&[1, 30]));
    while !decompressor.is_done() {
        if piece == 0 || random.below(often) == 0 {
            // Less than the last time now and then.
            let some = random.below(bytes.len() + 1);
            piece = random.pick(&[usize::MAX / 2, 1 << 16, 8192, 2500, 300, some]);
            room = random.pick(&[1 << 21, 1 << 16, 8192, 300, 40]);
        }
        output.resize(written + room, 0);
        let end = bytes.len().min(read + piece);
        let (input, is_last) = (&bytes[read..end], end == bytes.len());
        match decompressor.read(input, &mut output, written, is_last) {
            Ok((more_read, more_written)) => {
                read += more_read;
                written += more_written;
            }
            Err(error) => {
                output.truncate(written);
                return (output, Some(error));
            }
        }
    }
    output.truncate(written);
    (output, None)
}

#[test]
fn a_stream_inflates_to_its_bytes() {
    let mut random = Random(11);
    for at in 0..300 {
        let stream = Stream::random(&mut random);
        for _ in 0..3 {
            let (output, error) = inflate(&stream.bytes, &mut random);
            assert_eq!(error, None, "stream {at}");
            assert!(output == stream.output, "stream {at}");
        }
    }
}

/// In these streams a lane goes on past where the next one began, and only falls into
/// step with it after that one has been where the third began. Found by a search with
/// that case left out: 14 of 60,000 streams have it.
#[test]
fn lanes_that_meet_late_inflate_to_their_bytes() {
    for seed in [
        7379, 18015, 23540, 26757, 27691, 27874, 28322, 40356, 46057, 49460,
    ] {
        let stream = Stream::random(&mut Random(seed));
        let mut decompressor = Decompressor::new();
        decompressor.ignore_adler32();
        let mut output = vec![0; stream.output.len() + 1];
        let (mut read, mut written) = (0, 0);
        while !decompressor.is_done() {
            let (more_read, more_written) = decompressor
                .read(&stream.bytes[read..], &mut output, written, true)
                .unwrap_or_else(|error| panic!("seed {seed}: {error:?}"));
            (read, written) = (read + more_read, written + more_written);
        }
        assert!(output[..written] == stream.output, "seed {seed}");
    }
}

/// Three lookups take in 64 bits here, and most guesses come to the block's end at
/// once, as its code is one bit. Once the first lane took in more bits than it can
/// count with the last of these seeds.
#[test]
fn symbols_of_many_bits_inflate_to_their_bytes() {
    for seed in (0..40).chain([1548, 1946, 3452, 4425, 4767, 7401]) {
        let mut random = Random(seed);
        let mut lengths = [0; 320];
        let (literals, distances) = lengths.split_at_mut(288);
        let symbols = [256, 0, 257, 1, 2, 3, 4, 258, 259, 260, 281, 282];
        for (symbol, length) in symbols.into_iter().zip((1..=11).chain([11])) {
            literals[symbol] = length;
        }
        for (symbol, length) in (0..10).chain([28, 29]).zip((1..=11).chain([11])) {
            distances[symbol] = length;
        }
        let mut stream = Stream::default();
        stream.put(0x78, 8);
        stream.put(0x9c, 8);
        stream.header(&lengths, true);
        let (literals, distances) = (codes(&lengths[..288]), codes(&lengths[288..]));
        let codes = [&literals[..], &distances[..]];
        stream.symbol(codes[0], 0);
        stream.output.push(0);
        while stream.output.len() < 34_000 {
            stream.a_match(&mut random, codes, 281, 0);
        }
        for _ in 0..8 + random.below(60) {
            let share = random.pick(&[0, 20, 50, 80, 100, 100]);
            for _ in 0..random.below(600) {
                match random.below(100) < share {
                    true => stream.a_match(&mut random, codes, 281, 29),
                    false => stream.a_match(&mut random, codes, 257, 0),
                }
            }
        }
        stream.symbol(codes[0], 256);
        stream.end();
        let (output, error) = inflate(&stream.bytes, &mut Random(seed));
        assert_eq!(error, None, "seed {seed}");
        assert!(output == stream.output, "seed {seed}");
    }
}

/// What had no room is kept for the next call, which may have less input: not all
/// of the code that ends the block.
#[test]
fn input_may_be_shorter_than_before() {
    let mut random = Random(16);
    for at in 0..300 {
        let mut stream = Stream::default();
        stream.put(0x78, 8);
        stream.put(0x9c, 8);
        stream.block(&mut random, 12_000, false);
        let [.., (before, written), (after, _)] = stream.ends[..] else {
            continue;
        };
        stream.block(&mut random, 300, true);
        stream.end();
        let mut decompressor = Decompressor::new();
        decompressor.ignore_adler32();
        let mut output = vec![0; stream.output.len() + 1];
        // All of it with too little room, then up to somewhere in that code.
        let cut = before / 8 + random.below(after / 8 - before / 8 + 1);
        let mut calls = [(stream.bytes.len(), written * 9 / 10), (cut, output.len())].into_iter();
        let (mut read, mut written) = (0, 0);
        while !decompressor.is_done() {
            let (end, room) = calls.next().unwrap_or((stream.bytes.len(), output.len()));
            let (more_read, more_written) = decompressor
                .read(
                    &stream.bytes[read..end.max(read)],
                    &mut output[..room],
                    written,
                    false,
                )
                .unwrap_or_else(|error| panic!("stream {at}: {error:?}"));
            (read, written) = (read + more_read, written + more_written);
        }
        assert!(output[..written] == stream.output, "stream {at}");
    }
}

#[test]
fn a_stream_cut_short_gives_what_is_whole() {
    let mut random = Random(12);
    for at in 0..300 {
        let stream = Stream::random(&mut random);
        let end = random.below(stream.bytes.len() - 5);
        let whole = stream.ends.partition_point(|&(bits, _)| bits <= end * 8);
        let (output, error) = inflate(&stream.bytes[..end], &mut random);
        assert_eq!(error, Some(DecompressionError::InsufficientInput));
        assert!(output == stream.output[..output.len()], "stream {at}");
        // Of two literals looked up at once the first may be all there is.
        let expected = stream.written(whole.saturating_sub(1))..=stream.written(whole);
        assert!(
            expected.contains(&output.len()),
            "stream {at}: {expected:?}"
        );
    }
}

#[test]
fn damage_changes_nothing_before_it() {
    let mut random = Random(13);
    for at in 0..300 {
        let stream = Stream::random(&mut random);
        let mut bytes = stream.bytes.clone();
        let bit = 16 + random.below(bytes.len() * 8 - 16);
        bytes[bit / 8] ^= 1 << (bit % 8);
        let whole = stream.ends.partition_point(|&(bits, _)| bits <= bit);
        let written = stream.written(whole);
        let (output, _) = inflate(&bytes, &mut random);
        assert!(output.len() >= written, "stream {at}");
        assert!(output[..written] == stream.output[..written], "stream {at}");
    }
}

/// A stream of noise with a single block, whose code lengths `change` has changed.
fn with_code_lengths(random: &mut Random, change: impl Fn(&mut [u8; 320])) -> Vec<u8> {
    let mut lengths = [0; 320];
    let (literals, distances) = lengths.split_at_mut(288);
    // 254 codes of 8 bits and 4 of 9 bits are a whole code.
    literals[..254].fill(8);
    literals[254..258].fill(9);
    distances[..2].fill(1);
    change(&mut lengths);
    let mut stream = Stream::default();
    stream.put(0x78, 8);
    stream.put(0x9c, 8);
    stream.header(&lengths, true);
    for _ in 0..20_000 {
        stream.put(random.below(256), 8);
    }
    stream.bytes
}

/// The codes are looked at before anything is decoded, also where the block is long
/// enough for the lanes.
#[test]
fn codes_that_are_none_are_refused() {
    let mut random = Random(15);
    let mut refuse = |change: fn(&mut [u8; 320]), error| {
        let bytes = with_code_lengths(&mut random, change);
        assert_eq!(fdeflate::decompress_to_vec(&bytes), Err(error));
        assert_eq!(inflate(&bytes, &mut random), (Vec::new(), Some(error)));
    };
    // No end, one code too many, one too few, and the same of distances.
    refuse(
        |lengths| (lengths[256], lengths[258]) = (0, 9),
        DecompressionError::BadLiteralLengthHuffmanTree,
    );
    refuse(
        |lengths| lengths[258] = 9,
        DecompressionError::BadCodeLengthHuffmanTree,
    );
    refuse(
        |lengths| lengths[257] = 0,
        DecompressionError::BadCodeLengthHuffmanTree,
    );
    refuse(
        |lengths| lengths[290] = 1,
        DecompressionError::BadDistanceHuffmanTree,
    );
    refuse(
        |lengths| lengths[289] = 2,
        DecompressionError::BadDistanceHuffmanTree,
    );
}

/// What is wrong is said after all that comes before it, and what comes after it
/// is not looked at.
#[test]
fn a_match_that_is_none_is_refused() {
    let mut random = Random(14);
    for (before, error) in [
        // 1025 bytes back at the least.
        (1024, DecompressionError::DistanceTooFarBack),
        (4000, DecompressionError::InvalidDistanceCode),
    ] {
        for _ in 0..20 {
            // All literals, the end and one length, and one distance, whose code is
            // one bit: 0.
            let mut lengths = [0; 320];
            let (some, _) = lengths.split_at_mut(258);
            some.copy_from_slice(&random.code_lengths(258, 15, 60));
            random.shuffle(some);
            lengths[288 + 20] = 1;
            let mut stream = Stream::default();
            stream.put(0x78, 8);
            stream.put(0x9c, 8);
            stream.header(&lengths, true);
            let codes = codes(&lengths[..288]);
            let mut symbols = |stream: &mut Stream, count: usize| {
                for _ in 0..count {
                    let literal = random.below(256);
                    stream.symbol(&codes, literal);
                    stream.output.push(literal as u8);
                }
            };
            symbols(&mut stream, before);
            let output = stream.output.clone();
            stream.symbol(&codes, 257);
            stream.put(
                usize::from(error == DecompressionError::InvalidDistanceCode),
                1,
            );
            symbols(&mut stream, 9000);
            assert_eq!(inflate(&stream.bytes, &mut random), (output, Some(error)));
        }
    }
}
