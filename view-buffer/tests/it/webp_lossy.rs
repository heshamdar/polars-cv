//! The vendored image-webp's decode of lossy images, which has a path of its own
//! for x86-64 CPUs with AVX2 (`vendor/image-webp/src/lossy/avx2/`), on frames of
//! random bytes: whole, cut short and damaged, with alpha and without. What they
//! decode to, or the error, is held to the checksums of what the decoder made of
//! them before it had that path. So every CPU has to give the same, with the path
//! or without. In a debug build the path compares itself with the portable code
//! too, here and wherever a lossy image is decoded.

use std::io::Cursor;

use image_webp::WebPDecoder;

use crate::png_encode::checksum;
use crate::random::Random;

fn bytes(random: &mut Random, count: usize) -> Vec<u8> {
    let eights = (0..count.div_ceil(8)).flat_map(|_| random.next().to_le_bytes());
    eights.take(count).collect()
}

/// For the coefficients: with a few short stretches that have more ones than zeros,
/// which make some very large, or fewer, where blocks end early.
fn coefficients(random: &mut Random, count: usize) -> Vec<u8> {
    let mut data = bytes(random, count);
    for _ in 0..random.below(5) {
        let from = random.below(count + 1);
        let to = count.min(from + random.below(60));
        let ones = random.below(4) > 0;
        for byte in &mut data[from..to] {
            let other = random.next() as u8;
            *byte = if ones { *byte | other } else { *byte & other };
        }
    }
    data
}

/// A key frame that is random but for what makes it one. The fields of its header
/// have even odds, so these bytes give them any value: the filter and its levels,
/// the quantizers, the segments, the number of partitions. The modes and
/// coefficients are what is left of them.
fn frame(random: &mut Random, width: usize, height: usize) -> Vec<u8> {
    let macroblocks = width.div_ceil(16) * height.div_ceil(16);
    let mut first = bytes(random, 200 + 16 * macroblocks);
    // The colour space, which has to be 0.
    first[0] &= 0x7f;

    let tag = first.len() << 5 | 1 << 4;
    let mut frame = tag.to_le_bytes()[..3].to_vec();
    frame.extend([0x9d, 0x01, 0x2a]);
    frame.extend((width as u16).to_le_bytes());
    frame.extend((height as u16).to_le_bytes());
    frame.extend(first);
    // The sizes of all partitions but the last. If there are fewer than 8, the rest
    // of these sizes are data of the first one.
    let size = random.pick(&[0, 40, 200 * macroblocks]);
    for _ in 0..7 {
        frame.extend(&size.to_le_bytes()[..3]);
    }
    for _ in 0..8 {
        let mut partition = coefficients(random, size);
        // No encoder writes this first byte, and the decoder treats it apart.
        if size > 0 && random.below(40) == 0 {
            partition[0] = 255;
        }
        frame.extend(partition);
    }
    frame.extend(coefficients(random, 400 * macroblocks));
    frame
}

fn chunk(name: &[u8; 4], data: &[u8]) -> Vec<u8> {
    let mut chunk = name.to_vec();
    chunk.extend((data.len() as u32).to_le_bytes());
    chunk.extend(data);
    chunk.resize(chunk.len().next_multiple_of(2), 0);
    chunk
}

/// The file of a frame, with an alpha plane that is stored as it is or without.
fn file(random: &mut Random, frame: &[u8], alpha: Option<(usize, usize)>) -> Vec<u8> {
    let mut chunks = b"WEBP".to_vec();
    if let Some((width, height)) = alpha {
        let mut header = vec![0x10, 0, 0, 0];
        header.extend(&(width - 1).to_le_bytes()[..3]);
        header.extend(&(height - 1).to_le_bytes()[..3]);
        chunks.extend(chunk(b"VP8X", &header));
        let mut plane = vec![(random.below(4) << 2) as u8];
        plane.extend(bytes(random, width * height));
        chunks.extend(chunk(b"ALPH", &plane));
    }
    chunks.extend(chunk(b"VP8 ", frame));
    chunk(b"RIFF", &chunks)
}

/// The pixels, or the error.
fn decode(file: &[u8]) -> Result<Vec<u8>, String> {
    let mut decoder = WebPDecoder::new(Cursor::new(file)).map_err(|e| format!("{e:?}"))?;
    let mut pixels = vec![0; decoder.output_buffer_size().unwrap()];
    match decoder.read_image(&mut pixels) {
        Ok(()) => Ok(pixels),
        Err(e) => Err(format!("{e:?}")),
    }
}

/// How many of `count` files decode, and the checksum of what all of them do.
fn decodes(seed: u64, count: usize, alpha: bool, damage: bool) -> (usize, u64) {
    let random = &mut Random(seed);
    let (mut decoded, mut hash) = (0, 0xCBF2_9CE4_8422_2325);
    for _ in 0..count {
        // Beside and on the edges of macroblocks, and more and fewer of them than
        // the path wants for its tables.
        let [width, height] = [(); 2].map(|()| random.pick(&[1, 16, 33, 65, 80, 112, 160]));
        let (width, height) = (width + random.below(16), height + random.below(16));
        let mut data = frame(random, width, height);
        if damage {
            for _ in 0..random.below(4) {
                let at = random.below(data.len());
                data[at] = random.next() as u8;
            }
            data.truncate(data.len() - random.below(data.len()));
        }
        let data = file(random, &data, alpha.then_some((width, height)));
        hash = match decode(&data) {
            Ok(pixels) => {
                decoded += 1;
                checksum(hash, &pixels)
            }
            Err(error) => checksum(hash, error.as_bytes()),
        };
    }
    (decoded, hash)
}

#[test]
fn random_frames_decode_as_before() {
    let before = (169, 0xE53B_8FA7_FD7E_FDA7);
    assert_eq!(decodes(1, 300, false, false), before);
}

#[test]
fn random_frames_with_alpha_decode_as_before() {
    let before = (180, 0xCC46_F46B_CE6A_EA60);
    assert_eq!(decodes(2, 300, true, false), before);
}

#[test]
fn damaged_frames_decode_or_fail_as_before() {
    let before = (288, 0x39F3_D20D_521C_191F);
    assert_eq!(decodes(3, 600, false, true), before);
}
