//! The PNG encoder writes the files of its release.
//!
//! The vendored `png` chooses each row's filter in one pass and the vendored
//! `fdeflate` codes eight bytes at a time (their VENDORED.md), and neither
//! changes a byte. The checksums here are those of the files that png 0.18.1
//! with fdeflate 0.3.7 write, as released.

use view_buffer::{ImageAdapter, ViewBuffer};

use crate::random::Random;

/// Rows whose residuals have what the compressor tells apart: runs of zeros of
/// every length up to hundreds, anywhere in a chunk of eight bytes and over
/// several, and literals with short and with long codes.
fn samples(random: &mut Random, row: usize, height: usize) -> Vec<u8> {
    let mut out: Vec<u8> = Vec::with_capacity(row * height + 700);
    let kind = random.below(5);
    while out.len() < row * height {
        let above = out.len().checked_sub(row).map_or(0, |at| out[at]);
        let (run, literals, spread) = match kind {
            0 => (0, 1, 256),
            1 => (random.below(12), random.below(5), 7),
            2 => (random.below(700), random.below(12), 256),
            3 => (random.below(2), 1, 3),
            _ => (random.below(40), 1, 256),
        };
        let last = out.last().copied().unwrap_or(above);
        out.extend((0..run).map(|_| last));
        for _ in 0..literals {
            let near = if kind == 3 { above } else { last };
            out.push(near.wrapping_add(random.below(spread) as u8));
        }
        if run + literals == 0 {
            out.push(above);
        }
    }
    out.truncate(row * height);
    if kind == 4 {
        // A mask, whose rows of zeros have no residuals by several filters.
        out.iter_mut().for_each(|sample| *sample &= 1);
    }
    // Rows for which the search for a filter ends early.
    for at in (row..row * height).step_by(row) {
        match random.below(8) {
            0 => out[at..at + row].fill(0),
            1 => out.copy_within(at - row..at, at),
            _ => {}
        }
    }
    out
}

/// FNV-1a.
pub fn checksum(hash: u64, bytes: &[u8]) -> u64 {
    let step = |hash: u64, &byte: &u8| (hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01B3);
    bytes.iter().fold(hash, step)
}

#[test]
fn a_png_is_the_released_encoders_file() {
    let mut random = Random(0x9E37_79B9_7F4A_7C15);
    for (channels, eight, sixteen) in RELEASED {
        for (bytes, expected) in [(1, eight), (2, sixteen)] {
            let mut hash = 0xCBF2_9CE4_8422_2325;
            for i in 0..300 {
                // One in 30 is wide, and one so narrow that its rows reach the
                // compressor in calls shorter than what it codes at a time.
                let (widest, tallest) = match i % 30 {
                    0 => (3000, 9),
                    1 => (3, 3000),
                    _ => (70, 9),
                };
                let (width, height) = (1 + random.below(widest), 1 + random.below(tallest));
                let data = samples(&mut random, width * channels * bytes, height);
                let shape = vec![height, width, channels];
                let image = if bytes == 1 {
                    ViewBuffer::from_vec_with_shape(data, shape)
                } else {
                    let pairs = data.as_chunks::<2>().0;
                    let wide: Vec<u16> =
                        pairs.iter().map(|&pair| u16::from_be_bytes(pair)).collect();
                    ViewBuffer::from_vec_with_shape(wide, shape)
                };
                let file = ImageAdapter::encode(&image, image::ImageFormat::Png).unwrap();
                let back = ImageAdapter::decode(&file).unwrap();
                assert!(
                    back.to_blob() == image.to_blob(),
                    "{width}x{height}x{channels}"
                );
                hash = checksum(hash, &file);
            }
            assert_eq!(
                hash, expected,
                "{channels} channels of {bytes} bytes: {hash:#018X}"
            );
        }
    }
}

/// A run of zeros that takes more than the compressor keeps before it writes,
/// and residuals that would soon overflow the sums the filter is chosen by.
#[test]
fn a_long_row_comes_back() {
    let mut zeros = vec![0_u8; 5_000_000];
    zeros[4_999_990] = 1;
    for row in [zeros, vec![128; 20_000]] {
        let shape = vec![1, row.len(), 1];
        let image = ViewBuffer::from_vec_with_shape(row, shape);
        let file = ImageAdapter::encode(&image, image::ImageFormat::Png).unwrap();
        assert!(ImageAdapter::decode(&file).unwrap().to_blob() == image.to_blob());
    }
}

/// By channels, for samples of 8 and of 16 bits.
const RELEASED: [(usize, u64, u64); 4] = [
    (1, 0xFF40_BDA0_41AF_31E5, 0x30F5_1D22_8B31_154D),
    (2, 0x6AF6_1C72_87B6_6DF7, 0xF40E_AF56_7319_F595),
    (3, 0x06D4_3455_94FC_6B70, 0x84FC_A3E4_CECB_5664),
    (4, 0xECBF_178E_0FCF_4735, 0xC971_7D58_7A6F_8BFE),
];
