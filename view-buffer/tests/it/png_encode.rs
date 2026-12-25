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
fn checksum(hash: u64, bytes: &[u8]) -> u64 {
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
                let most = if i % 30 == 0 { 3000 } else { 70 };
                let (width, height) = (1 + random.below(most), 1 + random.below(9));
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

/// A run of zeros that takes more than the compressor keeps before it writes.
#[test]
fn a_row_of_five_million_zeros_comes_back() {
    let mut row = vec![0_u8; 5_000_000];
    row[4_999_990] = 1;
    let image = ViewBuffer::from_vec_with_shape(row, vec![1, 5_000_000, 1]);
    let file = ImageAdapter::encode(&image, image::ImageFormat::Png).unwrap();
    assert!(ImageAdapter::decode(&file).unwrap().to_blob() == image.to_blob());
}

/// By channels, for samples of 8 and of 16 bits.
const RELEASED: [(usize, u64, u64); 4] = [
    (1, 0x598E_C3F0_CF65_6105, 0x142E_577A_78E2_8C98),
    (2, 0x8AA5_6ED6_2815_050B, 0x6823_FB7F_0CAB_4D1C),
    (3, 0x30C0_0691_6EA2_22E9, 0xCE5E_2951_985D_CEE5),
    (4, 0x4A17_5967_F722_A5EA, 0xFB61_38AB_D93B_14AD),
];
