//! `ImageAdapter::decode_png_rows` (crop pushdown: stop inflating after the
//! last row a leading crop keeps) must produce exactly the first rows of the
//! full decode, for every PNG it accepts, and decline the ones it cannot
//! reproduce, which then decode in full.

use proptest::prelude::*;
use view_buffer::{DType, ImageAdapter, ViewBuffer};

use crate::random::Random;

fn encode(
    w: u32,
    h: u32,
    color: png::ColorType,
    depth: png::BitDepth,
    filter: png::Filter,
    seed: u64,
) -> Vec<u8> {
    let channels = match color {
        png::ColorType::Grayscale => 1,
        png::ColorType::GrayscaleAlpha => 2,
        png::ColorType::Rgb => 3,
        png::ColorType::Rgba => 4,
        png::ColorType::Indexed => 1,
    };
    let bytes_per = if depth == png::BitDepth::Sixteen {
        2
    } else {
        1
    };
    let mut state = seed | 1;
    let data: Vec<u8> = (0..(w * h) as usize * channels * bytes_per)
        .map(|i| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            // Smooth plus noise, so every filter type is exercised.
            ((i / 7) as u64 + (state >> 61)) as u8
        })
        .collect();
    let mut out = Vec::new();
    let mut enc = png::Encoder::new(&mut out, w, h);
    enc.set_color(color);
    enc.set_depth(depth);
    enc.set_filter(filter);
    if color == png::ColorType::Indexed {
        enc.set_palette((0..256 * 3).map(|i| i as u8).collect::<Vec<_>>());
    }
    let mut writer = enc.write_header().unwrap();
    writer.write_image_data(&data).unwrap();
    writer.finish().unwrap();
    out
}

fn first_rows(buf: &ViewBuffer, rows: usize) -> ViewBuffer {
    let s = buf.shape();
    buf.slice(&[0, 0, 0], &[rows, s[1], s[2]]).to_contiguous()
}

fn bytes_of(buf: &ViewBuffer) -> Vec<u8> {
    match buf.dtype() {
        DType::U8 => buf.as_slice::<u8>().to_vec(),
        DType::U16 => buf
            .as_slice::<u16>()
            .iter()
            .flat_map(|v| v.to_ne_bytes())
            .collect(),
        other => panic!("a PNG decodes to u8 or u16, not {other:?}"),
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(128))]

    #[test]
    fn rows_match_the_full_decode(
        (w, h) in (1u32..70, 2u32..70),
        color in prop::sample::select(vec![
            png::ColorType::Grayscale, png::ColorType::GrayscaleAlpha,
            png::ColorType::Rgb, png::ColorType::Rgba,
        ]),
        sixteen in any::<bool>(),
        filter in prop::sample::select(vec![
            png::Filter::NoFilter, png::Filter::Sub, png::Filter::Up,
            png::Filter::Avg, png::Filter::Paeth, png::Filter::Adaptive,
        ]),
        seed in any::<u64>(),
        at in any::<prop::sample::Index>(),
    ) {
        let depth = if sixteen { png::BitDepth::Sixteen } else { png::BitDepth::Eight };
        let bytes = encode(w, h, color, depth, filter, seed);
        let rows = 1 + at.index(h as usize - 1); // 1..h, strictly inside
        let full = ImageAdapter::decode(&bytes).unwrap();
        let got = ImageAdapter::decode_png_rows(&bytes, |_| Some(rows))
            .expect("an 8/16-bit, non-interlaced, palette-free PNG is accepted");
        let want = first_rows(&full, rows);
        prop_assert_eq!(got.dtype(), want.dtype());
        prop_assert_eq!(got.shape(), want.shape());
        prop_assert!(bytes_of(&got) == bytes_of(&want));
    }
}

#[test]
fn declines_what_it_cannot_reproduce() {
    let rgb = encode(
        9,
        9,
        png::ColorType::Rgb,
        png::BitDepth::Eight,
        png::Filter::Paeth,
        3,
    );
    let rows = |bytes: &[u8], count: usize| ImageAdapter::decode_png_rows(bytes, |_| Some(count));
    // The whole image, or none of it, is not a partial decode.
    assert!(rows(&rgb, 9).is_none());
    assert!(rows(&rgb, 0).is_none());
    // Nor is one where the caller, told the shape, asks for all of it.
    assert!(ImageAdapter::decode_png_rows(&rgb, |_| None).is_none());
    let half = ImageAdapter::decode_png_rows(&rgb, |[height, width, channels]| {
        assert_eq!((width, channels), (9, 3));
        Some(height / 2)
    });
    assert_eq!(half.unwrap().shape(), [4, 9, 3]);
    // Palette images expand differently: full decode.
    let indexed = encode(
        9,
        9,
        png::ColorType::Indexed,
        png::BitDepth::Eight,
        png::Filter::Sub,
        3,
    );
    assert!(rows(&indexed, 4).is_none());
    // A transparency key adds an alpha channel: full decode.
    let mut out = Vec::new();
    let mut enc = png::Encoder::new(&mut out, 4, 4);
    enc.set_color(png::ColorType::Rgb);
    enc.set_depth(png::BitDepth::Eight);
    enc.set_trns(vec![0u8, 0, 0, 0, 0, 0]);
    let mut writer = enc.write_header().unwrap();
    writer.write_image_data(&[7u8; 48]).unwrap();
    writer.finish().unwrap();
    assert!(rows(&out, 2).is_none());
    // Not a PNG.
    assert!(rows(b"\xff\xd8\xff\xe0 jpeg", 2).is_none());
}

/// A noise RGB PNG written in 1 KiB IDAT chunks (as encoders write larger
/// images), and the offset and length of its last IDAT chunk's data.
fn chunked_png() -> (Vec<u8>, usize, usize) {
    let (w, h) = (64u32, 128u32);
    let mut state = 0x2545_f491_4f6c_dd1du64;
    let data: Vec<u8> = (0..(w * h * 3) as usize)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state as u8
        })
        .collect();
    let mut bytes = Vec::new();
    {
        let mut enc = png::Encoder::new(&mut bytes, w, h);
        enc.set_color(png::ColorType::Rgb);
        enc.set_depth(png::BitDepth::Eight);
        enc.set_filter(png::Filter::NoFilter);
        let mut writer = enc.write_header().unwrap();
        let mut stream = writer.stream_writer_with_size(1024).unwrap();
        std::io::Write::write_all(&mut stream, &data).unwrap();
        stream.finish().unwrap();
    }
    let (mut at, mut last) = (8, None);
    while at + 8 <= bytes.len() {
        let len = u32::from_be_bytes(bytes[at..at + 4].try_into().unwrap()) as usize;
        if &bytes[at + 4..at + 8] == b"IDAT" {
            last = Some((at + 8, len));
        }
        at += 12 + len;
    }
    let (data_at, len) = last.expect("the image has IDAT chunks");
    (bytes, data_at, len)
}

#[test]
fn damage_in_a_later_chunk_is_not_read() {
    // The crop pushdown's one behaviour change, pinned: corruption in an IDAT
    // chunk after the kept rows' data (its CRC or its compressed bytes) no
    // longer fails the decode, since those chunks are never read.
    let (bytes, data_at, len) = chunked_png();
    let want = first_rows(&ImageAdapter::decode(&bytes).unwrap(), 8);
    for damaged_at in [data_at + len, data_at + len / 2] {
        let mut damaged = bytes.clone();
        damaged[damaged_at] ^= 0xff;
        assert!(ImageAdapter::decode(&damaged).is_err());
        let rows = ImageAdapter::decode_png_rows(&damaged, |_| Some(8));
        let rows = rows.expect("the kept rows are intact");
        assert_eq!(bytes_of(&rows), bytes_of(&want));
    }
}

#[test]
fn a_file_cut_short_fails_in_the_kept_rows_alone() {
    // As damage does: what is missing past the kept rows' data is never asked
    // for, while the full decode refuses the file.
    let (bytes, _, _) = chunked_png();
    let want = first_rows(&ImageAdapter::decode(&bytes).unwrap(), 8);
    let cut = &bytes[..bytes.len() / 2];
    assert!(ImageAdapter::decode(cut).is_err());
    let rows = |count: usize| ImageAdapter::decode_png_rows(cut, |_| Some(count));
    let kept = rows(8).expect("the kept rows are all there");
    assert_eq!(bytes_of(&kept), bytes_of(&want));
    assert!(rows(100).is_none());
}

/// The filters' definitions: what is added to a byte, given those to the left, above
/// and above left.
fn predicted(filter: u8, left: u8, up: u8, corner: u8) -> u8 {
    let from =
        |value: u8| (i16::from(left) + i16::from(up) - i16::from(corner) - i16::from(value)).abs();
    match filter {
        0 => 0,
        1 => left,
        2 => up,
        3 => ((u16::from(left) + u16::from(up)) / 2) as u8,
        // The first of them that is as near as any.
        _ => [left, up, corner]
            .into_iter()
            .min_by_key(|&value| from(value))
            .unwrap(),
    }
}

/// The decode undoes the filters of several rows at a time, four on ARM and eight on
/// x86-64 with AVX2. The rows here have them in any order, over any bytes, and are
/// held to the definitions.
#[test]
fn rows_of_every_filter_have_their_pixels() {
    let mut random = Random(1);
    for at in 0..300 {
        let (color, channels) = random.pick(&[
            (png::ColorType::Grayscale, 1),
            (png::ColorType::GrayscaleAlpha, 2),
            (png::ColorType::Rgb, 3),
            (png::ColorType::Rgba, 4),
        ]);
        let (depth, size) = random.pick(&[(png::BitDepth::Eight, 1), (png::BitDepth::Sixteen, 2)]);
        let (width, height) = (1 + random.below(150), 1 + random.below(30));
        let (pixel, line) = (channels * size, width * channels * size);
        let filters = random.pick(&[&[3][..], &[4], &[3, 4], &[0, 1, 2, 3, 4, 4]]);
        let most = random.pick(&[3, 16, 256]);
        // Above the first row all is zero.
        let (mut filtered, mut pixels) = (Vec::new(), vec![0; line]);
        for row in 0..height {
            let filter = random.pick(filters);
            filtered.push(filter);
            for x in 0..line {
                let up = pixels[row * line + x];
                let (left, corner) = match x.checked_sub(pixel) {
                    Some(x) => (pixels[(row + 1) * line + x], pixels[row * line + x]),
                    None => (0, 0),
                };
                let byte = random.below(most) as u8;
                filtered.push(byte);
                pixels.push(byte.wrapping_add(predicted(filter, left, up, corner)));
            }
        }
        let mut bytes = Vec::new();
        let mut encoder = png::Encoder::new(&mut bytes, width as u32, height as u32);
        encoder.set_color(color);
        encoder.set_depth(depth);
        let mut writer = encoder.write_header().unwrap();
        let data = fdeflate::compress_to_vec(&filtered);
        writer.write_chunk(png::chunk::IDAT, &data).unwrap();
        writer.finish().unwrap();

        let mut want = pixels.split_off(line);
        if size == 2 {
            for sample in want.as_chunks_mut().0 {
                *sample = u16::from_be_bytes(*sample).to_ne_bytes();
            }
        }
        let got = ImageAdapter::decode(&bytes).unwrap();
        assert!(
            bytes_of(&got) == want,
            "file {at}: {color:?} {depth:?} {filters:?}"
        );
    }
}

/// The chunks are whole, so that they are inflated together, but what they have is
/// broken at some place.
#[test]
fn a_broken_stream_in_whole_chunks_is_refused() {
    let mut random = Random(7);
    let (width, height) = (60, 50);
    let filtered: Vec<u8> = (0..height * (1 + width))
        .map(|at| {
            if at % (1 + width) == 0 {
                0
            } else {
                random.below(9) as u8
            }
        })
        .collect();
    let whole = fdeflate::compress_to_vec(&filtered);
    let mut refused = 0;
    for at in 2..whole.len() - 4 {
        let mut data = whole.clone();
        data[at] ^= 1 << random.below(8);
        let mut bytes = Vec::new();
        let mut encoder = png::Encoder::new(&mut bytes, width as u32, height as u32);
        encoder.set_color(png::ColorType::Grayscale);
        let mut writer = encoder.write_header().unwrap();
        for chunk in data.chunks(100) {
            writer.write_chunk(png::chunk::IDAT, chunk).unwrap();
        }
        drop(writer);
        refused += usize::from(ImageAdapter::decode(&bytes).is_err());
    }
    // Most often some code is none, or the stream ends elsewhere.
    assert!(refused > whole.len() / 4, "{refused} of {}", whole.len());
}
