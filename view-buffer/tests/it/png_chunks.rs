//! The vendored `png` on a damaged palette, and on a colour profile that inflates
//! without end (`vendor/png/VENDORED.md`).

use std::io::Write;

use view_buffer::ImageAdapter;

/// The bytes of a chunk, its checksum right.
fn chunk(kind: &[u8; 4], data: &[u8]) -> Vec<u8> {
    let body = [&kind[..], data].concat();
    let mut crc = flate2::Crc::new();
    crc.update(&body);
    let length = (data.len() as u32).to_be_bytes();
    [&length[..], &body, &crc.sum().to_be_bytes()].concat()
}

/// A PNG of 2x2 pixels of `colour` type, and with `chunks` before the pixels.
fn png(colour: png::ColorType, pixels: [&[u8]; 2], chunks: &[(&[u8; 4], &[u8])]) -> Vec<u8> {
    let header = [0, 0, 0, 2, 0, 0, 0, 2, 8, colour as u8, 0, 0, 0];
    let lines: Vec<u8> = pixels
        .iter()
        .flat_map(|line| [&[0], *line].concat())
        .collect();
    let mut file = b"\x89PNG\r\n\x1a\n".to_vec();
    file.extend(chunk(b"IHDR", &header));
    for (kind, data) in chunks {
        file.extend(chunk(kind, data));
    }
    file.extend(chunk(b"IDAT", &zlib(&lines)));
    file.extend(chunk(b"IEND", &[]));
    file
}

fn zlib(bytes: &[u8]) -> Vec<u8> {
    let mut zlib = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::fast());
    zlib.write_all(bytes).unwrap();
    zlib.finish().unwrap()
}

/// A palette whose length is no multiple of three is an error. It panicked, and in
/// the plugin that failed the whole query.
#[test]
fn a_palette_with_a_part_of_a_colour_is_refused() {
    let palette: Vec<u8> = (0..30).map(|k| k * 8).collect();
    for length in 3..=30 {
        let indexed = png(
            png::ColorType::Indexed,
            [&[0, 1], &[2, 0]],
            &[(b"PLTE", &palette[..length])],
        );
        let image = ImageAdapter::decode(&indexed);
        match length % 3 {
            0 => {
                let image = image.expect("a whole number of colours").to_contiguous();
                assert_eq!(image.shape(), [2, 2, 3]);
                assert_eq!(image.as_slice::<u8>()[..3], palette[..3]);
            }
            _ => {
                let error = image.expect_err("a part of a colour").to_string();
                assert!(error.contains("PLTE"), "{length}: {error}");
            }
        }
    }
}

/// Nothing reads the palette that an RGB image may suggest, so that does not matter.
#[test]
fn an_rgb_image_with_such_a_palette_still_decodes() {
    let lines: [&[u8]; 2] = [&[1, 2, 3, 4, 5, 6], &[7, 8, 9, 10, 11, 12]];
    let file = png(png::ColorType::Rgb, lines, &[(b"PLTE", &[9; 4])]);
    let image = ImageAdapter::decode(&file).unwrap().to_contiguous();
    assert_eq!(image.as_slice::<u8>(), lines.concat());
}

/// A profile of over 16 MiB is left out also where the decoder is given no limit, as
/// `image` gives the one of a PNG in an icon none: 1,000 times the size of the file.
#[test]
fn a_colour_profile_is_inflated_to_16_mib_at_most() {
    let lines: [&[u8]; 2] = [&[1, 2, 3, 4, 5, 6], &[7, 8, 9, 10, 11, 12]];
    for (length, is_kept) in [(3000, true), (16 << 20, true), ((16 << 20) + 1, false)] {
        let profile = [&b"name\0\0"[..], &zlib(&vec![0; length])].concat();
        let file = png(png::ColorType::Rgb, lines, &[(b"iCCP", &profile)]);
        let limits = png::Limits { bytes: usize::MAX };
        let decoder = png::Decoder::new_with_limits(std::io::Cursor::new(&file), limits);
        let mut reader = decoder.read_info().unwrap();
        let kept = reader
            .info()
            .icc_profile
            .as_ref()
            .map(|profile| profile.len());
        assert_eq!(kept, is_kept.then_some(length));
        let mut pixels = vec![0; reader.output_buffer_size().unwrap()];
        reader.next_frame(&mut pixels).unwrap();
        assert_eq!(pixels, lines.concat());
        assert!(ImageAdapter::decode(&file).is_ok());
    }
}
