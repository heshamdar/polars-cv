//! Fuzz target: the vendored zune-jpeg's decode, at each scale.
//!
//! Contract: `Err` or `Ok`, never a panic or undefined behaviour; an accepted
//! decode fills exactly the buffer `output_buffer_size` promised; and where the
//! crate's second decode, `decode_sound` (ARM), gives pixels, they are those, of
//! the image and of a window in it. The first input byte picks the scale (full, 1/2,
//! 1/4, 1/8) and an output colourspace, and with the input's length the window; the
//! rest is the JPEG. The decode is held to 4096 x 4096 so one
//! input cannot ask for the library's 16384 x 16384 ceiling (~800 MB) and stall
//! the fuzzer on memory rather than on a bug.
#![no_main]

use libfuzzer_sys::fuzz_target;
use zune_jpeg::zune_core::bytestream::ZCursor;
use zune_jpeg::zune_core::colorspace::ColorSpace;
use zune_jpeg::zune_core::options::DecoderOptions;
use zune_jpeg::{JpegDecoder, JpegScale};

fuzz_target!(|input: &[u8]| {
    let Some((&mode, jpeg)) = input.split_first() else {
        return;
    };
    let scale = [
        None,
        Some(JpegScale::Half),
        Some(JpegScale::Quarter),
        Some(JpegScale::Eighth),
    ][(mode & 3) as usize];
    let out = if mode & 4 == 0 {
        ColorSpace::RGB
    } else {
        ColorSpace::Luma
    };
    let options = DecoderOptions::default()
        .jpeg_set_out_colorspace(out)
        .jpeg_set_scale(scale)
        .set_max_width(4096)
        .set_max_height(4096);
    let mut decoder = JpegDecoder::new_with_options(ZCursor::new(jpeg), options);
    if decoder.decode_headers().is_err() {
        return;
    }
    let Some(expected) = decoder.output_buffer_size() else {
        return;
    };
    let Some((width, height)) = decoder.output_dimensions() else {
        return;
    };
    if width == 0 || height == 0 {
        return;
    }
    let side = |size: usize, by: usize| {
        let (a, b) = (input.len() * by % size, usize::from(mode) * by % size);
        a.min(b)..a.max(b) + 1
    };
    let window = [side(height, 7), side(width, 3)];
    #[cfg(target_arch = "aarch64")]
    let (sound, part) = (
        decoder.decode_sound(None, &view_buffer::Alone),
        decoder.decode_sound(Some(window.clone()), &view_buffer::Alone),
    );
    #[cfg(not(target_arch = "aarch64"))]
    let (sound, part): (Option<Vec<u8>>, Option<Vec<u8>>) = (None, None);
    let decoded = decoder.decode().ok();
    if let Some(pixels) = &decoded {
        assert_eq!(pixels.len(), expected);
    }
    assert!(sound.is_none() || sound == decoded);
    if let Some(part) = part {
        let pixels = decoded.expect("a file with a sound window decodes");
        let line = pixels.len() / height;
        let own = window[1].start * line / width..window[1].end * line / width;
        let cut = pixels.chunks_exact(line).skip(window[0].start).take(window[0].len());
        assert!(cut.flat_map(|line| &line[own.clone()]).eq(&part));
    }
});
