//! Fuzz target: `ImageAdapter::decode_png_rows` with fuzzed bytes and rows.
//!
//! Contract: `None` or the first `rows` rows of the image, never a panic or
//! undefined behaviour. The first two of the first four input bytes are `rows`
//! (a little-endian `u16`), the rest is the PNG.
#![no_main]

use libfuzzer_sys::fuzz_target;
use view_buffer::ImageAdapter;

fuzz_target!(|input: &[u8]| {
    let Some((head, png)) = input.split_first_chunk::<4>() else {
        return;
    };
    let rows = u16::from_le_bytes([head[0], head[1]]) as usize;
    if let Some(partial) = ImageAdapter::decode_png_rows(png, |_| Some(rows)) {
        assert_eq!(partial.shape()[0], rows, "the first `rows` rows");
        std::hint::black_box(partial.to_contiguous());
    }
});
