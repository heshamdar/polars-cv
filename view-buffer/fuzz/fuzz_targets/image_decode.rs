//! Fuzz target: `ImageAdapter::decode` and `ImageAdapter::orientation` on
//! arbitrary bytes.
//!
//! Contract: `Err` or `Ok`, never a panic, undefined behaviour or an
//! allocation far past the decode budget (`image`'s default `Limits`, 512 MiB).
//! `scripts/fuzz.sh` sets `-malloc_limit_mb` to twice that, as a WebP without
//! alpha, lossless or animated, takes 4 bytes a pixel for an output of 3. An
//! accepted image is a rank-3 `[H, W, C]` buffer that reads back whole.
#![no_main]

use libfuzzer_sys::fuzz_target;
use view_buffer::ImageAdapter;

fuzz_target!(|data: &[u8]| {
    // OpenEXR is left out: exr 1.74.0 allocates a block's header-declared
    // size before reading it (a 783-byte file asks for 1.5 GiB), which stops
    // every run at the allocation limit. An upstream defect, not one this
    // crate can bound; the format rejoins when the `exr` crate bounds it.
    if data.starts_with(&[0x76, 0x2f, 0x31, 0x01]) {
        return;
    }
    std::hint::black_box(ImageAdapter::orientation(data));
    if let Ok(image) = ImageAdapter::decode(data) {
        assert_eq!(image.shape().len(), 3, "a decoded image is [H, W, C]");
        std::hint::black_box(image.to_contiguous());
    }
});
