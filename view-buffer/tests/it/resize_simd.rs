//! Every CPU extension of the vendored `fast_image_resize` writes the bytes
//! its portable kernels write for a u8 image. `neon_dot.rs`, the dot product
//! kernels, is ours (vendor/fast_image_resize/VENDORED.md); on x86 this holds
//! upstream's AVX2 and SSE4.1 kernels to the same.

use fast_image_resize::images::Image;
use fast_image_resize::{CpuExtensions, FilterType, PixelType, ResizeAlg, ResizeOptions, Resizer};

/// Noise with runs of black and white, whose sums reach furthest past 0 and
/// 255 under a filter with negative weights.
fn pixels(len: usize, seed: u64) -> Vec<u8> {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state >> 40
    };
    let mut out = Vec::with_capacity(len);
    while out.len() < len {
        let run = 1 + next() as usize % 9;
        match next() % 3 {
            0 => out.resize(out.len() + run, 0),
            1 => out.resize(out.len() + run, 255),
            _ => out.extend((0..run).map(|_| next() as u8)),
        }
    }
    out.truncate(len);
    out
}

fn assert_portable(src: (u32, u32), dst: (u32, u32), pixel: PixelType, options: &ResizeOptions) {
    let len = (src.0 * src.1) as usize * pixel.size();
    let image = Image::from_vec_u8(
        src.0,
        src.1,
        pixels(len, u64::from(src.0 * 91 + dst.1)),
        pixel,
    );
    let image = image.expect("a buffer of the image's size");
    let run = |mut resizer: Resizer| {
        let mut out = Image::new(dst.0, dst.1, pixel);
        resizer
            .resize(&image, &mut out, options)
            .expect("a valid resize");
        out.into_vec()
    };
    let mut portable = Resizer::new();
    // SAFETY: every CPU runs the portable kernels.
    unsafe { portable.set_cpu_extensions(CpuExtensions::None) };
    assert!(
        run(Resizer::new()) == run(portable),
        "{src:?} -> {dst:?} {pixel:?} {options:?}"
    );
}

const PIXELS: [PixelType; 4] = [
    PixelType::U8,
    PixelType::U8x2,
    PixelType::U8x3,
    PixelType::U8x4,
];

const ALGORITHMS: [ResizeAlg; 6] = [
    ResizeAlg::Convolution(FilterType::Lanczos3),
    ResizeAlg::Convolution(FilterType::Bilinear),
    ResizeAlg::Convolution(FilterType::CatmullRom),
    ResizeAlg::Convolution(FilterType::Gaussian),
    ResizeAlg::Interpolation(FilterType::Lanczos3),
    ResizeAlg::Interpolation(FilterType::Bilinear),
];

/// Every small size, which the dot product kernels leave to upstream's.
#[test]
fn every_small_size_is_the_portable_one() {
    for n in 1..=40 {
        for pixel in PIXELS {
            for (i, alg) in ALGORITHMS.into_iter().enumerate() {
                let options = ResizeOptions::new().resize_alg(alg);
                let other = (n * 7 + i as u32 * 5) % 41 + 1;
                assert_portable((n, 41 - n), (other, n), pixel, &options);
                assert_portable((other, n), (n, other), pixel, &options);
                // One axis alone: each pass on its own.
                assert_portable((n, other), (other, other), pixel, &options);
                assert_portable((other, n), (other, other), pixel, &options);
            }
        }
    }
}

/// Every remainder of a block of 32 columns, a register of 16 bytes, a group
/// of 4 pixels and the rows computed together, at sizes the dot product
/// kernels take: one axis at a time, so each pass on its own.
#[test]
fn every_remainder_is_the_portable_one() {
    for n in 0..32 {
        for (i, pixel) in PIXELS.into_iter().enumerate() {
            let options = ResizeOptions::new().resize_alg(ALGORITHMS[(n as usize + i) % 5]);
            assert_portable((97 + n, 40 + n), (61, 40 + n), pixel, &options);
            assert_portable((64 + n, 97 + n), (64 + n, 61), pixel, &options);
        }
    }
}

/// Windows of up to 60 weights, and crops whose edges fall between pixels.
#[test]
fn large_shrinks_and_crops_are_the_portable_ones() {
    for pixel in PIXELS {
        for alg in ALGORITHMS {
            let options = ResizeOptions::new().resize_alg(alg);
            assert_portable((317, 211), (32, 45), pixel, &options);
            assert_portable((317, 211), (224, 224), pixel, &options);
            let cropped = options.crop(3.3, 7.0, 250.2, 199.5);
            assert_portable((317, 211), (61, 33), pixel, &cropped);
        }
    }
}
