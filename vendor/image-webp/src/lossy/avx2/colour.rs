//! A row of pixels to RGB, with the chroma of `upsample_row_fancy`.
use core::arch::x86_64::*;

use super::super::yuv::{self, get_fancy_chroma_value, set_pixel};
use super::load;

/// Rows of fewer pixels are left to the portable code: the first pixel, 32 more and maybe a last one.
const MIN_WIDTH: usize = 34;

/// Fills a row from its luma and, for each chroma plane, the nearer and the farther row. Returns false,
/// having done nothing, if the CPU cannot do it or the row is too short. The alpha of RGBA is 0 until
/// `fill_alpha` sets it.
pub(in super::super) fn fill_row<const BPP: usize>(
    rgb: &mut [u8],
    y: &[u8],
    u: [&[u8]; 2],
    v: [&[u8]; 2],
) -> bool {
    if y.len() < MIN_WIDTH || !super::is_supported() {
        return false;
    }
    // SAFETY: the CPU has the instructions that the function is compiled with.
    #[allow(unsafe_code)]
    unsafe {
        fill_row_avx2::<BPP>(rgb, y, u, v);
    }

    #[cfg(debug_assertions)]
    {
        let [u, v] = [u, v].map(|[near, far]| {
            let mut row = vec![0; y.len()];
            yuv::upsample_row_fancy(&mut row, near, far);
            row
        });
        let mut portable = vec![0; rgb.len()];
        yuv::fill_row::<BPP>(&mut portable, y, &u, &v);
        let (pixels, portable) = (rgb.as_chunks::<BPP>().0, portable.as_chunks::<BPP>().0);
        assert!(
            pixels.iter().zip(portable).all(|(a, b)| a[..3] == b[..3]),
            "other colours than the portable conversion's"
        );
    }
    true
}

#[target_feature(enable = "avx2")]
fn fill_row_avx2<const BPP: usize>(rgb: &mut [u8], y: &[u8], u: [&[u8]; 2], v: [&[u8]; 2]) {
    let mut lone = |x: usize| {
        let [u, v] = [u, v].map(|[near, far]| {
            let (near, far) = (near[x / 2], far[x / 2]);
            get_fancy_chroma_value(near, near, far, far)
        });
        set_pixel(&mut rgb[BPP * x..][..BPP], y[x], u, v);
    };
    // The pixels between two chroma samples, 16 pairs at a time, the last of them maybe once more.
    lone(0);
    let end = y.len() - 1 + y.len() % 2;
    if end < y.len() {
        lone(end);
    }
    for x in (1..end).step_by(32).map(|x| x.min(end - 32)) {
        let [u, v] = [u, v].map(|rows| upsample(rows.map(|row| &row[x / 2..][..17])));
        let y = y[x..x + 32].try_into().unwrap();
        fill_32::<BPP>(&mut rgb[BPP * x..][..BPP * 32], y, u, v);
    }
}

/// 32 values between 17 samples of the nearer row and 17 of the farther, times 2^8, in the order of the
/// bytes that `_mm256_unpacklo_epi8` and `_mm256_unpackhi_epi8` take.
#[inline]
#[target_feature(enable = "avx2")]
fn upsample([near, far]: [&[u8]; 2]) -> [__m256i; 2] {
    // Two values lie between two samples, so each pair of them is there twice. The second half is loaded
    // from the second sample on.
    let pairs = [
        _mm256_setr_epi8(
            0, 1, 0, 1, 1, 2, 1, 2, 2, 3, 2, 3, 3, 4, 3, 4, //
            8, 9, 8, 9, 9, 10, 9, 10, 10, 11, 10, 11, 11, 12, 11, 12,
        ),
        _mm256_setr_epi8(
            3, 4, 3, 4, 4, 5, 4, 5, 5, 6, 5, 6, 6, 7, 6, 7, //
            11, 12, 11, 12, 12, 13, 12, 13, 13, 14, 13, 14, 14, 15, 14, 15,
        ),
    ];
    [0, 1].map(|half| {
        let weighted = |row: &[u8], weights| {
            let samples = load::<u8, 16>(row[half..half + 16].try_into().unwrap());
            let samples = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(samples), pairs[half]);
            _mm256_maddubs_epi16(samples, weights)
        };
        let near = weighted(near, _mm256_set1_epi32(i32::from_le_bytes([9, 3, 3, 9])));
        let far = weighted(far, _mm256_set1_epi32(i32::from_le_bytes([3, 1, 1, 3])));
        let sum = _mm256_add_epi16(_mm256_add_epi16(near, far), _mm256_set1_epi16(8));
        // The 4 fraction bits are dropped, for the 8 that are to be there.
        _mm256_and_si256(_mm256_slli_epi16::<4>(sum), _mm256_set1_epi16(!0xff))
    })
}

/// Converts 32 pixels, by the formulas of `yuv_to_r` and the others.
#[inline]
#[target_feature(enable = "avx2")]
fn fill_32<const BPP: usize>(rgb: &mut [u8], y: &[u8; 32], u: [__m256i; 2], v: [__m256i; 2]) {
    let zero = _mm256_setzero_si256();
    let set = |value: u16| _mm256_set1_epi16(value as i16);
    let times = |v, by| _mm256_mulhi_epu16(v, set(by));
    // SAFETY: reads the 32 bytes that `y` borrows.
    #[allow(unsafe_code)]
    let y = unsafe { _mm256_loadu_si256(y.as_ptr().cast()) };
    let y = [_mm256_unpacklo_epi8(zero, y), _mm256_unpackhi_epi8(zero, y)];

    let [lo, hi] = [0, 1].map(|half| {
        let (y, u, v) = (times(y[half], 19077), u[half], v[half]);
        let r = _mm256_subs_epu16(_mm256_add_epi16(y, times(v, 26149)), set(14234));
        let g = _mm256_subs_epu16(
            _mm256_add_epi16(y, set(8708)),
            _mm256_add_epi16(times(u, 6419), times(v, 13320)),
        );
        let b = _mm256_subs_epu16(_mm256_add_epi16(y, times(u, 33050)), set(17685));
        [r, g, b].map(|v| _mm256_srli_epi16::<6>(v))
    });
    let [r, g, b] = [0, 1, 2].map(|c| _mm256_packus_epi16(lo[c], hi[c]));

    let out: [__m256i; 4] = if BPP == 3 {
        // Where the bytes of a colour are to be, each third of them, and from which of the two others the
        // rest are.
        let place = |v, first: __m128i| _mm256_shuffle_epi8(v, _mm256_broadcastsi128_si256(first));
        let r = place(
            r,
            _mm_setr_epi8(0, 11, 6, 1, 12, 7, 2, 13, 8, 3, 14, 9, 4, 15, 10, 5),
        );
        let g = place(
            g,
            _mm_setr_epi8(5, 0, 11, 6, 1, 12, 7, 2, 13, 8, 3, 14, 9, 4, 15, 10),
        );
        let b = place(
            b,
            _mm_setr_epi8(10, 5, 0, 11, 6, 1, 12, 7, 2, 13, 8, 3, 14, 9, 4, 15),
        );
        let third = |at: i8| {
            let mut mask = [0; 16];
            let mut i = at as usize;
            while i < 16 {
                mask[i] = -1;
                i += 3;
            }
            _mm256_broadcastsi128_si256(load::<i8, 16>(&mask))
        };
        let (second, last) = (third(1), third(2));
        let mix = |a, b, c| _mm256_blendv_epi8(_mm256_blendv_epi8(a, b, second), c, last);
        let (p, q, s) = (mix(r, g, b), mix(g, b, r), mix(b, r, g));
        [
            _mm256_permute2x128_si256::<0x20>(p, q),
            _mm256_permute2x128_si256::<0x30>(s, p),
            _mm256_permute2x128_si256::<0x31>(q, s),
            zero,
        ]
    } else {
        let (rg, rg_after) = (_mm256_unpacklo_epi8(r, g), _mm256_unpackhi_epi8(r, g));
        let (b, b_after) = (_mm256_unpacklo_epi8(b, zero), _mm256_unpackhi_epi8(b, zero));
        let (p, q) = (_mm256_unpacklo_epi16(rg, b), _mm256_unpackhi_epi16(rg, b));
        let (s, t) = (
            _mm256_unpacklo_epi16(rg_after, b_after),
            _mm256_unpackhi_epi16(rg_after, b_after),
        );
        [
            _mm256_permute2x128_si256::<0x20>(p, q),
            _mm256_permute2x128_si256::<0x20>(s, t),
            _mm256_permute2x128_si256::<0x31>(p, q),
            _mm256_permute2x128_si256::<0x31>(s, t),
        ]
    };
    for (rgb, v) in rgb.as_chunks_mut::<32>().0.iter_mut().zip(out) {
        // SAFETY: writes the 32 bytes that `rgb` borrows.
        #[allow(unsafe_code)]
        unsafe {
            _mm256_storeu_si256(rgb.as_mut_ptr().cast(), v);
        }
    }
}
