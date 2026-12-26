//! Unfiltering on x86-64.
//!
//! * [`rows`]: several rows of any filter types at once, as in `neon.rs`: each row is some pixels
//!   behind the row above it, so that "above" and "above left" are ready when a pixel needs them,
//!   and one register holds one pixel of every row. With AVX2 there are eight rows to a register,
//!   and each is a whole block behind, as a register of blocks is what is cheap to turn into one of
//!   pixels.
//! * [`sub`]: one row, a prefix sum of whole pixels in a register, with AVX2.
//! * [`paeth`]: one row, with the SSE2 that every x86-64 CPU has.
//!
//! All loads and stores go through slices, so there is no unchecked access. `unsafe` is needed to
//! call a function that requires a target feature, and to load and store an array.
use super::RowFilter;
use crate::common::{BytesPerPixel, Info};
use core::arch::x86_64::*;

/// Rows of fewer pixels go one by one, as [`rows`] would spend most of its time on their ends.
const MIN_PIXELS: usize = 64;

/// The number of rows that [`rows`] takes at once, or 1 if it does not suit the image or the CPU.
pub(crate) fn batch(info: &Info<'_>) -> usize {
    let bpp = info.bpp_in_prediction();
    let rowlen = info.checked_raw_row_length().unwrap_or(0);
    let is_small = info.interlaced || rowlen < MIN_PIXELS * bpp.into_usize();
    if is_small || !is_x86_feature_detected!("avx2") {
        return 1;
    }
    match bpp {
        BytesPerPixel::Six | BytesPerPixel::Eight => 4,
        _ => 8,
    }
}

/// Whether to call [`rows`] for a row with this filter type and those after it. Rows of the other
/// types cost next to nothing one by one, and then leave their place to another one.
pub(crate) fn is_worthwhile(filter: u8) -> bool {
    matches!(
        RowFilter::from_u8(filter),
        Some(RowFilter::Avg | RowFilter::Paeth)
    )
}

/// Unfilters the first [`batch`] rows of `data` in place. Every row is `rowlen` bytes long and
/// starts with its filter type; `prev` is the unfiltered row above them, without filter type.
///
/// Returns `false`, and does nothing, if a filter type is unknown or one by one is faster.
pub(crate) fn rows(tbpp: BytesPerPixel, prev: &[u8], data: &mut [u8], rowlen: usize) -> bool {
    if !is_x86_feature_detected!("avx2") {
        return false;
    }
    // SAFETY: the CPU has AVX2.
    #[allow(unsafe_code)]
    unsafe {
        match tbpp {
            BytesPerPixel::One => wave_any::<8, 4, 1, 4>(prev, data, rowlen),
            BytesPerPixel::Two => wave_any::<8, 4, 2, 8>(prev, data, rowlen),
            BytesPerPixel::Three => wave_any::<8, 4, 3, 12>(prev, data, rowlen),
            BytesPerPixel::Four => wave_any::<8, 4, 4, 16>(prev, data, rowlen),
            BytesPerPixel::Six => wave_any::<4, 2, 6, 12>(prev, data, rowlen),
            BytesPerPixel::Eight => wave_any::<4, 2, 8, 16>(prev, data, rowlen),
        }
    }
}

/// `Sub` for one row. Returns `false`, and does nothing, without AVX2.
pub(super) fn sub(tbpp: BytesPerPixel, row: &mut [u8]) -> bool {
    if !is_x86_feature_detected!("avx2") {
        return false;
    }
    // SAFETY: the CPU has AVX2.
    #[allow(unsafe_code)]
    unsafe {
        match tbpp {
            BytesPerPixel::One => sub_row::<1, 16>(row),
            BytesPerPixel::Two => sub_row::<2, 16>(row),
            BytesPerPixel::Three => sub_row::<3, 12>(row),
            BytesPerPixel::Four => sub_row::<4, 16>(row),
            BytesPerPixel::Six => sub_row::<6, 12>(row),
            BytesPerPixel::Eight => sub_row::<8, 16>(row),
        }
    }
    true
}

/// `Paeth` for one row.
pub(super) fn paeth(tbpp: BytesPerPixel, prev: &[u8], row: &mut [u8]) {
    // SAFETY: `sse2` is part of the target's baseline.
    #[allow(unsafe_code)]
    unsafe {
        match tbpp {
            BytesPerPixel::One => paeth_row::<1>(prev, row),
            BytesPerPixel::Two => paeth_row::<2>(prev, row),
            BytesPerPixel::Three => paeth_row::<3>(prev, row),
            BytesPerPixel::Four => paeth_row::<4>(prev, row),
            BytesPerPixel::Six => paeth_row::<6>(prev, row),
            BytesPerPixel::Eight => paeth_row::<8>(prev, row),
        }
    }
}

#[inline]
#[target_feature(enable = "avx2")]
fn load(b: &[u8; 16]) -> __m128i {
    // SAFETY: reads the 16 bytes that `b` borrows.
    #[allow(unsafe_code)]
    unsafe {
        _mm_loadu_si128(b.as_ptr().cast())
    }
}

#[inline]
#[target_feature(enable = "avx2")]
fn store(b: &mut [u8; 16], v: __m128i) {
    // SAFETY: writes the 16 bytes that `b` borrows.
    #[allow(unsafe_code)]
    unsafe {
        _mm_storeu_si128(b.as_mut_ptr().cast(), v)
    }
}

/// Writes the first 4, 8 or 16 bytes of `v`, as many as `N` at least.
#[inline]
#[target_feature(enable = "avx2")]
fn put<const N: usize>(b: &mut [u8], v: __m128i) {
    match N {
        4 => b[..4].copy_from_slice(&_mm_cvtsi128_si32(v).to_le_bytes()),
        8 => b[..8].copy_from_slice(&_mm_cvtsi128_si64(v).to_le_bytes()),
        _ => store(b.first_chunk_mut().unwrap(), v),
    }
}

#[target_feature(enable = "sse2")]
fn paeth_row<const BPP: usize>(prev: &[u8], row: &mut [u8]) {
    let zero = _mm_setzero_si128();
    // A pixel, 16 bits a byte.
    let wide = |px: &[u8; BPP]| {
        let mut b = [0; 8];
        b[..BPP].copy_from_slice(px);
        _mm_unpacklo_epi8(_mm_cvtsi64_si128(i64::from_le_bytes(b)), zero)
    };
    let (mut a, mut c) = (zero, zero);
    let above = prev.as_chunks::<BPP>().0;
    for (x, b) in row.as_chunks_mut::<BPP>().0.iter_mut().zip(above) {
        let b = wide(b);
        // As `filter_paeth_stbi` has it: with t = 3 * c - b - a the predictor is
        //   the smaller of a and b if t is no smaller than either,
        //   the larger if t is no larger than either,
        //   c if t is between them.
        // The next pixel waits for what comes after a alone. The subtraction saturates, which
        // 16 bits never do here, so that the compiler does not add a and b up first.
        let t = _mm_subs_epi16(_mm_add_epi16(_mm_add_epi16(c, c), c), b);
        let t = _mm_sub_epi16(t, a);
        let (small, large) = (_mm_min_epi16(a, b), _mm_max_epi16(a, b));
        // What the choice adds to c: the bytes of one of the two differences or none.
        let small = _mm_andnot_si128(_mm_cmpgt_epi16(large, t), _mm_sub_epi8(small, c));
        let large = _mm_andnot_si128(
            _mm_cmpgt_epi16(t, _mm_min_epi16(a, b)),
            _mm_sub_epi8(large, c),
        );
        a = _mm_add_epi8(_mm_add_epi8(wide(x), c), _mm_or_si128(small, large));
        c = b;
        let bytes = _mm_cvtsi128_si64(_mm_packus_epi16(a, a)).to_le_bytes();
        x.copy_from_slice(&bytes[..BPP]);
    }
}

/// `N` is a multiple of `BPP`: the bytes taken at a time.
#[target_feature(enable = "avx2")]
fn sub_row<const BPP: usize, const N: usize>(row: &mut [u8]) {
    // Of a block's sums the last pixel in all places, and after them the last bytes as they are.
    let last = const {
        let mut t = [0; 16];
        let mut i = 0;
        while i < 16 {
            t[i] = if i < N {
                N - BPP + i % BPP
            } else {
                i - (16 - N)
            } as u8;
            i += 1;
        }
        t
    };
    let last = load(&last);
    let row = row.as_chunks_mut::<BPP>().0.as_flattened_mut();
    let mut left = _mm_setzero_si128();
    let mut at = 0;
    while at + 16 <= row.len() {
        let block: &mut [u8; 16] = (&mut row[at..at + 16]).try_into().unwrap();
        let mut v = load(block);
        // Now `v[i]` is one pixel; make it the sum of all from the start of the block.
        if BPP == 1 {
            v = _mm_add_epi8(v, _mm_slli_si128::<1>(v));
        }
        if BPP <= 2 {
            v = _mm_add_epi8(v, _mm_slli_si128::<2>(v));
        }
        if BPP == 3 {
            v = _mm_add_epi8(v, _mm_slli_si128::<3>(v));
        }
        if BPP <= 4 && BPP != 3 {
            v = _mm_add_epi8(v, _mm_slli_si128::<4>(v));
        }
        if N == 12 {
            v = _mm_add_epi8(v, _mm_slli_si128::<6>(v));
        } else {
            v = _mm_add_epi8(v, _mm_slli_si128::<8>(v));
        }
        if N == 16 {
            store(block, _mm_add_epi8(v, left));
            left = _mm_add_epi8(left, _mm_shuffle_epi8(v, last));
        } else {
            v = _mm_add_epi8(v, left);
            if at == 0 {
                put::<8>(row, v);
                put::<4>(&mut row[8..], _mm_srli_si128::<8>(v));
            } else {
                // With the last bytes of the block before in front of it. The next load is of
                // nothing that this writes then, and has not to wait for it.
                let with_last = _mm_alignr_epi8::<12>(v, left);
                store((&mut row[at - 4..at + 12]).try_into().unwrap(), with_last);
            }
            left = _mm_shuffle_epi8(v, last);
        }
        at += N;
    }
    for i in at.max(BPP)..row.len() {
        row[i] = row[i].wrapping_add(row[i - BPP]);
    }
}

#[inline]
#[target_feature(enable = "avx2")]
fn wave_any<const K: usize, const S: usize, const BPP: usize, const N: usize>(
    prev: &[u8],
    data: &mut [u8],
    rowlen: usize,
) -> bool {
    if (rowlen - 1) % BPP != 0 {
        return false; // Not whole pixels: no such image exists, but `unfilter` defines it.
    }
    let mut filters = [RowFilter::NoFilter; K];
    for (f, row) in filters.iter_mut().zip(data.chunks_exact(rowlen)) {
        match RowFilter::from_u8(row[0]) {
            Some(x) => *f = x,
            None => return false,
        }
    }
    let count = |x| filters.iter().filter(|&&f| f == x).count();
    match (count(RowFilter::Paeth), count(RowFilter::Avg)) {
        // `Avg` alone costs about a third of what `Paeth` does.
        (paeth, avg) if 3 * paeth + avg <= K / 2 => return false,
        (paeth, _) if paeth == K => wave::<K, S, BPP, N, PAETH>(prev, data, rowlen, filters),
        (_, 0) => wave::<K, S, BPP, N, NO_AVG>(prev, data, rowlen, filters),
        _ => wave::<K, S, BPP, N, ANY>(prev, data, rowlen, filters),
    }
    true
}

/// What the rows of one [`wave`] are.
const PAETH: u8 = 0;
const NO_AVG: u8 = 1;
const ANY: u8 = 2;

/// `K` rows by blocks of `S = K / 2` pixels, `N = S * BPP` bytes. Row j is j blocks behind row 0.
#[target_feature(enable = "avx2")]
fn wave<const K: usize, const S: usize, const BPP: usize, const N: usize, const KIND: u8>(
    prev: &[u8],
    data: &mut [u8],
    rowlen: usize,
    filters: [RowFilter; K],
) {
    // The pixels of a block to lanes of 32 / K bytes, and back. A block of 12 bytes comes back to
    // the end of 16, after 4 that are free.
    let free = N.next_power_of_two() - N;
    let (spread, pack) = const {
        let lane = 16 / S;
        let (mut spread, mut pack) = ([255; 16], [255; 16]);
        let mut i = 0;
        while i < 16 {
            if i < N {
                spread[i / BPP * lane + i % BPP] = i as u8;
            }
            let from = (i + 2 * N - N.next_power_of_two()) % N;
            pack[i] = (from / BPP * lane + from % BPP) as u8;
            i += 1;
        }
        (spread, pack)
    };
    let spread = _mm256_broadcastsi128_si256(load(&spread));
    let pack = _mm256_broadcastsi128_si256(load(&pack));
    let down = _mm256_setr_epi32(0, 0, 1, 2, 3, 4, 5, 6);

    // Lane masks for rows that are not `Paeth`: its predictor is a or b where the other two are 0,
    // and 0 where all are.
    let lanes = |on: fn(RowFilter) -> bool| {
        let m: [i32; 8] = core::array::from_fn(|i| if on(filters[i * K / 8]) { -1 } else { 0 });
        _mm256_setr_epi32(m[0], m[1], m[2], m[3], m[4], m[5], m[6], m[7])
    };
    let see_left = lanes(|f| !matches!(f, RowFilter::NoFilter | RowFilter::Up));
    let see_above = lanes(|f| !matches!(f, RowFilter::NoFilter | RowFilter::Sub));
    let see_corner = lanes(|f| f == RowFilter::Paeth);
    let avg = lanes(|f| f == RowFilter::Avg);

    let (zero, one) = (_mm256_setzero_si256(), _mm256_set1_epi8(1));
    // The last block's pixels, and the last "above".
    let mut out = [zero; S];
    let mut b_before = zero;
    // From a block of every row, and that above the first one, to the blocks' pixels.
    let mut step = |up: &[u8; 16], x: [&[u8; 16]; K]| {
        let x = transpose::<S>(core::array::from_fn(|j| {
            let x = _mm256_set_m128i(load(x[j + S]), load(x[j]));
            match N {
                16 => x,
                _ => _mm256_shuffle_epi8(x, spread),
            }
        }));
        let mut a = out[S - 1];
        for i in 0..S {
            // What the row above has had here a block ago; above the first row it is `up`.
            let up = &up[i * BPP..];
            let mut b = if S == 4 {
                let up = _mm_cvtsi32_si128(i32::from_le_bytes(up[..4].try_into().unwrap()));
                let above = _mm256_permutevar8x32_epi32(out[i], down);
                _mm256_blend_epi32::<0b1>(above, _mm256_castsi128_si256(up))
            } else {
                let up = _mm_cvtsi64_si128(i64::from_le_bytes(up[..8].try_into().unwrap()));
                let above = _mm256_permute4x64_epi64::<0b10_01_00_00>(out[i]);
                _mm256_blend_epi32::<0b11>(above, _mm256_castsi128_si256(up))
            };
            let mut c = b_before;
            b_before = b;
            if KIND != PAETH {
                a = _mm256_and_si256(a, see_left);
                b = _mm256_and_si256(b, see_above);
                c = _mm256_and_si256(c, see_corner);
            }
            // The predictor is the larger of a and b if it is at least twice as far above c as
            // the smaller is below, the smaller if that is at least twice as far below, or else
            // c. Of one that is on the other side of c the distance is 0.
            let above = _mm256_subs_epu8(_mm256_max_epu8(a, b), c);
            let below = _mm256_subs_epu8(c, _mm256_min_epu8(a, b));
            let is_above = _mm256_subs_epu8(_mm256_adds_epu8(below, below), above);
            let is_below = _mm256_subs_epu8(_mm256_adds_epu8(above, above), below);
            let above = _mm256_and_si256(above, _mm256_cmpeq_epi8(is_above, zero));
            let below = _mm256_and_si256(below, _mm256_cmpeq_epi8(is_below, zero));
            let paeth = _mm256_sub_epi8(_mm256_add_epi8(_mm256_add_epi8(x[i], c), above), below);
            out[i] = paeth;
            if KIND == ANY {
                // The instruction rounds up.
                let odd = _mm256_and_si256(_mm256_xor_si256(a, b), one);
                let mean = _mm256_sub_epi8(_mm256_avg_epu8(a, b), odd);
                out[i] = _mm256_blendv_epi8(paeth, _mm256_add_epi8(x[i], mean), avg);
            }
            a = out[i];
        }
        transpose::<S>(out).map(|r| match N {
            16 => r,
            _ => _mm256_shuffle_epi8(r, pack),
        })
    };

    let len = rowlen - 1;
    let prev = &prev[..len];
    let mut data = data.chunks_exact_mut(rowlen);
    let mut rows: [&mut [u8]; K] = core::array::from_fn(|_| &mut data.next().unwrap()[1..][..len]);

    // The first blocks of a row, which 16 bytes can be loaded from, are read and written where they
    // are, the others in a copy of the row's end with zeros after it.
    let whole = (len + N).saturating_sub(16) / N;
    let blocks = len.div_ceil(N);
    let rest = len - whole * N;
    let end = |row: &[u8]| {
        let mut end = [0; 64];
        end[..rest].copy_from_slice(&row[whole * N..]);
        end
    };
    let prev_end = end(prev);
    let mut ends = rows.each_ref().map(|row| end(row));
    let part = |row: &[u8], end: &[u8; 64], block: usize| -> [u8; 16] {
        match block {
            _ if block < whole => *row[block * N..].first_chunk().unwrap(),
            _ if block < blocks => *end[(block - whole) * N..].first_chunk().unwrap(),
            _ => [0; 16],
        }
    };

    let mut before = [zero; S];
    let mut t = 0;
    while t < blocks + K - 1 {
        if t == K && t < whole {
            // Here all rows are inside. One slice of each, of the same length, so that there is
            // one check of where the block is for all of them.
            let size = (whole - t) * N;
            let window = size - N + 16;
            let up = &prev[t * N..][..window];
            let mut j = 0;
            let own = rows.each_mut().map(|row| {
                j += 1;
                &mut row[(t + 1 - j) * N - free..][..free + window]
            });
            for at in (0..size).step_by(N) {
                let up = up[at..].first_chunk().unwrap();
                let x = core::array::from_fn(|j| own[j][at..][free..].first_chunk().unwrap());
                let blocks = step(up, x);
                for j in 0..S {
                    // Where bytes are free the block before is written once more. The next load
                    // is of nothing that this writes then, and has not to wait for it.
                    let v = match free {
                        0 => blocks[j],
                        _ => _mm256_blend_epi32::<0b0001_0001>(blocks[j], before[j]),
                    };
                    put::<N>(&mut own[j][at..], _mm256_castsi256_si128(v));
                    put::<N>(&mut own[j + S][at..], _mm256_extracti128_si256::<1>(v));
                }
                before = blocks;
            }
            t = whole;
            continue;
        }
        // Row j is at block t - j, which can be before the first one or after the last.
        let x: [_; K] = core::array::from_fn(|j| part(rows[j], &ends[j], t.wrapping_sub(j)));
        before = step(&part(prev, &prev_end, t), x.each_ref());
        for j in 0..K {
            let mut block = [0; 16];
            let v = match j < S {
                true => _mm256_castsi256_si128(before[j]),
                false => _mm256_extracti128_si256::<1>(before[j - S]),
            };
            store(&mut block, v);
            let at = t.wrapping_sub(j);
            let to = match at {
                _ if at < whole => &mut rows[j][at * N..][..N],
                _ if at < blocks => &mut ends[j][(at - whole) * N..][..N],
                _ => continue,
            };
            to.copy_from_slice(&block[free..][..N]);
        }
        t += 1;
    }
    for (end, row) in ends.iter().zip(&mut rows) {
        row[whole * N..].copy_from_slice(&end[..rest]);
    }
}

/// In each half of the registers, `S` of `S` lanes each: lane i of register j to lane j of i.
#[inline]
#[target_feature(enable = "avx2")]
fn transpose<const S: usize>(v: [__m256i; S]) -> [__m256i; S] {
    let mut r = v;
    if S == 4 {
        let (low, low2) = (
            _mm256_unpacklo_epi32(v[0], v[1]),
            _mm256_unpacklo_epi32(v[2], v[3]),
        );
        let (high, high2) = (
            _mm256_unpackhi_epi32(v[0], v[1]),
            _mm256_unpackhi_epi32(v[2], v[3]),
        );
        r[0] = _mm256_unpacklo_epi64(low, low2);
        r[1] = _mm256_unpackhi_epi64(low, low2);
        r[2] = _mm256_unpacklo_epi64(high, high2);
        r[3] = _mm256_unpackhi_epi64(high, high2);
    } else {
        r[0] = _mm256_unpacklo_epi64(v[0], v[1]);
        r[1] = _mm256_unpackhi_epi64(v[0], v[1]);
    }
    r
}
