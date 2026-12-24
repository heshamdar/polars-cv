//! Unfiltering with NEON (aarch64 only; other targets keep the code in `mod.rs` and `paeth.rs`).
//!
//! * [`sub`]: one row, a prefix sum of whole pixels in a register.
//! * [`rows`]: several rows of any filter types at once, each `LAG` pixels behind the row above it,
//!   so that "above" and "above left" are ready when a pixel needs them (the wavefront order known
//!   from video deblocking and intra prediction). One register holds one pixel of every row.
//!
//! All loads and stores go through slices, so there is no unchecked access. `unsafe` is needed to
//! call a function that requires the target feature `neon`, and to load and store an array.
use super::RowFilter;
use crate::common::{BytesPerPixel, Info};
use core::arch::aarch64::*;

/// How many pixels a row runs behind the one above it. What is derived from the row above takes
/// about 20 cycles, the chain from pixel to pixel 8.
const LAG: usize = 3;

/// Rows of fewer pixels go one by one, as [`rows`] would spend most of its time on their ends.
const MIN_PIXELS: usize = 64;

/// The number of rows that [`rows`] takes at once, or 1 if it does not suit the image.
pub(crate) fn batch(info: &Info<'_>) -> usize {
    let bpp = info.bpp_in_prediction();
    let rowlen = info.checked_raw_row_length().unwrap_or(0);
    if info.interlaced || rowlen < MIN_PIXELS * bpp.into_usize() {
        return 1;
    }
    match bpp {
        BytesPerPixel::Six | BytesPerPixel::Eight => 2,
        _ => 4,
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

/// `Sub` for one row.
pub(super) fn sub(tbpp: BytesPerPixel, row: &mut [u8]) {
    // SAFETY: this module is compiled only where `neon` is part of the target's baseline.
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
}

/// Unfilters the first [`batch`] rows of `data` in place. Every row is `rowlen` bytes long and
/// starts with its filter type; `prev` is the unfiltered row above them, without filter type.
///
/// Returns `false`, and does nothing, if a filter type is unknown or one by one is faster.
pub(crate) fn rows(tbpp: BytesPerPixel, prev: &[u8], data: &mut [u8], rowlen: usize) -> bool {
    // SAFETY: this module is compiled only where `neon` is part of the target's baseline.
    #[allow(unsafe_code)]
    unsafe {
        match tbpp {
            BytesPerPixel::One => wave_any::<4, 1, 4>(prev, data, rowlen),
            BytesPerPixel::Two => wave_any::<4, 2, 8>(prev, data, rowlen),
            BytesPerPixel::Three => wave_any::<4, 3, 12>(prev, data, rowlen),
            BytesPerPixel::Four => wave_any::<4, 4, 16>(prev, data, rowlen),
            BytesPerPixel::Six => wave_any::<2, 6, 12>(prev, data, rowlen),
            BytesPerPixel::Eight => wave_any::<2, 8, 16>(prev, data, rowlen),
        }
    }
}

/// The first `N` bytes of `s`, then zeros.
#[inline]
#[target_feature(enable = "neon")]
fn get<const N: usize>(s: &[u8]) -> uint8x16_t {
    match N {
        4 => {
            let v = u32::from_le_bytes(s[..4].try_into().unwrap());
            vreinterpretq_u8_u32(vsetq_lane_u32::<0>(v, vdupq_n_u32(0)))
        }
        8 => {
            let v = u64::from_le_bytes(s[..8].try_into().unwrap());
            vreinterpretq_u8_u64(vsetq_lane_u64::<0>(v, vdupq_n_u64(0)))
        }
        12 => {
            let v = u32::from_le_bytes(s[8..12].try_into().unwrap());
            vreinterpretq_u8_u32(vsetq_lane_u32::<2>(v, vreinterpretq_u32_u8(get::<8>(s))))
        }
        _ => load(s[..16].try_into().unwrap()),
    }
}

/// Writes the first `N` bytes of `v`.
#[inline]
#[target_feature(enable = "neon")]
fn put<const N: usize>(s: &mut [u8], v: uint8x16_t) {
    let s = &mut s[..N];
    let (v4, v8) = (vreinterpretq_u32_u8(v), vreinterpretq_u64_u8(v));
    match N {
        4 => s.copy_from_slice(&vgetq_lane_u32::<0>(v4).to_le_bytes()),
        8 => s.copy_from_slice(&vgetq_lane_u64::<0>(v8).to_le_bytes()),
        12 => {
            s[..8].copy_from_slice(&vgetq_lane_u64::<0>(v8).to_le_bytes());
            s[8..].copy_from_slice(&vgetq_lane_u32::<2>(v4).to_le_bytes());
        }
        _ => s.copy_from_slice(&bytes(v)),
    }
}

#[inline]
#[target_feature(enable = "neon")]
fn load(b: &[u8; 16]) -> uint8x16_t {
    // SAFETY: reads the 16 bytes that `b` borrows.
    #[allow(unsafe_code)]
    unsafe {
        vld1q_u8(b.as_ptr())
    }
}

#[inline]
#[target_feature(enable = "neon")]
fn bytes(v: uint8x16_t) -> [u8; 16] {
    let mut b = [0; 16];
    // SAFETY: writes the 16 bytes of `b`.
    #[allow(unsafe_code)]
    unsafe {
        vst1q_u8(b.as_mut_ptr(), v)
    }
    b
}

/// `N` is a multiple of `BPP`: the bytes taken at a time.
#[target_feature(enable = "neon")]
fn sub_row<const BPP: usize, const N: usize>(row: &mut [u8]) {
    let last = const {
        let mut t = [0; 16];
        let mut i = 0;
        while i < 16 {
            t[i] = (N - BPP + i % BPP) as u8;
            i += 1;
        }
        t
    };
    let last = load(&last);
    let zero = vdupq_n_u8(0);
    // The pixel before this block, in every place.
    let mut left = zero;
    let mut at = 0;
    while at + 16 <= row.len() {
        let block = &mut row[at..at + 16];
        let mut v = get::<16>(block);
        // Now `v[i]` is one pixel; make it the sum of all from the start of the block.
        if BPP == 1 {
            v = vaddq_u8(v, vextq_u8::<15>(zero, v));
        }
        if BPP <= 2 {
            v = vaddq_u8(v, vextq_u8::<14>(zero, v));
        }
        if BPP == 3 {
            v = vaddq_u8(v, vextq_u8::<13>(zero, v));
        }
        if BPP <= 4 && BPP != 3 {
            v = vaddq_u8(v, vextq_u8::<12>(zero, v));
        }
        if BPP == 3 || BPP == 6 {
            v = vaddq_u8(v, vextq_u8::<10>(zero, v));
        } else {
            v = vaddq_u8(v, vextq_u8::<8>(zero, v));
        }
        put::<N>(block, vaddq_u8(v, left));
        left = vaddq_u8(left, vqtbl1q_u8(v, last));
        at += N;
    }
    let mut a = [0; BPP];
    a.copy_from_slice(&bytes(left)[..BPP]);
    for px in row[at..].chunks_exact_mut(BPP) {
        for (a, x) in a.iter_mut().zip(px) {
            *x = x.wrapping_add(*a);
            *a = *x;
        }
    }
}

#[inline]
#[target_feature(enable = "neon")]
fn wave_any<const K: usize, const BPP: usize, const N: usize>(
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
        (paeth, _) if paeth == K => wave::<K, BPP, N, PAETH>(prev, data, rowlen, filters),
        (_, avg) if avg == K => wave::<K, BPP, N, AVG>(prev, data, rowlen, filters),
        // `Avg` alone costs about half of what `Paeth` does.
        (paeth, avg) if 2 * paeth + avg < K => return false,
        _ => wave::<K, BPP, N, MIXED>(prev, data, rowlen, filters),
    }
    true
}

/// What the rows of one [`wave`] are.
const PAETH: u8 = 0;
const AVG: u8 = 1;
const MIXED: u8 = 2;

/// `K` rows by `K` pixels at a time, `N = K * BPP` bytes of each row.
#[target_feature(enable = "neon")]
fn wave<const K: usize, const BPP: usize, const N: usize, const KIND: u8>(
    prev: &[u8],
    data: &mut [u8],
    rowlen: usize,
    filters: [RowFilter; K],
) {
    // Pixels to and from lanes of 16 / K bytes, and what a pixel sees as "above": the row above
    // the first one (second register of `tbl`), and for other rows the output of the row before.
    let (spread, pack, above) = const {
        let lane = 16 / K;
        let (mut spread, mut pack, mut above) = ([255; 16], [255; 16], [[255; 16]; K]);
        let mut i = 0;
        while i < K {
            let mut j = 0;
            while j < BPP {
                spread[i * lane + j] = (i * BPP + j) as u8;
                pack[i * BPP + j] = (i * lane + j) as u8;
                j += 1;
            }
            let mut j = 0;
            while j < 16 {
                above[i][j] = if j < lane {
                    16 + i * lane + j
                } else {
                    j - lane
                } as u8;
                j += 1;
            }
            i += 1;
        }
        (spread, pack, above)
    };
    let (spread, pack) = (load(&spread), load(&pack));
    let above = above.map(|t| load(&t));
    // Looking a register up in itself hides from the compiler how it was made, see below.
    let same = load(&core::hint::black_box(core::array::from_fn(|i| i as u8)));

    // Lane masks for rows that are not `Paeth`. `Sub` is `Paeth` with nothing above. `Up` takes the
    // value above whatever is on the left, `NoFilter` does so with nothing above.
    let lanes = |on: fn(RowFilter) -> bool| {
        load(&core::array::from_fn(|i| {
            if on(filters[i / (16 / K)]) {
                255
            } else {
                0
            }
        }))
    };
    let see_above = lanes(|f| !matches!(f, RowFilter::NoFilter | RowFilter::Sub));
    let take_above = lanes(|f| matches!(f, RowFilter::NoFilter | RowFilter::Up));
    let avg = lanes(|f| f == RowFilter::Avg);

    // Row j is at pixel t - j * LAG when row 0 is at t. From `first` to `last` all are inside.
    let pixels = (rowlen - 1) / BPP;
    let first = ((K - 1) * LAG).next_multiple_of(K);
    let last = (pixels / K * K).max(first);
    let inside = |j: usize| (first - j * LAG) * BPP..(last - j * LAG) * BPP;
    let prev = &prev[..pixels * BPP];
    let mut data = data.chunks_exact_mut(rowlen);
    let mut rows: [&mut [u8]; K] =
        core::array::from_fn(|_| &mut data.next().unwrap()[1..][..pixels * BPP]);

    let one = vdupq_n_u8(1);
    // The last LAG outputs, oldest first, and the last "above".
    let mut out = [vdupq_n_u8(0); LAG];
    let mut b_before = vdupq_n_u8(0);
    let mut step = |mut up: uint8x16_t, mut x: [uint8x16_t; K]| {
        if N != 16 {
            up = vqtbl1q_u8(up, spread);
            x = x.map(|x| vqtbl1q_u8(x, spread));
        }
        x = transpose(x);
        for i in 0..K {
            let (x, a) = (&mut x[i], out[LAG - 1]);
            let mut b = vqtbl2q_u8(uint8x16x2_t(out[0], up), above[i]);
            if KIND == AVG {
                *x = vaddq_u8(*x, vhaddq_u8(a, b));
                out = [out[1], out[2], *x];
                continue;
            }
            if KIND == MIXED {
                b = vandq_u8(b, see_above);
            }
            let c = b_before;
            // For given b and c the predictor is a function of a. With d = |b - c| it is
            //   b if a lies from b towards c (and beyond), at most d + d / 2 away,
            //   c if a lies further that way, less than 3 * d away from b,
            //   a everywhere else.
            // (a == b counts as b, which is the same value.) `width` and `reach` are the last two
            // distances; `width` is cut at 0 or 255, whichever lies that way. "a in from..=from + n"
            // is `a - from <= n`, as the difference wraps for smaller a.
            let d = vabdq_u8(b, c);
            let below = vcltq_u8(b, c);
            let d3 = vqaddq_u8(vqaddq_u8(d, d), vqsubq_u8(d, one));
            let mut width = vminq_u8(veorq_u8(b, below), d3);
            let mut reach = vqaddq_u8(d, vshrq_n_u8::<1>(d));
            if KIND == MIXED {
                width = vorrq_u8(width, take_above);
                reach = vorrq_u8(reach, take_above);
            }
            let from = vqsubq_u8(b, vbicq_u8(width, below));
            let from_b = vqsubq_u8(b, vbicq_u8(reach, below));
            // `same` keeps the compiler from adding x after the choice, which is one operation
            // less but makes the chain from pixel to pixel longer.
            let (xb, xc) = (vqtbl1q_u8(vaddq_u8(*x, b), same), vaddq_u8(*x, c));

            // The chain: 8 cycles, and 2 more if there is `Avg`.
            let mut not_a = vcleq_u8(vsubq_u8(a, from), width);
            let is_b = vcleq_u8(vsubq_u8(a, from_b), reach);
            let mut from_a = a;
            if KIND == MIXED {
                from_a = vbslq_u8(avg, vhaddq_u8(a, b), a);
                not_a = vbicq_u8(not_a, avg);
            }
            *x = vbslq_u8(not_a, vbslq_u8(is_b, xb, xc), vaddq_u8(*x, from_a));
            b_before = b;
            out = [out[1], out[2], *x];
        }
        x = transpose(x);
        if N != 16 {
            x = x.map(|x| vqtbl1q_u8(x, pack));
        }
        x
    };

    let mut t = 0;
    while t < pixels + (K - 1) * LAG {
        if t == first && last > first {
            let mut j = 0;
            let mut blocks = rows.each_mut().map(|row| {
                j += 1;
                row[inside(j - 1)].chunks_exact_mut(N)
            });
            for up in prev[inside(0)].chunks_exact(N) {
                let block: [&mut [u8]; K] = core::array::from_fn(|j| blocks[j].next().unwrap());
                let r = step(get::<N>(up), core::array::from_fn(|j| get::<N>(block[j])));
                for j in 0..K {
                    put::<N>(block[j], r[j]);
                }
            }
            t = last;
        } else {
            let x = core::array::from_fn(|j| get_edge::<BPP, N>(rows[j], t, j * LAG));
            let r = step(get_edge::<BPP, N>(prev, t, 0), x);
            for j in 0..K {
                put_edge::<BPP, N>(rows[j], t, j * LAG, r[j]);
            }
            t += K;
        }
    }
}

/// Which bytes of a block that starts at pixel `t - lag` lie inside a row, and where.
#[inline]
fn overlap<const BPP: usize, const N: usize>(
    len: usize,
    t: usize,
    lag: usize,
) -> (usize, usize, usize) {
    let skip = (lag.saturating_sub(t) * BPP).min(N);
    let from = t.saturating_sub(lag) * BPP;
    let n = (N - skip).min((len / BPP * BPP).saturating_sub(from));
    (skip, from, n)
}

/// Like `get` at pixel `t - lag`, with zeros before and after the row.
#[inline(never)]
#[target_feature(enable = "neon")]
fn get_edge<const BPP: usize, const N: usize>(row: &[u8], t: usize, lag: usize) -> uint8x16_t {
    let (skip, from, n) = overlap::<BPP, N>(row.len(), t, lag);
    let mut b = [0; 16];
    if n > 0 {
        b[skip..skip + n].copy_from_slice(&row[from..from + n]);
    }
    load(&b)
}

#[inline(never)]
#[target_feature(enable = "neon")]
fn put_edge<const BPP: usize, const N: usize>(row: &mut [u8], t: usize, lag: usize, v: uint8x16_t) {
    let (skip, from, n) = overlap::<BPP, N>(row.len(), t, lag);
    let b = bytes(v);
    if n > 0 {
        row[from..from + n].copy_from_slice(&b[skip..skip + n]);
    }
}

/// Four registers of four lanes, or two of two.
#[inline]
#[target_feature(enable = "neon")]
fn transpose<const K: usize>(v: [uint8x16_t; K]) -> [uint8x16_t; K] {
    let mut r = v;
    if K == 4 {
        let w = [
            vreinterpretq_u32_u8(v[0]),
            vreinterpretq_u32_u8(v[1]),
            vreinterpretq_u32_u8(v[2]),
            vreinterpretq_u32_u8(v[3]),
        ];
        let lo = [vtrn1q_u32(w[0], w[1]), vtrn1q_u32(w[2], w[3])].map(|v| vreinterpretq_u64_u32(v));
        let hi = [vtrn2q_u32(w[0], w[1]), vtrn2q_u32(w[2], w[3])].map(|v| vreinterpretq_u64_u32(v));
        r[0] = vreinterpretq_u8_u64(vzip1q_u64(lo[0], lo[1]));
        r[1] = vreinterpretq_u8_u64(vzip1q_u64(hi[0], hi[1]));
        r[2] = vreinterpretq_u8_u64(vzip2q_u64(lo[0], lo[1]));
        r[3] = vreinterpretq_u8_u64(vzip2q_u64(hi[0], hi[1]));
    } else {
        let w = [vreinterpretq_u64_u8(v[0]), vreinterpretq_u64_u8(v[1])];
        r[0] = vreinterpretq_u8_u64(vzip1q_u64(w[0], w[1]));
        r[1] = vreinterpretq_u8_u64(vzip2q_u64(w[0], w[1]));
    }
    r
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `rows` against one row at a time, with bytes that hit the edges of the predictor.
    #[test]
    fn rows_like_single_rows() {
        let mut state = 1u32;
        let mut next = move || {
            state = state.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            state >> 16
        };
        for bpp in [1, 2, 3, 4, 6, 8] {
            let tbpp = BytesPerPixel::from_usize(bpp);
            let k = if bpp > 4 { 2 } else { 4 };
            for pixels in 1..60 {
                for round in 0..40 {
                    let len = pixels * bpp;
                    let mut byte = || match round % 4 {
                        0 => next() as u8,
                        1 => [0, 255, 1, 254, 127, 128][next() as usize % 6],
                        2 => (next() % 3) as u8,
                        _ => 120 + (next() % 16) as u8,
                    };
                    let prev: Vec<u8> = (0..len).map(|_| byte()).collect();
                    let mut data: Vec<u8> = (0..k * (len + 1)).map(|_| byte()).collect();
                    for (j, row) in data.chunks_exact_mut(len + 1).enumerate() {
                        row[0] = if round < 8 {
                            4
                        } else {
                            [4, 3, 1, 0, 2, 4, 3][(round + j * j) % 7]
                        };
                    }
                    let mut expected = data.clone();
                    let mut above = prev.clone();
                    for row in expected.chunks_exact_mut(len + 1) {
                        let filter = RowFilter::from_u8(row[0]).unwrap();
                        super::super::unfilter(filter, tbpp, &above, &mut row[1..]);
                        above.copy_from_slice(&row[1..]);
                    }
                    if rows(tbpp, &prev, &mut data, len + 1) {
                        assert_eq!(data, expected, "{bpp} bytes a pixel, {pixels} pixels");
                    }
                }
            }
        }
    }
}
