//! The loop filter: all edges of a macroblock, luma and chroma, in registers.
//!
//! Sections 15.2 and 15.3 of the specification, as in the `loop_filter` beside this module, on 32
//! positions along an edge at a time. An edge between macroblocks has 16 of luma and 8 of each of the
//! chroma planes, and so has the first edge between subblocks; the two after that have luma alone.
use core::arch::x86_64::*;
use std::io::Read;

use super::super::common::LumaMode;
use super::super::loop_filter::Limits;
use super::super::Vp8Decoder;
use super::{load, load4, load8, store, store8};

/// The samples across an edge, `p3 p2 p1 p0 | q0 q1 q2 q3`, one in each byte for the positions along it.
type Edge = [__m256i; 8];

#[inline]
#[target_feature(enable = "avx2")]
fn splat(v: i8) -> __m256i {
    _mm256_set1_epi8(v)
}

/// Unsigned samples to signed, and back.
#[inline]
#[target_feature(enable = "avx2")]
fn flip<const N: usize>(v: [__m256i; N]) -> [__m256i; N] {
    v.map(|v| _mm256_xor_si256(v, splat(-128)))
}

#[inline]
#[target_feature(enable = "avx2")]
fn abs_diff(a: __m256i, b: __m256i) -> __m256i {
    _mm256_or_si256(_mm256_subs_epu8(a, b), _mm256_subs_epu8(b, a))
}

/// All ones where `a` is not above `limit`.
#[inline]
#[target_feature(enable = "avx2")]
fn at_most(a: __m256i, limit: u8) -> __m256i {
    _mm256_cmpeq_epi8(
        _mm256_subs_epu8(a, splat(limit as i8)),
        _mm256_setzero_si256(),
    )
}

/// The simple filter's threshold, which the normal filter applies too.
#[inline]
#[target_feature(enable = "avx2")]
fn within_edge_limit(&[_, _, p1, p0, q0, q1, _, _]: &Edge, limit: u8) -> __m256i {
    let step = abs_diff(p0, q0);
    let half = _mm256_and_si256(_mm256_srli_epi16::<1>(abs_diff(p1, q1)), splat(0x7f));
    at_most(_mm256_adds_epu8(_mm256_adds_epu8(step, step), half), limit)
}

/// Where the normal filter applies, and where the variance at the edge is not high.
#[inline]
#[target_feature(enable = "avx2")]
fn normal_masks(edge: &Edge, limits: Limits) -> (__m256i, __m256i) {
    let &[p3, p2, p1, p0, q0, q1, q2, q3] = edge;
    let inner = _mm256_max_epu8(abs_diff(p1, p0), abs_diff(q1, q0));
    let outer = _mm256_max_epu8(
        _mm256_max_epu8(abs_diff(p3, p2), abs_diff(p2, p1)),
        _mm256_max_epu8(abs_diff(q3, q2), abs_diff(q2, q1)),
    );
    let on = _mm256_and_si256(
        within_edge_limit(edge, limits.edge_limit),
        at_most(_mm256_max_epu8(inner, outer), limits.interior_limit),
    );
    (on, at_most(inner, limits.hev_threshold))
}

/// `c(outer + 3 * (q0 - p0))`, by saturating steps.
#[inline]
#[target_feature(enable = "avx2")]
fn filter_value(outer: __m256i, p0: __m256i, q0: __m256i) -> __m256i {
    let step = _mm256_subs_epi8(q0, p0);
    _mm256_adds_epi8(_mm256_adds_epi8(_mm256_adds_epi8(outer, step), step), step)
}

/// `c(w + bias) >> 3`, plus 16 so that it can be shifted as an unsigned number.
#[inline]
#[target_feature(enable = "avx2")]
fn eighth_plus_16(w: __m256i, bias: i8) -> __m256i {
    let v = _mm256_adds_epu8(_mm256_xor_si256(w, splat(-128)), splat(bias));
    _mm256_and_si256(_mm256_srli_epi16::<3>(v), splat(0x1f))
}

#[inline]
#[target_feature(enable = "avx2")]
fn eighth(w: __m256i, bias: i8) -> __m256i {
    _mm256_sub_epi8(eighth_plus_16(w, bias), splat(16))
}

/// The simple filter, where `lanes` has ones.
#[inline]
#[target_feature(enable = "avx2")]
fn simple(edge: &mut Edge, limits: Limits, lanes: __m256i) {
    let on = _mm256_and_si256(within_edge_limit(edge, limits.edge_limit), lanes);
    let [_, _, p1, p0, q0, q1, _, _] = flip(*edge);
    let w = _mm256_and_si256(filter_value(_mm256_subs_epi8(p1, q1), p0, q0), on);
    [edge[3], edge[4]] = flip([
        _mm256_adds_epi8(p0, eighth(w, 3)),
        _mm256_subs_epi8(q0, eighth(w, 4)),
    ]);
}

/// The normal filter at an edge between subblocks, where `lanes` has ones.
#[inline]
#[target_feature(enable = "avx2")]
fn subblock(edge: &mut Edge, limits: Limits, lanes: __m256i) {
    let (on, flat) = normal_masks(edge, limits);
    let on = _mm256_and_si256(on, lanes);
    let [_, _, p1, p0, q0, q1, _, _] = flip(*edge);
    let outer = _mm256_andnot_si256(flat, _mm256_subs_epi8(p1, q1));
    let w = _mm256_and_si256(filter_value(outer, p0, q0), on);
    let a = eighth_plus_16(w, 4);
    // (a + 1) >> 1
    let half = _mm256_sub_epi8(_mm256_avg_epu8(a, _mm256_setzero_si256()), splat(8));
    let half = _mm256_and_si256(half, flat);
    [edge[2], edge[3], edge[4], edge[5]] = flip([
        _mm256_adds_epi8(p1, half),
        _mm256_adds_epi8(p0, eighth(w, 3)),
        _mm256_subs_epi8(q0, _mm256_sub_epi8(a, splat(16))),
        _mm256_subs_epi8(q1, half),
    ]);
}

/// The normal filter at an edge between macroblocks.
#[inline]
#[target_feature(enable = "avx2")]
fn macroblock(edge: &mut Edge, limits: Limits) {
    let (on, flat) = normal_masks(edge, limits);
    let [_, p2, p1, p0, q0, q1, q2, _] = flip(*edge);
    let w = _mm256_and_si256(filter_value(_mm256_subs_epi8(p1, q1), p0, q0), on);

    // Of these two filters one has the value and the other nothing.
    let sharp = _mm256_andnot_si256(flat, w);
    let flat = _mm256_and_si256(flat, w);

    // (9 * w + 63) >> 7, and the same for 18 and 27, in 16 bits.
    let zero = _mm256_setzero_si256();
    let nine = [
        _mm256_unpacklo_epi8(zero, flat),
        _mm256_unpackhi_epi8(zero, flat),
    ]
    .map(|v| _mm256_mulhi_epi16(v, _mm256_set1_epi16(9 << 8)));
    let plus_nine = |v: [__m256i; 2]| {
        [
            _mm256_add_epi16(v[0], nine[0]),
            _mm256_add_epi16(v[1], nine[1]),
        ]
    };
    let far = plus_nine([_mm256_set1_epi16(63); 2]);
    let middle = plus_nine(far);
    let near = plus_nine(middle);
    let [far, middle, near] = [far, middle, near]
        .map(|[lo, hi]| _mm256_packs_epi16(_mm256_srai_epi16::<7>(lo), _mm256_srai_epi16::<7>(hi)));

    let p0_change = _mm256_add_epi8(near, eighth(sharp, 3));
    let q0_change = _mm256_add_epi8(near, eighth(sharp, 4));
    [edge[1], edge[2], edge[3], edge[4], edge[5], edge[6]] = flip([
        _mm256_adds_epi8(p2, far),
        _mm256_adds_epi8(p1, middle),
        _mm256_adds_epi8(p0, p0_change),
        _mm256_subs_epi8(q0, q0_change),
        _mm256_subs_epi8(q1, middle),
        _mm256_subs_epi8(q2, far),
    ]);
}

/// Transposes the 16x16 bytes in each lane.
#[inline]
#[target_feature(enable = "avx2")]
fn transpose(mut v: [__m256i; 16]) -> [__m256i; 16] {
    // Interleaving the two halves moves the top bit of a byte's index to its bottom.
    for _ in 0..4 {
        let from = v;
        for i in 0..8 {
            v[2 * i] = _mm256_unpacklo_epi8(from[i], from[i + 8]);
            v[2 * i + 1] = _mm256_unpackhi_epi8(from[i], from[i + 8]);
        }
    }
    v
}

/// How a macroblock is filtered.
struct Filter {
    simple: bool,
    between_macroblocks: Limits,
    /// None if the edges between subblocks are left alone.
    between_subblocks: Option<Limits>,
}

impl Filter {
    /// Filters the edge between the first four registers and the next four, that of a macroblock.
    /// `luma` has ones in the lane with luma, the only plane that the simple filter is for.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn outer(&self, v: &mut [__m256i], luma: __m256i) {
        let edge: &mut Edge = v.try_into().unwrap();
        if self.simple {
            simple(edge, self.between_macroblocks, luma);
        } else {
            macroblock(edge, self.between_macroblocks);
        }
    }

    /// The same for an edge between subblocks, which is there in both lanes or only in luma's.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn inner(&self, limits: Limits, v: &mut [__m256i], luma: __m256i, both: bool) {
        let edge: &mut Edge = v.try_into().unwrap();
        if self.simple {
            simple(edge, limits, luma);
        } else {
            subblock(edge, limits, if both { splat(-1) } else { luma });
        }
    }

    /// Filters a macroblock of the rows that `y`, `u` and `v` begin with, or, if there is one above
    /// (`top`), whose last four rows of pixels they begin with. `x` is its first column in `u` and `v`,
    /// and `stride` the length of their rows.
    #[target_feature(enable = "avx2")]
    fn run(&self, y: &mut [u8], u: &mut [u8], v: &mut [u8], x: usize, stride: usize, top: bool) {
        let first = if top { 4 * stride } else { 0 };
        assert!(x + 8 <= stride);

        // The vertical edges. A register has a row, 16 pixels of luma and 8 of the one or the other
        // chroma plane, with the 4 before them. For the first two edges to be at the same place in both
        // lanes, the last 4 pixels of luma are where chroma leaves space:
        //     lower lane: chroma -4..8, luma 12..16      upper lane: luma -4..12
        let mut rows = [_mm256_setzero_si256(); 16];
        let mut lumas = y[2 * first..].chunks_exact(2 * stride);
        for (rows, plane) in rows.as_chunks_mut::<8>().0.iter_mut().zip([&*u, &*v]) {
            let chromas = plane[first..].chunks_exact(stride);
            for ((row, luma), chroma) in rows.iter_mut().zip(&mut lumas).zip(chromas) {
                let luma: [u8; 20] = with_left(luma, 2 * x);
                let chroma: [u8; 12] = with_left(chroma, x);
                let lower = _mm_insert_epi32::<2>(load8(&chroma), load4(&chroma[8..]));
                let lower = _mm_insert_epi32::<3>(lower, load4(&luma[16..]));
                *row = _mm256_set_m128i(load::<u8, 16>(luma[..16].try_into().unwrap()), lower);
            }
        }
        if x > 0 || self.between_subblocks.is_some() {
            let mut columns = transpose(rows);
            let luma = _mm256_setr_epi64x(0, 0, -1, -1);
            if x > 0 {
                self.outer(&mut columns[..8], luma);
            }
            if let Some(limits) = self.between_subblocks {
                self.inner(limits, &mut columns[4..12], luma, true);
                self.inner(limits, &mut columns[8..16], luma, false);
                // The last edge is between the two lanes: 8..12 are the upper ones, 12..16 the lower.
                let swap = |v| _mm256_permute2x128_si256::<0x01>(v, v);
                let [a, b, c, d] = [columns[12], columns[13], columns[14], columns[15]];
                let mut edge = [swap(a), swap(b), swap(c), swap(d), a, b, c, d];
                self.inner(limits, &mut edge, _mm256_setr_epi64x(-1, -1, 0, 0), false);
                columns[12] = edge[4];
                columns[13] = edge[5];
                columns[14] = _mm256_blend_epi32::<0xf0>(c, swap(edge[2]));
                columns[15] = _mm256_blend_epi32::<0xf0>(d, swap(edge[3]));
            }
            rows = transpose(columns);
        }
        if x > 0 {
            // The pixels before the macroblock are done. Those after them are written once more below.
            let mut lumas = y[2 * first..].chunks_exact_mut(2 * stride);
            for (rows, plane) in rows.as_chunks::<8>().0.iter().zip([&mut *u, &mut *v]) {
                let chromas = plane[first..].chunks_exact_mut(stride);
                for ((&row, luma), chroma) in rows.iter().zip(&mut lumas).zip(chromas) {
                    let luma = (&mut luma[2 * x - 4..2 * x + 12]).try_into().unwrap();
                    store(luma, _mm256_extracti128_si256::<1>(row));
                    store8(&mut chroma[x - 4..x + 4], _mm256_castsi256_si128(row));
                }
            }
        }

        // The horizontal edges. A register has a row again, but now all of luma in the lower lane, and
        // in the upper one the same row of both chroma planes. Before them, four rows of the macroblock
        // above.
        let mut lines = [_mm256_setzero_si256(); 20];
        let order = _mm256_setr_epi32(5, 6, 7, 3, 1, 2, 1, 2);
        for (line, &row) in lines[4..].iter_mut().zip(&rows) {
            *line = _mm256_permutevar8x32_epi32(row, order);
        }
        for i in 4..12 {
            lines[i] = _mm256_blend_epi32::<0xc0>(lines[i], lines[i + 8]);
        }
        let luma = _mm256_setr_epi64x(-1, -1, 0, 0);
        if top {
            let lumas = y.chunks_exact(2 * stride);
            let chromas = u.chunks_exact(stride).zip(v.chunks_exact(stride));
            for ((line, luma), (u, v)) in lines[..4].iter_mut().zip(lumas).zip(chromas) {
                let chroma = _mm_unpacklo_epi64(load8(&u[x..x + 8]), load8(&v[x..x + 8]));
                let luma: &[u8; 16] = luma[2 * x..2 * x + 16].try_into().unwrap();
                *line = _mm256_set_m128i(chroma, load(luma));
            }
            self.outer(&mut lines[..8], luma);
        }
        if let Some(limits) = self.between_subblocks {
            self.inner(limits, &mut lines[4..12], luma, true);
            self.inner(limits, &mut lines[8..16], luma, false);
            self.inner(limits, &mut lines[12..20], luma, false);
        }
        let lines = &lines[if top { 0 } else { 4 }..];
        for (&line, luma) in lines.iter().zip(y.chunks_exact_mut(2 * stride)) {
            let luma = (&mut luma[2 * x..2 * x + 16]).try_into().unwrap();
            store(luma, _mm256_castsi256_si128(line));
        }
        let chromas = u.chunks_exact_mut(stride).zip(v.chunks_exact_mut(stride));
        for (&line, (u, v)) in lines[..lines.len() - 8].iter().zip(chromas) {
            let chroma = _mm256_extracti128_si256::<1>(line);
            store8(&mut u[x..x + 8], chroma);
            store8(&mut v[x..x + 8], _mm_unpackhi_epi64(chroma, chroma));
        }
    }
}

/// `N` pixels of a row, beginning 4 before column `x`, or with zeros where that is outside the image.
#[inline(always)]
fn with_left<const N: usize>(row: &[u8], x: usize) -> [u8; N] {
    if x > 0 {
        row[x - 4..x - 4 + N].try_into().unwrap()
    } else {
        let mut out = [0; N];
        out[4..].copy_from_slice(&row[..N - 4]);
        out
    }
}

impl<R: Read> Vp8Decoder<R> {
    /// [`Vp8Decoder::loop_filter`] for the macroblocks of a row.
    #[target_feature(enable = "avx2")]
    pub(super) fn filter_row(&mut self, mby: usize) {
        let (width, stride) = (usize::from(self.mbwidth), 8 * usize::from(self.mbwidth));
        // The edges above a macroblock reach four rows of pixels into the one there.
        let above = if mby > 0 { 4 } else { 0 };
        let (start_luma, start) = ((16 * mby - above) * 2 * stride, (8 * mby - above) * stride);
        for mbx in 0..width {
            let mb = &self.macroblocks[mby * width + mbx];
            let (level, interior_limit, hev_threshold) = self.calculate_filter_parameters(mb);
            if level == 0 {
                continue;
            }
            let limits = |edge_limit| Limits {
                hev_threshold,
                interior_limit,
                edge_limit,
            };
            let has_inner_edges =
                mb.luma_mode == LumaMode::B || (!mb.coeffs_skipped && mb.non_zero_dct);
            let filter = Filter {
                simple: self.frame.filter_type,
                between_macroblocks: limits((level + 2) * 2 + interior_limit),
                between_subblocks: has_inner_edges.then(|| limits(level * 2 + interior_limit)),
            };
            filter.run(
                &mut self.frame.ybuf[start_luma..],
                &mut self.frame.ubuf[start..],
                &mut self.frame.vbuf[start..],
                8 * mbx,
                stride,
                mby > 0,
            );
        }
    }
}
