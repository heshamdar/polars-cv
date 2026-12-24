//! u8 convolution with ARM's dot product instructions (`sdot`, ARMv8.2), the
//! same sums as `neon.rs` in a third of the time. (Local change: see the
//! vendoring notes.)
//!
//! `sdot` adds four products of i8 by i8 to each lane of an i32 sum. A pixel
//! `p` is a u8 and a weight `c` an i16, so with `q = 127 - p` and
//! `-c = 256 * high + low`, which all are i8:
//!
//! `Σ c * p  =  127 * Σ c  +  256 * Σ high * q  +  Σ low * q`
//!
//! in wrapping i32 arithmetic, exactly the sum the other kernels shift and
//! clip. The weights are negated so that the largest, never below -32639,
//! has a `high` of -128 and not of 128.
//!
//! The four pixels under a lane are a **group**: rows, or columns, `4 * g` to
//! `4 * g + 3` of the source. Pixels are laid out by group once, and an output
//! position takes whole groups, its weights zero where it has none.

use core::arch::aarch64::*;
use core::arch::asm;

use crate::compat::*;
use crate::convolution::optimisations::{CoefficientsI16Chunk, Normalizer16};
use crate::pixels::InnerPixel;
use crate::{ImageView, ImageViewMut};

/// Laying pixels out by group costs more than it saves with fewer weights a
/// position than this,
const MIN_WINDOW: usize = 4;
/// with fewer products in all,
const MIN_PRODUCTS: usize = 8_000;
/// with fewer loops across the image to use the layout's memory again,
const MIN_LOOPS: usize = 2;
/// or where a pixel is in fewer windows (there are a handful of positions).
const MIN_USES: f32 = 1.5;

/// What an output position takes, beside its weights.
struct Position {
    /// Its first group.
    first: usize,
    /// `127 * Σ c`, and the half that rounds the shift.
    bias: i32,
}

/// A normalizer's weights by group.
pub(crate) struct GroupWeights {
    positions: Vec<Position>,
    /// How many groups every position takes: as many as the one that needs
    /// most, for a loop whose end the CPU predicts.
    taken: usize,
    /// The low and high bytes for each group a position takes.
    weights: Vec<[[i8; 4]; 2]>,
    precision: u8,
}

impl GroupWeights {
    /// The weights of an axis of `source` pixels, for a kernel that computes
    /// `together` of each position's `across` values at a time.
    ///
    /// `None` where `neon.rs` is to run instead: the CPU has no `sdot`, it is
    /// not worth it (`MIN_WINDOW` and the constants after it), or a weight does
    /// not split (no built-in filter has one).
    pub fn new(
        normalizer: &Normalizer16,
        source: usize,
        across: usize,
        together: usize,
    ) -> Option<Self> {
        #[cfg(feature = "std")]
        let has_dot = std::arch::is_aarch64_feature_detected!("dotprod");
        #[cfg(not(feature = "std"))]
        let has_dot = cfg!(target_feature = "dotprod");
        if !has_dot {
            return None;
        }

        let groups = |chunk: &CoefficientsI16Chunk| {
            let start = chunk.start as usize;
            start / 4..(start + chunk.values().len()).div_ceil(4)
        };
        let chunks = normalizer.chunks();
        let windows = || chunks.iter().map(|c| c.values().len());
        let weights = windows().sum::<usize>();
        let uses = weights as f32 / source as f32;
        if windows().max()? < MIN_WINDOW
            || weights * across < MIN_PRODUCTS
            || across < MIN_LOOPS * together
            || uses < MIN_USES
        {
            return None;
        }
        let taken = chunks.iter().map(|c| groups(c).len()).max()?;
        let last_first = chunks.iter().map(|c| groups(c).end).max()? - taken;

        let half = 1i32 << (normalizer.precision() - 1);
        let mut positions = Vec::with_capacity(chunks.len());
        let mut weights = vec![[[0i8; 4]; 2]; chunks.len() * taken];
        for (chunk, weights) in chunks.iter().zip(weights.chunks_exact_mut(taken)) {
            let first = groups(chunk).start.min(last_first);
            let mut sum = 0i32;
            for (i, &c) in (chunk.start as usize - 4 * first..).zip(chunk.values()) {
                let negated = -i32::from(c);
                let low = negated as i8;
                let high = i8::try_from((negated - i32::from(low)) >> 8).ok()?;
                weights[i / 4][0][i % 4] = low;
                weights[i / 4][1][i % 4] = high;
                sum += i32::from(c);
            }
            positions.push(Position {
                first,
                bias: 127 * sum + half,
            });
        }
        Some(Self {
            positions,
            taken,
            weights,
            precision: normalizer.precision(),
        })
    }

    fn iter(&self) -> impl Iterator<Item = (&Position, &[[[i8; 4]; 2]])> {
        let weights = self.weights.chunks_exact(self.taken);
        self.positions.iter().zip(weights)
    }
}

/// `sum + Σ a * b` over the four bytes of each lane. (`vdotq_s32` is unstable.)
#[inline]
#[target_feature(enable = "neon,dotprod")]
unsafe fn sdot(mut sum: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
    asm!(
        "sdot {sum:v}.4s, {a:v}.16b, {b:v}.16b",
        sum = inout(vreg) sum,
        a = in(vreg) a,
        b = in(vreg) b,
        options(pure, nomem, nostack, preserves_flags),
    );
    sum
}

/// `4 * N` output values, unclipped: the weighted sums of `groups`, each `N`
/// registers of pixels.
///
/// For safety, `groups` must give one for each of `weights`.
#[inline]
#[target_feature(enable = "neon,dotprod")]
unsafe fn sum_groups<const N: usize>(
    groups: impl Iterator<Item = *const i8>,
    weights: &[[[i8; 4]; 2]],
    bias: i32,
    precision: u8,
) -> [int16x4_t; N] {
    let mut low = [vdupq_n_s32(bias); N];
    let mut high = [vdupq_n_s32(0); N];
    for (pixels, [w_low, w_high]) in groups.zip(weights) {
        let w_low = vreinterpretq_s8_s32(vdupq_n_s32(i32::from_ne_bytes(w_low.map(|w| w as u8))));
        let w_high = vreinterpretq_s8_s32(vdupq_n_s32(i32::from_ne_bytes(w_high.map(|w| w as u8))));
        for i in 0..N {
            let q = vld1q_s8(pixels.add(16 * i));
            low[i] = sdot(low[i], q, w_low);
            high[i] = sdot(high[i], q, w_high);
        }
    }
    let shift = vdupq_n_s32(-i32::from(precision));
    let mut sums = [vdup_n_s16(0); N];
    for i in 0..N {
        let sum = vaddq_s32(low[i], vshlq_n_s32::<8>(high[i]));
        sums[i] = vqmovn_s32(vshlq_s32(sum, shift));
    }
    sums
}

/// The 16 bytes of `row` from `at`, with zeros past its end.
#[inline(always)]
unsafe fn load_padded(row: &[u8], at: usize) -> uint8x16_t {
    if at + 16 <= row.len() {
        return vld1q_u8(row.as_ptr().add(at));
    }
    let mut padded = [0u8; 16];
    let rest = row.get(at..).unwrap_or(&[]);
    padded[..rest.len()].copy_from_slice(rest);
    vld1q_u8(padded.as_ptr())
}

/// The weights of [`vert_convolution`] for an image `height` rows tall, over
/// output rows of `width` pixels.
pub(crate) fn vert_weights<T: InnerPixel<Component = u8>>(
    normalizer: &Normalizer16,
    height: u32,
    width: u32,
) -> Option<GroupWeights> {
    let across = width as usize * T::count_of_components();
    GroupWeights::new(normalizer, height as usize, across, COLUMNS)
}

pub(crate) fn vert_convolution<T: InnerPixel<Component = u8>>(
    src_view: &impl ImageView<Pixel = T>,
    dst_view: &mut impl ImageViewMut<Pixel = T>,
    offset: u32,
    weights: &GroupWeights,
) {
    let first = offset as usize * T::count_of_components();
    let width = dst_view.width() as usize * T::count_of_components();
    let src_rows: Vec<&[u8]> = src_view
        .iter_rows(0)
        .map(|row| &T::components(row)[first..first + width])
        .collect();
    let dst_rows = dst_view.iter_rows_mut(0).map(T::components_mut);
    // SAFETY: `GroupWeights` exists, so the CPU has `sdot`; every source row
    // and output row is `width` long.
    unsafe { vert_convolution_rows(&src_rows, dst_rows, width, weights) }
}

/// Bytes of an output row computed together.
pub(crate) const COLUMNS: usize = 32;

/// For safety, it is necessary to ensure the following conditions:
/// - length of all rows must be equal to width
/// - the weights are those of an image of `src_rows.len()` rows
#[target_feature(enable = "neon,dotprod")]
unsafe fn vert_convolution_rows<'a>(
    src_rows: &[&[u8]],
    dst_rows: impl Iterator<Item = &'a mut [u8]>,
    width: usize,
    weights: &GroupWeights,
) {
    // The groups the current output row takes, each in the slot of its number.
    let slots = weights.taken;
    let slot_len = width.next_multiple_of(COLUMNS) * 4;
    let mut groups = vec![0i8; slots * slot_len];
    let mut held = vec![usize::MAX; slots];
    let mut taken = Vec::with_capacity(slots);

    for (dst, (position, row_weights)) in dst_rows.zip(weights.iter()) {
        for g in position.first..position.first + slots {
            let slot = g % slots;
            if held[slot] != g {
                let row = |i: usize| src_rows[(4 * g + i).min(src_rows.len() - 1)];
                let group = &mut groups[slot * slot_len..][..slot_len];
                interleave_rows([row(0), row(1), row(2), row(3)], group);
                held[slot] = g;
            }
        }
        // Once all are filled: a borrow to fill one would end these pointers.
        taken.clear();
        let taken_slots = (position.first..position.first + slots).map(|g| g % slots);
        taken.extend(taken_slots.map(|slot| groups[slot * slot_len..][..slot_len].as_ptr()));
        let sums = |x: usize| {
            sum_groups::<{ COLUMNS / 4 }>(
                taken.iter().map(|group| group.add(4 * x)),
                row_weights,
                position.bias,
                weights.precision,
            )
        };
        let whole = width - width % COLUMNS;
        for x in (0..whole).step_by(COLUMNS) {
            store(sums(x), dst.as_mut_ptr().add(x));
        }
        if whole < width {
            let mut last = [0u8; COLUMNS];
            store(sums(whole), last.as_mut_ptr());
            dst[whole..].copy_from_slice(&last[..width - whole]);
        }
    }
}

/// The `4 * N` values of `sums` as u8.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn store<const N: usize>(sums: [int16x4_t; N], out: *mut u8) {
    for i in 0..N / 2 {
        let values = vqmovun_s16(vcombine_s16(sums[2 * i], sums[2 * i + 1]));
        vst1_u8(out.add(8 * i), values);
    }
}

/// Four rows as one group a column.
///
/// For safety, `out` must hold four of the rows, each padded to a multiple of
/// 16 bytes.
#[target_feature(enable = "neon")]
unsafe fn interleave_rows(rows: [&[u8]; 4], out: &mut [i8]) {
    let flip = vdupq_n_u8(0x7f);
    for x in (0..rows[0].len()).step_by(16) {
        let [a, b, c, d] = rows.map(|row| veorq_u8(load_padded(row, x), flip));
        // Two rounds of zips, which are faster than an `st4`.
        let (even, odd) = (vzipq_u8(a, c), vzipq_u8(b, d));
        let (low, high) = (vzipq_u8(even.0, odd.0), vzipq_u8(even.1, odd.1));
        let out = out.as_mut_ptr().add(4 * x).cast::<u8>();
        for (i, group) in [low.0, low.1, high.0, high.1].into_iter().enumerate() {
            vst1q_u8(out.add(16 * i), group);
        }
    }
}

/// The weights of [`horiz_convolution`] for an image `width` pixels wide, over
/// `height` rows.
pub(crate) fn horiz_weights<T: InnerPixel<Component = u8>, const N: usize>(
    normalizer: &Normalizer16,
    width: u32,
    height: u32,
) -> Option<GroupWeights> {
    let across = height as usize * T::count_of_components();
    GroupWeights::new(normalizer, width as usize, across, 4 * N)
}

/// `N` registers hold a group's pixels of `4 * N / T::count_of_components()`
/// rows, which are computed together.
pub(crate) fn horiz_convolution<T: InnerPixel<Component = u8>, const N: usize>(
    src_view: &impl ImageView<Pixel = T>,
    dst_view: &mut impl ImageViewMut<Pixel = T>,
    offset: u32,
    weights: &GroupWeights,
) {
    let src_rows: Vec<&[u8]> = src_view.iter_rows(offset).map(T::components).collect();
    let mut dst_rows: Vec<&mut [T]> = dst_view.iter_rows_mut(0).collect();
    let rows_together = 4 * N / T::count_of_components();
    let (mut groups, mut columns) = (Vec::new(), Vec::new());
    for (src, dst) in src_rows
        .chunks(rows_together)
        .zip(dst_rows.chunks_mut(rows_together))
    {
        // SAFETY: `GroupWeights` exists, so the CPU has `sdot`; the source rows
        // are of one length, and the output rows as long as there are positions.
        unsafe { horiz_convolution_rows::<T, N>(src, dst, &mut groups, &mut columns, weights) }
    }
}

/// For safety, it is necessary to ensure the following conditions:
/// - length of all rows in src_rows must be equal, and the weights those of
///   rows that long
/// - weights.positions.len() == length of all rows in dst_rows
/// - src_rows.len() >= dst_rows.len(), neither more than the rows of `N`
#[target_feature(enable = "neon,dotprod")]
unsafe fn horiz_convolution_rows<T: InnerPixel<Component = u8>, const N: usize>(
    src_rows: &[&[u8]],
    dst_rows: &mut [&mut [T]],
    groups: &mut Vec<i8>,
    columns: &mut Vec<u8>,
    weights: &GroupWeights,
) {
    let channels = T::count_of_components();
    // A group's four pixels, of one row, by channel.
    let mut by_channel = [0u8; 16];
    for (i, at) in by_channel.iter_mut().enumerate() {
        *at = (i / 4 + channels * (i % 4)) as u8;
    }
    let by_channel = vld1q_u8(by_channel.as_ptr());
    let flip = vdupq_n_u8(0x7f);

    let group_len = 4 * channels;
    let count = src_rows[0].len().div_ceil(group_len);
    // A row's 16 bytes may reach over the next one's, written after it.
    groups.resize(count * 16 * N + 16, 0);
    for g in 0..count {
        let out = groups.as_mut_ptr().add(g * 16 * N);
        let at = g * group_len;
        let whole = at + 16 <= src_rows[0].len();
        for (i, row) in src_rows.iter().enumerate() {
            let pixels = match whole {
                true => vld1q_u8(row.as_ptr().add(at)),
                false => load_padded(row, at),
            };
            let pixels = veorq_u8(vqtbl1q_u8(pixels, by_channel), flip);
            vst1q_u8(out.add(i * group_len).cast(), pixels);
        }
    }

    // The output's columns, one after another: a value scattered to its row as
    // it is computed costs as much as the sums.
    columns.resize(weights.positions.len() * 4 * N, 0);
    for (x, (position, column_weights)) in weights.iter().enumerate() {
        let pixels = groups.as_ptr().add(position.first * 16 * N);
        let sums: [int16x4_t; N] = sum_groups(
            (0..).step_by(16 * N).map(|at| pixels.add(at)),
            column_weights,
            position.bias,
            weights.precision,
        );
        store(sums, columns.as_mut_ptr().add(x * 4 * N));
    }
    for (i, row) in dst_rows.iter_mut().enumerate() {
        for (x, pixel) in row.iter_mut().enumerate() {
            let at = x * 4 * N + i * channels;
            *pixel = columns.as_ptr().add(at).cast::<T>().read_unaligned();
        }
    }
}
