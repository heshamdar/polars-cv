/*
 * Copyright (c) 2025.
 *
 * This software is free software;
 *
 * You can redistribute it or modify it under terms of the MIT, Apache License or Zlib license
 */

//! Aarch64 color conversion routines
//! NEON is mandatory on aarch64.

#![cfg(all(feature = "neon", all(target_arch = "aarch64", target_feature = "neon")))]
use core::arch::aarch64::{
    int16x8_t, int32x4_t, int8x16_t, uint8x16x3_t, uint8x16x4_t, vaddq_s16, vdupq_laneq_s16,
    vdupq_n_s16, vdupq_n_s32, vdupq_n_u8, vextq_s16, vget_low_s16, vget_low_s8, vld1q_s16,
    vmlal_high_laneq_s16, vmlal_laneq_s16, vmlaq_s16, vqmovun_high_s16, vqmovun_s16,
    vreinterpretq_s16_s32, vreinterpretq_s8_s16, vshll_high_n_s8, vshll_n_s8, vst3q_u8, vst4q_u8,
    vtrn2q_s8, vuzp2q_s16, vuzp2q_s8
};
use core::hint::black_box;

// Match native 16-bit fixed-point YCbCr -> RGB conversion bit-for-bit:
//   R = Y + (( 91881 * (Cr - 128) + 32768) >> 16)
//   G = Y + ((-46802 * (Cr - 128) - 22554 * (Cb - 128) + 32768) >> 16)
//   B = Y + ((116130 * (Cb - 128) + 32768) >> 16)
// With chroma doubled, c = 2 * (Cb - 128) or 2 * (Cr - 128), for all of 0..=255:
//   -46802 = 2 * -23401 and -22554 = 2 * -11277: G in 32 bits, of which the upper half is taken
//   sqrdmulh(c, 22971) = (91884 * (Cr - 128) + 32768) >> 16 == exact R - Y
//   sqrdmulh(c, 29033) = (116132 * (Cb - 128) + 32768) >> 16 == exact B - Y
const C_G_CB: i16 = -11_277;
const C_G_CR: i16 = -23_401;
const C_R_CR: i16 = 22_971;
const C_B_CB: i16 = 29_033;

#[inline(always)]
fn block<const CHANNELS: usize, const SWAP_RB: bool>(
    y: &[i16; 16], cb: &[i16; 16], cr: &[i16; 16], out: &mut [u8], offset: &mut usize
) {
    // check if we have enough space to write.
    let out = out
        .get_mut(*offset..*offset + 16 * CHANNELS)
        .expect("Slice to small cannot write");
    row::<CHANNELS, SWAP_RB>(y, cb, cr, out, 16);
    *offset += 16 * CHANNELS;
}

pub fn ycbcr_to_rgb_neon(
    y: &[i16; 16], cb: &[i16; 16], cr: &[i16; 16], out: &mut [u8], offset: &mut usize
) {
    block::<3, false>(y, cb, cr, out, offset);
}

pub fn ycbcr_to_bgr_neon(
    y: &[i16; 16], cb: &[i16; 16], cr: &[i16; 16], out: &mut [u8], offset: &mut usize
) {
    block::<3, true>(y, cb, cr, out, offset);
}

pub fn ycbcr_to_rgba_neon(
    y: &[i16; 16], cb: &[i16; 16], cr: &[i16; 16], out: &mut [u8], offset: &mut usize
) {
    block::<4, false>(y, cb, cr, out, offset);
}

pub fn ycbcr_to_bgra_neon(
    y: &[i16; 16], cb: &[i16; 16], cr: &[i16; 16], out: &mut [u8], offset: &mut usize
) {
    block::<4, true>(y, cb, cr, out, offset);
}

/// The constants of [`rgb_16`] in registers.
///
/// Every constant here and in [`Filter`] goes through `black_box` once a row.
/// Where the compiler knows them it undoes the multiply-accumulates, which cost
/// as much as an addition: a product used twice is computed once and added
/// twice, a rounding constant is moved into an addition of its own.
pub(super) struct Weights {
    /// [`C_G_CB`], [`C_G_CR`], [`C_R_CR`] and [`C_B_CB`]
    pub(super) mul: int16x8_t,
    /// 0.5 in 16.16 fixed point
    pub(super) half: int32x4_t,
    two:   int16x8_t,
    /// -128 doubled
    minus: int16x8_t
}

#[inline(always)]
pub(super) fn weights() -> Weights {
    // SAFETY: NEON is part of the target; these build registers, one of them from
    // an array of eight.
    unsafe {
        Weights {
            mul:   black_box(vld1q_s16([C_G_CB, C_G_CR, C_R_CR, C_B_CB, 0, 0, 0, 0].as_ptr())),
            half:  black_box(vdupq_n_s32(1 << 15)),
            two:   black_box(vdupq_n_s16(2)),
            minus: black_box(vdupq_n_s16(-256))
        }
    }
}

/// `y + ((2 * chroma * K) >> 16)` rounded half up, for `K` in lane `LANE` of `mul`.
#[inline(always)]
fn add_scaled<const LANE: i32>(y: int16x8_t, chroma: int16x8_t, mul: int16x8_t) -> int16x8_t {
    // SAFETY: the target has NEON, and RDM where its instruction is used. Neither
    // form can saturate: |y| <= 255 and the product is at most 227.
    #[cfg(target_feature = "rdm")]
    unsafe {
        core::arch::aarch64::vqrdmlahq_laneq_s16::<LANE>(y, chroma, mul)
    }
    #[cfg(not(target_feature = "rdm"))]
    unsafe {
        vaddq_s16(y, core::arch::aarch64::vqrdmulhq_laneq_s16::<LANE>(chroma, mul))
    }
}

/// Eight green samples not yet clamped, from chroma doubled and centred on 0.
#[inline(always)]
fn green_8(y: int16x8_t, cb: int16x8_t, cr: int16x8_t, w: &Weights) -> int16x8_t {
    // SAFETY: NEON is part of the target; no memory is touched.
    unsafe {
        let lo = vmlal_laneq_s16::<0>(w.half, vget_low_s16(cb), w.mul);
        let lo = vmlal_laneq_s16::<1>(lo, vget_low_s16(cr), w.mul);
        let hi = vmlal_high_laneq_s16::<0>(w.half, cb, w.mul);
        let hi = vmlal_high_laneq_s16::<1>(hi, cr, w.mul);
        // The upper halves are the sums shifted right by 16.
        vaddq_s16(y, vuzp2q_s16(vreinterpretq_s16_s32(lo), vreinterpretq_s16_s32(hi)))
    }
}

/// Sixteen pixels from luma in `0..=255` and chroma doubled and centred on 0.
#[inline(always)]
fn rgb_16(y: [int16x8_t; 2], cb: [int16x8_t; 2], cr: [int16x8_t; 2], w: &Weights) -> uint8x16x3_t {
    let r = [add_scaled::<2>(y[0], cr[0], w.mul), add_scaled::<2>(y[1], cr[1], w.mul)];
    let g = [green_8(y[0], cb[0], cr[0], w), green_8(y[1], cb[1], cr[1], w)];
    let b = [add_scaled::<3>(y[0], cb[0], w.mul), add_scaled::<3>(y[1], cb[1], w.mul)];
    // SAFETY: NEON is part of the target; no memory is touched.
    let clamp = |v: [int16x8_t; 2]| unsafe { vqmovun_high_s16(vqmovun_s16(v[0]), v[1]) };
    uint8x16x3_t(clamp(r), clamp(g), clamp(b))
}

/// Write 16 pixels to `out`, which has to have room for them.
#[inline(always)]
pub(super) fn store_16<const CHANNELS: usize, const SWAP_RB: bool>(p: uint8x16x3_t, out: &mut [u8]) {
    let uint8x16x3_t(r, g, b) = p;
    let (r, b) = if SWAP_RB { (b, r) } else { (r, b) };
    assert!(out.len() >= 16 * CHANNELS && (CHANNELS == 3 || CHANNELS == 4));
    // SAFETY: just checked: the stores write 16 * CHANNELS bytes.
    unsafe {
        if CHANNELS == 4 {
            vst4q_u8(out.as_mut_ptr(), uint8x16x4_t(r, g, b, vdupq_n_u8(255)));
        } else {
            vst3q_u8(out.as_mut_ptr(), uint8x16x3_t(r, g, b));
        }
    }
}

/// Write as many of 16 pixels as `out` has room for.
#[inline(always)]
pub(super) fn store_part<const CHANNELS: usize, const SWAP_RB: bool>(
    p: uint8x16x3_t, out: &mut [u8]
) {
    let mut pixels = [0; 64];
    store_16::<CHANNELS, SWAP_RB>(p, &mut pixels);
    out.copy_from_slice(&pixels[..out.len()]);
}

/// Eight samples at `row[at..]`.
#[inline(always)]
fn load_8(row: &[i16], at: usize) -> int16x8_t {
    let from = &row[at..at + 8];
    // SAFETY: `from` is eight readable samples.
    unsafe { vld1q_s16(from.as_ptr()) }
}

/// Chroma of 16 pixels, centred on 0, doubled and widened.
#[inline(always)]
pub(super) fn double_16(c: int8x16_t) -> [int16x8_t; 2] {
    // SAFETY: NEON is part of the target; no memory is touched.
    unsafe { [vshll_n_s8::<1>(vget_low_s8(c)), vshll_high_n_s8::<1>(c)] }
}

/// The constants of the 4:2:0 filter, see [`Weights`] for why they are hidden.
struct Filter {
    /// 3, twice: with one register for both phases the product is shared
    three: [int16x8_t; 2],
    k16:   int16x8_t,
    k48:   int16x8_t,
    even:  int16x8_t,
    odd:   int16x8_t
}

/// `3 * row[x] + row[x - 1]` and `3 * row[x] + row[x + 1]` for eight `x` from `c`.
/// `FIRST` and `LAST` repeat the sample at the row's edge.
#[inline(always)]
fn sums<const FIRST: bool, const LAST: bool>(
    row: &[i16], c: usize, three: [int16x8_t; 2]
) -> (int16x8_t, int16x8_t) {
    let cur = load_8(row, c);
    // SAFETY: NEON is part of the target; no memory is touched.
    unsafe {
        let prev = if FIRST {
            vextq_s16::<7>(vdupq_laneq_s16::<0>(cur), cur)
        } else {
            load_8(row, c - 1)
        };
        let next = if LAST {
            vextq_s16::<1>(cur, vdupq_laneq_s16::<7>(cur))
        } else {
            load_8(row, c + 1)
        };
        (vmlaq_s16(prev, cur, three[0]), vmlaq_s16(next, cur, three[1]))
    }
}

/// Chroma of 16 pixels in each of the two rows of a pair, centred on 0.
///
/// A sample is `(3 * (3a + b) + (3c + d) + 8) >> 4`, with 7 for 8 at odd `x`:
/// `a` is the nearest sample, `b` its neighbour in the row, `c` and `d` the two
/// under or over them. Computed 16 times as large it fills the upper byte of 16
/// bits exactly (at most `16 * 4088 = 65408`), so one `trn2` shifts, narrows
/// and interleaves. The bias holds the rounding and the -128.
#[inline(always)]
fn upsample_16<const FIRST: bool, const LAST: bool>(
    rows: &[&[i16]; 3], c: usize, f: &Filter
) -> (int8x16_t, int8x16_t) {
    let (in_e, in_o) = sums::<FIRST, LAST>(rows[0], c, f.three);
    let (near_e, near_o) = sums::<FIRST, LAST>(rows[1], c, f.three);
    let (far_e, far_o) = sums::<FIRST, LAST>(rows[2], c, f.three);
    // SAFETY: NEON is part of the target; no memory is touched.
    unsafe {
        let even = vmlaq_s16(f.even, in_e, f.k48);
        let odd = vmlaq_s16(f.odd, in_o, f.k48);
        let join = |e, o| vtrn2q_s8(vreinterpretq_s8_s16(e), vreinterpretq_s8_s16(o));
        (
            join(vmlaq_s16(even, near_e, f.k16), vmlaq_s16(odd, near_o, f.k16)),
            join(vmlaq_s16(even, far_e, f.k16), vmlaq_s16(odd, far_o, f.k16))
        )
    }
}

/// Fused h2v2 (4:2:0) fancy chroma upsampling and YCbCr to RGB/BGR/RGBA/BGRA
/// conversion of a pair of rows, whose chroma is `cb_in` and `cr_in` with
/// `near` the row above them and `far` the row below.
///
/// Rows are read in whole blocks of 16 pixels: for `n = width.div_ceil(16)`,
/// luma needs `16 * n` samples and chroma `8 * n`, all in `0..=255`.
#[allow(clippy::too_many_arguments)]
pub fn ycbcr_h2v2_pair_neon<const CHANNELS: usize, const SWAP_RB: bool>(
    y_top: &[i16], y_bot: &[i16],
    cb_in: &[i16], cb_near: &[i16], cb_far: &[i16],
    cr_in: &[i16], cr_near: &[i16], cr_far: &[i16],
    out_top: &mut [u8], out_bot: Option<&mut [u8]>, width: usize
) {
    let cb = [cb_in, cb_near, cb_far];
    let cr = [cr_in, cr_near, cr_far];
    match out_bot {
        Some(bot) => h2v2_rows::<CHANNELS, SWAP_RB, true>(
            [y_top, y_bot], cb, cr, [out_top, bot], width
        ),
        None => h2v2_rows::<CHANNELS, SWAP_RB, false>(
            [y_top, y_bot], cb, cr, [out_top, &mut []], width
        )
    }
}

fn h2v2_rows<const CHANNELS: usize, const SWAP_RB: bool, const BOTTOM: bool>(
    y: [&[i16]; 2], cb: [&[i16]; 3], cr: [&[i16]; 3], out: [&mut [u8]; 2], width: usize
) {
    let blocks = width.div_ceil(16);
    if blocks == 0 {
        return;
    }
    // Cut to length here, so that the checks in the loop are known to hold.
    let y = y.map(|row| &row[..blocks * 16]);
    let cb = cb.map(|row| &row[..blocks * 8]);
    let cr = cr.map(|row| &row[..blocks * 8]);
    let [top, bot] = out;
    let top = &mut top[..width * CHANNELS];
    let bot = if BOTTOM { &mut bot[..width * CHANNELS] } else { bot };

    let w = weights();
    // SAFETY: NEON is part of the target; these only build registers.
    let f = unsafe {
        Filter {
            three: [black_box(vdupq_n_s16(3)), black_box(vdupq_n_s16(3))],
            k16:   black_box(vdupq_n_s16(16)),
            k48:   black_box(vdupq_n_s16(48)),
            even:  black_box(vdupq_n_s16(i16::MIN + 16 * 8)),
            odd:   black_box(vdupq_n_s16(i16::MIN + 16 * 7))
        }
    };

    macro_rules! block {
        ($first:literal, $last:literal, $block:expr) => {{
            let x = $block * 16;
            let (cb_top, cb_bot) = upsample_16::<$first, $last>(&cb, $block * 8, &f);
            let (cr_top, cr_bot) = upsample_16::<$first, $last>(&cr, $block * 8, &f);
            let emit = |y: &[i16], cb, cr, out: &mut [u8]| {
                let y = [load_8(y, x), load_8(y, x + 8)];
                let p = rgb_16(y, double_16(cb), double_16(cr), &w);
                if $last && x + 16 > width {
                    store_part::<CHANNELS, SWAP_RB>(p, &mut out[x * CHANNELS..]);
                } else {
                    store_16::<CHANNELS, SWAP_RB>(p, &mut out[x * CHANNELS..(x + 16) * CHANNELS]);
                }
            };
            emit(y[0], cb_top, cr_top, top);
            if BOTTOM {
                emit(y[1], cb_bot, cr_bot, bot);
            }
        }};
    }
    if blocks == 1 {
        block!(true, true, 0);
        return;
    }
    block!(true, false, 0);
    for block in 1..blocks - 1 {
        block!(false, false, block);
    }
    block!(false, true, blocks - 1);
}

/// Fused h2v1 (4:2:2) fancy chroma upsampling and YCbCr to RGB/BGR/RGBA/BGRA
/// conversion of a row. As for [`ycbcr_h2v2_pair_neon`], rows are read in whole
/// blocks of 16 pixels.
///
/// A chroma sample is `(3a + b + 1) >> 2`, with 2 for 1 at odd `x`. Computed 64
/// times as large it fills the upper byte of 16 bits (at most `64 * 1022`).
pub fn ycbcr_h2v1_row_neon<const CHANNELS: usize, const SWAP_RB: bool>(
    y: &[i16], cb: &[i16], cr: &[i16], out: &mut [u8], width: usize
) {
    let blocks = width.div_ceil(16);
    if blocks == 0 {
        return;
    }
    // Cut to length here, so that the checks in the loop are known to hold.
    let (y, cb, cr) = (&y[..blocks * 16], &cb[..blocks * 8], &cr[..blocks * 8]);
    let out = &mut out[..width * CHANNELS];
    let w = weights();
    // SAFETY: NEON is part of the target; these only build registers.
    let (three, k64, even, odd) = unsafe {
        (
            [black_box(vdupq_n_s16(3)), black_box(vdupq_n_s16(3))],
            black_box(vdupq_n_s16(64)),
            black_box(vdupq_n_s16(i16::MIN + 64)),
            black_box(vdupq_n_s16(i16::MIN + 64 * 2))
        )
    };
    macro_rules! block {
        ($first:literal, $last:literal, $block:expr) => {{
            let x = $block * 16;
            let upsample = |row: &[i16]| {
                let (e, o) = sums::<$first, $last>(row, $block * 8, three);
                // SAFETY: NEON is part of the target; no memory is touched.
                unsafe {
                    vtrn2q_s8(
                        vreinterpretq_s8_s16(vmlaq_s16(even, e, k64)),
                        vreinterpretq_s8_s16(vmlaq_s16(odd, o, k64))
                    )
                }
            };
            let (cb, cr) = (upsample(cb), upsample(cr));
            let p = rgb_16([load_8(y, x), load_8(y, x + 8)], double_16(cb), double_16(cr), &w);
            if $last && x + 16 > width {
                store_part::<CHANNELS, SWAP_RB>(p, &mut out[x * CHANNELS..]);
            } else {
                store_16::<CHANNELS, SWAP_RB>(p, &mut out[x * CHANNELS..(x + 16) * CHANNELS]);
            }
        }};
    }
    if blocks == 1 {
        block!(true, true, 0);
        return;
    }
    block!(true, false, 0);
    for block in 1..blocks - 1 {
        block!(false, false, block);
    }
    block!(false, true, blocks - 1);
}

/// Fused h1v2 (4:4:0) fancy chroma upsampling and YCbCr to RGB/BGR/RGBA/BGRA
/// conversion of a pair of rows of at least 16 pixels, whose chroma is `cb_in`
/// and `cr_in` with `near` the row above them and `far` the row below.
///
/// The filter is that of [`ycbcr_h2v1_row_neon`], down the columns.
#[allow(clippy::too_many_arguments)]
pub fn ycbcr_h1v2_pair_neon<const CHANNELS: usize, const SWAP_RB: bool>(
    y_top: &[i16], y_bot: &[i16],
    cb_in: &[i16], cb_near: &[i16], cb_far: &[i16],
    cr_in: &[i16], cr_near: &[i16], cr_far: &[i16],
    out_top: &mut [u8], out_bot: Option<&mut [u8]>, width: usize
) {
    // Rounded with 1 in the upper row of the pair and with 2 in the lower.
    v2_row::<CHANNELS, SWAP_RB>(y_top, [cb_in, cb_near], [cr_in, cr_near], out_top, 1, width);
    if let Some(out_bot) = out_bot {
        v2_row::<CHANNELS, SWAP_RB>(y_bot, [cb_in, cb_far], [cr_in, cr_far], out_bot, 2, width);
    }
}

fn v2_row<const CHANNELS: usize, const SWAP_RB: bool>(
    y: &[i16], cb: [&[i16]; 2], cr: [&[i16]; 2], out: &mut [u8], round: i16, width: usize
) {
    assert!(width >= 16);
    // Cut to length here, so that the checks in the loop are known to hold.
    let y = &y[..width];
    let (cb, cr) = (cb.map(|row| &row[..width]), cr.map(|row| &row[..width]));
    let out = &mut out[..width * CHANNELS];
    let w = weights();
    // SAFETY: NEON is part of the target; these only build registers.
    let (three, k64, bias) = unsafe {
        (
            black_box(vdupq_n_s16(3)),
            black_box(vdupq_n_s16(64)),
            black_box(vdupq_n_s16(i16::MIN + 64 * round))
        )
    };
    for n in 0..width.div_ceil(16) {
        let x = (n * 16).min(width - 16);
        let upsample = |[row, other]: [&[i16]; 2]| {
            let (a0, a1) = (load_8(row, x), load_8(row, x + 8));
            let (b0, b1) = (load_8(other, x), load_8(other, x + 8));
            // SAFETY: NEON is part of the target; no memory is touched.
            unsafe {
                vuzp2q_s8(
                    vreinterpretq_s8_s16(vmlaq_s16(bias, vmlaq_s16(b0, a0, three), k64)),
                    vreinterpretq_s8_s16(vmlaq_s16(bias, vmlaq_s16(b1, a1, three), k64))
                )
            }
        };
        let (cb, cr) = (upsample(cb), upsample(cr));
        let p = rgb_16([load_8(y, x), load_8(y, x + 8)], double_16(cb), double_16(cr), &w);
        store_16::<CHANNELS, SWAP_RB>(p, &mut out[x * CHANNELS..(x + 16) * CHANNELS]);
    }
}

/// Convert a row of at least 16 pixels to RGB or BGR, overlapping the final vector for a tail.
///
/// Input samples have to be in `0..=255`.
pub fn ycbcr_to_rgb_row_neon<const BGR: bool>(
    y_row: &[i16], cb_row: &[i16], cr_row: &[i16], out_row: &mut [u8], width: usize
) {
    row::<3, BGR>(y_row, cb_row, cr_row, out_row, width);
}

/// Convert a row of at least 16 pixels to RGBA or BGRA, overlapping the final vector for a tail.
///
/// Input samples have to be in `0..=255`.
pub fn ycbcr_to_rgba_row_neon<const BGRA: bool>(
    y_row: &[i16], cb_row: &[i16], cr_row: &[i16], out_row: &mut [u8], width: usize
) {
    row::<4, BGRA>(y_row, cb_row, cr_row, out_row, width);
}

#[inline(always)]
fn row<const CHANNELS: usize, const SWAP_RB: bool>(
    y: &[i16], cb: &[i16], cr: &[i16], out: &mut [u8], width: usize
) {
    assert!(width >= 16);
    let (y, cb, cr) = (&y[..width], &cb[..width], &cr[..width]);
    let out = &mut out[..width * CHANNELS];
    let w = weights();
    // SAFETY: NEON is part of the target; no memory is touched.
    let double = |c: int16x8_t| unsafe { vmlaq_s16(w.minus, c, w.two) };
    let mut block = |x: usize| {
        let y = [load_8(y, x), load_8(y, x + 8)];
        let cb = [double(load_8(cb, x)), double(load_8(cb, x + 8))];
        let cr = [double(load_8(cr, x)), double(load_8(cr, x + 8))];
        let out = &mut out[x * CHANNELS..(x + 16) * CHANNELS];
        store_16::<CHANNELS, SWAP_RB>(rgb_16(y, cb, cr, &w), out);
    };
    for x in 0..width / 16 {
        block(x * 16);
    }
    if width % 16 != 0 {
        block(width - 16);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pixel(y: i32, cb: i32, cr: i32) -> [u8; 3] {
        let (cb, cr) = (cb - 128, cr - 128);
        [
            y + ((91_881 * cr + 32_768) >> 16),
            y + ((-46_802 * cr - 22_554 * cb + 32_768) >> 16),
            y + ((116_130 * cb + 32_768) >> 16)
        ]
        .map(|v| v.clamp(0, 255) as u8)
    }

    /// Every one of the 2^24 inputs, through the row converters.
    #[test]
    fn every_pixel() {
        let y: Vec<i16> = (0..256).collect();
        let (mut rgb, mut bgra) = (vec![0; 768], vec![0; 1024]);
        for cb in 0..256 {
            for cr in 0..256 {
                let (b, r) = ([cb as i16; 256], [cr as i16; 256]);
                ycbcr_to_rgb_row_neon::<false>(&y, &b, &r, &mut rgb, 256);
                ycbcr_to_rgba_row_neon::<true>(&y, &b, &r, &mut bgra, 256);
                for y in 0..256 {
                    let want = pixel(y as i32, cb, cr);
                    assert_eq!(rgb[y * 3..][..3], want, "{y} {cb} {cr}");
                    assert_eq!(bgra[y * 4..][..4], [want[2], want[1], want[0], 255]);
                }
            }
        }
    }

    /// Chroma of the 4:2:0 filter: all 4081 sums `9a + 3b + 3c + d` at both
    /// phases, and random rows of every width against the plain formulas.
    #[test]
    fn filters() {
        let mut state = 0x9E37_79B9_7F4A_7C15_u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 29) as usize
        };
        for round in 0..40_000 {
            let width = 1 + next() % 100;
            let n = width.div_ceil(16);
            let kind = round % 4;
            let mut row = |len: usize| -> Vec<i16> {
                (0..len)
                    .map(|_| match kind {
                        0 => (next() & 255) as i16,
                        1 => [0, 255][next() & 1],
                        2 => [0, 1, 127, 128, 129, 254, 255, 77][next() & 7],
                        _ => 100 + (next() & 31) as i16
                    })
                    .collect()
            };
            let y = [row(n * 16), row(n * 16)];
            let c: Vec<Vec<i16>> = (0..6).map(|_| row(n * 8)).collect();
            let near = |x: usize| {
                let (at, last) = (x / 2, n * 8 - 1);
                (at, if x % 2 == 0 { at.saturating_sub(1) } else { (at + 1).min(last) })
            };
            let mut want = vec![[0u8; 3]; 0];
            for (row, y) in y.iter().enumerate() {
                for x in 0..width {
                    let (a, b) = near(x);
                    let hv = |p: usize| {
                        let sum = |x: usize| {
                            3 * i32::from(c[p][x]) + i32::from(c[p + 1 + row][x])
                        };
                        (3 * sum(a) + sum(b) + if x % 2 == 0 { 8 } else { 7 }) >> 4
                    };
                    want.push(pixel(i32::from(y[x]), hv(0), hv(3)));
                }
            }
            let mut got = vec![9u8; width * 6 + 5];
            let (top, bot) = got.split_at_mut(width * 3);
            ycbcr_h2v2_pair_neon::<3, false>(
                &y[0], &y[1], &c[0], &c[1], &c[2], &c[3], &c[4], &c[5], top,
                Some(&mut bot[..width * 3]), width
            );
            assert_eq!(got[..width * 6], *want.as_flattened(), "4:2:0 {width}");
            assert_eq!(got[width * 6..], [9; 5]);
            let mut alone = vec![9u8; width * 4];
            ycbcr_h2v2_pair_neon::<4, true>(
                &y[0], &y[1], &c[0], &c[1], &c[2], &c[3], &c[4], &c[5], &mut alone, None, width
            );
            for (got, want) in alone.chunks_exact(4).zip(&want) {
                assert_eq!(got, [want[2], want[1], want[0], 255]);
            }

            let want: Vec<[u8; 3]> = (0..width)
                .map(|x| {
                    let (a, b) = near(x);
                    let h = |p: usize| {
                        (3 * i32::from(c[p][a]) + i32::from(c[p][b]) + 1 + (x % 2) as i32) >> 2
                    };
                    pixel(i32::from(y[0][x]), h(0), h(3))
                })
                .collect();
            let mut got = vec![9u8; width * 3 + 5];
            ycbcr_h2v1_row_neon::<3, false>(&y[0], &c[0], &c[3], &mut got[..width * 3], width);
            assert_eq!(got[..width * 3], *want.as_flattened(), "4:2:2 {width}");
            assert_eq!(got[width * 3..], [9; 5]);

            // 4:4:0, on as many columns as the chroma rows have
            let width = n * 8;
            if width < 16 {
                continue;
            }
            let mut got = vec![9u8; width * 6];
            let (top, bot) = got.split_at_mut(width * 3);
            ycbcr_h1v2_pair_neon::<3, false>(
                &y[0], &y[1], &c[0], &c[1], &c[2], &c[3], &c[4], &c[5], top, Some(bot), width
            );
            for (at, got) in got.chunks_exact(3).enumerate() {
                let (row, x) = (at / width, at % width);
                let v = |p: usize| {
                    (3 * i32::from(c[p][x]) + i32::from(c[p + 1 + row][x]) + 1 + row as i32) >> 2
                };
                assert_eq!(got, pixel(i32::from(y[row][x]), v(0), v(3)), "4:4:0 {width}");
            }
        }
        // The upper byte of the scaled sum, for every sum there can be.
        for sum in 0..=16 * 255i32 {
            for bias in [8, 7] {
                let scaled = (16 * sum + 16 * bias + (1 << 15)) as u16;
                assert_eq!(i32::from((scaled >> 8) as u8 as i8), ((sum + bias) >> 4) - 128);
            }
        }
    }
}
