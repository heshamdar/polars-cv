//! Colour kernels: conversion between colour spaces and the alpha split
//! around it, in each dtype's colour range; the BT.601 luma authority.

use std::mem::MaybeUninit;
use std::sync::LazyLock;

use crate::core::buffer::ViewBuffer;
use crate::core::convert::CastFrom;
use crate::core::dtype::DType;
use crate::core::map::{map_pixels, PixelMap};
use crate::kernels::channel::{apply_channel_merge, apply_channel_swap};
use crate::kernels::pixel::grayscale_strided;
use crate::ops::color::{color_channels, ColorConvertOp, ColorSpace};
use crate::ops::traits::Op;

/// The colour channels and the alpha channel of an image that has one, as
/// views of it: `[H, W, 4]` -> (`[H, W, 3]`, `[H, W, 1]`), `[H, W, 2]` ->
/// (`[H, W, 1]`, `[H, W, 1]`).
pub(crate) fn split_alpha(buf: &ViewBuffer) -> (ViewBuffer, ViewBuffer) {
    let (h, w, c) = (buf.shape()[0], buf.shape()[1], buf.shape()[2]);
    let color_c = color_channels(c);
    (
        buf.slice(&[0, 0, 0], &[h, w, color_c]),
        buf.slice(&[0, 0, color_c], &[h, w, c]),
    )
}

/// An alpha plane of dtype `from` rescaled to `to`'s value range (u8 255
/// is f32 1.0), in f64, then stored as `to`.
pub(crate) fn rescale_alpha(alpha_buf: &ViewBuffer, from: DType, to: DType) -> ViewBuffer {
    let k = to.value_range_max() / from.value_range_max();
    let alpha = alpha_buf.cast(DType::F64).to_contiguous();
    let scaled: Vec<f64> = alpha.as_slice::<f64>().iter().map(|a| a * k).collect();
    ViewBuffer::from_vec_with_shape(scaled, alpha_buf.shape().to_vec()).cast(to)
}

/// Core color conversion logic operating on color channels only (no alpha).
pub(crate) fn apply_color_convert_core(buf: &ViewBuffer, op: &ColorConvertOp) -> ViewBuffer {
    if op.from_space == op.to_space {
        return buf.clone();
    }

    // BGR is just a channel reorder — delegate to swap
    if op.from_space == ColorSpace::Rgb && op.to_space == ColorSpace::Bgr {
        return apply_channel_swap(buf, &[2, 1, 0]);
    }
    if op.from_space == ColorSpace::Bgr && op.to_space == ColorSpace::Rgb {
        return apply_channel_swap(buf, &[2, 1, 0]);
    }

    // Grayscale from RGB
    if op.from_space == ColorSpace::Rgb && op.to_space == ColorSpace::Gray {
        return grayscale_strided(buf.clone());
    }
    if op.from_space == ColorSpace::Bgr && op.to_space == ColorSpace::Gray {
        let rgb = apply_channel_swap(buf, &[2, 1, 0]);
        return grayscale_strided(rgb);
    }

    // Gray to RGB/BGR: replicate single channel
    if op.from_space == ColorSpace::Gray
        && (op.to_space == ColorSpace::Rgb || op.to_space == ColorSpace::Bgr)
    {
        let gray = buf.to_contiguous();
        return apply_channel_merge(&[&gray; 3]);
    }

    // The usual image, bytes, has kernels of its own: the sRGB curve of a byte
    // is read off a table, and HSV is a ratio of small integers.
    if buf.dtype() == DType::U8 {
        use ColorSpace::{Bgr, Hsv, Lab, Rgb};
        let reversed = op.from_space == Bgr;
        match (op.from_space, op.to_space) {
            (Rgb | Bgr, Lab) => {
                return map_pixels::<u8, f32, 3, 3, _>(buf, &BytesToLab { reversed })
            }
            (Rgb | Bgr, Hsv) => {
                return map_pixels::<u8, u8, 3, 3, _>(buf, &BytesToHsv { reversed })
            }
            (Hsv, Rgb | Bgr) => {
                let reversed = op.to_space == Bgr;
                return map_pixels::<u8, u8, 3, 3, _>(buf, &HsvToBytes { reversed });
            }
            _ => {}
        }
    }

    // Every other pair: decode to RGB, encode the target, in each dtype's
    // colour range (`ColorRange`).
    convert_ranged(buf, op, op.resolve_output_dtype(buf.dtype()))
}

// =============================================================================
// Colour ranges: how each dtype holds a colour value (OpenCV's conventions)
// =============================================================================

/// How a hue is stored.
#[derive(Debug, Clone, Copy, PartialEq)]
enum HueScale {
    /// u8: half-degrees, `[0, 180)` (OpenCV's `COLOR_RGB2HSV`).
    HalfDegrees,
    /// Floats: degrees, `[0, 360)`.
    Degrees,
    /// The wider unsigned integers: the whole range is one turn, `[0, MAX]`,
    /// the period `MAX + 1`. OpenCV has no HSV above 8 bits; this extends its
    /// 8-bit `HSV_FULL` scheme and is polars-cv's own convention.
    Full(f64),
}

/// How a dtype holds colour values — the one table the ranged conversions
/// (HSV, Lab, YCbCr) read, after OpenCV: an unsigned integer spans
/// `0..=MAX` ([`DType::value_range_max`]) with chroma centred at
/// `(MAX + 1) / 2`; a float spans `[0, 1]` with chroma centred at `0.5`.
/// Signed integers have no colour range, and are refused
/// ([`ColorConvertOp::validate`]).
#[derive(Debug, Clone, Copy)]
struct ColorRange {
    /// Full scale: the value of a saturated channel.
    full: f64,
    /// The centre of a chroma channel (YCbCr's Cb and Cr).
    chroma_offset: f64,
    hue: HueScale,
}

impl ColorRange {
    fn of(dtype: DType) -> Self {
        let full = dtype.value_range_max();
        match dtype {
            DType::U8 => ColorRange {
                full,
                chroma_offset: 128.0,
                hue: HueScale::HalfDegrees,
            },
            DType::U16 | DType::U32 | DType::U64 => ColorRange {
                full,
                chroma_offset: (full + 1.0) / 2.0,
                hue: HueScale::Full(full + 1.0),
            },
            DType::F32 | DType::F64 => ColorRange {
                full,
                chroma_offset: 0.5,
                hue: HueScale::Degrees,
            },
            DType::I8 | DType::I16 | DType::I32 | DType::I64 => unreachable!(
                "signed integers have no colour range; ColorConvertOp::validate refuses them"
            ),
        }
    }

    /// Degrees as this range stores them. A hue an integer dtype rounds up to
    /// its period is the same angle as 0 (OpenCV wraps 359.8° to 0, not 180).
    #[inline(always)]
    fn encode_hue(&self, hues: &mut [f64]) {
        let period = match self.hue {
            HueScale::Degrees => return,
            HueScale::HalfDegrees => {
                hues.iter_mut().for_each(|h| *h /= 2.0);
                180.0
            }
            HueScale::Full(period) => {
                hues.iter_mut().for_each(|h| *h = *h * period / 360.0);
                period
            }
        };
        for h in hues {
            let rounded = h.round();
            let wrapped = rounded - period;
            *h = if rounded >= period { wrapped } else { rounded };
        }
    }

    /// Stored hues as degrees.
    #[inline(always)]
    fn decode_hue(&self, hues: &mut [f64]) {
        match self.hue {
            HueScale::HalfDegrees => hues.iter_mut().for_each(|h| *h *= 2.0),
            HueScale::Degrees => {}
            HueScale::Full(period) => hues.iter_mut().for_each(|h| *h = *h * 360.0 / period),
        }
    }
}

/// Pixels converted together: a block's planes stay in L1.
const BLOCK: usize = 64;

/// Up to [`BLOCK`] pixels, one plane per channel, in f64.
///
/// Every loop below runs along the planes with nothing to decide in it (a
/// colour space is chosen per block, and a pixel's cases are selected among
/// results all of them computed), so the compiler vectorises it.
struct Block {
    planes: [[f64; BLOCK]; 3],
    len: usize,
}

impl Block {
    #[inline(always)]
    fn map(&mut self, f: impl Fn([f64; 3]) -> [f64; 3]) {
        let [a, b, c] = &mut self.planes;
        for i in 0..self.len.min(BLOCK) {
            [a[i], b[i], c[i]] = f([a[i], b[i], c[i]]);
        }
    }

    /// The pixels' RGB, in units of `scale` (a channel at full scale is
    /// `scale`), in place of their values in `from`, stored in `range`.
    #[inline(always)]
    fn decode(&mut self, from: ColorSpace, range: &ColorRange, scale: f64) {
        let (full, offset) = (range.full, range.chroma_offset);
        match from {
            ColorSpace::Rgb => {}
            ColorSpace::Bgr => self.planes.swap(0, 2),
            ColorSpace::Gray => self.map(|[y, ..]| [y, y, y]),
            ColorSpace::Hsv => {
                let len = self.len;
                range.decode_hue(&mut self.planes[0][..len]);
                self.map(|[hue, s, v]| [hue, s / full, v * scale / full]);
                self.hsv_to_rgb();
            }
            ColorSpace::YCbCr => {
                let k = scale / full;
                self.map(|[y, cb, cr]| {
                    let (y, cb, cr) = (y * k, (cb - offset) * k, (cr - offset) * k);
                    [
                        clamp(y + 1.402 * cr, scale),
                        clamp(y - 0.344136 * cb - 0.714136 * cr, scale),
                        clamp(y + 1.772 * cb, scale),
                    ]
                });
            }
            ColorSpace::Lab => self.map(|[l, a, b]| lab_to_rgb(l, a, b).map(|v| v * scale)),
        }
    }

    /// The pixels' values in `to`, stored in `range`, in place of their RGB in
    /// units of `scale`.
    #[inline(always)]
    fn encode(&mut self, to: ColorSpace, range: &ColorRange, scale: f64) {
        let (k, full, offset) = (range.full / scale, range.full, range.chroma_offset);
        match to {
            ColorSpace::Rgb => self.map(|rgb| rgb.map(|v| v * k)),
            ColorSpace::Bgr => self.map(|[r, g, b]| [b * k, g * k, r * k]),
            ColorSpace::Gray => self.map(|[r, g, b]| {
                let y = luma_f64(r, g, b) * k;
                [y, y, y]
            }),
            ColorSpace::Hsv => {
                self.map(|[r, g, b]| {
                    let [hue, s, max] = rgb_to_hsv(r, g, b);
                    [hue, s * full, max * k]
                });
                range.encode_hue(&mut self.planes[0][..self.len]);
            }
            ColorSpace::YCbCr => self.map(|[r, g, b]| {
                [
                    luma_f64(r, g, b) * k,
                    offset + (-0.168736 * r - 0.331264 * g + 0.5 * b) * k,
                    offset + (0.5 * r - 0.418688 * g - 0.081312 * b) * k,
                ]
            }),
            ColorSpace::Lab => self.map(|[r, g, b]| rgb_to_lab(r / scale, g / scale, b / scale)),
        }
    }

    /// HSV (hue in degrees, saturation in [0, 1]) to RGB in the value's units.
    #[inline(always)]
    fn hsv_to_rgb(&mut self) {
        let hues = &self.planes[0][..self.len];
        // Which sixth of the circle a hue is in, and how far into it.
        let mut sixths = [0.0; BLOCK];
        let mut fractions = [0.0; BLOCK];
        let places = sixths.iter_mut().zip(&mut fractions).zip(hues);
        if hues.iter().all(|h| h.abs() < 1e15) {
            for ((sixth, fraction), hue) in places {
                let sector = hue / 60.0;
                let whole = sector.floor();
                *sixth = whole - 6.0 * (whole / 6.0).floor();
                *fraction = sector - whole;
            }
        } else {
            // A hue past the exact f64 integers, or none at all.
            for ((sixth, fraction), hue) in places {
                let sector = hue / 60.0;
                let whole = sector.floor() as i64;
                *sixth = whole.rem_euclid(6) as f64;
                *fraction = sector - whole as f64;
            }
        }
        let [hues, saturations, values] = &mut self.planes;
        for i in 0..self.len.min(BLOCK) {
            let (sixth, f, s, v) = (sixths[i], fractions[i], saturations[i], values[i]);
            // Without saturation `p`, `q` and `t` are all `v`, the hue being
            // anything, NaN included.
            let f = if s == 0.0 { 0.0 } else { f };
            let p = v * (1.0 - s);
            let q = v * (1.0 - s * f);
            let t = v * (1.0 - s * (1.0 - f));
            // A channel rises through `t` in one sixth, is `v` for the two after
            // it, falls through `q` in the next and is `p` for the last two.
            let is = |k: f64| sixth == k;
            let channel = |rising: bool, whole: bool, falling: bool| {
                let x = if rising { t } else { p };
                let x = if falling { q } else { x };
                if whole {
                    v
                } else {
                    x
                }
            };
            let rgb = [
                channel(is(4.0), is(5.0) | is(0.0), is(1.0)),
                channel(is(0.0), is(1.0) | is(2.0), is(3.0)),
                channel(is(2.0), is(3.0) | is(4.0), is(5.0)),
            ];
            [hues[i], saturations[i], values[i]] = rgb;
        }
    }
}

/// `x` in `[0, hi]`, a NaN as it is: `f64::clamp` without its check of the
/// bounds, which, made per pixel, keeps the loop around it scalar.
#[inline(always)]
fn clamp(x: f64, hi: f64) -> f64 {
    let x = if x < 0.0 { 0.0 } else { x };
    if x > hi {
        hi
    } else {
        x
    }
}

/// Hue in degrees, saturation in [0, 1] and value in the RGB's units.
#[inline(always)]
fn rgb_to_hsv(r: f64, g: f64, b: f64) -> [f64; 3] {
    use crate::ops::util::{maximum, minimum};
    let max = maximum(maximum(r, g), b);
    let min = minimum(minimum(r, g), b);
    let diff = max - min;
    let ratio = diff / max;
    let s = if max == 0.0 { 0.0 } else { ratio };
    // Around red the hue is `from`'s angle, turned once more below 0; around
    // green and blue it counts from theirs.
    let (from, turn) = if max == g {
        (b - r, 120.0)
    } else {
        (r - g, 240.0)
    };
    let (from, turn) = if max == r {
        (g - b, 360.0)
    } else {
        (from, turn)
    };
    let angle = 60.0 * from / diff;
    let turned = angle + turn;
    let below = angle < 0.0;
    let hue = if (max == r) & !below { angle } else { turned };
    [if diff == 0.0 { 0.0 } else { hue }, s, max]
}

/// Convert colour channels (no alpha) between spaces at least one of which
/// is ranged: decode each pixel to RGB in the input's range, encode the
/// target in the output's, in f64 (which holds every dtype's values the
/// math needs; f32 rounded u32/u64 channels), then store in `out_dtype`. An
/// integer hue that rounds up to its period wraps to 0.
fn convert_ranged(buf: &ViewBuffer, op: &ColorConvertOp, out_dtype: DType) -> ViewBuffer {
    let shape = buf.shape();
    let (h, w) = (shape[0], shape[1]);
    let in_c = op.from_space.channels();
    let out_c = op.to_space.channels();
    let in_range = ColorRange::of(buf.dtype());
    let out_range = ColorRange::of(out_dtype);
    // RGB is carried in the input's units, or the output's when the input
    // is Lab (which has none).
    let scale = if op.from_space == ColorSpace::Lab {
        out_range.full
    } else {
        in_range.full
    };
    let map = Ranged {
        from: op.from_space,
        to: op.to_space,
        in_range,
        out_range,
        scale,
    };
    // A pixel map (`core::map`), so a view is read where it lies. The
    // dtypes images arrive in load and store inside the map, converting
    // each value as `cast` would (`CastFrom`, the one conversion rule): the
    // same f64 arithmetic per pixel, without an f64 copy of the image and a
    // second pass to store it. Every other dtype goes through f64 buffers,
    // where an f64 input's cast is the input itself.
    let out = match (buf.dtype(), out_dtype) {
        (DType::U8, DType::U8) => ranged_pixels::<u8, u8>(buf, &map, in_c, out_c),
        (DType::F32, DType::F32) => ranged_pixels::<f32, f32>(buf, &map, in_c, out_c),
        _ => ranged_pixels::<f64, f64>(&buf.cast(DType::F64), &map, in_c, out_c).cast(out_dtype),
    };
    debug_assert_eq!(out.shape(), [h, w, out_c]);
    out
}

/// [`Ranged`] over every pixel of `buf`, loading `S` and storing `D`.
fn ranged_pixels<S, D>(buf: &ViewBuffer, map: &Ranged, in_c: usize, out_c: usize) -> ViewBuffer
where
    S: crate::core::dtype::ViewType,
    D: crate::core::dtype::ViewType + CastFrom<f64>,
    f64: CastFrom<S>,
{
    match (in_c, out_c) {
        (1, 1) => map_pixels::<S, D, 1, 1, _>(buf, map),
        (1, 3) => map_pixels::<S, D, 1, 3, _>(buf, map),
        (3, 1) => map_pixels::<S, D, 3, 1, _>(buf, map),
        (3, 3) => map_pixels::<S, D, 3, 3, _>(buf, map),
        (i, o) => unreachable!("a colour space has 1 or 3 channels, not {i} or {o}"),
    }
}

/// [`convert_ranged`]'s per-pixel conversion: decode to RGB in the input's
/// range, encode the target in the output's, in f64. Each value is loaded
/// from `S` and stored to `D` by the conversion rule (`CastFrom`), so a
/// `<u8, u8>` map computes exactly what casting to f64, mapping
/// `<f64, f64>` and casting back did.
struct Ranged {
    from: ColorSpace,
    to: ColorSpace,
    in_range: ColorRange,
    out_range: ColorRange,
    scale: f64,
}

// SAFETY: the blocks of `dst` pair up with those of `src`, and each writes all
// `O` slots of its pixels.
unsafe impl<S, D, const C: usize, const O: usize> PixelMap<S, D, C, O> for Ranged
where
    S: crate::core::dtype::ViewType,
    D: crate::core::dtype::ViewType + CastFrom<f64>,
    f64: CastFrom<S>,
{
    #[inline(always)]
    fn map_into(&self, src: &[[S; C]], dst: &mut [MaybeUninit<D>]) {
        let mut block = Block {
            planes: [[0.0; BLOCK]; 3],
            len: 0,
        };
        let dst = dst.as_chunks_mut::<O>().0;
        for (src, dst) in src.chunks(BLOCK).zip(dst.chunks_mut(BLOCK)) {
            block.len = src.len();
            for (i, px) in src.iter().enumerate() {
                for (plane, &x) in block.planes.iter_mut().zip(px) {
                    plane[i] = f64::cast_from(x);
                }
            }
            block.decode(self.from, &self.in_range, self.scale);
            block.encode(self.to, &self.out_range, self.scale);
            for (i, out) in dst.iter_mut().enumerate() {
                for (plane, x) in block.planes.iter().zip(out) {
                    x.write(D::cast_from(plane[i]));
                }
            }
        }
    }
}

// =============================================================================
// RGB ↔ HSV of bytes
// =============================================================================

/// A block's pixels and where they go, seen by the compiler to be as many, and
/// no more than [`BLOCK`]. A loop over them then has one way to end; with a
/// bounds check inside for a second, it finishes every block a pixel at a time.
#[inline(always)]
fn block_of<'a, S, D>(src: &'a [S], dst: &'a mut [D]) -> (&'a [S], &'a mut [D]) {
    let len = src.len().min(dst.len()).min(BLOCK);
    (&src[..len], &mut dst[..len])
}

/// The whole part of a small non-negative `x`.
#[inline(always)]
fn whole_byte(x: f32) -> u8 {
    // SAFETY: both kernels below pass values in `[0, 256)`, whatever the pixel
    // (`every_byte_colour_*`, over every colour).
    unsafe { x.to_int_unchecked::<i32>() as u8 }
}

/// `n / d` of each pair, rounded down, for quotients below 256.
///
/// An f32 holds both exactly, and a quotient that is not whole falls short of
/// the next whole number by `1 / d`, `1 / 255` at least: more than the
/// division rounds by.
#[inline(always)]
fn quotients(n: &[u16; BLOCK], d: &[u16; BLOCK]) -> [u8; BLOCK] {
    std::array::from_fn(|i| whole_byte(i32::from(n[i]) as f32 / i32::from(d[i]) as f32))
}

/// u8 RGB (BGR when `reversed`) to HSV: what [`Ranged`] computes, to the bit.
///
/// Hue and saturation are each one ratio of two small integers, which rounds
/// half up as `(n + d / 2) / d` rounded down.
struct BytesToHsv {
    reversed: bool,
}

// SAFETY: `map_into` writes the three slots of every output pixel.
unsafe impl PixelMap<u8, u8, 3, 3> for BytesToHsv {
    #[inline(always)]
    fn map_into(&self, src: &[[u8; 3]], dst: &mut [MaybeUninit<u8>]) {
        let (mut values, mut turns) = ([0u8; BLOCK], [0u8; BLOCK]);
        let mut hues = ([0u16; BLOCK], [1u16; BLOCK]);
        let mut saturations = ([0u16; BLOCK], [1u16; BLOCK]);
        let dst = dst.as_chunks_mut::<3>().0;
        for (src, dst) in src.chunks(BLOCK).zip(dst.chunks_mut(BLOCK)) {
            let (src, dst) = block_of(src, dst);
            for i in 0..src.len() {
                let [r, g, b] = src[i];
                let (r, b) = if self.reversed { (b, r) } else { (r, b) };
                let max = r.max(g).max(b);
                let diff = max - r.min(g).min(b);
                // As in `rgb_to_hsv`: the hue counts from the largest channel's
                // own, by the difference of the other two.
                let (red, green) = (max == r, max == g);
                let (up, down) = if green { (b, r) } else { (r, g) };
                let (up, down) = if red { (g, b) } else { (up, down) };
                let turn = if green { 60 } else { 120 };
                let red_turn = if up < down { 180 } else { 0 };
                turns[i] = if red { red_turn } else { turn };
                values[i] = max;
                // Half-degrees, from 30 below the largest channel's hue so that
                // no numerator is negative. A grey has no difference: over 1 it
                // is 30 on from there, at 0.
                let d = diff.max(1);
                let from = u16::from(up) + u16::from(d) - u16::from(down);
                hues.0[i] = 30 * from + u16::from(d / 2);
                hues.1[i] = u16::from(d);
                let d = max.max(1);
                saturations.0[i] = 255 * u16::from(diff) + u16::from(d / 2);
                saturations.1[i] = u16::from(d);
            }
            let mut hue = quotients(&hues.0, &hues.1);
            for (hue, turn) in hue.iter_mut().zip(&turns) {
                let turned = hue.wrapping_add(*turn).wrapping_sub(30);
                *hue = if turned == 180 { 0 } else { turned };
            }
            let saturation = quotients(&saturations.0, &saturations.1);
            for i in 0..dst.len() {
                dst[i][0].write(hue[i]);
                dst[i][1].write(saturation[i]);
                dst[i][2].write(values[i]);
            }
        }
    }
}

/// u8 HSV to RGB (or BGR): what [`Ranged`] computes, to the bit.
///
/// A channel's exact value is a whole number of `1 / FULL`, which an f32 tells
/// from a half, unless it is one. There [`Ranged`]'s own rounding on the way
/// decides, so its arithmetic is repeated: for about one pixel in 500.
struct HsvToBytes {
    reversed: bool,
}

impl HsvToBytes {
    /// The channel between the largest and the smallest, as [`Ranged`] has it.
    fn slope([h, s, v]: [u8; 3]) -> u8 {
        let (sector, s, v) = (
            f64::from(h) * 2.0 / 60.0,
            f64::from(s) / 255.0,
            f64::from(v),
        );
        let past = sector - sector.floor();
        let falling = sector.floor() % 2.0 == 1.0;
        let away = if falling { past } else { 1.0 - past };
        u8::cast_from(v * (1.0 - s * away))
    }
}

// SAFETY: `map_into` writes the three slots of every output pixel.
unsafe impl PixelMap<u8, u8, 3, 3> for HsvToBytes {
    #[inline(always)]
    fn map_into(&self, src: &[[u8; 3]], dst: &mut [MaybeUninit<u8>]) {
        /// Saturation's full scale by a sixth of the circle in half-degrees.
        const FULL: u16 = 255 * 30;
        /// What an f32 result is off by at most (2e-5), and some: added to a
        /// half, it puts the halves, and nothing else, in the first
        /// `2 * LIFT` above a whole number.
        const LIFT: f32 = 4e-5;
        let mut hsv = [[0u8; BLOCK]; 3];
        let [mut sixths, mut lows, mut slopes] = [[0u8; BLOCK]; 3];
        let mut halves = [false; BLOCK];
        let dst = dst.as_chunks_mut::<3>().0;
        for (src, dst) in src.chunks(BLOCK).zip(dst.chunks_mut(BLOCK)) {
            let (src, dst) = block_of(src, dst);
            let [hues, saturations, values] = &mut hsv;
            for i in 0..src.len() {
                [hues[i], saturations[i], values[i]] = src[i];
            }
            for i in 0..BLOCK {
                let (sixth, past) = (hues[i] / 30, hues[i] % 30);
                sixths[i] = if sixth < 6 { sixth } else { sixth - 6 };
                let (s, v) = (u16::from(saturations[i]), u16::from(values[i]));
                // `v * (255 - s) / 255`, rounded, without a division.
                let low = v * (255 - s) + 128;
                lows[i] = ((low + (low >> 8)) >> 8) as u8;
                // The channel between, falling in the odd sixths, rising in the
                // even ones.
                let away = if sixth % 2 == 1 { past } else { 30 - past };
                let share = f32::from(FULL - s * u16::from(away));
                let slope = share * f32::from(v) * (1.0 / f32::from(FULL)) + (0.5 + LIFT);
                slopes[i] = whole_byte(slope);
                halves[i] = slope - f32::from(slopes[i]) < 2.0 * LIFT;
            }
            if halves.iter().fold(false, |any, half| any | half) {
                for i in (0..src.len()).filter(|&i| halves[i]) {
                    slopes[i] = Self::slope(src[i]);
                }
            }
            for i in 0..dst.len() {
                // Read whichever is picked: a read only one case makes is a branch.
                let (low, slope, value) = (lows[i], slopes[i], values[i]);
                let is = |sixth| sixths[i] == sixth;
                let channel = |sloping: bool, whole: bool| {
                    let x = if sloping { slope } else { low };
                    if whole {
                        value
                    } else {
                        x
                    }
                };
                let r = channel(is(1) | is(4), is(5) | is(0));
                let g = channel(is(3) | is(0), is(1) | is(2));
                let b = channel(is(5) | is(2), is(3) | is(4));
                let (r, b) = if self.reversed { (b, r) } else { (r, b) };
                dst[i][0].write(r);
                dst[i][1].write(g);
                dst[i][2].write(b);
            }
        }
    }
}

// =============================================================================
// Luma: the one BT.601 authority
// =============================================================================

/// BT.601 luma, `Y = 0.299R + 0.587G + 0.114B`, of values in any units.
///
/// **The one luma formula**: `grayscale()` (through [`Luma`]),
/// `convert_color` to gray and the YCbCr encoder all read it, so no two can
/// weigh the channels differently.
#[inline(always)]
pub(crate) fn luma_f64(r: f64, g: f64, b: f64) -> f64 {
    0.299 * r + 0.587 * g + 0.114 * b
}

/// An element type's luma, stored in its own dtype: u8 in fixed point
/// (`(77R + 150G + 29B + 128) >> 8`), every other dtype as [`luma_f64`]
/// stored by the conversion rule (rounded and saturated for an integer).
/// `grayscale()` and `convert_color(rgb -> gray)` both run it.
pub(crate) trait Luma: crate::core::dtype::ViewType {
    fn luma(r: Self, g: Self, b: Self) -> Self;
}

/// Fixed-point BT.601 luma of one u8 pixel. The sum peaks at
/// `256 * 255 + 128 = 65408`, so it fits in `u16`, which gives the vector
/// loop twice the lanes of `u32`.
impl Luma for u8 {
    #[inline(always)]
    fn luma(r: u8, g: u8, b: u8) -> u8 {
        ((77 * u16::from(r) + 150 * u16::from(g) + 29 * u16::from(b) + 128) >> 8) as u8
    }
}

macro_rules! luma_by_f64 {
    ($($t:ty),+) => {$(
        impl Luma for $t {
            #[inline(always)]
            fn luma(r: $t, g: $t, b: $t) -> $t {
                let f = f64::cast_from;
                <$t>::cast_from(luma_f64(f(r), f(g), f(b)))
            }
        }
    )+};
}
luma_by_f64!(i8, u16, i16, u32, i32, u64, i64, f32, f64);

// =============================================================================
// RGB ↔ CIE LAB (D65 illuminant, sRGB transfer)
// =============================================================================

// D65 reference white point
const D65_XN: f64 = 0.950456;
const D65_YN: f64 = 1.0;
const D65_ZN: f64 = 1.088754;

const LAB_DELTA: f64 = 6.0 / 29.0;
const LAB_DELTA_SQ: f64 = LAB_DELTA * LAB_DELTA;
const LAB_DELTA_CU: f64 = LAB_DELTA * LAB_DELTA * LAB_DELTA;

/// sRGB gamma removal (linearize).
#[inline]
fn srgb_to_linear(v: f64) -> f64 {
    if v <= 0.04045 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

/// sRGB gamma application.
#[inline]
fn linear_to_srgb(v: f64) -> f64 {
    if v <= 0.0031308 {
        12.92 * v
    } else {
        encoded(v)
    }
}

/// The curved part of the sRGB transfer. A call of its own, so that a dark
/// pixel does not pay for it: inlined into a loop, both sides of the branch
/// above are computed for every pixel, and one kept.
#[inline(never)]
fn encoded(v: f64) -> f64 {
    1.055 * v.powf(1.0 / 2.4) - 0.055
}

/// Lab f(t) function.
#[inline]
fn lab_f(t: f64) -> f64 {
    if t > LAB_DELTA_CU {
        t.cbrt()
    } else {
        t / (3.0 * LAB_DELTA_SQ) + 4.0 / 29.0
    }
}

/// sRGB in [0, 1] to CIE Lab (D65): L in [0, 100], a and b about [-128, 127].
fn rgb_to_lab(r: f64, g: f64, b: f64) -> [f64; 3] {
    linear_to_lab(srgb_to_linear(r), srgb_to_linear(g), srgb_to_linear(b))
}

/// Linear RGB in [0, 1] to CIE Lab.
#[inline(always)]
fn linear_to_lab(r: f64, g: f64, b: f64) -> [f64; 3] {
    let x = 0.4124564 * r + 0.3575761 * g + 0.1804375 * b;
    let y = 0.2126729 * r + 0.7151522 * g + 0.0721750 * b;
    let z = 0.0193339 * r + 0.1191920 * g + 0.9503041 * b;
    let fx = lab_f(x / D65_XN);
    let fy = lab_f(y / D65_YN);
    let fz = lab_f(z / D65_ZN);
    [116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)]
}

/// [`srgb_to_linear`] of every byte.
static LINEAR: LazyLock<[f64; 256]> =
    LazyLock::new(|| std::array::from_fn(|v| srgb_to_linear(v as f64 / 255.0)));

/// u8 RGB (BGR when `reversed`) to f32 Lab: what [`Ranged`] computes, its
/// three `powf` a pixel read from [`LINEAR`].
struct BytesToLab {
    reversed: bool,
}

// SAFETY: `map_into` writes the three slots of every output pixel.
unsafe impl PixelMap<u8, f32, 3, 3> for BytesToLab {
    #[inline(always)]
    fn map_into(&self, src: &[[u8; 3]], dst: &mut [MaybeUninit<f32>]) {
        let linear = &*LINEAR;
        for (px, out) in src.iter().zip(dst.as_chunks_mut::<3>().0) {
            let [r, g, b] = px.map(|v| linear[usize::from(v)]);
            let (r, b) = if self.reversed { (b, r) } else { (r, b) };
            for (o, v) in out.iter_mut().zip(linear_to_lab(r, g, b)) {
                o.write(f32::cast_from(v));
            }
        }
    }
}

/// CIE Lab (D65) to sRGB in [0, 1], clamped.
fn lab_to_rgb(l: f64, a: f64, b: f64) -> [f64; 3] {
    let fy = (l + 16.0) / 116.0;
    let fx = a / 500.0 + fy;
    let fz = fy - b / 200.0;
    let x = D65_XN * lab_f_inv(fx);
    let y = D65_YN * lab_f_inv(fy);
    let z = D65_ZN * lab_f_inv(fz);
    let r = 3.2404542 * x - 1.5371385 * y - 0.4985314 * z;
    let g = -0.9692660 * x + 1.8760108 * y + 0.0415560 * z;
    let b = 0.0556434 * x - 0.2040259 * y + 1.0572252 * z;
    [r, g, b].map(|v| linear_to_srgb(v).clamp(0.0, 1.0))
}

/// Lab f_inv(t) function.
#[inline]
fn lab_f_inv(t: f64) -> f64 {
    if t > LAB_DELTA {
        t * t * t
    } else {
        3.0 * LAB_DELTA_SQ * (t - 4.0 / 29.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The conversion this module had before it worked in planes: one pixel at
    /// a time, a branch per case. The oracle for [`Ranged`].
    mod scalar {
        use super::super::*;

        fn hue_encoded(range: &ColorRange, degrees: f64) -> f64 {
            match range.hue {
                HueScale::HalfDegrees => degrees / 2.0,
                HueScale::Degrees => degrees,
                HueScale::Full(period) => degrees * period / 360.0,
            }
        }

        fn hue_decoded(range: &ColorRange, stored: f64) -> f64 {
            match range.hue {
                HueScale::HalfDegrees => stored * 2.0,
                HueScale::Degrees => stored,
                HueScale::Full(period) => stored * 360.0 / period,
            }
        }

        fn hue_period(range: &ColorRange) -> Option<f64> {
            match range.hue {
                HueScale::HalfDegrees => Some(180.0),
                HueScale::Degrees => None,
                HueScale::Full(period) => Some(period),
            }
        }

        fn hsv_to_rgb(hue: f64, s: f64, v: f64) -> [f64; 3] {
            if s == 0.0 {
                return [v, v, v];
            }
            let sector = hue / 60.0;
            let sector_int = sector.floor() as i64;
            let f = sector - sector_int as f64;
            let p = v * (1.0 - s);
            let q = v * (1.0 - s * f);
            let t = v * (1.0 - s * (1.0 - f));
            match sector_int.rem_euclid(6) {
                0 => [v, t, p],
                1 => [q, v, p],
                2 => [p, v, t],
                3 => [p, q, v],
                4 => [t, p, v],
                _ => [v, p, q],
            }
        }

        fn decode_rgb(from: ColorSpace, px: &[f64], range: &ColorRange, scale: f64) -> [f64; 3] {
            let v = |i: usize| px[i];
            match from {
                ColorSpace::Rgb => [v(0), v(1), v(2)],
                ColorSpace::Bgr => [v(2), v(1), v(0)],
                ColorSpace::Gray => [v(0), v(0), v(0)],
                ColorSpace::Hsv => {
                    let hue = hue_decoded(range, v(0));
                    let s = v(1) / range.full;
                    let val = v(2) * scale / range.full;
                    hsv_to_rgb(hue, s, val)
                }
                ColorSpace::YCbCr => {
                    let k = scale / range.full;
                    let y = v(0) * k;
                    let cb = (v(1) - range.chroma_offset) * k;
                    let cr = (v(2) - range.chroma_offset) * k;
                    [
                        (y + 1.402 * cr).clamp(0.0, scale),
                        (y - 0.344136 * cb - 0.714136 * cr).clamp(0.0, scale),
                        (y + 1.772 * cb).clamp(0.0, scale),
                    ]
                }
                ColorSpace::Lab => {
                    let [r, g, b] = lab_to_rgb(v(0), v(1), v(2));
                    [r * scale, g * scale, b * scale]
                }
            }
        }

        fn encode(to: ColorSpace, [r, g, b]: [f64; 3], scale: f64, range: &ColorRange) -> [f64; 3] {
            let k = range.full / scale;
            match to {
                ColorSpace::Rgb => [r * k, g * k, b * k],
                ColorSpace::Bgr => [b * k, g * k, r * k],
                ColorSpace::Gray => {
                    let y = luma_f64(r, g, b) * k;
                    [y, y, y]
                }
                ColorSpace::Hsv => {
                    use crate::ops::util::{maximum, minimum};
                    let max = maximum(maximum(r, g), b);
                    let min = minimum(minimum(r, g), b);
                    let diff = max - min;
                    let s = if max == 0.0 { 0.0 } else { diff / max };
                    let hue = if diff == 0.0 {
                        0.0
                    } else if max == r {
                        let h = 60.0 * (g - b) / diff;
                        if h < 0.0 {
                            h + 360.0
                        } else {
                            h
                        }
                    } else if max == g {
                        60.0 * (b - r) / diff + 120.0
                    } else {
                        60.0 * (r - g) / diff + 240.0
                    };
                    [hue_encoded(range, hue), s * range.full, max * k]
                }
                ColorSpace::YCbCr => [
                    luma_f64(r, g, b) * k,
                    range.chroma_offset + (-0.168736 * r - 0.331264 * g + 0.5 * b) * k,
                    range.chroma_offset + (0.5 * r - 0.418688 * g - 0.081312 * b) * k,
                ],
                ColorSpace::Lab => rgb_to_lab(r / scale, g / scale, b / scale),
            }
        }

        pub fn convert(map: &Ranged, px: &[f64]) -> [f64; 3] {
            let rgb = decode_rgb(map.from, px, &map.in_range, map.scale);
            let mut v = encode(map.to, rgb, map.scale, &map.out_range);
            let period = hue_period(&map.out_range).filter(|_| map.to == ColorSpace::Hsv);
            if let Some(period) = period {
                let rounded = v[0].round();
                v[0] = if rounded >= period {
                    rounded - period
                } else {
                    rounded
                };
            }
            v
        }
    }

    const SPACES: [ColorSpace; 6] = [
        ColorSpace::Rgb,
        ColorSpace::Bgr,
        ColorSpace::Gray,
        ColorSpace::Hsv,
        ColorSpace::YCbCr,
        ColorSpace::Lab,
    ];

    /// The general conversion between `from` and `to` of f64 pixels that hold
    /// `dtype`'s values.
    fn ranged(from: ColorSpace, to: ColorSpace, dtype: DType) -> Ranged {
        let range = ColorRange::of(dtype);
        Ranged {
            from,
            to,
            in_range: range,
            out_range: range,
            scale: range.full,
        }
    }

    fn assert_is_scalar<S, D>(map: &Ranged, values: &[S])
    where
        S: crate::core::dtype::ViewType,
        D: crate::core::dtype::ViewType + CastFrom<f64> + PartialEq,
        f64: CastFrom<S> + CastFrom<D>,
    {
        let (in_c, out_c) = (map.from.channels(), map.to.channels());
        let pixels = values.len() / in_c;
        let values = values[..pixels * in_c].to_vec();
        let buf = ViewBuffer::from_vec_with_shape(values.clone(), vec![1, pixels, in_c]);
        let got = ranged_pixels::<S, D>(&buf, map, in_c, out_c);
        let got = got.as_slice::<D>().chunks(out_c);
        for (i, (got, px)) in got.zip(values.chunks(in_c)).enumerate() {
            let px: Vec<f64> = px.iter().map(|&v| f64::cast_from(v)).collect();
            let want = scalar::convert(map, &px);
            for (&got, &want) in got.iter().zip(&want) {
                // Compared as stored, a NaN as any NaN.
                let (got, want) = (f64::cast_from(got), f64::cast_from(D::cast_from(want)));
                assert!(
                    got.to_bits() == want.to_bits() || got.is_nan() && want.is_nan(),
                    "{:?} -> {:?} of {px:?} (pixel {i}): {got}, not {want}",
                    map.from,
                    map.to
                );
            }
        }
    }

    /// Every pair of spaces, in every range, over ordinary values, the ends of
    /// the range, equal channels, and floats that are no colour: beyond the
    /// range, infinite, NaN, a hue of many turns.
    #[test]
    fn every_pair_of_spaces_is_the_scalar_conversion() {
        let noise = |n: usize| {
            (0..n).map(|i| {
                let x = (i as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                (x ^ (x >> 29)).wrapping_mul(0xBF58_476D_1CE4_E5B9) >> 32
            })
        };
        for from in SPACES {
            for to in SPACES {
                let bytes: Vec<u8> = noise(6000)
                    .map(|x| match x % 5 {
                        0 => 0,
                        1 => 255,
                        2 => 128,
                        _ => (x >> 8) as u8,
                    })
                    .collect();
                let map = ranged(from, to, DType::U8);
                assert_is_scalar::<u8, u8>(&map, &bytes);
                assert_is_scalar::<u8, u8>(&map, &bytes[..6 * 11]);
                for dtype in [DType::U16, DType::U64, DType::F64] {
                    let full = dtype.value_range_max();
                    let wild = [
                        0.0,
                        -0.0,
                        1.0,
                        0.5,
                        -0.25,
                        1.75,
                        360.0,
                        -30.0,
                        1e14,
                        1e16,
                        -1e30,
                        f64::INFINITY,
                        f64::NEG_INFINITY,
                        f64::NAN,
                    ];
                    for tame in [true, false] {
                        let value = |x: u64| match x % 8 {
                            0 if !tame => wild[(x >> 8) as usize % wild.len()],
                            1 => 0.0,
                            2 => full,
                            _ => (x >> 8) as f64 / f64::from(1 << 24) * full,
                        };
                        let values: Vec<f64> = noise(6000).map(value).collect();
                        assert_is_scalar::<f64, f64>(&ranged(from, to, dtype), &values);
                        // Hues in degrees, as a float image holds them.
                        let hues = |(i, v)| if i % 3 == 0 { v * 400.0 - 20.0 } else { v };
                        let values: Vec<f64> = values.into_iter().enumerate().map(hues).collect();
                        assert_is_scalar::<f64, f64>(&ranged(from, to, dtype), &values);
                    }
                }
            }
        }
    }

    /// Every colour there is, both ways between RGB and HSV and RGB and YCbCr.
    #[test]
    #[ignore = "every u8 colour: seconds with optimisation, minutes without"]
    fn every_byte_colour_is_the_scalar_conversion() {
        let colours: Vec<u8> = (0..1u32 << 24)
            .flat_map(|x| [x as u8, (x >> 8) as u8, (x >> 16) as u8])
            .collect();
        for other in [ColorSpace::Hsv, ColorSpace::YCbCr] {
            assert_is_scalar::<u8, u8>(&ranged(ColorSpace::Rgb, other, DType::U8), &colours);
            assert_is_scalar::<u8, u8>(&ranged(other, ColorSpace::Rgb, DType::U8), &colours);
        }
        assert_hsv_of_bytes(&colours);
    }

    /// Bytes to HSV and back, in both channel orders, as the engine converts
    /// them, against the scalar conversion.
    fn assert_hsv_of_bytes(values: &[u8]) {
        let pixels = values.as_chunks::<3>().0;
        let buf = ViewBuffer::from_vec_with_shape(values.to_vec(), vec![1, pixels.len(), 3]);
        for order in [ColorSpace::Rgb, ColorSpace::Bgr] {
            for (from_space, to_space) in [(order, ColorSpace::Hsv), (ColorSpace::Hsv, order)] {
                let op = ColorConvertOp {
                    from_space,
                    to_space,
                };
                let out = apply_color_convert_core(&buf, &op);
                assert_eq!((out.dtype(), out.shape()), (DType::U8, buf.shape()));
                let map = ranged(from_space, to_space, DType::U8);
                for (px, got) in pixels.iter().zip(out.as_slice::<u8>().as_chunks::<3>().0) {
                    let want = scalar::convert(&map, &px.map(f64::from)).map(u8::cast_from);
                    assert_eq!(*got, want, "{px:?}, {from_space:?} to {to_space:?}");
                }
            }
        }
    }

    /// The colours where a case changes: greys, black, equal and neighbouring
    /// channels, a hue on either side of red and of every sixth, and the
    /// saturations and values whose ratios fall on a half; at lengths that
    /// leave every remainder of a block.
    #[test]
    fn hsv_of_bytes_is_the_scalar_conversion() {
        let levels = [
            0u8, 1, 2, 3, 29, 30, 31, 89, 90, 127, 128, 179, 180, 210, 254, 255,
        ];
        let mut values = Vec::new();
        for r in levels {
            for g in levels {
                for b in levels {
                    values.extend([r, g, b]);
                }
            }
        }
        // Every hue at every third saturation.
        for i in 0..256usize * 86 {
            values.extend([i as u8, (i / 256 * 3) as u8, (i * 7 + i / 256) as u8]);
        }
        assert_hsv_of_bytes(&values);
        for pixels in 1..=2 * BLOCK + 1 {
            assert_hsv_of_bytes(&values[values.len() / 2..][..3 * pixels]);
        }
    }

    /// Every byte in every channel, in both orders, is [`Ranged`]'s result to
    /// the bit.
    #[test]
    fn bytes_to_lab_is_the_general_conversion() {
        let values = (0..768usize).flat_map(|p| [p, p * 3, p * 7 + p / 256]);
        let values: Vec<u8> = values.map(|v| v as u8).collect();
        let img = ViewBuffer::from_vec_with_shape(values, vec![32, 24, 3]);
        for from_space in [ColorSpace::Rgb, ColorSpace::Bgr] {
            let op = ColorConvertOp {
                from_space,
                to_space: ColorSpace::Lab,
            };
            let bits = |b: ViewBuffer| -> Vec<u32> {
                b.as_slice::<f32>().iter().map(|v| v.to_bits()).collect()
            };
            let got = apply_color_convert_core(&img, &op);
            assert_eq!(got.shape(), img.shape());
            assert_eq!(bits(got), bits(convert_ranged(&img, &op, DType::F32)));
        }
    }
}
