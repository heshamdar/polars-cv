//! Colour kernels: conversion between colour spaces and the alpha split
//! around it, in each dtype's colour range; the BT.601 luma authority.

use std::mem::MaybeUninit;
use std::sync::LazyLock;

use crate::core::buffer::ViewBuffer;
use crate::core::convert::CastFrom;
use crate::core::dtype::{DType, DTypeCategory};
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

    // The usual image into Lab: the sRGB curve of a byte is read off a table.
    if (buf.dtype(), op.to_space) == (DType::U8, ColorSpace::Lab)
        && matches!(op.from_space, ColorSpace::Rgb | ColorSpace::Bgr)
    {
        let reversed = op.from_space == ColorSpace::Bgr;
        return map_pixels::<u8, f32, 3, 3, _>(buf, &BytesToLab { reversed });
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

    fn encode_hue(&self, degrees: f64) -> f64 {
        match self.hue {
            HueScale::HalfDegrees => degrees / 2.0,
            HueScale::Degrees => degrees,
            HueScale::Full(period) => degrees * period / 360.0,
        }
    }

    fn decode_hue(&self, stored: f64) -> f64 {
        match self.hue {
            HueScale::HalfDegrees => stored * 2.0,
            HueScale::Degrees => stored,
            HueScale::Full(period) => stored * 360.0 / period,
        }
    }

    /// The stored hue's period, for an integer dtype: a hue that rounds up
    /// to it is the same angle as 0 (OpenCV wraps 359.8° to 0, not 180).
    fn hue_period(&self) -> Option<f64> {
        match self.hue {
            HueScale::HalfDegrees => Some(180.0),
            HueScale::Degrees => None,
            HueScale::Full(period) => Some(period),
        }
    }
}

/// A pixel's RGB, in units of `scale` (a channel at full scale is `scale`).
#[inline(always)]
fn decode_rgb(from: ColorSpace, px: &[f64], range: &ColorRange, scale: f64) -> [f64; 3] {
    let v = |i: usize| px[i];
    match from {
        ColorSpace::Rgb => [v(0), v(1), v(2)],
        ColorSpace::Bgr => [v(2), v(1), v(0)],
        ColorSpace::Gray => [v(0), v(0), v(0)],
        ColorSpace::Hsv => {
            let hue = range.decode_hue(v(0));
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

/// A pixel's target-space values from its RGB in units of `scale`, stored
/// in `range`.
#[inline(always)]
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
            [range.encode_hue(hue), s * range.full, max * k]
        }
        ColorSpace::YCbCr => [
            luma_f64(r, g, b) * k,
            range.chroma_offset + (-0.168736 * r - 0.331264 * g + 0.5 * b) * k,
            range.chroma_offset + (0.5 * r - 0.418688 * g - 0.081312 * b) * k,
        ],
        ColorSpace::Lab => rgb_to_lab(r / scale, g / scale, b / scale),
    }
}

/// HSV (hue in degrees, saturation in [0, 1]) to RGB in the value's units.
#[inline(always)]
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
    let wrap = (op.to_space == ColorSpace::Hsv && DTypeCategory::Integer.accepts(out_dtype))
        .then(|| out_range.hue_period())
        .flatten();
    let map = Ranged {
        from: op.from_space,
        to: op.to_space,
        in_range,
        out_range,
        scale,
        wrap,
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
    /// The hue period an integer HSV output wraps at.
    wrap: Option<f64>,
}

// SAFETY: `map_into` writes all `O` slots of every output pixel.
unsafe impl<S, D, const C: usize, const O: usize> PixelMap<S, D, C, O> for Ranged
where
    S: crate::core::dtype::ViewType,
    D: crate::core::dtype::ViewType + CastFrom<f64>,
    f64: CastFrom<S>,
{
    #[inline(always)]
    fn map_into(&self, src: &[[S; C]], dst: &mut [MaybeUninit<D>]) {
        // The commonest pair gets a loop of its own with its spaces as
        // constants, so the per-pixel `match`es in `decode_rgb`/`encode` fold
        // away; the arithmetic is the same functions either way.
        match (self.from, self.to) {
            (ColorSpace::Rgb, ColorSpace::Hsv) => {
                self.convert::<S, D, C, O>(src, dst, ColorSpace::Rgb, ColorSpace::Hsv);
            }
            (ColorSpace::Hsv, ColorSpace::Rgb) => {
                self.convert::<S, D, C, O>(src, dst, ColorSpace::Hsv, ColorSpace::Rgb);
            }
            (from, to) => self.convert::<S, D, C, O>(src, dst, from, to),
        }
    }
}

impl Ranged {
    /// [`Ranged`]'s loop, `from` and `to` given so a caller can pass them
    /// as constants.
    #[inline(always)]
    fn convert<S, D, const C: usize, const O: usize>(
        &self,
        src: &[[S; C]],
        dst: &mut [MaybeUninit<D>],
        from: ColorSpace,
        to: ColorSpace,
    ) where
        S: crate::core::dtype::ViewType,
        D: crate::core::dtype::ViewType + CastFrom<f64>,
        f64: CastFrom<S>,
    {
        for (px, out) in src.iter().zip(dst.as_chunks_mut::<O>().0) {
            let px = px.map(f64::cast_from);
            let rgb = decode_rgb(from, &px, &self.in_range, self.scale);
            let mut v = encode(to, rgb, self.scale, &self.out_range);
            if let Some(period) = self.wrap {
                let rounded = v[0].round();
                v[0] = if rounded >= period {
                    rounded - period
                } else {
                    rounded
                };
            }
            for (o, &x) in out.iter_mut().zip(&v[..O]) {
                o.write(D::cast_from(x));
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
        1.055 * v.powf(1.0 / 2.4) - 0.055
    }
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
