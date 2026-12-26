//! Rows of samples to rows of RGB pixels, with the kernels of the processor (polars-cv
//! vendoring).
//!
//! A row is of at least 16 pixels, and is read in whole blocks of 16: its samples have
//! to go on to the end of the last. A pair of rows has one of chroma, and of that the
//! row above it and the row below. The lower row may be missing.

#[cfg(target_arch = "aarch64")]
pub(super) use neon::*;
#[cfg(target_arch = "x86_64")]
pub(super) use x86::*;

#[cfg(target_arch = "aarch64")]
mod neon {
    use crate::color_convert::neon64;

    pub(in super::super) fn row(y: &[i16], cb: &[i16], cr: &[i16], out: &mut [u8], width: usize) {
        neon64::ycbcr_to_rgb_row_neon::<false>(y, cb, cr, out, width);
    }

    pub(in super::super) fn h2v1_row(
        y: &[i16], cb: &[i16], cr: &[i16], out: &mut [u8], width: usize
    ) {
        neon64::ycbcr_h2v1_row_neon::<3, false>(y, cb, cr, out, width);
    }

    #[allow(clippy::too_many_arguments)]
    pub(in super::super) fn h1v2_pair(
        y: &[i16], y_below: &[i16], cb: &[i16], cb_above: &[i16], cb_below: &[i16], cr: &[i16],
        cr_above: &[i16], cr_below: &[i16], out: &mut [u8], out_below: Option<&mut [u8]>,
        width: usize
    ) {
        neon64::ycbcr_h1v2_pair_neon::<3, false>(
            y, y_below, cb, cb_above, cb_below, cr, cr_above, cr_below, out, out_below, width
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub(in super::super) fn h2v2_pair(
        y: &[i16], y_below: &[i16], cb: &[i16], cb_above: &[i16], cb_below: &[i16], cr: &[i16],
        cr_above: &[i16], cr_below: &[i16], out: &mut [u8], out_below: Option<&mut [u8]>,
        width: usize
    ) {
        neon64::ycbcr_h2v2_pair_neon::<3, false>(
            y, y_below, cb, cb_above, cb_below, cr, cr_above, cr_below, out, out_below, width
        );
    }
}

/// All of these need AVX2: they are called by `decode_sound` alone, which goes on only
/// where there is that. The samples are clamped to 0..=255 by the inverse DCT.
#[cfg(target_arch = "x86_64")]
mod x86 {
    use crate::color_convert::avx;

    pub(in super::super) fn row(y: &[i16], cb: &[i16], cr: &[i16], out: &mut [u8], width: usize) {
        // SAFETY: see above.
        unsafe { avx::ycbcr_to_rgb_row_avx2::<false>(y, cb, cr, out, width) };
    }

    pub(in super::super) fn h2v1_row(
        y: &[i16], cb: &[i16], cr: &[i16], out: &mut [u8], width: usize
    ) {
        // SAFETY: see above.
        unsafe { avx::ycbcr_h2v1_row_avx2(y, cb, cr, out, width) };
    }

    #[allow(clippy::too_many_arguments)]
    pub(in super::super) fn h1v2_pair(
        y: &[i16], y_below: &[i16], cb: &[i16], cb_above: &[i16], cb_below: &[i16], cr: &[i16],
        cr_above: &[i16], cr_below: &[i16], out: &mut [u8], out_below: Option<&mut [u8]>,
        width: usize
    ) {
        // SAFETY: see above.
        unsafe {
            avx::ycbcr_h1v2_pair_avx2::<3, false>(
                y, y_below, cb, cb_above, cb_below, cr, cr_above, cr_below, out, out_below, width
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(in super::super) fn h2v2_pair(
        y: &[i16], y_below: &[i16], cb: &[i16], cb_above: &[i16], cb_below: &[i16], cr: &[i16],
        cr_above: &[i16], cr_below: &[i16], out: &mut [u8], out_below: Option<&mut [u8]>,
        width: usize
    ) {
        // SAFETY: see above.
        unsafe {
            avx::ycbcr_h2v2_pair_avx2(
                [y, y_below], [cb, cb_above, cb_below], [cr, cr_above, cr_below], out, out_below,
                width
            );
        }
    }
}
