//! Decoding lossy images on x86-64 CPUs that have AVX2.
//!
//! The steps are those of the modules beside this one, and so are the results: a debug build does
//! everything both ways and compares them. They are written anew where the compiler does not find
//! these CPUs' instructions for portable code, or where another way suits them better, and the rest is
//! compiled for them. A wheel is for every x86-64 CPU, so [`is_supported`] is asked while it runs.
//!
//! * [`tokens`]: the coefficients of a macroblock.
//! * [`reconstruct`]: their inverse DCT, and the prediction it is added to.
//! * [`loop_filter`]: all edges of a macroblock.
//! * [`colour`]: a row of pixels to RGB.
//!
//! All loads and stores go through slices, so there is no unchecked access. `unsafe` is needed to call
//! a function that is compiled for these CPUs, and to load and store an array.
use core::arch::x86_64::*;
use std::io::Read;

use super::common::LumaMode;
use super::transform::iwht4x4;
use super::{Frame, MacroBlock, PreviousMacroBlock, Vp8Decoder};
use crate::decoder::DecodingError;
use reconstruct::Residue;
use tokens::{Nodes, MAX_LEVEL};

pub(super) mod colour;
mod loop_filter;
mod reconstruct;
mod tokens;

/// In a smaller image, making the [`Nodes`] takes longer than they save.
const MIN_MACROBLOCKS: usize = 16;

/// Whether the CPU has all that this module is compiled for. BMI and LZCNT came with AVX2, but a
/// virtual machine may hide them.
pub(super) fn is_supported() -> bool {
    is_x86_feature_detected!("avx2")
        && is_x86_feature_detected!("bmi1")
        && is_x86_feature_detected!("bmi2")
        && is_x86_feature_detected!("lzcnt")
}

/// [`Vp8Decoder::decode_frame`] on a CPU that [`is_supported`].
pub(super) fn decode_frame<R: Read>(r: R) -> Result<Frame, DecodingError> {
    #[cfg(debug_assertions)]
    let (r, data) = {
        let (mut r, mut data) = (r, Vec::new());
        r.read_to_end(&mut data)?;
        (std::io::Cursor::new(data.clone()), data)
    };

    // SAFETY: the CPU has the instructions, as the caller asked.
    #[allow(unsafe_code)]
    let frame = unsafe { Vp8Decoder::new(r).decode_frame_avx2() };

    #[cfg(debug_assertions)]
    match (&frame, &Vp8Decoder::new(&data[..]).decode_frame_()) {
        (Ok(frame), Ok(portable)) => assert!(
            [&frame.ybuf, &frame.ubuf, &frame.vbuf]
                == [&portable.ybuf, &portable.ubuf, &portable.vbuf],
            "other pixels than the portable decoder's"
        ),
        (frame, portable) => assert_eq!(
            frame.as_ref().err().map(ToString::to_string),
            portable.as_ref().err().map(ToString::to_string)
        ),
    }
    frame
}

impl<R: Read> Vp8Decoder<R> {
    /// [`Vp8Decoder::decode_frame_`] for these CPUs. Each row of macroblocks is filtered when it is
    /// decoded, and not the image at the end, to find it in the cache: the next row is predicted from
    /// copies of this one's last pixels.
    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
    fn decode_frame_avx2(mut self) -> Result<Frame, DecodingError> {
        self.read_frame_header()?;
        let (width, height) = (usize::from(self.mbwidth), usize::from(self.mbheight));
        let nodes = (width * height >= MIN_MACROBLOCKS).then(|| Nodes::new(&self.token_probs));

        let mut residue = Residue::NONE;
        for mby in 0..height {
            let p = mby % usize::from(self.num_partitions);
            self.left = PreviousMacroBlock::default();
            self.left_border_y.fill(129);
            self.left_border_u.fill(129);
            self.left_border_v.fill(129);

            for mbx in 0..width {
                let mut mb = self.read_macroblock_header(mbx)?;
                if mb.coeffs_skipped {
                    for complexity in [&mut self.top[mbx].complexity, &mut self.left.complexity] {
                        // Without a Y2 block, the context of the next one is that of the last one.
                        let of_y2 = if mb.luma_mode == LumaMode::B {
                            complexity[0]
                        } else {
                            0
                        };
                        *complexity = [of_y2, 0, 0, 0, 0, 0, 0, 0, 0];
                    }
                    self.reconstruct(mbx, mby, &mb, &Residue::NONE);
                } else if nodes
                    .as_ref()
                    .is_some_and(|nodes| self.read_residue(nodes, &mut residue, &mut mb, mbx, p))
                {
                    self.reconstruct(mbx, mby, &mb, &residue);
                } else {
                    let mut coefficients = self.read_residual_data(&mut mb, mbx, p)?;
                    if residue.set_from(&coefficients.blocks) {
                        self.reconstruct(mbx, mby, &mb, &residue);
                    } else {
                        // No encoder writes coefficients as large as these.
                        self.intra_predict_luma(mbx, mby, &mb, &mut coefficients);
                        self.intra_predict_chroma(mbx, mby, &mb, &mut coefficients);
                    }
                }
                self.macroblocks.push(mb);
            }
            self.filter_row(mby);
        }
        Ok(self.frame)
    }

    /// `read_residual_data` by the [`Nodes`], with the inverse DCT. Returns false, having read nothing,
    /// if the end of the data may be near or a product of a level and its quantizer too large for
    /// [`Residue::set`].
    #[inline]
    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
    fn read_residue(
        &mut self,
        nodes: &Nodes,
        residue: &mut Residue,
        mb: &mut MacroBlock,
        mbx: usize,
        p: usize,
    ) -> bool {
        let segment = &self.segment[usize::from(mb.segmentid)];
        let mut luma = [segment.ydc, segment.yac];
        let chroma = [segment.uvdc, segment.uvac];
        // The largest level of which all products lie in -2048..2048.
        let limits = [luma, chroma].map(|[dc, ac]| 2047 / dc.max(ac));
        if limits.into_iter().any(|limit| limit < MAX_LEVEL) {
            return false;
        }

        let mut levels = [[0; 16]; 25];
        let has_y2 = mb.luma_mode != LumaMode::B;
        let contexts = [self.top[mbx].complexity, self.left.complexity];
        let read = self.partitions[p].read_levels(
            nodes,
            &self.token_probs,
            &mut levels,
            has_y2,
            limits,
            contexts,
        );
        let Some((mut not_zero, [above, left], state)) = read else {
            return false;
        };
        if has_y2 {
            let mut y2 = levels[24].map(|level| i32::from(level) * i32::from(segment.y2ac));
            y2[0] = i32::from(levels[24][0]) * i32::from(segment.y2dc);
            iwht4x4(&mut y2);
            if y2.iter().any(|dc| !(-2048..2048).contains(dc)) {
                return false;
            }
            for (k, dc) in y2.into_iter().enumerate() {
                levels[k][0] = dc as i16;
                not_zero |= u32::from(dc != 0) << k;
            }
            luma[0] = 1;
        }
        self.partitions[p].state = state;
        self.top[mbx].complexity = above;
        self.left.complexity = left;
        mb.non_zero_dct = not_zero != 0;
        residue.set(&levels, [luma, chroma]);
        true
    }
}

/// The 16 bytes of an array.
#[inline]
#[target_feature(enable = "avx2")]
fn load<T: Copy, const N: usize>(from: &[T; N]) -> __m128i {
    const { assert!(size_of::<[T; N]>() == 16) };
    // SAFETY: reads the 16 bytes that `from` borrows.
    #[allow(unsafe_code)]
    unsafe {
        _mm_loadu_si128(from.as_ptr().cast())
    }
}

#[inline]
#[target_feature(enable = "avx2")]
fn store(to: &mut [u8; 16], v: __m128i) {
    // SAFETY: writes the 16 bytes that `to` borrows.
    #[allow(unsafe_code)]
    unsafe {
        _mm_storeu_si128(to.as_mut_ptr().cast(), v)
    }
}

/// The first 8 bytes of a slice, then zeros.
#[inline]
#[target_feature(enable = "avx2")]
fn load8(from: &[u8]) -> __m128i {
    _mm_cvtsi64_si128(i64::from_le_bytes(from[..8].try_into().unwrap()))
}

#[inline]
#[target_feature(enable = "avx2")]
fn store8(to: &mut [u8], v: __m128i) {
    to[..8].copy_from_slice(&_mm_cvtsi128_si64(v).to_le_bytes());
}

#[inline]
fn load4(from: &[u8]) -> i32 {
    i32::from_le_bytes(from[..4].try_into().unwrap())
}

/// In place of the number of a byte, `_mm_shuffle_epi8` writes a zero for this.
const Z: i8 = -128;
