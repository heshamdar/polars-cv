//! Spatial filtering (convolution) operations.
//!
//! Provides generic 2D convolution with arbitrary kernels and configurable
//! border handling. Higher-level operations like Sobel, Laplacian, and
//! sharpen are implemented in the Python layer as predefined kernel wrappers.

use crate::core::buffer::ViewBuffer;
use crate::core::dtype::{with_dtype, DType, DTypeCategory, OutputDTypeRule};
use crate::ops::shape_rule::OpShape;
use crate::ops::spatial_rule::{Refusal, SpatialDependency};
use crate::ops::traits::{IdentityRule, MemoryEffect, Op};

use crate::kernels::filter::convolve_in;
use crate::mode::{Exec, Mode};
use polars_cv_macros::{Ops, Resolve};

/// Border handling mode for convolution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BorderMode {
    /// Replicate the nearest edge pixel.
    Replicate,
    /// Treat out-of-bounds pixels as zero.
    Zero,
    /// Reflect pixels around the edge (dcba|abcd|dcba).
    Reflect,
}

crate::naming::named_variants!(BorderMode: "Border-handling mode for 2D convolution (``convolve2d``).\n\n- REPLICATE: Replicate the nearest edge pixel.\n- ZERO: Treat out-of-bounds pixels as zero.\n- REFLECT: Reflect pixels around the edge (dcba|abcd|dcba)." {
    "replicate" => Replicate,
    "zero" => Zero,
    "reflect" => Reflect,
});

impl BorderMode {
    /// The index inside an axis of `n >= 1` that index `i` reads, in it or
    /// out of it; `None` for a zero. **The one reading of a border**: a
    /// convolution, a rank filter and a `symmetric` pad all ask here, so a
    /// window wider than the image goes on reflecting in each of them.
    #[inline(always)]
    pub(crate) fn index(self, i: isize, n: usize) -> Option<usize> {
        let end = n as isize;
        match self {
            _ if (0..end).contains(&i) => Some(i as usize),
            BorderMode::Zero => None,
            BorderMode::Replicate => Some(i.clamp(0, end - 1) as usize),
            BorderMode::Reflect => {
                let at = i.rem_euclid(2 * end);
                Some(at.min(2 * end - 1 - at) as usize)
            }
        }
    }
}

/// Apply generic 2D convolution with an arbitrary kernel.
///
/// Example:
///     ```python
///     >>> edge = Pipeline().source("image_bytes").convolve2d(
///     ...     [-1, -1, -1, -1, 8, -1, -1, -1, -1]
///     ... )
///     ```
#[derive(Debug, Clone, PartialEq, Ops, Resolve)]
#[op(name = "convolve2d", sample = {"kernel": [0, 0, 0, 0, 1, 0, 0, 0, 0],
                                    "normalize": false, "border": "replicate"})]
pub struct ConvolveOp<M: Mode = Exec> {
    /// Flattened square kernel, row-major: its length is the square of an odd
    /// side (9 for 3×3, 25 for 5×5, ...), which is the kernel's size. **Each
    /// coefficient may be a literal float or a Polars expression**, so a batch
    /// can convolve with a different kernel per row; the length is structural.
    pub kernel: Vec<M::V<f64>>,
    /// If True, divide output by the sum of absolute kernel values.
    #[param(default = false)]
    pub normalize: M::V<bool>,
    /// Border handling mode (``"replicate"``, ``"zero"``, ``"reflect"``).
    #[param(default = "replicate")]
    pub border: M::V<BorderMode>,
}

impl<M: Mode> ConvolveOp<M> {
    /// The kernel's side, from its length (structural, so known at plan time).
    pub fn side(&self) -> usize {
        self.kernel.len().isqrt()
    }

    /// Refuse a kernel no row can run: its length must be the square of an
    /// odd side.
    pub fn check(&self) -> Result<(), String> {
        let len = self.kernel.len();
        let side = self.side();
        if side * side != len || side.is_multiple_of(2) {
            return Err(format!(
                "convolve2d: kernel length {len} must be the square of an odd \
                 number (9 for 3x3, 25 for 5x5, ...)"
            ));
        }
        Ok(())
    }

    /// Same-size convolution (padded to keep the dimensions).
    pub fn shape(&self) -> OpShape {
        OpShape::Preserve
    }
}

#[deny(clippy::wildcard_enum_match_arm)]
impl<M: Mode> Op for ConvolveOp<M> {
    fn validate(
        &self,
        input_shapes: &[&[crate::ops::Dim]],
        _input_dtypes: &[crate::PlannedDType],
    ) -> Result<(), crate::ops::validation::ValidationError> {
        self.check()
            .map_err(|message| crate::ops::validation::ValidationError::Generic { message })?;
        crate::ops::validation::require_hw_or_hwc(input_shapes[0])
    }

    fn name(&self) -> &'static str {
        "Convolve2D"
    }

    fn shape(&self) -> OpShape {
        ConvolveOp::shape(self)
    }

    fn memory_effect(&self) -> MemoryEffect {
        // Reads any layout a row at a time: in place where the rows are
        // packed and already in the accumulator's dtype, else each row
        // packed and converted once into a ring of `ksize` rows (`Rows`). A
        // planned pack would copy the view.
        MemoryEffect::StridePreserving
    }

    fn identity_rule(&self) -> IdentityRule {
        // Computes / combines / reduces — never a removable no-op.
        IdentityRule::Never
    }

    fn is_spatial_window(&self) -> bool {
        false // A convolution is not an H/W crop window.
    }

    fn spatial_dependency(&self) -> SpatialDependency {
        // A side×side kernel: output at (y, x) depends on input within
        // side / 2 pixels of (y, x), summed in the kernel's order whether
        // the pixel is interior or has its border filled in.
        SpatialDependency::neighborhood(self.side() / 2)
    }

    fn refusal(&self) -> Refusal {
        // Any height and width, the border filled in where the kernel
        // reaches past them.
        Refusal::OnLayout
    }

    fn infer_strides(
        &self,
        _input_shape: &[usize],
        _input_strides: &[isize],
    ) -> Option<Vec<isize>> {
        None // Produces contiguous output
    }

    fn accepted_input_dtypes(&self) -> DTypeCategory {
        DTypeCategory::Numeric
    }

    fn working_dtype(&self) -> Option<DType> {
        None // Accumulates in the input's `DType::accumulator`
    }

    fn output_dtype_rule(&self) -> OutputDTypeRule {
        OutputDTypeRule::PromoteToFloat
    }
}

/// Apply 2D convolution to a buffer.
///
/// Accumulates in the input's [`DType::accumulator`] (f32, or f64 for f64 and
/// 32/64-bit integer input) and stores the declared output dtype
/// (`PromoteToFloat`: f64 for f64, f32 otherwise). For multi-channel images,
/// each channel is convolved independently.
///
/// The kernel (`kernels/filter.rs`) runs through `core::dispatch`, so its
/// whole body has an AVX2 build:
/// - each input row is converted to the accumulator as it is reached, into a
///   ring of the rows a tap can reach (read in place when already in it);
/// - interior pixels are summed a register-held chunk at a time across every
///   tap of shifted row segments — no bounds handling, vectorizes for any
///   channel count;
/// - the border ring keeps the original per-pixel clamped/reflected gather.
///
/// Every element sums `coefficient * pixel` from zero in the same
/// `ky`-outer/`kx`-inner order as the original per-pixel loop, and
/// `norm_factor` is a final multiply, so the result is bit-exact with it (see
/// tests/it/convolve_ref.rs). Over an integer input a zero coefficient's tap
/// is skipped, which adds only ±0.0 to such a sum and so changes no bit; over
/// u8/i8 with integer coefficients small enough that every sum is an exact
/// integer below `i16::MAX`, the interior sums in i16 and converts.
pub fn apply_convolve2d(buf: &ViewBuffer, op: &ConvolveOp) -> ViewBuffer {
    let out_dtype = op.output_dtype_rule().resolve(buf.dtype());
    let dtype = buf.dtype();
    let out = with_dtype!(dtype, T => if dtype.accumulator() == DType::F64 {
        convolve_in::<T, f64>(buf, op)
    } else {
        convolve_in::<T, f32>(buf, op)
    });
    if out.dtype() == out_dtype {
        out
    } else {
        out.cast(out_dtype)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Eight pixels either side of `abc`, spelled out: a window reaching past
    /// the first reflection goes on reflecting.
    #[test]
    fn a_border_reads_these_pixels() {
        for (border, want) in [
            (BorderMode::Zero, "........abc........"),
            (BorderMode::Replicate, "aaaaaaaaabccccccccc"),
            (BorderMode::Reflect, "baabccbaabccbaabccb"),
        ] {
            let read = |i| border.index(i, 3).map_or('.', |i| ['a', 'b', 'c'][i]);
            assert_eq!((-8..11).map(read).collect::<String>(), want, "{border:?}");
        }
    }
}
