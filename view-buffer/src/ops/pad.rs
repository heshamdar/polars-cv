//! Padding: the `PadMode` / `PadPosition` settings and the `pad` /
//! `pad_to_size` entries, in constant, edge, reflect and symmetric modes.
//! The loops are in `kernels/pad.rs`.
//!
//! All padding math lives here in the engine (it was previously implemented
//! inside the polars-cv plugin's graph executor). One dtype-generic
//! implementation covers every element type, so padding **preserves the
//! input dtype for all ten dtypes** — the old plugin implementation silently
//! cast non-u8/f32/f64 inputs to f32, violating the declared `PreserveInput`
//! dtype rule.
//!
//! Rank is preserved: a 2-D `[H, W]` input pads to 2-D, a 3-D `[H, W, C]`
//! input to 3-D (matching the `PreserveRank` contract).

use crate::core::buffer::ViewBuffer;

use serde::{Deserialize, Serialize};

/// Padding mode for Pad operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PadMode {
    /// Fill with constant value.
    Constant,
    /// Replicate edge values.
    Edge,
    /// Reflect without edge (NumPy `mode="reflect"`): `[a,b,c,d]` → `dcb|abcd|cba`.
    Reflect,
    /// Reflect with edge (NumPy `mode="symmetric"`): `[a,b,c,d]` → `cba|abcd|dcb`.
    Symmetric,
}

/// Position for PadToSize operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PadPosition {
    /// Center content in padded area.
    Center,
    /// Place at top-left corner.
    TopLeft,
    /// Place at bottom-right corner.
    BottomRight,
}

crate::naming::named_variants!(PadMode: "Padding mode selection.\n\nControls how padding values are determined:\n- CONSTANT: Fill with a constant value (default)\n- EDGE: Replicate edge values\n- REFLECT: Reflect values at edge (not including edge)\n- SYMMETRIC: Reflect values at edge (including edge)" {
    "constant" => Constant,
    "edge" => Edge,
    "reflect" => Reflect,
    "symmetric" => Symmetric,
});

crate::naming::named_variants!(PadPosition: "Position for pad_to_size.\n\nControls where the original content is placed:\n- CENTER: Center content in padded area (default)\n- TOP_LEFT: Place content at top-left corner\n- BOTTOM_RIGHT: Place content at bottom-right corner" {
    "center" => Center,
    "top-left" => TopLeft,
    "bottom-right" => BottomRight,
});

/// Pad a `[H, W]` or `[H, W, C]` buffer.
///
/// COST: full data copy — O(output_H × output_W × C); always allocates.
pub fn pad(
    buffer: &ViewBuffer,
    top: u32,
    bottom: u32,
    left: u32,
    right: u32,
    value: f64,
    mode: PadMode,
) -> ViewBuffer {
    crate::core::dtype::with_dtype!(buffer.dtype(), T => {
        crate::kernels::pad::pad_generic::<T>(buffer, top, bottom, left, right, value, mode)
    })
}

/// The `(top, bottom, left, right)` amounts that pad an `in_h × in_w` buffer
/// to `height × width` at the given position.
///
/// Shared by [`pad_to_size`] and plan-time shape math so placement cannot
/// diverge between planning and execution. Inputs larger than the target
/// saturate to zero padding on that axis.
pub fn pad_to_size_offsets(
    in_h: usize,
    in_w: usize,
    height: u32,
    width: u32,
    position: PadPosition,
) -> (u32, u32, u32, u32) {
    let pad_h = (height as usize).saturating_sub(in_h) as u32;
    let pad_w = (width as usize).saturating_sub(in_w) as u32;
    match position {
        PadPosition::Center => {
            let t = pad_h / 2;
            let l = pad_w / 2;
            (t, pad_h - t, l, pad_w - l)
        }
        PadPosition::TopLeft => (0, pad_h, 0, pad_w),
        PadPosition::BottomRight => (pad_h, 0, pad_w, 0),
    }
}

/// Constant-pad a buffer to an exact `height × width` at the given position.
pub fn pad_to_size(
    buffer: &ViewBuffer,
    height: u32,
    width: u32,
    position: PadPosition,
    value: f64,
) -> ViewBuffer {
    let shape = buffer.shape();
    let (top, bottom, left, right) =
        pad_to_size_offsets(shape[0], shape[1], height, width, position);
    pad(buffer, top, bottom, left, right, value, PadMode::Constant)
}

#[cfg(test)]
mod tests {
    /// Padding the non-empty axis of an empty image gives an empty image, as
    /// numpy's does (`np.pad(np.zeros((5, 0)), ((0, 1), (0, 0)), "edge")` is
    /// 6x0): edge mode read a zero-width row's first pixel and panicked. (An
    /// empty axis itself is extended only by "constant": the op's contract.)
    #[test]
    fn padding_the_other_axis_of_an_empty_image_is_empty() {
        for mode in [
            PadMode::Edge,
            PadMode::Reflect,
            PadMode::Symmetric,
            PadMode::Constant,
        ] {
            let cols = ViewBuffer::from_vec_with_shape(Vec::<u8>::new(), vec![5, 0, 1]);
            assert_eq!(
                pad(&cols, 0, 1, 0, 0, 0.0, mode).shape(),
                &[6, 0, 1],
                "{mode:?}"
            );
            let rows = ViewBuffer::from_vec_with_shape(Vec::<f32>::new(), vec![0, 4]);
            assert_eq!(
                pad(&rows, 0, 0, 2, 1, 0.0, mode).shape(),
                &[0, 7],
                "{mode:?}"
            );
        }
    }

    use super::*;
    use crate::core::dtype::DType;

    fn buf_u8(data: Vec<u8>, shape: Vec<usize>) -> ViewBuffer {
        ViewBuffer::from_vec_with_shape(data, shape)
    }

    /// Padding preserves the element dtype for EVERY dtype — the contract the
    /// old f32-casting implementation violated for e.g. u16.
    #[test]
    fn pad_preserves_dtype_for_all_dtypes() {
        macro_rules! check {
            ($t:ty, $dt:expr) => {{
                let buf = ViewBuffer::from_vec_with_shape(vec![1 as $t; 4], vec![2, 2, 1]);
                let padded = pad(&buf, 1, 1, 1, 1, 7.0, PadMode::Constant);
                assert_eq!(padded.dtype(), $dt, "dtype must be preserved");
                assert_eq!(padded.shape(), &[4, 4, 1]);
                let data = padded.as_slice::<$t>();
                assert_eq!(data[0], 7 as $t, "border carries the fill value");
                assert_eq!(data[1 * 4 + 1], 1 as $t, "interior preserved");
            }};
        }
        check!(u8, DType::U8);
        check!(i8, DType::I8);
        check!(u16, DType::U16);
        check!(i16, DType::I16);
        check!(u32, DType::U32);
        check!(i32, DType::I32);
        check!(u64, DType::U64);
        check!(i64, DType::I64);
        check!(f32, DType::F32);
        check!(f64, DType::F64);
    }

    #[test]
    fn pad_preserves_rank_for_2d_input() {
        let buf = buf_u8(vec![1, 2, 3, 4], vec![2, 2]);
        let padded = pad(&buf, 1, 0, 0, 0, 0.0, PadMode::Constant);
        assert_eq!(padded.shape(), &[3, 2], "2-D input must stay 2-D");
    }

    /// NumPy semantics for reflect/symmetric (doc examples, 1 row).
    #[test]
    fn pad_reflect_symmetric_match_numpy_semantics() {
        let buf = buf_u8(vec![1, 2, 3, 4], vec![1, 4, 1]);
        // np.pad([1,2,3,4], 3, mode="reflect") -> [4,3,2, 1,2,3,4, 3,2,1]
        let reflect = pad(&buf, 0, 0, 3, 3, 0.0, PadMode::Reflect);
        assert_eq!(reflect.as_slice::<u8>(), &[4, 3, 2, 1, 2, 3, 4, 3, 2, 1]);
        // np.pad([1,2,3,4], 3, mode="symmetric") -> [3,2,1, 1,2,3,4, 4,3,2]
        let symmetric = pad(&buf, 0, 0, 3, 3, 0.0, PadMode::Symmetric);
        assert_eq!(symmetric.as_slice::<u8>(), &[3, 2, 1, 1, 2, 3, 4, 4, 3, 2]);
    }

    #[test]
    fn pad_edge_replicates_borders() {
        let buf = buf_u8(vec![1, 2, 3, 4], vec![2, 2, 1]);
        let padded = pad(&buf, 1, 1, 1, 1, 0.0, PadMode::Edge);
        assert_eq!(padded.shape(), &[4, 4, 1]);
        let d = padded.as_slice::<u8>();
        assert_eq!(d[0], 1, "top-left corner replicates [0,0]");
        assert_eq!(d[3], 2, "top-right corner replicates [0,1]");
        assert_eq!(d[12], 3, "bottom-left corner replicates [1,0]");
        assert_eq!(d[15], 4, "bottom-right corner replicates [1,1]");
    }

    #[test]
    fn pad_to_size_positions() {
        let buf = buf_u8(vec![9; 4], vec![2, 2, 1]);
        let center = pad_to_size(&buf, 4, 4, PadPosition::Center, 0.0);
        assert_eq!(center.shape(), &[4, 4, 1]);
        assert_eq!(center.as_slice::<u8>()[4 + 1], 9, "content centered");

        let tl = pad_to_size(&buf, 4, 4, PadPosition::TopLeft, 0.0);
        assert_eq!(tl.as_slice::<u8>()[0], 9, "content at top-left");

        let br = pad_to_size(&buf, 4, 4, PadPosition::BottomRight, 0.0);
        assert_eq!(br.as_slice::<u8>()[15], 9, "content at bottom-right");

        // Input larger than the target: no padding on that axis.
        let same = pad_to_size(&buf, 1, 1, PadPosition::Center, 0.0);
        assert_eq!(same.shape(), &[2, 2, 1]);
    }

    #[test]
    fn pad_to_size_offsets_are_shared_math() {
        assert_eq!(
            pad_to_size_offsets(2, 2, 5, 4, PadPosition::Center),
            (1, 2, 1, 1)
        );
        assert_eq!(
            pad_to_size_offsets(2, 2, 4, 4, PadPosition::TopLeft),
            (0, 2, 0, 2)
        );
        assert_eq!(
            pad_to_size_offsets(2, 2, 4, 4, PadPosition::BottomRight),
            (2, 0, 2, 0)
        );
    }
}
