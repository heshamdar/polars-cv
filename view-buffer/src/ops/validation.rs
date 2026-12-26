//! Validation framework for operation requirements.
//!
//! Provides plan-time validation of shape and dtype constraints,
//! allowing invalid pipelines to be rejected before execution.

use crate::core::dtype::{DType, OutputDTypeRule, PlannedDType};
use crate::ops::shape_rule::{known_dims, show_dims, Dim};
use thiserror::Error;

use serde::{Deserialize, Serialize};

/// Why an operation cannot run on its inputs. Every variant is a verdict on
/// a known fact (see [`Op::validate`](crate::ops::traits::Op::validate)).
#[derive(Debug, Clone, Error, Serialize, Deserialize)]
pub enum ValidationError {
    /// Shape requirement not met.
    #[error("Shape requirement: {requirement}. Got shape {}", show_dims(.got))]
    ShapeRequirement {
        requirement: &'static str,
        got: Vec<Dim>,
    },

    /// DType requirement not met.
    #[error("DType requirement: expected one of {expected:?}, got {got:?}")]
    DTypeRequirement { expected: Vec<DType>, got: DType },

    /// Rank requirement not met.
    #[error("Rank requirement: expected {expected}, got {got}")]
    RankRequirement { expected: &'static str, got: usize },

    /// Generic validation error.
    #[error("Validation failed: {message}")]
    Generic { message: String },

    /// Insufficient inputs for operation.
    #[error("Operation requires {expected} inputs, got {got}")]
    InsufficientInputs { expected: usize, got: usize },

    /// Invalid axis for operation.
    #[error("Invalid axis {axis} for array with {ndim} dimensions")]
    InvalidAxis { axis: usize, ndim: usize },

    /// Invalid parameter value.
    #[error("Invalid parameter '{param}': {reason}")]
    InvalidParameter { param: String, reason: String },

    /// An axis list that must reorder every input axis exactly once does not.
    #[error("axes {axes:?} are not a permutation of the {ndim} input axes")]
    NotAPermutation { axes: Vec<usize>, ndim: usize },

    /// An output larger than what the op was given and over
    /// [`output_budget`] ([`check_output_shape`], the one place this is
    /// raised).
    #[error(
        "the output, shape {shape:?} of {}, would take {}: over the memory limit for one \
         op's output ({limit} bytes; set POLARS_CV_MAX_OUTPUT_BYTES to a byte count, or to \
         \"none\", to change it)",
        dtype.numpy_name(),
        show_bytes(.bytes)
    )]
    OutputTooLarge {
        shape: Vec<usize>,
        dtype: DType,
        bytes: Option<u64>,
        limit: u64,
    },
}

/// [`Op::validate`](crate::ops::traits::Op::validate) over inputs whose every
/// size and dtype is known — the executor's call, before an op runs on a row.
pub fn validate_concrete(
    op: &dyn crate::ops::traits::Op,
    input_shapes: &[&[usize]],
    input_dtypes: &[DType],
) -> Result<(), ValidationError> {
    let shapes: Vec<Vec<Dim>> = input_shapes.iter().map(|s| known_dims(s)).collect();
    let shapes: Vec<&[Dim]> = shapes.iter().map(Vec::as_slice).collect();
    let dtypes: Vec<PlannedDType> = input_dtypes
        .iter()
        .map(|&d| PlannedDType::Known(d))
        .collect();
    op.validate(&shapes, &dtypes)?;
    check_output_size(
        &op.shape(),
        op.output_dtype_rule(),
        input_shapes,
        input_dtypes,
    )
}

/// The environment variable that replaces the default [`output_budget`].
pub const OUTPUT_BUDGET_VAR: &str = "POLARS_CV_MAX_OUTPUT_BYTES";

/// The most bytes one op's output may take when it is larger than what the op
/// was given. By default the allocation budget an image decode is held to
/// ([`ImageAdapter::decode_budget`](crate::interop::image::ImageAdapter::decode_budget));
/// [`OUTPUT_BUDGET_VAR`] replaces it with a byte count, or removes it with
/// `none`. `Ok(None)` is no limit. Read on each check that reaches it (only an
/// op that grows its input), so a change takes effect on the next row.
pub fn output_budget() -> Result<Option<u64>, ValidationError> {
    budget_from(std::env::var_os(OUTPUT_BUDGET_VAR).as_deref())
}

/// [`output_budget`] for the variable's value, unset when `None`. A value
/// that is neither a byte count nor `none` is an error, not the default: a
/// mistyped limit must not read as the limit having been set.
fn budget_from(raw: Option<&std::ffi::OsStr>) -> Result<Option<u64>, ValidationError> {
    let Some(raw) = raw else {
        return Ok(crate::interop::image::ImageAdapter::decode_budget());
    };
    match raw.to_str().map(str::trim) {
        Some(text) if text.eq_ignore_ascii_case("none") => Ok(None),
        Some(text) => text.parse().map(Some).map_err(|_| ()),
        None => Err(()),
    }
    .map_err(|()| ValidationError::Generic {
        message: format!(
            "{OUTPUT_BUDGET_VAR} must be a whole number of bytes or \"none\", got {raw:?}"
        ),
    })
}

/// Refuse an op with these rules whose output, over these known inputs, has
/// more elements than they hold together *and* is over [`output_budget`]:
/// the one statement of that rule, for the engine's ops
/// ([`validate_concrete`]) and for a caller with rules but no [`Op`]
/// (the plugin's graph-only steps).
///
/// An op sized by a parameter (`resize`, `pad`, `warp_affine`, a rasterized
/// canvas) allocates what it is told, and a failed allocation aborts the
/// process: no row policy sees it. The output's shape is the op's own
/// [`OpShape`](crate::ops::shape_rule::OpShape) on the row's sizes, so this
/// is checked before any kernel runs, in checked arithmetic.
///
/// An output with no more elements than the inputs is never refused: a cast
/// of a large buffer the caller already holds is not this check's business.
/// Nor is a size the rule leaves to the data (a selection's length, a stack's
/// count), which is not known before the op runs: the op that learns it calls
/// [`check_output_shape`] then.
///
/// [`Op`]: crate::ops::traits::Op
pub fn check_output_size(
    shape: &crate::ops::shape_rule::OpShape,
    dtype: OutputDTypeRule,
    input_shapes: &[&[usize]],
    input_dtypes: &[DType],
) -> Result<(), ValidationError> {
    // As many elements as it is given, or no buffer at all: a contour
    // transform keeps its points, and has no input here to read a size off.
    if matches!(shape, crate::ops::shape_rule::OpShape::Preserve) {
        return Ok(());
    }
    let shapes: Vec<Vec<Dim>> = input_shapes.iter().map(|s| known_dims(s)).collect();
    let shapes: Vec<&[Dim]> = shapes.iter().map(Vec::as_slice).collect();
    let Some(out) = shape.dims(&shapes) else {
        return Ok(());
    };
    let Some(out): Option<Vec<usize>> = out.iter().map(|d| d.known()).collect() else {
        return Ok(());
    };
    // An op with no buffer input (a rasterized canvas) has an output dtype
    // only where its rule does not read one.
    let dtype = match (dtype, input_dtypes.first()) {
        (rule, Some(&input)) => rule.resolve(input),
        (OutputDTypeRule::PreserveInput | OutputDTypeRule::PromoteToFloat, None) => return Ok(()),
        (rule, None) => rule.resolve(DType::U8),
    };
    let given = input_shapes
        .iter()
        .map(|s| elements(s).unwrap_or(u64::MAX))
        .fold(0u64, u64::saturating_add);
    check_output_shape(&out, dtype, given)
}

/// [`check_output_size`] on an output whose shape is known: refuse `shape` of
/// `dtype` from an op given `given` elements when it has more elements than
/// that and is over [`output_budget`].
pub fn check_output_shape(
    shape: &[usize],
    dtype: DType,
    given: u64,
) -> Result<(), ValidationError> {
    let out = elements(shape);
    if out.is_some_and(|n| n <= given) {
        return Ok(());
    }
    let Some(limit) = output_budget()? else {
        return Ok(());
    };
    let bytes = out.and_then(|n| n.checked_mul(dtype.size_of() as u64));
    if bytes.is_some_and(|b| b <= limit) {
        return Ok(());
    }
    Err(ValidationError::OutputTooLarge {
        shape: shape.to_vec(),
        dtype,
        bytes,
        limit,
    })
}

/// How many elements a buffer of `shape` holds, where a `u64` counts them.
fn elements(shape: &[usize]) -> Option<u64> {
    shape
        .iter()
        .try_fold(1u64, |acc, &n| acc.checked_mul(n as u64))
}

/// `bytes` as [`ValidationError::OutputTooLarge`] shows it.
fn show_bytes(bytes: &Option<u64>) -> String {
    match bytes {
        Some(bytes) => format!("{bytes} bytes"),
        None => "more bytes than can be addressed".to_string(),
    }
}

// --- Shape Predicates ---

/// Checks if shape is 2D-like: either HW (rank 2) or HW1 (rank 3 with C=1).
///
/// This is the required shape for operations like Normalize that operate
/// on single-channel or grayscale data.
pub fn is_2d_like(shape: &[usize]) -> bool {
    match shape.len() {
        2 => true,
        3 => shape[2] == 1,
        _ => false,
    }
}

/// Checks if shape is image-like: HWC with C in {1, 3, 4}.
///
/// Supports grayscale (1), RGB (3), and RGBA (4) channel layouts.
pub fn is_image_like(shape: &[usize]) -> bool {
    shape.len() == 3 && matches!(shape[2], 1 | 3 | 4)
}

/// `[H, W]` or `[H, W, C]`: the layout the image kernels index directly.
pub fn require_hw_or_hwc(shape: &[Dim]) -> Result<(), ValidationError> {
    if matches!(shape.len(), 2 | 3) {
        Ok(())
    } else {
        Err(ValidationError::ShapeRequirement {
            requirement: "a [H, W] or [H, W, C] buffer",
            got: shape.to_vec(),
        })
    }
}

/// At least `[H, W]`: kernels that read the first two axes as height and width.
pub fn require_spatial(shape: &[Dim]) -> Result<(), ValidationError> {
    if shape.len() >= 2 {
        Ok(())
    } else {
        Err(ValidationError::ShapeRequirement {
            requirement: "at least two dimensions [H, W, ...]",
            got: shape.to_vec(),
        })
    }
}

/// `[H, W]` or `[H, W, 1]`: kernels defined on one channel. An unknown
/// channel count is not refused.
pub fn require_single_channel(shape: &[Dim]) -> Result<(), ValidationError> {
    let ok = match shape {
        [_, _] => true,
        [_, _, c] => c.known().is_none_or(|c| c == 1),
        _ => false,
    };
    if ok {
        Ok(())
    } else {
        Err(ValidationError::ShapeRequirement {
            requirement: "single-channel input [H, W] or [H, W, 1]; \
                          use .grayscale() or .channel_select() first",
            got: shape.to_vec(),
        })
    }
}

/// At least `[H, W, C]` with `C >= min_channels` in axis 2. An unknown channel
/// count is not refused.
pub fn require_channels_at_least(
    shape: &[Dim],
    min_channels: usize,
    requirement: &'static str,
) -> Result<(), ValidationError> {
    let ok = shape.len() >= 3 && shape[2].known().is_none_or(|c| c >= min_channels);
    if ok {
        Ok(())
    } else {
        Err(ValidationError::ShapeRequirement {
            requirement,
            got: shape.to_vec(),
        })
    }
}

/// Every index in `axes` names an axis of `shape`.
pub fn require_axes(shape: &[Dim], axes: &[usize]) -> Result<(), ValidationError> {
    match axes.iter().find(|&&a| a >= shape.len()) {
        Some(&axis) => Err(ValidationError::InvalidAxis {
            axis,
            ndim: shape.len(),
        }),
        None => Ok(()),
    }
}

// --- DType Predicates ---

/// Checks if dtype is a floating-point type.
pub fn is_float_dtype(dtype: DType) -> bool {
    matches!(dtype, DType::F32 | DType::F64)
}

/// Checks if dtype is an integer type.
pub fn is_integer_dtype(dtype: DType) -> bool {
    matches!(
        dtype,
        DType::U8
            | DType::I8
            | DType::U16
            | DType::I16
            | DType::U32
            | DType::I32
            | DType::U64
            | DType::I64
    )
}

/// Checks if dtype is unsigned.
pub fn is_unsigned_dtype(dtype: DType) -> bool {
    matches!(dtype, DType::U8 | DType::U16 | DType::U32 | DType::U64)
}

/// Whether [`apply_channel_merge`](crate::kernels::channel::apply_channel_merge) can merge buffers of these shapes and dtypes:
/// at least one input, every input `[H, W]` or `[H, W, C]`
/// with the same H and W, and all of one dtype (each is read as the first
/// input's element type).
///
/// Over what is known of them (the planner's call; execution passes known
/// ones): two H (or W) sizes differ only when both are known, and two dtypes
/// only when both are, so an error is a verdict on a known fact.
pub fn validate_channel_merge(
    shapes: &[&[crate::ops::Dim]],
    dtypes: &[crate::PlannedDType],
) -> Result<(), crate::ops::validation::ValidationError> {
    use crate::ops::validation::ValidationError;
    use crate::PlannedDType;
    if shapes.is_empty() {
        return Err(ValidationError::InsufficientInputs {
            expected: 1,
            got: 0,
        });
    }
    // The first input that is not [H, W] or [H, W, C], or whose known H or W
    // differs from one known earlier.
    let mut hw: [Option<usize>; 2] = [None, None];
    for shape in shapes {
        let clash = !matches!(shape.len(), 2 | 3)
            || shape[..2]
                .iter()
                .zip(&mut hw)
                .any(|(d, seen)| match (d.known(), *seen) {
                    (Some(n), Some(m)) => n != m,
                    (Some(n), None) => {
                        *seen = Some(n);
                        false
                    }
                    (None, _) => false,
                });
        if clash {
            return Err(ValidationError::ShapeRequirement {
                requirement: "every channel_merge input [H, W] or [H, W, C] with the same H and W",
                got: shape.to_vec(),
            });
        }
    }
    let known: Vec<DType> = dtypes
        .iter()
        .filter_map(|d| match d {
            PlannedDType::Known(d) => Some(*d),
            PlannedDType::SomeFloat | PlannedDType::Unknown => None,
        })
        .collect();
    if known.iter().any(|d| *d != known[0]) {
        return Err(ValidationError::Generic {
            message: format!(
                "channel_merge inputs must share one dtype, got {known:?}: cast them \
                 to one first (`.cast(...)`)"
            ),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_is_2d_like() {
        assert!(is_2d_like(&[100, 100]));
        assert!(is_2d_like(&[100, 100, 1]));
        assert!(!is_2d_like(&[100, 100, 3]));
        assert!(!is_2d_like(&[100]));
        assert!(!is_2d_like(&[1, 2, 3, 4]));
    }

    #[test]
    fn test_is_image_like() {
        assert!(is_image_like(&[100, 100, 1]));
        assert!(is_image_like(&[100, 100, 3]));
        assert!(is_image_like(&[100, 100, 4]));
        assert!(!is_image_like(&[100, 100, 2]));
        assert!(!is_image_like(&[100, 100]));
    }

    #[test]
    fn test_dtype_predicates() {
        assert!(is_float_dtype(DType::F32));
        assert!(is_float_dtype(DType::F64));
        assert!(!is_float_dtype(DType::U8));

        assert!(is_integer_dtype(DType::U8));
        assert!(is_integer_dtype(DType::I32));
        assert!(!is_integer_dtype(DType::F32));

        assert!(is_unsigned_dtype(DType::U8));
        assert!(!is_unsigned_dtype(DType::I8));
    }
}

#[cfg(test)]
mod budget_tests {
    use super::{budget_from, OUTPUT_BUDGET_VAR};
    use crate::interop::image::ImageAdapter;
    use std::ffi::OsStr;

    #[test]
    fn the_budget_is_the_decode_budget_unless_the_variable_says_otherwise() {
        assert_eq!(budget_from(None).unwrap(), ImageAdapter::decode_budget());
        assert_eq!(budget_from(Some(OsStr::new("4096"))).unwrap(), Some(4096));
        assert_eq!(budget_from(Some(OsStr::new(" 4096 "))).unwrap(), Some(4096));
        assert_eq!(budget_from(Some(OsStr::new("none"))).unwrap(), None);
        assert_eq!(budget_from(Some(OsStr::new("NONE"))).unwrap(), None);
    }

    #[test]
    fn a_value_that_is_no_byte_count_is_an_error_not_the_default() {
        for bad in ["", "512MiB", "-1", "unlimited", "1e9"] {
            let err = budget_from(Some(OsStr::new(bad))).unwrap_err().to_string();
            assert!(err.contains(OUTPUT_BUDGET_VAR), "{bad:?}: {err}");
        }
    }
}
