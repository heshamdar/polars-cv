//! Validation system tests.
//!
//! Tests for the plan-time validation framework.

use view_buffer::ops::validation::validate_concrete;
use view_buffer::ops::validation::{is_2d_like, is_float_dtype, is_image_like, is_integer_dtype};
use view_buffer::ops::{ComputeOp, NormalizeMethod, Op};
use view_buffer::DType;

// --- Shape Predicate Tests ---

#[test]
fn test_is_2d_like_accepts_2d() {
    assert!(is_2d_like(&[10, 10]));
    assert!(is_2d_like(&[100, 200]));
    assert!(is_2d_like(&[1, 1]));
}

#[test]
fn test_is_2d_like_accepts_hw1() {
    assert!(is_2d_like(&[10, 10, 1]));
    assert!(is_2d_like(&[100, 200, 1]));
}

#[test]
fn test_is_2d_like_rejects_hwc() {
    assert!(!is_2d_like(&[10, 10, 3]));
    assert!(!is_2d_like(&[10, 10, 4]));
    assert!(!is_2d_like(&[10, 10, 2]));
}

#[test]
fn test_is_2d_like_rejects_other_ranks() {
    assert!(!is_2d_like(&[10]));
    assert!(!is_2d_like(&[10, 10, 3, 1]));
    assert!(!is_2d_like(&[]));
}

#[test]
fn test_is_image_like() {
    assert!(is_image_like(&[10, 10, 1])); // Grayscale
    assert!(is_image_like(&[10, 10, 3])); // RGB
    assert!(is_image_like(&[10, 10, 4])); // RGBA

    assert!(!is_image_like(&[10, 10])); // 2D
    assert!(!is_image_like(&[10, 10, 2])); // Invalid channel count
    assert!(!is_image_like(&[10, 10, 5])); // Invalid channel count
}

// --- DType Predicate Tests ---

#[test]
fn test_is_float_dtype() {
    assert!(is_float_dtype(DType::F32));
    assert!(is_float_dtype(DType::F64));

    assert!(!is_float_dtype(DType::U8));
    assert!(!is_float_dtype(DType::I32));
}

#[test]
fn test_is_integer_dtype() {
    assert!(is_integer_dtype(DType::U8));
    assert!(is_integer_dtype(DType::I8));
    assert!(is_integer_dtype(DType::U16));
    assert!(is_integer_dtype(DType::I16));
    assert!(is_integer_dtype(DType::U32));
    assert!(is_integer_dtype(DType::I32));
    assert!(is_integer_dtype(DType::U64));
    assert!(is_integer_dtype(DType::I64));

    assert!(!is_integer_dtype(DType::F32));
    assert!(!is_integer_dtype(DType::F64));
}

// --- Op Validation Tests ---

/// MinMax/ZScore take global statistics over every element (as documented on
/// `Pipeline.normalize`), so any shape is valid. These tests used to pin a
/// "2-D or single-channel only" rule that execution never enforced — it never
/// called `validate` — and that contradicts the kernel; enforcing it
/// would have rejected every minmax normalize of an RGB image.
#[test]
fn test_normalize_accepts_any_shape() {
    let op: ComputeOp = ComputeOp::Normalize {
        method: NormalizeMethod::MinMax,
        out_dtype: Some(DType::F32),
    };
    for shape in [
        &[10, 10][..],
        &[100, 200],
        &[10, 10, 1],
        &[10, 10, 3],
        &[10, 10, 4],
        &[10],
    ] {
        assert!(
            validate_concrete(&op, &[shape], &[DType::F32]).is_ok(),
            "{shape:?}"
        );
    }
}

#[test]
fn test_normalize_accepts_all_numeric_dtypes() {
    let op: ComputeOp = ComputeOp::Normalize {
        method: NormalizeMethod::MinMax,
        out_dtype: Some(DType::F32),
    };

    // With dtype promotion, all numeric types are valid
    // The operation internally casts to f32 for computation
    assert!(validate_concrete(&op, &[&[10, 10]], &[DType::F32]).is_ok());
    assert!(validate_concrete(&op, &[&[10, 10]], &[DType::U8]).is_ok());
    assert!(validate_concrete(&op, &[&[10, 10]], &[DType::I32]).is_ok());
    assert!(validate_concrete(&op, &[&[10, 10]], &[DType::F64]).is_ok());
    assert!(validate_concrete(&op, &[&[10, 10]], &[DType::U16]).is_ok());
    assert!(validate_concrete(&op, &[&[10, 10]], &[DType::I16]).is_ok());
}

#[test]
fn test_normalize_preset_error_message_names_the_mismatch() {
    // The per-channel method is the one that constrains the channel count.
    let op: ComputeOp = ComputeOp::NormalizePreset {
        mean: vec![0.5, 0.5],
        std: vec![0.2, 0.2],
        out_dtype: Some(DType::F32),
    };
    let msg = format!(
        "{}",
        validate_concrete(&op, &[&[10, 10, 3]], &[DType::F32]).unwrap_err()
    );
    assert!(msg.contains("channel"), "{msg}");
}

#[test]
fn test_normalize_dtype_promotion_behavior() {
    // With dtype promotion, normalize accepts all numeric types
    // This test verifies the working dtype is used correctly
    let op: ComputeOp = ComputeOp::Normalize {
        method: NormalizeMethod::MinMax,
        out_dtype: Some(DType::F32),
    };

    // All numeric types should be accepted - the operation handles casting internally
    assert!(validate_concrete(&op, &[&[10, 10]], &[DType::U8]).is_ok());
    assert!(validate_concrete(&op, &[&[10, 10]], &[DType::F32]).is_ok());

    // The working dtype should be F32
    assert_eq!(op.working_dtype(), Some(DType::F32));
}

#[test]
fn test_other_compute_ops_have_no_validation() {
    let ops: [ComputeOp; 4] = [
        ComputeOp::Cast { dtype: DType::U8 },
        ComputeOp::Scale { factor: 2.0 },
        ComputeOp::Relu,
        ComputeOp::Clamp { min: 0.0, max: 1.0 },
    ];

    // These should all pass validation with any input
    for op in &ops {
        assert!(
            validate_concrete(op, &[&[10, 10, 3]], &[DType::U8]).is_ok(),
            "Op {op:?} should have no special validation requirements"
        );
    }
}

#[test]
fn test_zscore_normalize_validates_same_as_minmax() {
    let op: ComputeOp = ComputeOp::Normalize {
        method: NormalizeMethod::ZScore,
        out_dtype: Some(DType::F32),
    };

    // Same requirements as MinMax: a global statistic, any shape, any numeric dtype.
    assert!(validate_concrete(&op, &[&[10, 10]], &[DType::F32]).is_ok());
    assert!(validate_concrete(&op, &[&[10, 10, 3]], &[DType::F32]).is_ok());
    assert!(validate_concrete(&op, &[&[10, 10]], &[DType::U8]).is_ok());
}

// --- Output-size budget ---

mod output_size_budget {
    use view_buffer::expr::ViewExpr;
    use view_buffer::interop::image::ImageAdapter;
    use view_buffer::ops::validation::validate_concrete;
    use view_buffer::ops::{ComputeOp, FilterType, ImageOp, ImageOpKind, PadMode, ViewDto, ViewOp};
    use view_buffer::{DType, InterpolationType, ViewBuffer};

    fn resize(height: u32, width: u32) -> ViewDto {
        ImageOp {
            kind: ImageOpKind::Resize {
                height,
                width,
                filter: FilterType::Nearest,
            },
        }
        .into()
    }

    /// Ops sized by a parameter, each asked for an output no row should
    /// allocate from a 4x4 image.
    fn oversized() -> Vec<(&'static str, ViewDto)> {
        let image = |kind| ViewDto::from(ImageOp { kind });
        vec![
            ("resize", resize(40_000, 40_000)),
            ("resize past usize", resize(u32::MAX, u32::MAX)),
            (
                "resize_scale",
                image(ImageOpKind::ResizeScale {
                    scale_x: 10_000.0,
                    scale_y: 10_000.0,
                    filter: FilterType::Nearest,
                }),
            ),
            (
                "pad",
                image(ImageOpKind::Pad {
                    top: 40_000,
                    bottom: 0,
                    left: 40_000,
                    right: 0,
                    value: 0.0,
                    mode: PadMode::Constant,
                }),
            ),
            (
                "pad_to_size",
                image(ImageOpKind::PadToSize {
                    height: 40_000,
                    width: 40_000,
                    position: view_buffer::ops::PadPosition::Center,
                    value: 0.0,
                }),
            ),
            (
                "warp_affine",
                ComputeOp::WarpAffine {
                    matrix: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                    output_size: [40_000, 40_000],
                    interpolation: InterpolationType::Nearest,
                    border_value: 0.0,
                }
                .into(),
            ),
        ]
    }

    /// An op told to grow a small image past the decode budget is a
    /// validation error at the executor's entry, before any kernel
    /// allocates: not an allocation failure, which aborts the process.
    #[test]
    fn an_op_that_grows_its_input_past_the_budget_is_refused() {
        for dtype in [DType::U8, DType::F32] {
            let source = ViewExpr::new_source(
                ViewBuffer::from_vec_with_shape(vec![0u8; 48], vec![4, 4, 3]).cast_to(dtype),
            );
            for (name, op) in oversized() {
                let err = match source.try_apply_op(op) {
                    Ok(_) => panic!("{name} over {dtype:?} was planned"),
                    Err(e) => e.to_string(),
                };
                assert!(
                    err.contains("budget") || err.contains("too large to address"),
                    "{name}: {err}"
                );
            }
        }
    }

    /// The budget is the decode's, to the byte: an output of exactly that
    /// many bytes is allowed, one row more is not.
    #[test]
    fn the_budget_is_the_decode_budget() {
        let max = ImageAdapter::decode_budget().expect("image's default limits set max_alloc");
        let width = 4096u64;
        let rows = (max / width) as u32;
        let ok = resize(rows, width as u32);
        let over = resize(rows + 1, width as u32);
        assert!(validate_concrete(ok.as_op(), &[&[4, 4]], &[DType::U8]).is_ok());
        assert!(validate_concrete(over.as_op(), &[&[4, 4]], &[DType::U8]).is_err());
    }

    /// An output no larger than its input is never refused, whatever its
    /// size in bytes: a cast to f64, a same-size resize, a crop and a
    /// transpose of a 20000x20000 RGB image all pass (checked on shapes
    /// alone; nothing is allocated).
    #[test]
    fn an_op_that_does_not_grow_its_input_is_never_refused() {
        let big: &[usize] = &[20_000, 20_000, 3];
        let ops: Vec<ViewDto> = vec![
            ComputeOp::Cast { dtype: DType::F64 }.into(),
            resize(20_000, 20_000),
            resize(10, 10),
            ViewOp::transpose(&[1, 0, 2]).into(),
            ViewOp::Slice {
                start: vec![0, 0, 0],
                end: vec![15_000, 15_000, 3],
            }
            .into(),
        ];
        for op in ops {
            let checked = validate_concrete(op.as_op(), &[big], &[DType::U8]);
            assert!(checked.is_ok(), "{}: {checked:?}", op.name());
        }
    }
}
