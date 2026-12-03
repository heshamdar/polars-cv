//! Memory-effect verification tests.
//!
//! Each op declares a `MemoryEffect`, and the planner trusts it: `build_plan`
//! inserts a `MaterializeContiguous` from it, and `calc_strides` decides from
//! it whether an output can keep its input's strides. These tests bind the
//! declaration to what actually happens at runtime:
//! - `View` ops must preserve storage_id (no allocation)
//! - allocating ops must create new storage
//! - dtype must be preserved unless explicitly changed

use view_buffer::ops::validation::validate_concrete;
use view_buffer::ops::{ComputeOp, MemoryEffect, NormalizeMethod, Op, ViewOp};
use view_buffer::{DType, ViewBuffer, ViewExpr};

// --- Helper Functions ---

/// Asserts that two buffers share the same underlying storage (zero-copy).
fn assert_zero_copy(original: &ViewBuffer, transformed: &ViewBuffer) {
    assert_eq!(
        original.storage_id(),
        transformed.storage_id(),
        "Expected zero-copy (same storage_id), but buffers have different storage"
    );
}

/// Asserts that two buffers have different storage (allocation occurred).
fn assert_allocated(original: &ViewBuffer, transformed: &ViewBuffer) {
    assert_ne!(
        original.storage_id(),
        transformed.storage_id(),
        "Expected new allocation (different storage_id), but buffers share storage"
    );
}

fn make_2d_buffer() -> ViewBuffer {
    let data: Vec<f32> = (0..100).map(|i| i as f32).collect();
    let buf = ViewBuffer::from_vec(data);
    ViewExpr::new_source(buf)
        .reshape(vec![10, 10])
        .plan()
        .execute()
}

#[allow(dead_code)]
fn make_3d_buffer() -> ViewBuffer {
    let data: Vec<u8> = (0..300).map(|i| (i % 256) as u8).collect();
    let buf = ViewBuffer::from_vec(data);
    ViewExpr::new_source(buf)
        .reshape(vec![10, 10, 3])
        .plan()
        .execute()
}

// --- MemoryEffect Declaration Tests ---

#[test]
fn test_view_ops_declare_zero_copy() {
    let ops = [
        ViewOp::transpose(&[1, 0]),
        ViewOp::flip(&[0]),
        ViewOp::Slice {
            start: vec![0, 0],
            end: vec![5, 5],
        },
    ];

    for op in &ops {
        assert_eq!(
            op.memory_effect(),
            MemoryEffect::View,
            "ViewOp {op:?} must declare View (metadata-only)"
        );
    }
}

/// A reshape is metadata-only too, but it reinterprets row-major order, so a
/// strided input (a flip, a transpose) is packed first: it declares
/// `ViewOfContiguous`, which the planner reads to insert that copy.
#[test]
fn test_reshape_declares_a_view_of_contiguous_input() {
    let op: ViewOp = ViewOp::Reshape { shape: vec![100] };
    assert_eq!(op.memory_effect(), MemoryEffect::ViewOfContiguous);
    assert_eq!(
        op.memory_effect().input_layout(),
        view_buffer::ops::InputLayout::Contiguous
    );
}

#[test]
fn test_compute_ops_declare_allocating() {
    let ops: [ComputeOp; 5] = [
        ComputeOp::Cast { dtype: DType::F32 },
        ComputeOp::Scale { factor: 2.0 },
        ComputeOp::Relu,
        ComputeOp::Normalize {
            method: NormalizeMethod::MinMax,
            out_dtype: Some(DType::F32),
        },
        ComputeOp::Clamp { min: 0.0, max: 1.0 },
    ];

    for op in &ops {
        // "Allocating" is *both* StridePreserving and RequiresContiguous —
        // the distinction the planner needs and the old OpCost collapsed.
        // Asserting RequiresContiguous alone would fail for Cast/Scale/Relu/
        // Clamp, which read strided input directly.
        assert_ne!(
            op.memory_effect(),
            MemoryEffect::View,
            "ComputeOp {op:?} allocates, so it must not declare View"
        );
    }
}

// --- Runtime Behavior Tests ---

#[test]
fn test_transpose_is_zero_copy() {
    let original = make_2d_buffer();
    let transposed = original.permute(&[1, 0]);
    assert_zero_copy(&original, &transposed);
}

#[test]
fn test_flip_is_zero_copy() {
    let original = make_2d_buffer();
    let flipped = original.flip(&[0]);
    assert_zero_copy(&original, &flipped);
}

#[test]
fn test_crop_is_zero_copy() {
    let original = make_2d_buffer();
    let cropped = original.slice(&[0, 0], &[5, 5]);
    assert_zero_copy(&original, &cropped);
}

#[test]
fn test_clone_is_zero_copy() {
    let original = make_2d_buffer();
    let cloned = original.clone();
    assert_zero_copy(&original, &cloned);
}

#[test]
fn test_to_contiguous_on_contiguous_is_zero_copy() {
    let original = make_2d_buffer();
    assert!(original.layout_facts().is_contiguous());
    let contig = original.to_contiguous();
    assert_zero_copy(&original, &contig);
}

#[test]
fn test_to_contiguous_on_strided_allocates() {
    let original = make_2d_buffer();
    let transposed = original.permute(&[1, 0]);
    // Transposed buffer is not contiguous
    assert!(!transposed.layout_facts().is_contiguous());
    let contig = transposed.to_contiguous();
    assert_allocated(&transposed, &contig);
}

#[test]
fn test_fused_kernel_allocates() {
    use view_buffer::ops::scalar::{FusedKernel, ScalarOp};

    let original = make_2d_buffer();
    let mut kernel = FusedKernel::new();
    kernel.push(ScalarOp::Mul(2.0));

    let result = original.apply_fused_kernel(&kernel);
    assert_allocated(&original, &result);
}

// --- DType Preservation Tests ---

#[test]
fn test_scale_preserves_dtype() {
    let original = make_2d_buffer();
    assert_eq!(original.dtype(), DType::F32);

    let expr = ViewExpr::new_source(original);
    let scaled = expr.scale(2.0).plan().execute();
    assert_eq!(
        scaled.dtype(),
        DType::F32,
        "Scale should preserve F32 dtype"
    );
}

#[test]
fn test_relu_preserves_dtype() {
    let original = make_2d_buffer();
    assert_eq!(original.dtype(), DType::F32);

    let expr = ViewExpr::new_source(original);
    let relued = expr.relu().plan().execute();
    assert_eq!(relued.dtype(), DType::F32, "Relu should preserve F32 dtype");
}

#[test]
fn test_clamp_preserves_dtype() {
    let original = make_2d_buffer();
    assert_eq!(original.dtype(), DType::F32);

    let expr = ViewExpr::new_source(original);
    let clamped = expr.clamp(0.0, 1.0).plan().execute();
    assert_eq!(
        clamped.dtype(),
        DType::F32,
        "Clamp should preserve F32 dtype"
    );
}

#[test]
fn test_normalize_preserves_dtype() {
    let original = make_2d_buffer();
    assert_eq!(original.dtype(), DType::F32);

    let expr = ViewExpr::new_source(original);
    let normalized = expr
        .normalize(NormalizeMethod::MinMax, DType::F32)
        .plan()
        .execute();
    assert_eq!(
        normalized.dtype(),
        DType::F32,
        "Normalize should preserve F32 dtype"
    );
}

#[test]
fn test_cast_changes_dtype() {
    let original = make_2d_buffer();
    assert_eq!(original.dtype(), DType::F32);

    let expr = ViewExpr::new_source(original);
    let casted = expr.cast(DType::U8).plan().execute();
    assert_eq!(casted.dtype(), DType::U8, "Cast should change dtype to U8");
}

// --- Validation Tests ---

#[test]
fn test_normalize_validation_accepts_2d() {
    let buf_2d = make_2d_buffer(); // [10, 10] F32
    let op: ComputeOp = ComputeOp::Normalize {
        method: NormalizeMethod::MinMax,
        out_dtype: Some(DType::F32),
    };
    let result = validate_concrete(&op, &[buf_2d.shape()], &[buf_2d.dtype()]);
    assert!(result.is_ok(), "Normalize should accept 2D F32 buffer");
}

#[test]
fn test_normalize_validation_accepts_hw1() {
    // Create HW1 buffer
    let data: Vec<f32> = (0..100).map(|i| i as f32).collect();
    let buf = ViewBuffer::from_vec(data);
    let buf_hw1 = ViewExpr::new_source(buf)
        .reshape(vec![10, 10, 1])
        .plan()
        .execute();

    let op: ComputeOp = ComputeOp::Normalize {
        method: NormalizeMethod::MinMax,
        out_dtype: Some(DType::F32),
    };
    let result = validate_concrete(&op, &[buf_hw1.shape()], &[buf_hw1.dtype()]);
    assert!(result.is_ok(), "Normalize should accept HW1 F32 buffer");
}

/// MinMax/ZScore are global statistics over every element, as documented on
/// `Pipeline.normalize`, so a multi-channel buffer is valid input. This test
/// used to assert the opposite, pinning a `validate` rule nothing enforced
/// (execution never called `validate`); once execution did, that rule
/// would have rejected every minmax normalize of an RGB image. Only the
/// per-channel `Preset` method constrains the channel count.
#[test]
fn test_normalize_validation_channel_rules() {
    let data: Vec<f32> = (0..300).map(|i| i as f32).collect();
    let buf = ViewBuffer::from_vec(data);
    let buf_hwc = ViewExpr::new_source(buf)
        .reshape(vec![10, 10, 3])
        .plan()
        .execute();

    for method in [NormalizeMethod::MinMax, NormalizeMethod::ZScore] {
        let op: ComputeOp = ComputeOp::Normalize {
            method,
            out_dtype: Some(DType::F32),
        };
        assert!(validate_concrete(&op, &[buf_hwc.shape()], &[buf_hwc.dtype()]).is_ok());
    }

    let mismatched: ComputeOp = ComputeOp::NormalizePreset {
        mean: vec![0.5, 0.5],
        std: vec![0.2, 0.2],
        out_dtype: Some(DType::F32),
    };
    assert!(
        validate_concrete(&mismatched, &[buf_hwc.shape()], &[buf_hwc.dtype()]).is_err(),
        "a preset with 2 means cannot normalize 3 channels"
    );
}

#[test]
fn test_normalize_validation_accepts_all_numeric_types() {
    // With the dtype promotion system, normalize now accepts all numeric types
    // and handles casting internally. This test verifies that behavior.
    let op: ComputeOp = ComputeOp::Normalize {
        method: NormalizeMethod::MinMax,
        out_dtype: Some(DType::F32),
    };

    // Test that all numeric types are accepted
    let numeric_dtypes = [
        DType::U8,
        DType::I8,
        DType::U16,
        DType::I16,
        DType::U32,
        DType::I32,
        DType::U64,
        DType::I64,
        DType::F32,
        DType::F64,
    ];

    for dtype in numeric_dtypes {
        let result = validate_concrete(&op, &[&[10, 10]], &[dtype]);
        assert!(
            result.is_ok(),
            "Normalize should accept {dtype:?} dtype with dtype promotion"
        );
    }
}

/// Every view op that declares `MemoryEffect::View` keeps its input's storage.
///
/// The planner trusts the declaration and the copy census measures only the
/// copies a view causes downstream, so an op that declared `View` and copied
/// on every layout (`channel_select` did) was invisible to both. Driven by the
/// catalogue's samples, so a new view op is checked by being declared.
#[test]
fn every_op_declared_a_view_shares_its_inputs_storage() {
    use view_buffer::mode::{Literals, Resolve, Wire};
    use view_buffer::ViewDto;

    // The widest input each op takes: three channels, where selecting one is
    // a strided view a copy would show (one channel is contiguous either
    // way, so a copy of it shares nothing to tell apart), else one (what a
    // squeeze of the last axis names).
    let inputs = [
        ViewBuffer::from_vec((0..192u8).collect::<Vec<_>>()).reshape(vec![8, 8, 3]),
        ViewBuffer::from_vec((0..64u8).collect::<Vec<_>>()).reshape(vec![8, 8, 1]),
    ];
    // The catalogue's samples, and the engine-internal views no wire op
    // spells (what `rotate` and a crop execute as), which have none.
    let internal = [
        ViewOp::Slice {
            start: vec![1, 2, 0],
            end: vec![5, 7, 1],
        },
        ViewOp::Rotate90,
        ViewOp::Rotate180,
        ViewOp::Rotate270,
    ];
    let ops = ViewOp::<Wire>::samples()
        .into_iter()
        .map(|wire| wire.resolve(&Literals).expect("a sample resolves"))
        .chain(internal);
    let mut checked = Vec::new();
    for op in ops {
        let op: ViewOp = op;
        if op.memory_effect() != MemoryEffect::View {
            continue;
        }
        let input = inputs
            .iter()
            .find(|i| validate_concrete(&op, &[i.shape()], &[i.dtype()]).is_ok())
            .unwrap_or_else(|| panic!("{op:?} fits no probe input"));
        // Through the engine's entry point, as a pipeline step runs: some
        // view ops (a clipped crop) execute as another view there.
        let out = ViewExpr::new_source(input.clone())
            .apply_op(ViewDto::View(op.clone()))
            .plan()
            .execute();
        assert_eq!(
            input.storage_id(),
            out.storage_id(),
            "{} declares MemoryEffect::View but copied its input",
            op.name()
        );
        checked.push(op.name());
    }
    // Crop, CropClip, Transpose, Flip, ChannelSelect, Squeeze, ExpandDims,
    // Slice, Rotate90/180/270: a sample list that lost one would shrink this.
    assert!(
        checked.len() >= 11,
        "only {} view ops checked: {checked:?}",
        checked.len()
    );
}
