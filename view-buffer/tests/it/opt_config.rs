//! Engine-tier (Tier-2) optimization toggles and their on/off equivalence.
//!
//! Every rewrite in `ViewExpr::optimize_with` is guarded by an `OptConfig`
//! toggle so it can be A/B differential tested: the output with the optimization
//! enabled must equal the output with it disabled. These tests exercise each
//! toggle and pin the consecutive-cast-collapse soundness fix (a narrowing
//! intermediate cast must not be dropped).

use std::sync::Arc;

use view_buffer::ops::{Footprint, ImageOp, ImageOpKind};
use view_buffer::{ComputeOp, DType, OptConfig, PlanStep, ViewBuffer, ViewDto, ViewExpr};

/// All engine optimizations disabled — the "without optimization" baseline.
fn all_off() -> OptConfig {
    OptConfig {
        row_window_pushdown: false,
        view_flip_involution: false,
        view_transpose_merge: false,
        cast_identity: false,
        cast_chain_collapse: false,
        scalar_fusion: false,
    }
}

/// Execute `expr` under `cfg` and read the first `n` elements as f32.
fn run(expr: &Arc<ViewExpr>, cfg: &OptConfig, n: usize) -> Vec<f32> {
    let out = expr.plan_with(cfg).execute();
    let (ptr, _, _, _) = out.as_raw_parts();
    // SAFETY: every caller's plan ends in a contiguous F32 buffer of at least
    // `n` elements starting at `ptr`; `out` outlives the copy.
    unsafe { std::slice::from_raw_parts(ptr as *const f32, n) }.to_vec()
}

/// Execute `expr` under `cfg` and read the first `n` elements as u8.
fn run_u8(expr: &Arc<ViewExpr>, cfg: &OptConfig, n: usize) -> Vec<u8> {
    let out = expr.plan_with(cfg).execute();
    let (ptr, _, _, _) = out.as_raw_parts();
    // SAFETY: every caller's plan ends in a contiguous U8 buffer of at least
    // `n` elements starting at `ptr`; `out` outlives the copy.
    unsafe { std::slice::from_raw_parts(ptr, n) }.to_vec()
}

fn steps(expr: &Arc<ViewExpr>, cfg: &OptConfig) -> usize {
    expr.plan_with(cfg).steps.len()
}

#[test]
fn cast_chain_int_through_float_to_int_is_preserved() {
    // u16 -> cast(f32) -> cast(u8): f32 holds every u16 exactly, so the
    // intermediate is lossless — but float -> int *saturates* while int -> int
    // *wraps*, so dropping it changes the final cast's semantics (300 -> 44
    // instead of 255). The intermediate must run.
    let expr = ViewExpr::new_source(ViewBuffer::from_vec(vec![300u16, 1000, 40000, 7]))
        .cast(DType::F32)
        .cast(DType::U8);
    assert_eq!(run_u8(&expr, &all_off(), 4), vec![255, 255, 255, 7]);
    assert_eq!(
        run_u8(&expr, &OptConfig::default(), 4),
        run_u8(&expr, &all_off(), 4),
        "cast_chain_collapse changed u16 -> f32 -> u8"
    );

    // Signed source: negatives saturate to 0 through the float, wrap without it.
    let expr = ViewExpr::new_source(ViewBuffer::from_vec(vec![-5i16, 300, -300, 7]))
        .cast(DType::F32)
        .cast(DType::U8);
    assert_eq!(run_u8(&expr, &all_off(), 4), vec![0, 255, 0, 7]);
    assert_eq!(
        run_u8(&expr, &OptConfig::default(), 4),
        run_u8(&expr, &all_off(), 4),
        "cast_chain_collapse changed i16 -> f32 -> u8"
    );
}

#[test]
fn cast_chain_collapse_still_fires_where_the_final_cast_is_unchanged() {
    // Control for the test above: the collapse is only barred when the dropped
    // intermediate would switch the final cast between the int and float
    // conversion paths. A float target (u16 -> f32 -> f64) and a float-to-float
    // intermediate (f32 -> f64 -> u8) stay on one path and must still collapse.
    let int_to_float = ViewExpr::new_source(ViewBuffer::from_vec(vec![300u16, 7, 40000, 1]))
        .cast(DType::F32)
        .cast(DType::F64);
    assert!(
        steps(&int_to_float, &OptConfig::default()) < steps(&int_to_float, &all_off()),
        "u16 -> f32 -> f64 did not collapse"
    );

    let float_to_int = ViewExpr::new_source(ViewBuffer::from_vec(vec![0.4f32, 2.6, 300.0, -3.0]))
        .cast(DType::F64)
        .cast(DType::U8);
    assert_eq!(
        run_u8(&float_to_int, &OptConfig::default(), 4),
        run_u8(&float_to_int, &all_off(), 4)
    );
    assert!(
        steps(&float_to_int, &OptConfig::default()) < steps(&float_to_int, &all_off()),
        "f32 -> f64 -> u8 did not collapse"
    );
}

#[test]
fn cast_chain_narrowing_intermediate_is_preserved() {
    // f32 -> cast(u8) -> cast(f32): the u8 step quantizes and MUST run. Dropping
    // it (the old unconditional collapse) returned the raw f32 unchanged.
    let data = vec![0.7f32, 2.3, 3.9, 0.1];
    let expr = ViewExpr::new_source(ViewBuffer::from_vec(data))
        .cast(DType::U8)
        .cast(DType::F32);

    let on = run(&expr, &OptConfig::default(), 4);
    let off = run(&expr, &all_off(), 4);

    // The mandate: output with optimization == output without.
    assert_eq!(on, off, "cast_chain_collapse changed the output");
    // And the u8 quantization actually happened (every value is now integral),
    // whatever the cast's rounding mode — i.e. the intermediate was not dropped.
    assert!(
        on.iter().all(|v| v.fract() == 0.0),
        "u8 quantization was skipped: {on:?}"
    );
}

#[test]
fn cast_chain_widening_intermediate_collapses_but_preserves_output() {
    // u8 -> cast(u16) -> cast(f32): u16 losslessly holds u8, so the intermediate
    // is safe to drop; output must be unchanged and the collapse must fire.
    let data: Vec<u8> = vec![10, 20, 30, 40];
    let expr = ViewExpr::new_source(ViewBuffer::from_vec(data))
        .cast(DType::U16)
        .cast(DType::F32);

    assert_eq!(
        run(&expr, &OptConfig::default(), 4),
        vec![10.0, 20.0, 30.0, 40.0]
    );
    assert_eq!(run(&expr, &all_off(), 4), vec![10.0, 20.0, 30.0, 40.0]);
    // The collapse fired: one fewer step than the unoptimized chain.
    assert!(
        steps(&expr, &OptConfig::default()) < steps(&expr, &all_off()),
        "widening cast chain did not collapse"
    );
}

#[test]
fn flip_involution_toggle_is_output_preserving() {
    let data = vec![1.0f32, 2.0, 3.0, 4.0];
    let expr = ViewExpr::new_source(ViewBuffer::from_vec(data))
        .reshape(vec![2, 2])
        .flip(vec![0])
        .flip(vec![0]);

    assert_eq!(
        run(&expr, &OptConfig::default(), 4),
        run(&expr, &all_off(), 4)
    );
    assert_eq!(
        run(&expr, &OptConfig::default(), 4),
        vec![1.0, 2.0, 3.0, 4.0]
    );
    // With the toggle on the two flips cancel to nothing; off keeps them.
    assert!(steps(&expr, &OptConfig::default()) < steps(&expr, &all_off()));
}

#[test]
fn transpose_merge_toggle_is_output_preserving() {
    // Two transposes that compose to the identity permutation.
    let data = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let expr = ViewExpr::new_source(ViewBuffer::from_vec(data))
        .reshape(vec![2, 3])
        .transpose(vec![1, 0])
        .transpose(vec![1, 0]);

    assert_eq!(
        run(&expr, &OptConfig::default(), 6),
        run(&expr, &all_off(), 6)
    );
    assert_eq!(
        run(&expr, &OptConfig::default(), 6),
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    );
}

#[test]
fn scalar_fusion_toggle_is_output_preserving() {
    let data = vec![1.0f32, -2.0, 3.0, 4.0];
    let expr = ViewExpr::new_source(ViewBuffer::from_vec(data))
        .apply_op(ViewDto::Compute(ComputeOp::Scale { factor: 2.0 }))
        .apply_op(ViewDto::Compute(ComputeOp::Relu));

    assert_eq!(
        run(&expr, &OptConfig::default(), 4),
        run(&expr, &all_off(), 4)
    );
    assert_eq!(
        run(&expr, &OptConfig::default(), 4),
        vec![2.0, 0.0, 6.0, 8.0]
    );
}

/// `scalar_fusion` never changes an integer chain's result: an `invert`
/// (which keeps its integer dtype) followed by a cast to every dtype gives
/// the same bytes fused and unfused, for every integer dtype `invert` fuses
/// on. The fused kernel stores its f32 result by the float -> int rule
/// (round, saturate), but the unfused cast from the integer intermediate
/// wraps (`u16` 64535 -> `u8` 23): fusing a cast whose rule differs changed
/// 23 to 255.
#[test]
fn fusing_invert_then_cast_keeps_the_int_conversion() {
    let fused = OptConfig::default();
    let unfused = OptConfig {
        scalar_fusion: false,
        ..OptConfig::default()
    };
    let sources: Vec<(DType, ViewBuffer)> = vec![
        (DType::U8, ViewBuffer::from_vec(vec![0u8, 1, 100, 200, 255])),
        (
            DType::U16,
            ViewBuffer::from_vec(vec![0u16, 1, 1000, 60000, 65535]),
        ),
        (DType::I8, ViewBuffer::from_vec(vec![-128i8, -1, 0, 5, 127])),
        (
            DType::I16,
            ViewBuffer::from_vec(vec![-32768i16, -300, 0, 300, 32767]),
        ),
    ];
    for (dtype, buf) in sources {
        for &target in DType::ALL {
            let expr = ViewExpr::new_source(buf.clone())
                .apply_op(ViewDto::Compute(ComputeOp::Invert))
                .apply_op(ViewDto::Compute(ComputeOp::Cast { dtype: target }));
            let a = expr.plan_with(&fused).execute().cast(DType::F64);
            let b = expr.plan_with(&unfused).execute().cast(DType::F64);
            assert_eq!(
                a.to_contiguous().as_slice::<f64>(),
                b.to_contiguous().as_slice::<f64>(),
                "{dtype:?} invert -> cast {target:?}: fused vs unfused"
            );
        }
    }
}

/// `scalar_fusion` never changes a wide-integer chain's result. The fused
/// kernel computes in f32, so it may only take an input whose accumulator is
/// f32 (`DType::accumulator`). A u32/i32/u64/i64 pixel above 2^24 is not an
/// f32, and the unfused float-promoting ops compute it in f64: fusing rounded
/// it to f32 first.
#[test]
fn scalar_fusion_never_fuses_a_wide_integer_through_f32() {
    let fused = OptConfig::default();
    let unfused = OptConfig {
        scalar_fusion: false,
        ..OptConfig::default()
    };
    // Integers f32 cannot hold: 2^24 + 1 and up, odd, across the u32 range.
    let wide: Vec<u64> = (0..4096u64)
        .map(|i| 16_777_217 + i * 1_048_573 * 2)
        .collect();
    let sources: Vec<(DType, ViewBuffer)> = vec![
        (
            DType::U32,
            ViewBuffer::from_vec(wide.iter().map(|&v| v as u32).collect()),
        ),
        (
            DType::I32,
            ViewBuffer::from_vec(wide.iter().map(|&v| (v as u32 >> 1) as i32).collect()),
        ),
        (DType::U64, ViewBuffer::from_vec(wide.clone())),
        (
            DType::I64,
            ViewBuffer::from_vec(wide.iter().map(|&v| v as i64).collect()),
        ),
    ];
    let inner = [
        ComputeOp::Scale { factor: 3.0 },
        ComputeOp::AdjustGamma { gamma: 0.5 },
        ComputeOp::Sqrt,
        ComputeOp::Reciprocal,
        ComputeOp::AddConstant { value: 0.5 },
        ComputeOp::Square,
    ];
    // An outer cast lowers to the kernel's own store, so it fuses onto any
    // inner op whose lowering the gate admits.
    let outer = [
        ComputeOp::Relu,
        ComputeOp::Cast { dtype: DType::F32 },
        ComputeOp::Cast { dtype: DType::I64 },
    ];
    let mut differ = Vec::new();
    for (dtype, buf) in &sources {
        for (op, last) in inner.iter().flat_map(|i| outer.iter().map(move |o| (i, o))) {
            let expr = ViewExpr::new_source(buf.clone())
                .apply_op(ViewDto::Compute(op.clone()))
                .apply_op(ViewDto::Compute(last.clone()));
            let a = expr.plan_with(&fused).execute().cast(DType::F64);
            let b = expr.plan_with(&unfused).execute().cast(DType::F64);
            let (a, b) = (a.to_contiguous(), b.to_contiguous());
            let bits = |x: &[f64]| x.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            if bits(a.as_slice::<f64>()) != bits(b.as_slice::<f64>()) {
                differ.push(format!("{dtype:?} {op:?} -> {last:?}"));
            }
        }
    }
    assert!(differ.is_empty(), "fused differs from unfused: {differ:#?}");
}

/// The windows of a plan and the names of its other ops, in order.
fn outline(expr: &Arc<ViewExpr>, cfg: &OptConfig) -> Vec<String> {
    let plan = expr.plan_with(cfg);
    plan.steps
        .iter()
        .filter_map(|step| match step {
            PlanStep::Op(ViewDto::View(view)) => {
                let (start, end) = view.window()?;
                Some(format!(
                    "{}..{}, {}..{}",
                    start[0], end[0], start[1], end[1]
                ))
            }
            PlanStep::Op(op) => Some(op.name().to_string()),
            PlanStep::MaterializeContiguous | PlanStep::MaterializeDenseRows => None,
        })
        .collect()
}

/// `row_window_pushdown` takes a window before the pointwise ops and the
/// filters it follows, each filter's grown by its reach and cut at the image's
/// own edges, and gives the bytes of the window taken last. (The exactness of
/// each filter is swept in the plugin crate, `graph/window_parity.rs`.)
#[test]
fn a_window_is_taken_before_the_ops_it_follows() {
    let on = OptConfig::default();
    let image = |h: usize, w: usize| {
        let values: Vec<u8> = (0..h * w * 3).map(|i| (i * 7919 % 251) as u8).collect();
        ViewExpr::new_source(ViewBuffer::from_vec_with_shape(values, vec![h, w, 3]))
    };
    let blur = |sigma| -> ViewDto {
        ImageOp {
            kind: ImageOpKind::Blur { sigma },
        }
        .into()
    };
    let window = |top: usize, left: usize, h: usize, w: usize| {
        (vec![top, left, 0], vec![top + h, left + w, usize::MAX])
    };
    let crop = |expr: Arc<ViewExpr>, (start, end): (Vec<usize>, Vec<usize>)| expr.crop(start, end);

    // Two filters with a pointwise op between: blur(1.0) reaches 3 pixels,
    // and erode 2, with the left edge met on the way.
    let chain = image(40, 50)
        .apply_op(blur(1.0))
        .grayscale()
        .erode(5, 1, Footprint::Square);
    let expr = crop(chain, window(20, 4, 8, 8));
    assert_eq!(
        outline(&expr, &on),
        [
            "15..33, 0..17",
            "Blur",
            "3..15, 2..14",
            "Grayscale",
            "Erode",
            "2..10, 2..10"
        ]
    );
    let last = outline(&expr, &all_off());
    assert_eq!(last, ["Blur", "Grayscale", "Erode", "20..28, 4..12"]);

    // A window so near the size of the image that the filter needs all of it
    // stays where it is, and so does one after an op that reads every pixel.
    let near = crop(image(40, 50).apply_op(blur(1.0)), window(1, 1, 38, 48));
    assert_eq!(outline(&near, &on), outline(&near, &all_off()));
    let global = crop(
        image(40, 50).apply_op(
            ImageOp {
                kind: ImageOpKind::HistogramEqualize,
            }
            .into(),
        ),
        window(5, 5, 8, 8),
    );
    assert_eq!(outline(&global, &on), outline(&global, &all_off()));

    for expr in [&expr, &near, &global] {
        let (a, b) = (
            expr.plan_with(&on).execute().to_contiguous(),
            expr.plan_with(&all_off()).execute().to_contiguous(),
        );
        assert_eq!(a.shape(), b.shape());
        assert_eq!(a.as_slice::<u8>(), b.as_slice::<u8>());
    }
}
