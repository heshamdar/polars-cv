//! A window taken before a filter gives the bytes the window took after it:
//! the neighbourhood pushdown's exactness, held for every op it applies to.
//!
//! `LogicalPass::NeighborhoodWindowPushdown` rests on two declarations no
//! second authority checks: that a filter reads no further than the radius
//! its `SpatialDependency` gives, and that it meets a border the same way
//! wherever the border is. This runs `[filter, window]` and what the pass
//! makes of it on real pixels and compares the bytes.
//!
//! **Registry-driven, both ways.** The filters are the `TypedOp::samples()`
//! the pass rewrites, so a new neighbourhood op is swept the day it is
//! added, and [`SWEPT`] names them: a filter the pass stops applying to, or
//! starts applying to, fails until the list says so. [`VARIANTS`] adds the
//! parameters the samples do not exercise (each border, a disk, several
//! iterations).
//!
//! Limits: the windows and images are a fixed set chosen to reach every edge
//! and corner, not a search. A filter whose result depends on where its input
//! sits in memory in a way these sizes do not reach is not seen.

use polars::prelude::*;
use view_buffer::ops::Domain;
use view_buffer::{DType, ViewBuffer};

use super::compiled::CompiledGraph;
use crate::catalog::TypedOp;
use crate::passes::{rewritten, LogicalPass, Node};

/// The catalogue ops the pass takes a window across.
const SWEPT: &[&str] = &[
    "blur",
    "convolve2d",
    "dilate",
    "erode",
    "morphology_gradient",
    "rank_filter",
];

/// Parameters beyond the samples'.
const VARIANTS: &[&str] = &[
    r#"{"op": "blur", "sigma": 2.5}"#,
    r#"{"op": "blur", "sigma": 0.4}"#,
    r#"{"op": "erode", "ksize": 5, "iterations": 2, "footprint": "disk"}"#,
    r#"{"op": "dilate", "ksize": 3, "iterations": 3, "footprint": "square"}"#,
    r#"{"op": "morphology_gradient", "ksize": 5, "footprint": "disk"}"#,
    r#"{"op": "rank_filter", "height": 5, "width": 3, "q": 25.0, "border": "zero"}"#,
    r#"{"op": "rank_filter", "height": 3, "width": 7, "q": 100.0, "border": "reflect"}"#,
    r#"{"op": "convolve2d", "kernel": [1.0, 2.0, 1.0, 0.0, 0.0, 0.0, -1.0, -2.0, -1.0], "normalize": false, "border": "zero"}"#,
    r#"{"op": "convolve2d", "kernel": [0.1, 0.2, 0.1, 0.2, 0.4, 0.2, 0.1, 0.2, 0.3], "normalize": true, "border": "reflect"}"#,
    r#"{"op": "convolve2d", "kernel": [1.0, 4.0, 6.0, 4.0, 1.0, 4.0, 16.0, 24.0, 16.0, 4.0, 6.0, 24.0, 36.0, 24.0, 6.0, 4.0, 16.0, 24.0, 16.0, 4.0, 1.0, 4.0, 6.0, 4.0, 1.0], "normalize": true, "border": "replicate"}"#,
];

const DTYPES: [DType; 5] = [DType::U8, DType::U16, DType::I16, DType::F32, DType::F64];

/// Image sizes: one with room around every window, one smaller than most
/// reaches, so a grown window is clipped on every side at once.
const IMAGES: [[usize; 2]; 2] = [[37, 41], [6, 5]];

/// Windows as `(top, left, height, width)`, `None` to the end: the interior,
/// each edge and corner, a single pixel, the whole frame, and windows the
/// image does not hold (refused by `crop`, clipped by `crop_clip`).
const WINDOWS: &[(i64, i64, Option<u32>, Option<u32>)] = &[
    (12, 14, Some(9), Some(11)),
    (0, 0, Some(5), Some(6)),
    (0, 20, Some(4), Some(21)),
    (30, 0, Some(7), Some(3)),
    (33, 36, Some(4), Some(5)),
    (18, 19, Some(1), Some(1)),
    (0, 0, None, None),
    (3, 2, None, Some(2)),
    (2, 1, Some(3), Some(3)),
    (-4, -3, Some(9), Some(8)),
    (35, 39, Some(10), Some(10)),
    (40, 2, Some(3), Some(3)),
];

/// A `dtype` image of `shape` whose values span the dtype and have no
/// pattern a filter could align with.
fn image(shape: [usize; 3], dtype: DType) -> Series {
    let n: usize = shape.iter().product();
    let mut state = 0x9E37_79B9_7F4A_7C15_u64 ^ (n as u64);
    let values: Vec<f64> = (0..n)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let unit = (state >> 11) as f64 / (1u64 << 53) as f64;
            match dtype {
                DType::U8 => (unit * 256.0).floor(),
                DType::U16 => (unit * 65536.0).floor(),
                DType::I16 => (unit * 65536.0).floor() - 32768.0,
                // Fractions and negatives, so a float sum has rounding to
                // get wrong.
                _ => (unit - 0.5) * 1000.123,
            }
        })
        .collect();
    let blob = ViewBuffer::from_vec_with_shape(values, shape.to_vec())
        .cast(dtype)
        .to_blob();
    Series::new("b".into(), std::slice::from_ref(&blob))
}

fn graph(ops: &[TypedOp], dtype: DType) -> String {
    let ops: Vec<_> = ops.iter().map(crate::plan::wire).collect();
    serde_json::json!({
        "version": 2,
        "nodes": {"n0": {
            "input": {"decode": {"column": 0, "source": {"format": "blob", "dtype": dtype.short_name()}}},
            "ops": ops,
        }},
        "outputs": {"_output": {"node": "n0", "sink": {"format": "blob"}}},
    })
    .to_string()
}

/// One row of `ops` over `input`: its blob, or why it did not run.
fn run(ops: &[TypedOp], input: &Series, dtype: DType) -> Result<Vec<u8>, String> {
    let compiled = CompiledGraph::compile_json(&graph(ops, dtype)).map_err(|e| e.to_string())?;
    let out = compiled
        .execute_without_credentials(std::slice::from_ref(input))
        .map_err(|e| e.to_string())?;
    let out = out.binary().map_err(|e| e.to_string())?;
    out.get(0).map(<[u8]>::to_vec).ok_or("a null row".into())
}

fn window(
    kind: &str,
    (top, left, height, width): (i64, i64, Option<u32>, Option<u32>),
) -> Option<TypedOp> {
    if kind == "crop" && (top < 0 || left < 0) {
        return None;
    }
    let fields = serde_json::json!({"top": top, "left": left, "height": height, "width": width});
    Some(TypedOp::from_fields(kind, fields).unwrap().unwrap())
}

/// What the pass makes of `[filter, window]`, if it applies.
fn pushed(filter: &TypedOp, window: &TypedOp) -> Option<Vec<TypedOp>> {
    let ops = [filter.clone(), window.clone()];
    // The pass reads no state: the reach and the window are the ops' own.
    let state = crate::plan::State::new(
        Domain::Buffer,
        view_buffer::PlannedDType::Unknown,
        crate::plan::PlannedShape::unknown(),
    );
    let states = vec![state; 3];
    let node = Node {
        ops: &ops,
        states: &states,
    };
    rewritten(LogicalPass::NeighborhoodWindowPushdown, &node).unwrap()
}

fn filters() -> Vec<TypedOp> {
    let probe = window("crop", (1, 1, Some(2), Some(2))).unwrap();
    let mut filters: Vec<TypedOp> = TypedOp::samples()
        .into_iter()
        .filter(|s| s.input_domains().contains(&Domain::Buffer))
        .filter(|s| pushed(s, &probe).is_some())
        .collect();
    let mut swept: Vec<&str> = filters.iter().map(TypedOp::name).collect();
    swept.sort_unstable();
    swept.dedup();
    assert_eq!(
        swept, SWEPT,
        "the ops the neighbourhood pushdown applies to changed; SWEPT names them"
    );
    for variant in VARIANTS {
        let op: TypedOp = crate::wire::from_str(variant).unwrap();
        assert!(SWEPT.contains(&op.name()), "{variant}");
        assert!(pushed(&op, &probe).is_some(), "the pass skips {variant}");
        filters.push(op);
    }
    filters
}

#[test]
fn a_window_before_a_filter_is_the_window_after_it() {
    let (mut compared, mut refused_alike) = (0usize, 0usize);
    let mut problems: Vec<String> = Vec::new();
    for filter in filters() {
        for dtype in DTYPES {
            for [h, w] in IMAGES {
                for c in [3usize, 1] {
                    let input = image([h, w, c], dtype);
                    // A filter that refuses this input whole has nothing to compare.
                    if run(std::slice::from_ref(&filter), &input, dtype).is_err() {
                        continue;
                    }
                    for &at in WINDOWS {
                        for kind in ["crop", "crop_clip"] {
                            let Some(window) = window(kind, at) else {
                                continue;
                            };
                            let Some(after) = pushed(&filter, &window) else {
                                continue;
                            };
                            let before = [filter.clone(), window];
                            let case = || {
                                format!(
                                    "{} then {kind}{at:?} on {dtype:?} [{h}, {w}, {c}]",
                                    crate::plan::wire(&filter)
                                )
                            };
                            match (run(&before, &input, dtype), run(&after, &input, dtype)) {
                                (Ok(a), Ok(b)) if a == b => compared += 1,
                                (Ok(_), Ok(_)) => {
                                    problems.push(format!("{}: different bytes", case()))
                                }
                                (Err(_), Err(_)) => refused_alike += 1,
                                (Ok(_), Err(e)) => {
                                    problems.push(format!(
                                        "{}: only the pushed form fails: {e}",
                                        case()
                                    ));
                                }
                                (Err(e), Ok(_)) => {
                                    problems.push(format!(
                                        "{}: only the written form fails: {e}",
                                        case()
                                    ));
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    assert!(
        problems.is_empty(),
        "{} of {} cases differ:\n{}",
        problems.len(),
        compared + refused_alike + problems.len(),
        problems
            .iter()
            .take(40)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n")
    );
    // Enough ran to mean something, and the refusals were exercised too.
    assert!(compared > 2000, "only {compared} cases compared");
    assert!(
        refused_alike > 50,
        "only {refused_alike} windows refused both ways"
    );
}
