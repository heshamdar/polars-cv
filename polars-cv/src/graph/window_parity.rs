//! A window taken before a filter gives the bytes the window took after it:
//! the window pushdowns' exactness, held for every filter they cross.
//!
//! `LogicalPass::NeighborhoodWindowPushdown` and the engine's
//! `row_window_pushdown` rest on two declarations no second authority checks:
//! that a filter reads no further than the radius its `SpatialDependency`
//! gives, and that it meets a border the same way wherever the border is.
//! This runs `[filter, window]` as written (every pass off), as the logical
//! pass makes it and as the engine pass does, on real pixels, and compares
//! the bytes; a window that is refused is refused in the same words.
//!
//! **Registry-driven, both ways.** The filters are the `TypedOp::samples()`
//! the pass rewrites, so a new neighbourhood op is swept the day it is
//! added, and [`SWEPT`] names them: a filter the pass stops applying to, or
//! starts applying to, fails until the list says so. [`VARIANTS`] adds the
//! parameters the samples do not exercise (each border, a disk, several
//! iterations).
//!
//! **It sees a radius one too small.** `a_halo_one_pixel_short_is_seen`
//! takes each filter's window with a halo one short and requires the bytes to
//! differ, so the sweep would fail for a filter that declared less than it
//! reads.
//!
//! Limits: `WINDOWS` on `IMAGES` is a fixed set chosen to reach every edge
//! and corner; the random chains search sizes up to 40. A filter whose result
//! depends on where its input sits in memory in a way these sizes do not
//! reach is not seen. Which NaN a sum of several gives is not compared
//! ([`same`]).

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

/// The rest, which the filters take through the same kernels' generic paths.
const OTHER_DTYPES: [DType; 5] = [DType::I8, DType::U32, DType::I32, DType::U64, DType::I64];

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
                DType::I8 => (unit * 256.0).floor() - 128.0,
                DType::U16 => (unit * 65536.0).floor(),
                DType::I16 => (unit * 65536.0).floor() - 32768.0,
                DType::U32 => (unit * 4_294_967_296.0).floor(),
                DType::I32 => (unit * 4_294_967_296.0).floor() - 2_147_483_648.0,
                // Past f64's integers, so a sum of them rounds.
                DType::U64 => unit * 1.8e19,
                DType::I64 => (unit - 0.5) * 1.8e19,
                // Fractions and negatives, so a float sum has rounding to
                // get wrong.
                DType::F32 | DType::F64 => (unit - 0.5) * 1000.123,
            }
        })
        .collect();
    blob(values, shape, dtype)
}

/// A `dtype` float image with NaN, both infinities and both zeros among its
/// values: what a kernel scans its input for to choose its arithmetic.
fn special(shape: [usize; 3], dtype: DType) -> Series {
    let n: usize = shape.iter().product();
    let at = [
        f64::NAN,
        -0.0,
        0.0,
        f64::INFINITY,
        f64::NEG_INFINITY,
        1.5,
        -2.25,
    ];
    let values: Vec<f64> = (0..n)
        .map(|i| match i * 7919 % 61 {
            k if k < at.len() => at[k],
            k => k as f64 - 30.0,
        })
        .collect();
    blob(values, shape, dtype)
}

fn blob(values: Vec<f64>, shape: [usize; 3], dtype: DType) -> Series {
    let blob = ViewBuffer::from_vec_with_shape(values, shape.to_vec())
        .cast(dtype)
        .to_blob();
    Series::new("b".into(), std::slice::from_ref(&blob))
}

/// Whether two blobs hold one array: the same bytes, or the same but for
/// which NaN a pixel is. A sum of several NaNs is one of them, and the
/// compiler picks which (it may order an addition either way), so a kernel's
/// vector loop and its tail may differ in it.
fn same(a: &[u8], b: &[u8]) -> bool {
    if a == b {
        return true;
    }
    let (Ok(a), Ok(b)) = (ViewBuffer::from_blob(a), ViewBuffer::from_blob(b)) else {
        return false;
    };
    let values = |b: &ViewBuffer| -> Option<Vec<u64>> {
        let wide = matches!(b.dtype(), DType::F32 | DType::F64).then(|| b.cast(DType::F64))?;
        let bits = |v: &f64| if v.is_nan() { u64::MAX } else { v.to_bits() };
        Some(
            wide.to_contiguous()
                .as_slice::<f64>()
                .iter()
                .map(bits)
                .collect(),
        )
    };
    a.shape() == b.shape()
        && a.dtype() == b.dtype()
        && values(&a).is_some_and(|v| Some(v) == values(&b))
}

/// The graph of one node running `ops`, with the engine's window pushdown on
/// or off.
fn graph(ops: &[TypedOp], dtype: DType, row_window_pushdown: bool) -> String {
    let ops: Vec<_> = ops.iter().map(crate::plan::wire).collect();
    serde_json::json!({
        "version": 2,
        "opt": {"row_window_pushdown": row_window_pushdown},
        "nodes": {"n0": {
            "input": {"decode": {"column": 0, "source": {"format": "blob", "dtype": dtype.short_name()}}},
            "ops": ops,
        }},
        "outputs": {"_output": {"node": "n0", "sink": {"format": "blob"}}},
    })
    .to_string()
}

/// One row of `ops` over `input`, in the order given: its blob, or why it did
/// not run.
fn run(ops: &[TypedOp], input: &Series, dtype: DType) -> Result<Vec<u8>, String> {
    run_graph(&graph(ops, dtype, false), input)
}

/// The same with the engine free to take a window earlier.
fn run_engine(ops: &[TypedOp], input: &Series, dtype: DType) -> Result<Vec<u8>, String> {
    run_graph(&graph(ops, dtype, true), input)
}

fn run_graph(graph: &str, input: &Series) -> Result<Vec<u8>, String> {
    let compiled = CompiledGraph::compile_json(graph).map_err(|e| e.to_string())?;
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
    pushed_all(&[filter.clone(), window.clone()])
}

/// What the pass makes of `ops`, if it applies.
fn pushed_all(ops: &[TypedOp]) -> Option<Vec<TypedOp>> {
    // The pass reads no state: the reach and the window are the ops' own.
    let state = crate::plan::State::new(
        Domain::Buffer,
        view_buffer::PlannedDType::Unknown,
        crate::plan::PlannedShape::unknown(),
    );
    let states = vec![state; ops.len() + 1];
    let node = Node {
        upstream: &[],
        ops,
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

/// What a sweep found: how many cases gave one array, how many were refused
/// alike, and each that did neither.
#[derive(Default)]
struct Found {
    compared: usize,
    refused_alike: usize,
    problems: Vec<String>,
}

impl Found {
    /// `ops` run as written, the reference, against `forms` of them.
    fn compare(
        &mut self,
        written: &Result<Vec<u8>, String>,
        forms: impl IntoIterator<Item = (&'static str, Result<Vec<u8>, String>)>,
        case: impl Fn() -> String,
    ) {
        for (form, got) in forms {
            let problem = match (written, got) {
                (Ok(a), Ok(b)) if same(a, &b) => {
                    self.compared += 1;
                    continue;
                }
                // The words too: a moved window is refused as it was written.
                (Err(a), Err(b)) if *a == b => {
                    self.refused_alike += 1;
                    continue;
                }
                (Ok(_), Ok(_)) => "different bytes".to_string(),
                (Err(a), Err(b)) => format!("written: {a}; {form}: {b}"),
                (Ok(_), Err(e)) => format!("only the {form} form fails: {e}"),
                (Err(e), Ok(_)) => format!("only the written form fails: {e}"),
            };
            self.problems
                .push(format!("{} ({form}): {problem}", case()));
        }
    }

    /// Fails with the cases that differ, and unless enough ran to mean
    /// something.
    fn check(self, compared: usize, refused_alike: usize) {
        let ran = self.compared + self.refused_alike + self.problems.len();
        assert!(
            self.problems.is_empty(),
            "{} of {ran} cases differ:\n{}",
            self.problems.len(),
            self.problems[..self.problems.len().min(40)].join("\n")
        );
        assert!(
            self.compared > compared && self.refused_alike > refused_alike,
            "only {} cases compared and {} refused alike",
            self.compared,
            self.refused_alike
        );
    }
}

#[test]
fn a_window_before_a_filter_is_the_window_after_it() {
    let mut found = Found::default();
    let mut inputs: Vec<(DType, [usize; 3], Series)> = Vec::new();
    for [h, w] in IMAGES {
        for dtype in DTYPES {
            for c in [3usize, 1] {
                inputs.push((dtype, [h, w, c], image([h, w, c], dtype)));
            }
        }
        for dtype in OTHER_DTYPES {
            inputs.push((dtype, [h, w, 1], image([h, w, 1], dtype)));
        }
        for dtype in [DType::U8, DType::F32] {
            for c in [2usize, 4] {
                inputs.push((dtype, [h, w, c], image([h, w, c], dtype)));
            }
        }
        for dtype in [DType::F32, DType::F64] {
            inputs.push((dtype, [h, w, 1], special([h, w, 1], dtype)));
        }
    }
    for filter in filters() {
        for (dtype, shape, input) in &inputs {
            // A filter that refuses this input whole has nothing to compare.
            if run(std::slice::from_ref(&filter), input, *dtype).is_err() {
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
                    let forms = [
                        ("logical", run(&after, input, *dtype)),
                        ("engine", run_engine(&before, input, *dtype)),
                    ];
                    found.compare(&run(&before, input, *dtype), forms, || {
                        let filter = crate::plan::wire(&filter);
                        format!("{filter} then {kind}{at:?} on {dtype:?} {shape:?}")
                    });
                }
            }
        }
    }
    found.check(10_000, 1000);
}

/// Each filter with its window taken one pixel short of its reach gives other
/// bytes, so the sweep above holds every declared radius from below. All but
/// the catalogue's sample convolution, whose kernel is 1 at its centre and 0
/// around it.
#[test]
fn a_halo_one_pixel_short_is_seen() {
    let window = window("crop", (12, 14, Some(9), Some(11))).unwrap();
    let input = image([37, 41, 3], DType::F64);
    let mut unseen: Vec<TypedOp> = Vec::new();
    for filter in filters() {
        let view_buffer::SpatialDependency::Neighborhood(support) = filter.spatial_dependency()
        else {
            panic!("{} is not a filter", filter.name());
        };
        let radius = support.radius.known().expect("a literal reach");
        let taken = |halo: usize| {
            let (before, after) = window.dilated_window(halo).unwrap();
            run(&[before, filter.clone(), after], &input, DType::F64).unwrap()
        };
        let written = run(&[filter.clone(), window.clone()], &input, DType::F64).unwrap();
        assert!(same(&written, &taken(radius)), "{filter:?}: halo {radius}");
        if same(&written, &taken(radius - 1)) {
            unseen.push(filter);
        }
    }
    let centre = TypedOp::samples()
        .into_iter()
        .find(|s| s.name() == "convolve2d")
        .unwrap();
    assert_eq!(unseen, [centre], "a shorter halo is enough");
}

/// A refusal without the channel count of the shape it names: a window hoisted
/// past an op that changes the count meets another.
fn but_channels(refusal: String) -> String {
    match refusal.split_once("of shape [") {
        Some((says, shape)) => {
            let hw: Vec<&str> = shape.split([',', ']']).take(2).collect();
            format!("{says}of shape {hw:?}")
        }
        None => refusal,
    }
}

/// Random chains of filters and pointwise ops ending in a random window, on
/// random sizes, channels and dtypes: as written, through every logical pass,
/// and through the engine's.
#[test]
fn a_random_chain_is_the_same_with_its_window_taken_early() {
    use super::optimize::{optimize, Nodes};
    let filters = filters();
    let pointwise: Vec<TypedOp> = [
        r#"{"op": "invert"}"#,
        r#"{"op": "grayscale"}"#,
        r#"{"op": "threshold", "value": 10.0}"#,
        r#"{"op": "scale", "factor": 0.5}"#,
        r#"{"op": "cast", "dtype": "f32"}"#,
    ]
    .iter()
    .map(|op| crate::wire::from_str(op).unwrap())
    .collect();
    let passes: Vec<LogicalPass> = LogicalPass::NAMED.iter().map(|(_, pass)| *pass).collect();
    let mut state = 0x2545_F491_4F6C_DD1D_u64;
    let mut below = |n: usize| {
        // xorshift64*
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        (state.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 33) as usize % n
    };
    let mut found = Found::default();
    let mut moved = 0usize;
    for _ in 0..3000 {
        let shape = [1 + below(40), 1 + below(40), 1 + below(4)];
        let dtype = DTYPES[below(DTYPES.len())];
        let input = if matches!(dtype, DType::F32 | DType::F64) && below(4) == 0 {
            special(shape, dtype)
        } else {
            image(shape, dtype)
        };
        let mut ops: Vec<TypedOp> = Vec::new();
        for _ in 0..1 + below(3) {
            if below(3) == 0 {
                ops.push(pointwise[below(pointwise.len())].clone());
            }
            ops.push(filters[below(filters.len())].clone());
        }
        if below(3) == 0 {
            ops.push(pointwise[below(pointwise.len())].clone());
        }
        if run(&ops, &input, dtype).is_err() {
            continue;
        }
        let kind = ["crop", "crop_clip"][below(2)];
        let mut axis = |size: usize| {
            let origin = below(size + 2) as i64 - i64::from(kind == "crop_clip") * 3;
            let extent = (below(4) > 0).then(|| 1 + below(size + 2) as u32);
            (origin.max(if kind == "crop" { 0 } else { -3 }), extent)
        };
        let ((top, height), (left, width)) = (axis(shape[0]), axis(shape[1]));
        ops.push(window(kind, (top, left, height, width)).unwrap());
        let node = crate::wire::from_str(&graph(&ops, dtype, false))
            .map(|g: serde_json::Value| g["nodes"]["n0"].clone())
            .unwrap();
        let written = Nodes {
            nodes: vec![("n0".into(), serde_json::from_value(node).unwrap())],
            outputs: vec!["n0".into()],
        };
        let optimized = optimize(written, &passes).unwrap();
        let [(_, node)] = optimized.nodes.as_slice() else {
            panic!("one chain is one node");
        };
        moved += usize::from(node.ops != ops);
        let forms = [
            ("logical", run(&node.ops, &input, dtype)),
            ("engine", run_engine(&ops, &input, dtype)),
            ("both", run_engine(&node.ops, &input, dtype)),
        ]
        .map(|(form, got)| (form, got.map_err(but_channels)));
        let written = run(&ops, &input, dtype).map_err(but_channels);
        found.compare(&written, forms, || {
            let ops: Vec<_> = ops.iter().map(crate::plan::wire).collect();
            format!("{ops:?} on {dtype:?} {shape:?}")
        });
    }
    assert!(
        moved > 1000,
        "the passes moved a window in only {moved} chains"
    );
    found.check(3000, 300);
}

/// The same where the filter already reads a window the user wrote: the pass
/// narrows it to what the second window needs, in the first's coordinates.
#[test]
fn a_filter_between_two_windows_is_the_same_narrowed() {
    let leads = [
        (3, 2, Some(30), Some(34)),
        (0, 0, Some(20), None),
        (-2, 5, Some(25), Some(60)),
    ];
    let mut found = Found::default();
    for filter in filters() {
        for dtype in [DType::U8, DType::F32] {
            for c in [3usize, 1] {
                let input = image([37, 41, c], dtype);
                if run(std::slice::from_ref(&filter), &input, dtype).is_err() {
                    continue;
                }
                for lead in leads {
                    let lead = window("crop_clip", lead).unwrap();
                    for &at in WINDOWS {
                        for kind in ["crop", "crop_clip"] {
                            let Some(window) = window(kind, at) else {
                                continue;
                            };
                            let before = [lead.clone(), filter.clone(), window];
                            let Some(after) = pushed_all(&before) else {
                                continue;
                            };
                            let forms = [
                                ("logical", run(&after, &input, dtype)),
                                ("engine", run_engine(&before, &input, dtype)),
                            ];
                            found.compare(&run(&before, &input, dtype), forms, || {
                                let (filter, lead) =
                                    (crate::plan::wire(&filter), crate::plan::wire(&lead));
                                format!(
                                    "{filter} between {lead} and {kind}{at:?} on {dtype:?} c={c}"
                                )
                            });
                        }
                    }
                }
            }
        }
    }
    found.check(2000, 40);
}

/// A `dtype` image of `shape` holding `value` everywhere.
fn filled(shape: [usize; 3], dtype: DType, value: f64) -> Series {
    let n: usize = shape.iter().product();
    blob(vec![value; n], shape, dtype)
}

/// An op that declares it refuses a row on its layout alone
/// (`Refusal::OnLayout`) is what a window may be taken ahead of, so the
/// declaration is held here against the op itself: for one dtype and channel
/// count, every size and every value either runs or is refused. A lookup
/// table that refuses a value past its last row, declared `OnLayout`, fails
/// on the first dtype.
///
/// Limits: the sizes and values are a fixed set (one pixel up to 37 by 41;
/// the dtype's ends, zero, and for a float NaN and both infinities), not a
/// search, and each op is its catalogue sample.
#[test]
fn an_op_that_refuses_on_layout_alone_takes_any_size_and_value() {
    use view_buffer::ops::Refusal;
    const SIZES: [[usize; 2]; 4] = [[37, 41], [6, 5], [1, 1], [2, 9]];
    let values = |dtype: DType| -> Vec<f64> {
        match dtype {
            DType::U8 => vec![0.0, 1.0, 255.0],
            DType::U16 => vec![0.0, 1.0, 65535.0],
            DType::I16 => vec![-32768.0, -1.0, 0.0, 32767.0],
            _ => vec![
                0.0,
                -0.0,
                -1.5,
                1e30,
                -1e30,
                f64::NAN,
                f64::INFINITY,
                f64::NEG_INFINITY,
            ],
        }
    };
    let (mut ops, mut ran) = (0usize, 0usize);
    let mut problems: Vec<String> = Vec::new();
    for op in TypedOp::samples()
        .into_iter()
        .filter(|s| s.input_domains().contains(&Domain::Buffer))
        .filter(|s| s.refusal() == Refusal::OnLayout)
    {
        ops += 1;
        for dtype in DTYPES {
            for c in [3usize, 1] {
                let mut outcomes: Vec<(String, bool)> = Vec::new();
                for [h, w] in SIZES {
                    let noise = image([h, w, c], dtype);
                    let ok = run(std::slice::from_ref(&op), &noise, dtype).is_ok();
                    outcomes.push((format!("{h}x{w} of noise"), ok));
                    for value in values(dtype) {
                        let input = filled([h, w, c], dtype, value);
                        let ok = run(std::slice::from_ref(&op), &input, dtype).is_ok();
                        outcomes.push((format!("{h}x{w} of {value}"), ok));
                    }
                }
                let taken = outcomes.iter().filter(|(_, ok)| *ok).count();
                ran += taken;
                if taken != 0 && taken != outcomes.len() {
                    let refused: Vec<&str> = outcomes
                        .iter()
                        .filter(|(_, ok)| !ok)
                        .map(|(what, _)| what.as_str())
                        .take(4)
                        .collect();
                    problems.push(format!(
                        "{} on {} with {c} channel(s) takes {taken} of {} inputs and refuses {refused:?}",
                        op.name(),
                        dtype.short_name(),
                        outcomes.len()
                    ));
                }
            }
        }
    }
    assert!(
        problems.is_empty(),
        "ops declared Refusal::OnLayout that refuse a size or a value:\n{}",
        problems.join("\n")
    );
    // A sweep that selected or ran nothing would hold nothing.
    assert!(ops >= 30 && ran >= 2000, "{ops} ops, {ran} runs");
}

/// An op whose output can hold more elements than its input is refused by
/// size once that output is over the output budget (`check_output_size`),
/// so it may not declare `Refusal::OnLayout`: a window taken ahead of a
/// gray-to-RGB conversion would let through a row the conversion refuses.
///
/// Limits: the catalogue samples, every colour conversion and one full
/// palette table, on u8 over ranks 2 and 3 with up to four channels.
#[test]
fn an_op_that_refuses_on_layout_alone_never_grows_its_input() {
    use view_buffer::ops::{ColorSpace, Refusal};
    let op = |name: &str, fields: serde_json::Value| {
        TypedOp::from_fields(name, fields).unwrap().unwrap()
    };
    let mut candidates: Vec<TypedOp> = TypedOp::samples()
        .into_iter()
        .filter(|s| s.input_domains().contains(&Domain::Buffer))
        .collect();
    for (from, _) in ColorSpace::NAMED {
        for (to, _) in ColorSpace::NAMED {
            let fields = serde_json::json!({"from_space": from, "to_space": to});
            candidates.push(op("cvt_color", fields));
        }
    }
    let palette = vec![[0.0, 1.0, 2.0]; usize::from(u16::MAX) + 1];
    let fields = serde_json::json!({"table": palette, "out_dtype": "u8"});
    candidates.push(op("apply_lut", fields));
    let (mut held, mut growing) = (0usize, 0usize);
    let mut problems: Vec<String> = Vec::new();
    for op in &candidates {
        for shape in [
            vec![6, 5],
            vec![6, 5, 1],
            vec![6, 5, 2],
            vec![6, 5, 3],
            vec![6, 5, 4],
        ] {
            let given: usize = shape.iter().product();
            let blob = ViewBuffer::from_vec_with_shape(vec![7u8; given], shape.clone()).to_blob();
            let input = Series::new("b".into(), std::slice::from_ref(&blob));
            let Ok(out) = run(std::slice::from_ref(op), &input, DType::U8) else {
                continue;
            };
            let Ok(out) = ViewBuffer::from_blob(&out) else {
                continue;
            };
            let grows = out.shape().iter().product::<usize>() > given;
            growing += usize::from(grows);
            if op.refusal() == Refusal::OnLayout {
                held += 1;
                if grows {
                    problems.push(format!(
                        "{} takes {shape:?} to {:?}",
                        op.name(),
                        out.shape()
                    ));
                }
            }
        }
    }
    assert!(
        problems.is_empty(),
        "ops declared Refusal::OnLayout that grow their input:\n{}",
        problems.join("\n")
    );
    // A sweep that held nothing, or met no growing op, would show nothing.
    assert!(
        held >= 100 && growing >= 10,
        "{held} held, {growing} growing"
    );
}
