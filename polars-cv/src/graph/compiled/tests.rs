//! End-to-end tests of compiling, caching and running graphs.

use polars::prelude::*;
use std::borrow::Cow;
use std::sync::atomic::Ordering;
use std::sync::{Arc, RwLock};

use crate::graph::node_output::NodeOutput;
use crate::graph::types::OutputSpec;
use view_buffer::ops::Domain;
use view_buffer::{ViewBuffer, ViewDto};

use crate::catalog::TypedOp;
use crate::params::ParamCtx;

use crate::graph::step::GraphStep;

use super::cache::*;
use super::compile::*;
use super::run::*;

const SIMPLE_GRAPH: &str = r#"{
        "version": 2,
        "nodes": {
            "n0": {
                "input": {"decode": {"column": 0, "source": {"format": "blob"}}},
                "ops": [{"op": "relu"}]
            }
        },
        "outputs": {
            "_output": {"node": "n0", "sink": {"format": "blob"}}
        }
    }"#;

const DYNAMIC_GRAPH: &str = r#"{
        "version": 2,
        "nodes": {
            "n0": {
                "input": {"decode": {"column": 0, "source": {"format": "blob"}}},
                "ops": [{"op": "scale", "factor": {"$slot": 1}}]
            }
        },
        "outputs": {
            "_output": {"node": "n0", "sink": {"format": "blob"}}
        }
    }"#;

/// Pin the live decode path for `blob` and `raw` sources: both are decoded
/// by the zero-copy branch of `decode::decode_source_row`
/// (`decode_binary_row`),
/// NOT by `execute::decode_image_bytes` — its blob/raw arms are deliberately
/// absent. This end-to-end test must keep passing when those dead arms are
/// deleted.
#[test]
fn blob_and_raw_sources_decode_via_zero_copy() {
    // blob: f32 buffer round-trips through source(blob) → relu → sink(blob).
    let buf = ViewBuffer::from_vec_with_shape(vec![1.0f32, -2.0, 3.0], vec![3]);
    let input = Series::new("b".into(), &[buf.to_blob()]);
    let compiled = CompiledGraph::compile_json(SIMPLE_GRAPH).unwrap();
    let out = compiled.execute_without_credentials(&[input]).unwrap();
    let out_bytes = out.binary().unwrap().get(0).unwrap();
    let decoded = ViewBuffer::from_blob(out_bytes).unwrap();
    assert_eq!(decoded.as_slice::<f32>(), &[1.0, 0.0, 3.0]);

    // raw: u8 bytes with an explicit dtype decode as a 1-D u8 buffer
    // (relu then promotes to f32 per the scalar-op dtype contract).
    const RAW_GRAPH: &str = r#"{
            "version": 2,
            "nodes": {
                "n0": {
                    "input": {"decode": {"column": 0, "source": {"format": "raw", "dtype": "u8"}}},
                    "ops": [{"op": "relu"}]
                }
            },
            "outputs": {
                "_output": {"node": "n0", "sink": {"format": "blob"}}
            }
        }"#;
    let input = Series::new("r".into(), &[vec![1u8, 2, 3]]);
    let compiled = CompiledGraph::compile_json(RAW_GRAPH).unwrap();
    let out = compiled.execute_without_credentials(&[input]).unwrap();
    let out_bytes = out.binary().unwrap().get(0).unwrap();
    let decoded = ViewBuffer::from_blob(out_bytes).unwrap();
    assert_eq!(decoded.as_slice::<f32>(), &[1.0, 2.0, 3.0]);
}

use crate::catalog::graph::Role;
use std::cell::RefCell;
use std::collections::BTreeSet;

/// The variant a step belongs to.
///
/// Exhaustive, so adding a `GraphStep` fails to compile here. That alone
/// only forced *this match* to grow: the per-variant graphs in
/// `every_graph_step_variant_executes` are hand-written, and
/// `assert_step_covered` was called exactly once — with a `Buffer` step —
/// so nothing checked that the other nine had a graph. Two tests close
/// that now: `every_graph_step_variant_is_reachable_from_a_known_op`
/// over the catalogue's samples, the same way `every_graph_geometry_op_executes`
/// does in `namespaces/exec.rs`, and the coverage assertion at the end of
/// `every_graph_step_variant_executes`, which records what that test
/// actually ran.
fn step_name(step: &GraphStep) -> &'static str {
    match step {
        GraphStep::Buffer(_) => "Buffer",
        GraphStep::Geometry(_) => "Geometry",
        GraphStep::Reduction(_) => "Reduction",
        GraphStep::Histogram(_) => "Histogram",
        GraphStep::Lut(_) => "Lut",
        GraphStep::PerceptualHash(_) => "PerceptualHash",
        // A graph op is named by its role: each executes differently.
        GraphStep::Graph(graph) => match graph.role() {
            Role::Binary(..) => "Binary",
            Role::Regions(..) => "Regions",
            Role::ApplyMask { .. } => "ApplyMask",
            Role::ReduceMasked { .. } => "ReduceMasked",
            Role::MaskedSelect { .. } => "MaskedSelect",
            Role::NormalizePercentileMasked { .. } => "NormalizePercentileMasked",
            Role::ResizeLike { .. } => "ResizeLike",
            Role::ChannelMerge { .. } => "ChannelMerge",
            Role::ExtractShape => "ExtractShape",
            Role::AssertShape { .. } => "AssertShape",
            Role::LabelReduce { .. } => "LabelReduce",
            Role::Crops { .. } => "Crops",
        },
    }
}

/// The variants `step_name` acknowledges, read back from this file.
fn acknowledged_steps() -> Vec<String> {
    let src = include_str!("tests.rs");
    let body = src
        .split("fn step_name(step: &GraphStep) -> &'static str {")
        .nth(1)
        .expect("step_name's definition moved — this scan reads nothing");
    let body = body
        .split("\n    }")
        .next()
        .expect("step_name's body has no closing brace");
    // An engine step's variant, or a graph op's role; `Graph` itself is
    // only the role's container.
    let names: Vec<String> = body
        .lines()
        .filter_map(|line| {
            let line = line.trim();
            line.strip_prefix("GraphStep::")
                .or_else(|| line.strip_prefix("Role::"))
        })
        .filter_map(|rest| rest.split([' ', '(']).next())
        .filter(|name| *name != "Graph")
        .map(str::to_string)
        .collect();
    assert!(
        names.len() >= 10,
        "parsed {} arms from step_name; the scan is out of date",
        names.len()
    );
    names
}

/// Every `GraphStep` variant is reachable from some registered op.
///
/// A variant no op produces is dead vocabulary that every match still has
/// to answer for; a variant that exists but is unreachable is also one the
/// execution graphs below cannot really be covering. Driven from the
/// typed catalogue's samples rather than a probe list, so the axis is the
/// op registry.
#[test]
fn every_graph_step_variant_is_reachable_from_a_known_op() {
    let mut reachable: BTreeSet<&'static str> = BTreeSet::new();
    for op in crate::catalog::TypedOp::samples() {
        let step = op
            .resolve(0, &ParamCtx::empty())
            .expect("a registered sample resolves");
        reachable.insert(step_name(&step));
    }

    let missing: Vec<String> = acknowledged_steps()
        .into_iter()
        .filter(|name| !reachable.contains(name.as_str()))
        .collect();
    assert!(
        missing.is_empty(),
        "these GraphStep variants are acknowledged but no registered op \
             produces them: {missing:?}"
    );
}

thread_local! {
    /// `GraphStep` variants `exec` has compiled on this thread.
    ///
    /// Thread-local because each `#[test]` runs on its own thread, so this
    /// records exactly what the calling test ran and nothing another test
    /// happened to execute in parallel. Written by [`exec`], read by
    /// `every_graph_step_variant_executes`.
    static EXECUTED_STEPS: RefCell<BTreeSet<&'static str>> =
        const { RefCell::new(BTreeSet::new()) };
}

fn exec(graph: &str, inputs: &[Series]) -> Series {
    let compiled = CompiledGraph::compile_json(graph).expect("graph must compile");
    EXECUTED_STEPS.with(|seen| {
        let mut seen = seen.borrow_mut();
        for step in compiled.plan.iter().flat_map(|np| &np.steps) {
            // A literal-param op holds its step already; a slot-bound one
            // re-resolves per row, and resolving it against an empty
            // context is enough to learn which variant it is. Failures are
            // skipped rather than asserted: this is bookkeeping for the
            // coverage assertion, and the execute() below is what proves
            // the graph runs.
            let step = match &step.resolver {
                OpResolver::Static(step) => Some(Cow::Borrowed(step)),
                OpResolver::Dynamic(spec) => {
                    spec.resolve(0, &ParamCtx::empty()).ok().map(Cow::Owned)
                }
            };
            if let Some(step) = step {
                seen.insert(step_name(&step));
            }
        }
    });
    compiled
        .execute_without_credentials(inputs)
        .expect("graph must execute")
}

fn mask_blob() -> Vec<u8> {
    // 4x4 single-channel u8 with a bright 2x2 block.
    let mut data = vec![0u8; 16];
    for y in 1..3 {
        for x in 1..3 {
            data[y * 4 + x] = 255;
        }
    }
    ViewBuffer::from_vec_with_shape(data, vec![4, 4, 1]).to_blob()
}

/// Every `GraphStep` variant executes end-to-end through
/// `CompiledGraph::execute`.
///
/// The graphs below are hand-written, one per variant, and the assertion
/// at the end is what makes them a *set*: `exec` records the variants each
/// graph compiled to, and the recorded set must cover every arm
/// `step_name` acknowledges. Before that, this test called
/// `assert_step_covered` exactly once — with a `Buffer` step — so a new
/// variant could be acknowledged, be reachable from an op, and still have
/// no graph here, while the test's name went on claiming otherwise.
#[test]
fn every_graph_step_variant_executes() {
    let f32_blob =
        ViewBuffer::from_vec_with_shape(vec![1.0f32, -2.0, 3.0, 4.0], vec![2, 2]).to_blob();

    // Buffer (relu executes via the fused ViewExpr run).
    let out = exec(
        SIMPLE_GRAPH,
        &[Series::new("b".into(), std::slice::from_ref(&f32_blob))],
    );
    assert_eq!(out.null_count(), 0);

    // Binary: n1 = n0 + n0.
    let out = exec(
        r#"{
                "version": 2,
                "nodes": {
                    "n0": {"input": {"decode": {"column": 0, "source": {"format": "blob"}}}},
                    "n1": {"input": {"node": "n0"},
                           "ops": [{"op": "add", "other": "n0"}]}
                },
                "outputs": {"_output": {"node": "n1", "sink": {"format": "blob"}}}
            }"#,
        &[Series::new("b".into(), std::slice::from_ref(&f32_blob))],
    );
    let doubled = ViewBuffer::from_blob(out.binary().unwrap().get(0).unwrap()).unwrap();
    assert_eq!(doubled.as_slice::<f32>(), &[2.0, -4.0, 6.0, 8.0]);

    // ApplyMask: mask a buffer with itself (u8 mask semantics).
    let out = exec(
        r#"{
                "version": 2,
                "nodes": {
                    "n0": {"input": {"decode": {"column": 0, "source": {"format": "blob"}}}},
                    "n1": {"input": {"node": "n0"},
                           "ops": [{"op": "apply_mask", "mask": "n0", "invert": false}]}
                },
                "outputs": {"_output": {"node": "n1", "sink": {"format": "blob"}}}
            }"#,
        &[Series::new("b".into(), &[mask_blob()])],
    );
    assert_eq!(out.null_count(), 0);

    // ReduceMasked: a buffer's mean over the pixels it selects itself.
    let out = exec(
        r#"{
                "version": 2,
                "nodes": {
                    "n0": {"input": {"decode": {"column": 0, "source": {"format": "blob"}}}},
                    "n1": {"input": {"node": "n0"},
                           "ops": [{"op": "reduce_masked", "mask": "n0", "reduction": "mean"}]}
                },
                "outputs": {"_output": {"node": "n1"}}
            }"#,
        &[Series::new("b".into(), &[mask_blob()])],
    );
    assert_eq!(out.f64().unwrap().get(0), Some(255.0));

    // MaskedSelect: a buffer's values where it is set itself.
    let out = exec(
        r#"{
                "version": 2,
                "nodes": {
                    "n0": {"input": {"decode": {"column": 0, "source": {"format": "blob"}}}},
                    "n1": {"input": {"node": "n0"},
                           "ops": [{"op": "masked_select", "mask": "n0"}]}
                },
                "outputs": {"_output": {"node": "n1", "sink": {"format": "blob"}}}
            }"#,
        &[Series::new("b".into(), &[mask_blob()])],
    );
    let selected = ViewBuffer::from_blob(out.binary().unwrap().get(0).unwrap()).unwrap();
    assert_eq!(selected.shape(), &[4]);
    assert_eq!(selected.to_contiguous().as_slice::<u8>(), &[255; 4]);

    // NormalizePercentileMasked: a buffer's window from its own set
    // pixels (all 255): a constant selection, the empty window's zeros.
    let out = exec(
        r#"{
                "version": 2,
                "nodes": {
                    "n0": {"input": {"decode": {"column": 0, "source": {"format": "blob"}}}},
                    "n1": {"input": {"node": "n0"},
                           "ops": [{"op": "normalize_percentile_masked", "mask": "n0",
                                    "low": 2.0, "high": 98.0}]}
                },
                "outputs": {"_output": {"node": "n1", "sink": {"format": "blob"}}}
            }"#,
        &[Series::new("b".into(), &[mask_blob()])],
    );
    let normalized = ViewBuffer::from_blob(out.binary().unwrap().get(0).unwrap()).unwrap();
    assert_eq!(normalized.shape(), &[4, 4, 1]);
    assert_eq!(normalized.to_contiguous().as_slice::<f32>(), &[0.0; 16]);

    // ResizeLike: a buffer onto its own grid is itself.
    let out = exec(
        r#"{
                "version": 2,
                "nodes": {
                    "n0": {"input": {"decode": {"column": 0, "source": {"format": "blob"}}}},
                    "n1": {"input": {"node": "n0"},
                           "ops": [{"op": "resize_like", "like": "n0", "filter": "nearest"}]}
                },
                "outputs": {"_output": {"node": "n1", "sink": {"format": "blob"}}}
            }"#,
        &[Series::new("b".into(), &[mask_blob()])],
    );
    let same = ViewBuffer::from_blob(out.binary().unwrap().get(0).unwrap()).unwrap();
    let input = ViewBuffer::from_blob(&mask_blob()).unwrap();
    assert_eq!(same.shape(), input.shape());

    // ChannelMerge: [2,2] + [2,2] -> [2,2,2].
    let single = ViewBuffer::from_vec_with_shape(vec![1u8, 2, 3, 4], vec![2, 2]).to_blob();
    let out = exec(
        r#"{
                "version": 2,
                "nodes": {
                    "n0": {"input": {"decode": {"column": 0, "source": {"format": "blob"}}}},
                    "n1": {"input": {"node": "n0"},
                           "ops": [{"op": "channel_merge", "others": ["n0"]}]}
                },
                "outputs": {"_output": {"node": "n1", "sink": {"format": "blob"}}}
            }"#,
        &[Series::new("b".into(), &[single])],
    );
    let merged = ViewBuffer::from_blob(out.binary().unwrap().get(0).unwrap()).unwrap();
    assert_eq!(merged.shape(), &[2, 2, 2]);

    // Geometry: extract_contours from a binary mask (buffer -> contour).
    let out = exec(
        r#"{
                "version": 2,
                "nodes": {"n0": {"input": {"decode": {"column": 0, "source": {"format": "blob"}}},
                                  "ops": [{"op": "extract_contours", "mode": "external", "method": "simple"}]}},
                "outputs": {"_output": {"node": "n0"}}
            }"#,
        &[Series::new("b".into(), &[mask_blob()])],
    );
    assert_eq!(out.null_count(), 0);

    // Reduction: global sum -> scalar.
    let out = exec(
        r#"{
                "version": 2,
                "nodes": {"n0": {"input": {"decode": {"column": 0, "source": {"format": "blob"}}},
                                  "ops": [{"op": "reduce", "reduction": "sum"}]}},
                "outputs": {"_output": {"node": "n0"}}
            }"#,
        &[Series::new("b".into(), std::slice::from_ref(&f32_blob))],
    );
    assert_eq!(out.f64().unwrap().get(0), Some(6.0));

    // Histogram: a counts vector (u64).
    let out = exec(
        r#"{
                "version": 2,
                "nodes": {"n0": {"input": {"decode": {"column": 0, "source": {"format": "blob"}}},
                                  "ops": [{"op": "histogram", "bins": 4, "range": null,
                                           "closed": "left", "output": "counts"}]}},
                "outputs": {"_output": {"node": "n0"}}
            }"#,
        &[Series::new("b".into(), std::slice::from_ref(&f32_blob))],
    );
    let counts = out.list().unwrap().get_as_series(0).unwrap();
    assert_eq!(counts.dtype(), &DataType::UInt64);
    assert_eq!(counts.sum::<u64>().unwrap(), 4);

    // Lut: a 2-entry palette over a [2, 2] u8 buffer -> [2, 2, 2].
    let indices = ViewBuffer::from_vec_with_shape(vec![0u8, 1, 1, 0], vec![2, 2]).to_blob();
    let out = exec(
        r#"{
                "version": 2,
                "nodes": {"n0": {"input": {"decode": {"column": 0, "source": {"format": "blob"}}},
                                  "ops": [{"op": "apply_lut", "table": [[10, 20], [30, 40]],
                                           "out_dtype": "u8"}]}},
                "outputs": {"_output": {"node": "n0", "sink": {"format": "blob"}}}
            }"#,
        &[Series::new("b".into(), std::slice::from_ref(&indices))],
    );
    let mapped = ViewBuffer::from_blob(out.binary().unwrap().get(0).unwrap()).unwrap();
    assert_eq!(mapped.shape(), &[2, 2, 2]);
    assert_eq!(mapped.as_slice::<u8>(), &[10, 20, 30, 40, 30, 40, 10, 20]);

    // PerceptualHash: image buffer -> 1-D u8 fingerprint (vector domain;
    // u8, so the typed list/array sinks preserve UInt8).
    let out = exec(
        r#"{
                "version": 2,
                "nodes": {"n0": {"input": {"decode": {"column": 0, "source": {"format": "blob"}}},
                                  "ops": [{"op": "perceptual_hash",
                                           "algorithm": "average", "hash_size": 64}]}},
                "outputs": {"_output": {"node": "n0"}}
            }"#,
        &[Series::new("b".into(), std::slice::from_ref(&f32_blob))],
    );
    let hash = out.list().unwrap().get_as_series(0).unwrap();
    assert_eq!(hash.dtype(), &DataType::UInt8);
    assert_eq!(hash.len(), 8);

    // ExtractShape: dimension vector.
    let out = exec(
        r#"{
                "version": 2,
                "nodes": {"n0": {"input": {"decode": {"column": 0, "source": {"format": "blob"}}},
                                  "ops": [{"op": "extract_shape"}]}},
                "outputs": {"_output": {"node": "n0"}}
            }"#,
        &[Series::new("b".into(), std::slice::from_ref(&f32_blob))],
    );
    assert_eq!(out.null_count(), 0);

    // LabelReduce: score one contour region from an expression column.
    let contour = view_buffer::geometry::Contour::from_tuples(&[
        (0.0, 0.0),
        (3.0, 0.0),
        (3.0, 3.0),
        (0.0, 3.0),
    ]);
    let contour_av = crate::namespaces::contour::contour_to_anyvalue(&contour);
    let inner = Series::from_any_values("".into(), &[contour_av], false).unwrap();
    let row = AnyValue::List(inner);
    let cont_col = Series::from_any_values("cont".into(), &[row], false).unwrap();
    let out = exec(
        r#"{
                "version": 2,
                "nodes": {"n0": {"input": {"decode": {"column": 0, "source": {"format": "blob"}}},
                                  "ops": [{"op": "label_reduce",
                                           "contours": {"$slot": 1},
                                           "reduction": "max",
                                           "region_mode": "interior"}]}},
                "outputs": {"_output": {"node": "n0"}}
            }"#,
        &[Series::new("b".into(), &[mask_blob()]), cont_col.clone()],
    );
    assert_eq!(out.null_count(), 0);

    // Crops: the contour's bounding box, cropped and resized to 2 x 2.
    let out = exec(
        r#"{
                "version": 2,
                "nodes": {"n0": {"input": {"decode": {"column": 0, "source": {"format": "blob"}}},
                                  "ops": [{"op": "crops", "regions": {"$slot": 1},
                                           "height": 2, "width": 2}]}},
                "outputs": {"_output": {"node": "n0", "sink": {"format": "list"}}}
            }"#,
        &[Series::new("b".into(), &[mask_blob()]), cont_col.clone()],
    );
    assert_eq!(out.null_count(), 0);
    assert_eq!(out.list().unwrap().get_as_series(0).unwrap().len(), 1);

    // Regions: a contour set intersected with itself is itself.
    let out = exec(
        r#"{
                "version": 2,
                "nodes": {
                    "n0": {"input": {"decode": {"column": 0, "source": {"format": "contour"}}}},
                    "n1": {"input": {"node": "n0"},
                           "ops": [{"op": "intersection", "other": "n0"}]}
                },
                "outputs": {"_output": {"node": "n1"}}
            }"#,
        &[cont_col],
    );
    assert_eq!(out.null_count(), 0);
    assert_eq!(out.list().unwrap().get_as_series(0).unwrap().len(), 1);

    // AssertShape: a declaration that holds passes the data through; one
    // that does not fails the row naming what the user wrote.
    let declared = |dims: &str| {
        format!(
            r#"{{
                    "version": 2,
                    "nodes": {{"n0": {{"input": {{"decode": {{"column": 0, "source": {{"format": "blob"}}}}}},
                                      "ops": [{{"op": "assert_shape", "dims": {dims}}}]}}}},
                    "outputs": {{"_output": {{"node": "n0", "sink": {{"format": "blob"}}}}}}
                }}"#
        )
    };
    let blob_input = [Series::new("b".into(), std::slice::from_ref(&f32_blob))];
    assert_eq!(exec(&declared("[2, 2]"), &blob_input).null_count(), 0);
    let err = CompiledGraph::compile_json(&declared("[2, 3]"))
        .unwrap()
        .execute_without_credentials(&blob_input)
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("assert_shape(dims=[2, 3]) does not hold: the data is [2, 2]"),
        "{err}"
    );

    // The set assertion. Without it the graphs above are a list somebody
    // remembered to extend, which is the shape this repo keeps regretting.
    let executed = EXECUTED_STEPS.with(|seen| seen.borrow().clone());
    let missing: Vec<String> = acknowledged_steps()
        .into_iter()
        .filter(|name| !executed.contains(name.as_str()))
        .collect();
    assert!(
        missing.is_empty(),
        "these GraphStep variants have no graph in this test, so nothing \
             here executes them: {missing:?} (executed: {executed:?})"
    );
}

/// An axis reduction over a 1-D buffer yields shape [1] but its declared
/// domain is Buffer — the executor must follow the op's output_domain()
/// (the planning authority), not sniff the [1] shape into a scalar.
#[test]
fn axis_reduction_of_1d_buffer_stays_buffer() {
    let blob = ViewBuffer::from_vec_with_shape(vec![1.0f32, 5.0, 3.0], vec![3]).to_blob();
    let out = exec(
        r#"{
                "version": 2,
                "nodes": {"n0": {"input": {"decode": {"column": 0, "source": {"format": "blob"}}},
                                  "ops": [{"op": "reduce", "reduction": "max",
                                           "axis": 0}]}},
                "outputs": {"_output": {"node": "n0", "sink": {"format": "blob"}}}
            }"#,
        &[Series::new("b".into(), &[blob])],
    );
    let buf = ViewBuffer::from_blob(out.binary().unwrap().get(0).unwrap()).unwrap();
    assert_eq!(buf.shape(), &[1], "axis reduction must stay a buffer");
    assert_eq!(buf.as_slice::<f64>(), &[5.0]);
}

/// Percentile is a global scalar reduction end-to-end (regression for the
/// old DTO match that mislabeled it Buffer).
#[test]
fn percentile_reduction_is_scalar() {
    let blob = ViewBuffer::from_vec_with_shape(vec![1.0f32, 2.0, 3.0, 4.0], vec![4]).to_blob();
    let out = exec(
        r#"{
                "version": 2,
                "nodes": {"n0": {"input": {"decode": {"column": 0, "source": {"format": "blob"}}},
                                  "ops": [{"op": "reduce",
                                           "reduction": "p50"}]}},
                "outputs": {"_output": {"node": "n0"}}
            }"#,
        &[Series::new("b".into(), &[blob])],
    );
    assert_eq!(out.dtype(), &DataType::Float64);
    assert!(out.f64().unwrap().get(0).is_some());
}

#[test]
fn cache_hit_returns_same_compilation() {
    let (a, _) = get_or_compile(SIMPLE_GRAPH).unwrap();
    let (b, _) = get_or_compile(SIMPLE_GRAPH).unwrap();
    assert!(
        Arc::ptr_eq(&a, &b),
        "identical kwargs must hit the cache, not recompile"
    );
}

/// A graph reading `gs://bucket/` paths with `token` as its bearer token and
/// as a pass-through SAS token, so a credential the reserved keys do not name
/// is covered too.
fn credentialed_graph(token: &str) -> String {
    format!(
        r#"{{"version": 2,
            "nodes": {{"n0": {{"input": {{"decode": {{"column": 0, "source": {{
                "format": "file_path", "allowed_roots": ["gs://bucket/"],
                "cloud_options": {{"bearer_token": "{token}",
                                   "azure_storage_sas_token": "{token}"}}}}}}}},
                "ops": [{{"op": "relu"}}]}}}},
            "outputs": {{"_output": {{"node": "n0", "sink": {{"format": "blob"}}}}}}}}"#
    )
}

/// No credential outlives its call: the compiled-graph cache's keys and the
/// compiled graph it holds carry none, whichever entry point compiled it
/// (execution, schema, `check_graph` and `explain` all go through
/// `get_or_compile`), and neither does `explain`'s text.
#[test]
fn no_credential_reaches_the_graph_cache() {
    const SECRET: &str = "s3cr3t-bearer-0b5e7d";
    let graph = credentialed_graph(SECRET);
    let (compiled, credentials) = get_or_compile(&graph).unwrap();
    assert_eq!(
        credentials.for_node("n0").unwrap().bearer_token.as_deref(),
        Some(SECRET),
        "the call itself keeps its credentials"
    );
    for key in cached_keys() {
        assert!(!key.contains(SECRET), "a cache key holds the secret: {key}");
    }
    let held = format!("{:?}", compiled.graph());
    assert!(
        !held.contains(SECRET),
        "the compiled graph holds it: {held}"
    );
    assert!(held.contains(super::credentials::REDACTED), "{held}");
    let described = crate::graph::explain::describe(&graph, &["paths".into()])
        .unwrap()
        .to_string();
    assert!(
        !described.contains(SECRET),
        "explain prints it: {described}"
    );
}

/// Two calls of one graph that differ only in credentials share a compiled
/// entry, and each call's fetcher gets its own call's credentials: a rotated
/// token is used by the next call, never the one cached first.
#[test]
fn each_call_reads_with_its_own_credentials() {
    let paths = Series::new("p".into(), &["gs://bucket/a.png"]);
    let (first, first_credentials) = get_or_compile(&credentialed_graph("token-a")).unwrap();
    let (second, second_credentials) = get_or_compile(&credentialed_graph("token-b")).unwrap();
    assert!(
        Arc::ptr_eq(&first, &second),
        "credentials are not part of the key"
    );
    for (compiled, credentials, token) in [
        (&first, &first_credentials, "token-a"),
        (&second, &second_credentials, "token-b"),
    ] {
        let inputs = std::slice::from_ref(&paths);
        let fetchers = compiled.fetchers(inputs, credentials).unwrap();
        let options = fetchers[0].as_ref().expect("a path fetcher").options();
        let options = options.expect("the call's options");
        assert_eq!(options.bearer_token.as_deref(), Some(token));
        assert_eq!(
            options
                .config
                .get("azure_storage_sas_token")
                .map(String::as_str),
            Some(token)
        );
    }
}

const RAW_CHAIN_GRAPH: &str = r#"{
        "version": 2,
        "nodes": {
            "n0": {
                "input": {"decode": {"column": 0, "source": {"format": "raw", "dtype": "u8"}}},
                "ops": [{"op": "invert"}, {"op": "scale", "factor": 2.0}]
            }
        },
        "outputs": {
            "_output": {"node": "n0", "sink": {"format": "blob"}}
        }
    }"#;

fn plans_during(compiled: &CompiledGraph, f: impl FnOnce()) -> usize {
    let before = compiled.plan_builds.load(Ordering::Relaxed);
    f();
    compiled.plan_builds.load(Ordering::Relaxed) - before
}

/// A static op segment is planned once per source dtype/shape/strides in a
/// call, not once per row, and replanned when any of them changes.
#[test]
fn static_segments_plan_once_per_source_layout() {
    let rows: Vec<Vec<u8>> = vec![
        vec![0, 10, 20, 30],
        vec![1, 11, 21, 31],
        vec![2, 12, 22, 32],
        vec![5, 6, 7, 8, 9, 10],
    ];
    let compiled = CompiledGraph::compile_json(RAW_CHAIN_GRAPH).unwrap();
    let input = Series::new("r".into(), &rows);
    let mut out = None;
    let plans = plans_during(&compiled, || {
        out = Some(compiled.execute_without_credentials(&[input]).unwrap())
    });
    assert_eq!(
        plans, 2,
        "three [4] rows share one plan, the [6] row needs its own"
    );

    // Each row equals the same row executed alone.
    let out = out.unwrap();
    for (i, row) in rows.iter().enumerate() {
        let alone = compiled
            .execute_without_credentials(&[Series::new("r".into(), std::slice::from_ref(row))])
            .unwrap();
        assert_eq!(
            out.binary().unwrap().get(i),
            alone.binary().unwrap().get(0),
            "row {i}"
        );
    }
}

/// Replaying a cached plan allocates nothing: a hit is compared against
/// the source's own shape and strides and hands out a shared step list.
/// It runs once per segment per row, and on a small row a key copy and a
/// step-list copy were a measurable share of the row (performance plan,
/// phase 5).
#[test]
fn a_cache_hit_allocates_nothing() {
    let source = ViewBuffer::from_vec_with_shape(vec![1u8; 8 * 8 * 3], vec![8, 8, 3]);
    let ops = [ViewDto::Compute(view_buffer::ComputeOp::Invert)];
    let refs: Vec<&ViewDto> = ops.iter().collect();
    let cache = RwLock::default();
    let cfg = view_buffer::OptConfig::default();
    run_segment(
        NodeOutput::from_buffer(source.clone()),
        &refs,
        Some(&cache),
        &cfg,
    )
    .unwrap();

    let plans = cache.read().unwrap();
    let (hit, count) =
        crate::test_alloc::large_allocations(1, || cached_steps(&plans, &source).is_some());
    assert!(hit, "the layout planned above was not found");
    assert_eq!(count, 0, "{count} allocations to find a cached plan");
}

/// A row that panics while planning under a segment's plan lock (an engine
/// bug, caught as that row's error) poisons it. The list holds only whole
/// plans, so later rows read it as it is: they used to panic on the poison,
/// each reported as an engine panic of its own.
#[test]
fn a_poisoned_plan_lock_does_not_fail_later_rows() {
    let source = ViewBuffer::from_vec_with_shape(vec![1u8; 8 * 8 * 3], vec![8, 8, 3]);
    let ops = [ViewDto::Compute(view_buffer::ComputeOp::Invert)];
    let refs: Vec<&ViewDto> = ops.iter().collect();
    let cache: RwLock<Vec<CachedPlan>> = RwLock::default();
    let cfg = view_buffer::OptConfig::default();
    let run = || {
        run_segment(
            NodeOutput::from_buffer(source.clone()),
            &refs,
            Some(&cache),
            &cfg,
        )
    };

    let poisoned = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _plans = cache.write().unwrap();
        panic!("a row panicked while planning");
    }));
    assert!(poisoned.is_err() && cache.is_poisoned());

    // A miss (planned under the write lock), then a hit (the read lock).
    let (_, planned) = run().unwrap();
    assert!(planned);
    let (out, planned) = run().unwrap();
    assert!(
        !planned,
        "the plan made through the poisoned lock was not kept"
    );
    assert_eq!(out.as_buffer().unwrap().as_slice::<u8>()[0], 254);
}

/// A panic while the compiled-graph cache's lock is held (it holds whole
/// entries at every step) must not fail every later pipeline call in the
/// process.
#[test]
fn a_poisoned_graph_cache_still_serves() {
    let poisoned = std::panic::catch_unwind(|| {
        let _entries = graph_cache().lock().unwrap_or_else(|p| p.into_inner());
        panic!("a panic under the graph cache lock");
    });
    assert!(poisoned.is_err() && graph_cache().is_poisoned());
    let graph = SIMPLE_GRAPH.replace("relu", "abs");
    let (first, _) = get_or_compile(&graph).unwrap();
    let (second, _) = get_or_compile(&graph).unwrap();
    assert!(Arc::ptr_eq(&first, &second), "a hit after the poison");
}

/// A panic while the output Series are built (outside every row's catch) is
/// the call's error, naming the pipeline and the panic. It used to unwind to
/// pyo3-polars' FFI catch, which reports a bare panic with no message.
#[test]
fn a_panic_building_the_series_is_the_calls_error() {
    let compiled = CompiledGraph::compile_json(SIMPLE_GRAPH).unwrap();
    compiled.build_panics.store(true, Ordering::SeqCst);
    let blob = ViewBuffer::from_vec_with_shape(vec![1.0f32; 4], vec![2, 2, 1]).to_blob();
    let input = Series::new("b".into(), &[blob]);
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        compiled.execute_without_credentials(&[input])
    }));
    let err = outcome
        .expect("the panic left `execute`")
        .expect_err("a panicking build returned a Series")
        .to_string();
    assert!(
        err.contains("Pipeline batch failed")
            && err.contains("internal error: the engine panicked")
            && err.contains("a panic while building the output Series"),
        "{err}"
    );
}

/// Image-sized allocations one single-row call of `graph` makes (one
/// row runs inline, so the per-thread count sees all of it).
fn copies_in_call(graph: &str, input: &Series, image_bytes: usize) -> usize {
    let compiled = CompiledGraph::compile_json(graph).unwrap();
    let (out, count) = crate::test_alloc::large_allocations(image_bytes, || {
        compiled
            .execute_without_credentials(std::slice::from_ref(input))
            .unwrap()
    });
    assert_eq!(out.null_count(), 0);
    count
}

/// A numpy row read in place from a blob column holds its own bytes and
/// no other row's: the column's rows share one data buffer, and handing a
/// row that whole buffer made `to_list()` of an n-row column materialise
/// n copies of it (the `zero_copy_blob` benchmark ran 22x slower).
#[test]
fn a_blob_row_read_in_place_carries_only_its_bytes() {
    let blobs: Vec<Vec<u8>> = (0..4u8)
        .map(|i| ViewBuffer::from_vec_with_shape(vec![i; 64 * 64], vec![64, 64, 1]).to_blob())
        .collect();
    let input = Series::new("b".into(), &blobs);
    let graph = r#"{"version": 2, "nodes": {"n0": {"input": {"decode": {"column": 0, "source": {"format": "blob", "dtype": "u8"}}}}},
            "outputs": {"_output": {"node": "n0", "sink": {"format": "tensor"}}}}"#;
    let out = CompiledGraph::compile_json(graph)
        .unwrap()
        .execute_without_credentials(&[input])
        .unwrap();
    // The tensor sink's column is tagged: its fields are its storage's.
    let data = out
        .ext()
        .unwrap()
        .storage()
        .struct_()
        .unwrap()
        .field_by_name("data")
        .unwrap();
    for (i, row) in data.binary().unwrap().iter().enumerate() {
        let row = row.unwrap();
        assert!(row.len() < 2 * 64 * 64, "row {i} holds {} bytes", row.len());
        assert!(row.contains(&(i as u8)), "row {i} lost its pixels");
    }
}

/// A `list` or `array` sink copies each row's values once, into the
/// column's flat values buffer, whatever the row's layout: it costs one
/// values-sized allocation more than the zero-copy `tensor` sink over the
/// same graph, never a per-row intermediate. (f64 elements, so a list's
/// offsets — one 8-byte offset per innermost list — stay below the
/// values' size and only copies of the values are counted.)
#[test]
fn tensor_sinks_copy_each_row_once() {
    let (h, w, c) = (64usize, 48usize, 3usize);
    let image_bytes = h * w * c * 8;
    let blob = ViewBuffer::from_vec_with_shape(
        (0..h * w * c).map(|i| i as f64).collect::<Vec<f64>>(),
        vec![h, w, c],
    )
    .to_blob();
    let input = Series::new("b".into(), std::slice::from_ref(&blob));
    let graph = |ops: &str, sink: &str| {
        format!(
            r#"{{"version": 2, "nodes": {{"n0": {{"input": {{"decode": {{"column": 0, "source": {{"format": "blob", "dtype": "f64"}}}}}},
                                     "ops": [{ops}]}}}},
                    "outputs": {{"_output": {{"node": "n0", "sink": {sink}}}}}}}"#
        )
    };
    for (layout, ops, shape) in [
        ("contiguous", "", format!("[{h}, {w}, {c}]")),
        (
            "transposed",
            r#"{"op": "transpose", "axes": [1, 0, 2]}"#,
            format!("[{w}, {h}, {c}]"),
        ),
    ] {
        let baseline = copies_in_call(&graph(ops, r#"{"format": "tensor"}"#), &input, image_bytes);
        for sink in [
            r#"{"format": "list"}"#.to_string(),
            format!(r#"{{"format": "array", "shape": {shape}}}"#),
        ] {
            let copies = copies_in_call(&graph(ops, &sink), &input, image_bytes);
            assert_eq!(
                copies,
                baseline + 1,
                "{layout} row, sink {sink}: {copies} image-sized allocations, \
                     the tensor sink makes {baseline}"
            );
        }
    }
}

/// f32 `[h, w, c]` image-sized allocations one single-row call makes, and
/// its output.
fn f32_copies_in_call(graph: &str, input: &Series, elems: usize) -> (Series, usize) {
    let compiled = CompiledGraph::compile_json(graph).unwrap();
    crate::test_alloc::large_allocations(elems * 4, || {
        compiled
            .execute_without_credentials(std::slice::from_ref(input))
            .unwrap()
    })
}

/// A row's values as f32, whichever tensor-struct field holds them.
fn f32_values(out: &Series, field: Option<&str>) -> Vec<f32> {
    let s = match field {
        Some(name) => out.struct_().unwrap().field_by_name(name).unwrap(),
        None => out.clone(),
    };
    // The tensor sink's column is tagged: its fields are its storage's.
    let data = s
        .ext()
        .unwrap()
        .storage()
        .struct_()
        .unwrap()
        .field_by_name("data")
        .unwrap();
    let bytes = data
        .binary()
        .unwrap()
        .get(0)
        .expect("a null row: a reader lost the output another node consumed")
        .to_vec();
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_ne_bytes(*b))
        .collect()
}

/// A fused f32 op runs in place on a buffer its node owns: at the start
/// of a node's ops, and on an upstream node's output that nothing else
/// reads. An output some other reader still needs (a graph output, an
/// operand) is neither written nor taken from that reader.
#[test]
fn scalar_ops_run_in_place_on_an_owned_buffer() {
    let elems = 32 * 24 * 3;
    let values: Vec<u8> = (0..elems).map(|i| (i % 200) as u8).collect();
    let blob = ViewBuffer::from_vec_with_shape(values.clone(), vec![32, 24, 3]).to_blob();
    let input = Series::new("b".into(), std::slice::from_ref(&blob));
    let doubled: Vec<f32> = values.iter().map(|&v| v as f32 * 2.0).collect();
    let cast: Vec<f32> = values.iter().map(|&v| v as f32).collect();

    // n0 casts (one f32 allocation); n1 scales n0's buffer, which only n1
    // reads, so it writes in place.
    let chain = r#"{
            "version": 2,
            "nodes": {
                "n0": {"input": {"decode": {"column": 0, "source": {"format": "blob", "dtype": "u8"}}},
                       "ops": [{"op": "cast", "dtype": "f32"}]},
                "n1": {"input": {"node": "n0"},
                       "ops": [{"op": "scale", "factor": 2.0}]}
            },
            "outputs": {"_output": {"node": "n1", "sink": {"format": "tensor"}}}
        }"#;
    let (out, copies) = f32_copies_in_call(chain, &input, elems);
    assert_eq!(f32_values(&out, None), doubled);
    assert_eq!(copies, 1, "the scale copied a buffer only it reads");

    // n0 is an output too: n1 must not write into it.
    let shared = r#"{
            "version": 2,
            "nodes": {
                "n0": {"input": {"decode": {"column": 0, "source": {"format": "blob", "dtype": "u8"}}},
                       "ops": [{"op": "cast", "dtype": "f32"}]},
                "n1": {"input": {"node": "n0"},
                       "ops": [{"op": "scale", "factor": 2.0}]}
            },
            "outputs": {"a": {"node": "n0", "sink": {"format": "tensor"}},
                        "b": {"node": "n1", "sink": {"format": "tensor"}}}
        }"#;
    let (out, copies) = f32_copies_in_call(shared, &input, elems);
    assert_eq!(
        f32_values(&out, Some("a")),
        cast,
        "n0's output was overwritten"
    );
    assert_eq!(f32_values(&out, Some("b")), doubled);
    assert_eq!(copies, 2);

    // n1 reads n0 twice (as its input and as the other operand): n0's
    // buffer is not n1's to consume.
    let operand = r#"{
            "version": 2,
            "nodes": {
                "n0": {"input": {"decode": {"column": 0, "source": {"format": "blob", "dtype": "u8"}}},
                       "ops": [{"op": "cast", "dtype": "f32"}]},
                "n1": {"input": {"node": "n0"},
                       "ops": [{"op": "scale", "factor": 2.0}, {"op": "add", "other": "n0"}]}
            },
            "outputs": {"_output": {"node": "n1", "sink": {"format": "tensor"}}}
        }"#;
    let (out, _) = f32_copies_in_call(operand, &input, elems);
    let tripled: Vec<f32> = values.iter().map(|&v| v as f32 * 3.0).collect();
    assert_eq!(
        f32_values(&out, None),
        tripled,
        "the operand saw the scaled buffer"
    );

    // One node: the cast's fresh buffer is the scale's to write.
    let single = r#"{
            "version": 2,
            "nodes": {"n0": {"input": {"decode": {"column": 0, "source": {"format": "blob", "dtype": "u8"}}},
                             "ops": [{"op": "cast", "dtype": "f32"},
                                     {"op": "assert_shape", "dims": [32, 24, 3]},
                                     {"op": "scale", "factor": 2.0}]}},
            "outputs": {"_output": {"node": "n0", "sink": {"format": "tensor"}}}
        }"#;
    let (out, copies) = f32_copies_in_call(single, &input, elems);
    assert_eq!(f32_values(&out, None), doubled);
    assert_eq!(
        copies, 1,
        "the scale after a segment boundary copied its own buffer"
    );
}

/// An `array` sink's rows are written into the column as they are computed: a call
/// holds the column and one row, not every row until the last is done.
#[test]
fn array_rows_do_not_wait_for_the_column() {
    const ROWS: usize = 6;
    let elems = 64 * 48 * 3;
    let blob = ViewBuffer::from_vec_with_shape(vec![3u8; elems], vec![64, 48, 3]).to_blob();
    let mut rows = vec![Some(blob); ROWS];
    rows[2] = None;
    let input = Series::new("a".into(), rows);
    let graph = r#"{"version": 2,
        "nodes": {"n0": {"input": {"decode": {"column": 0, "source": {"format": "blob", "dtype": "u8"}}},
                         "ops": [{"op": "cast", "dtype": "f32"}, {"op": "scale", "factor": 2.0},
                                 {"op": "transpose", "axes": [2, 0, 1]}]}},
        "outputs": {"_output": {"node": "n0", "sink": {"format": "array", "shape": [3, 64, 48]}}}}"#;
    let compiled = CompiledGraph::compile_json(graph).unwrap();
    // On this thread alone, which is the one that is counted.
    let _alone = crate::row_split::exclusive_pool();
    let was = crate::row_split::set_enabled(false);
    let (out, peak) = crate::test_alloc::peak_large_allocations(elems * 4, || {
        compiled.execute_without_credentials(std::slice::from_ref(&input))
    });
    crate::row_split::set_enabled(was);
    let out = out.unwrap();
    assert!(
        peak <= 2,
        "{peak} of the column and its rows were alive at once"
    );
    assert_eq!(out.null_count(), 1);
    let flat = out.array().unwrap().get_inner();
    let flat = flat.array().unwrap().get_inner();
    let flat = flat.array().unwrap().get_inner();
    let values: Vec<_> = flat.f32().unwrap().into_no_null_iter().collect();
    assert_eq!(values.len(), ROWS * elems);
    let row = |r: usize| &values[r * elems..(r + 1) * elems];
    assert!((0..ROWS).all(|r| row(r).iter().all(|&v| v == if r == 2 { 0.0 } else { 6.0 })));
}

/// A buffer several nodes read goes to the last of them as its own: that
/// reader writes it in place unless another output still views its storage,
/// and it is freed with that reader's work, not at the end of the row. The
/// order siblings run in is not fixed, so each claim holds for either.
#[test]
fn the_last_reader_of_a_shared_buffer_owns_it() {
    let elems = 32 * 24 * 3;
    let values: Vec<u8> = (0..elems).map(|i| (i % 200) as u8).collect();
    let blob = ViewBuffer::from_vec_with_shape(values.clone(), vec![32, 24, 3]).to_blob();
    let input = Series::new("b".into(), std::slice::from_ref(&blob));
    let times = |k: f32| -> Vec<f32> { values.iter().map(|&v| v as f32 * k).collect() };
    const CAST: &str = r#""n0": {"input": {"decode": {"column": 0, "source": {"format": "blob", "dtype": "u8"}}},
                                "ops": [{"op": "cast", "dtype": "f32"}]}"#;

    // Two readers scale n0: the first copies it, the last writes it.
    let two = format!(
        r#"{{"version": 2,
            "nodes": {{{CAST},
                "n1": {{"input": {{"node": "n0"}}, "ops": [{{"op": "scale", "factor": 2.0}}]}},
                "n2": {{"input": {{"node": "n0"}}, "ops": [{{"op": "scale", "factor": 3.0}}]}}}},
            "outputs": {{"a": {{"node": "n1", "sink": {{"format": "tensor"}}}},
                         "b": {{"node": "n2", "sink": {{"format": "tensor"}}}}}}}}"#
    );
    let (out, copies) = f32_copies_in_call(&two, &input, elems);
    assert_eq!(f32_values(&out, Some("a")), times(2.0));
    assert_eq!(f32_values(&out, Some("b")), times(3.0));
    assert_eq!(
        copies, 2,
        "the last reader copied a buffer nothing else reads"
    );

    // One reader's output is a view of n0's storage: the other may not
    // write that storage, whichever of them runs last.
    let viewed = format!(
        r#"{{"version": 2,
            "nodes": {{{CAST},
                "n1": {{"input": {{"node": "n0"}}, "ops": [{{"op": "flip", "axes": [0]}}]}},
                "n2": {{"input": {{"node": "n0"}}, "ops": [{{"op": "scale", "factor": 2.0}}]}}}},
            "outputs": {{"a": {{"node": "n1", "sink": {{"format": "tensor"}}}},
                         "b": {{"node": "n2", "sink": {{"format": "tensor"}}}}}}}}"#
    );
    let (out, copies) = f32_copies_in_call(&viewed, &input, elems);
    assert_eq!(
        f32_values(&out, Some("a")),
        times(1.0),
        "a view's storage was overwritten"
    );
    assert_eq!(f32_values(&out, Some("b")), times(2.0));
    assert_eq!(copies, 2);

    // A chain of buffers, each read by a statistic and by the next link:
    // never more than two alive, however long the chain.
    let links = 6;
    let mut nodes = vec![CAST.to_string()];
    let mut outputs = Vec::new();
    for i in 0..links {
        nodes.push(format!(
            r#""s{i}": {{"input": {{"node": "n{i}"}}, "ops": [{{"op": "reduce", "reduction": "mean"}}]}}"#
        ));
        nodes.push(format!(
            r#""n{}": {{"input": {{"node": "n{i}"}}, "ops": [{{"op": "scale", "factor": 2.0}}]}}"#,
            i + 1
        ));
        outputs.push(format!(r#""s{i}": {{"node": "s{i}"}}"#));
    }
    outputs.push(format!(
        r#""end": {{"node": "n{links}", "sink": {{"format": "tensor"}}}}"#
    ));
    let chain = format!(
        r#"{{"version": 2, "nodes": {{{}}}, "outputs": {{{}}}}}"#,
        nodes.join(", "),
        outputs.join(", ")
    );
    let compiled = CompiledGraph::compile_json(&chain).unwrap();
    let (out, peak) = crate::test_alloc::peak_large_allocations(elems * 4, || {
        compiled
            .execute_without_credentials(std::slice::from_ref(&input))
            .unwrap()
    });
    assert_eq!(f32_values(&out, Some("end")), times(64.0));
    assert!(
        peak <= 2,
        "{peak} of the chain's buffers were alive at once"
    );

    // An operand is dropped by its last reader too.
    let operand = format!(
        r#"{{"version": 2,
            "nodes": {{{CAST},
                "n1": {{"input": {{"decode": {{"column": 0, "source": {{"format": "blob", "dtype": "u8"}}}}}},
                        "ops": [{{"op": "cast", "dtype": "f32"}}, {{"op": "add", "other": "n0"}}]}},
                "n2": {{"input": {{"node": "n1"}}, "ops": [{{"op": "add", "other": "n1"}}]}}}},
            "outputs": {{"a": {{"node": "n2", "sink": {{"format": "tensor"}}}}}}}}"#
    );
    let compiled = CompiledGraph::compile_json(&operand).unwrap();
    let at = |id: &str| compiled.node_index[id];
    assert_eq!(compiled.node_plan("n1").release.as_slice(), [at("n0")]);
    // Read as input and as operand: shared for the step, then dropped.
    assert!(matches!(
        compiled.node_plan("n2").input,
        PlannedInput::Node { take: false, .. }
    ));
    assert_eq!(compiled.node_plan("n2").release.as_slice(), [at("n1")]);
    let out = compiled
        .execute_without_credentials(std::slice::from_ref(&input))
        .unwrap();
    assert_eq!(f32_values(&out, Some("a")), times(4.0));
}

/// One call spreads its rows over the plugin's thread pool, so a
/// single-chunk frame on the in-memory engine is not single-threaded,
/// and the rows still come back in order.
#[test]
fn a_call_runs_its_rows_on_several_threads() {
    let _pool = crate::row_split::exclusive_pool();
    use pyo3_polars::export::polars_core::runtime::THREAD_POOL;
    if THREAD_POOL.current_num_threads() < 2 {
        eprintln!("skipped: the pool has a single thread");
        return;
    }
    let rows: Vec<Vec<u8>> = (0..256u32).map(|i| vec![i as u8; 64]).collect();
    let compiled = CompiledGraph::compile_json(RAW_CHAIN_GRAPH).unwrap();
    // The call's second row waits (up to 5 s) for a second thread to
    // run a row: a parallel call gets one at once, a sequential call
    // times out.
    compiled.rendezvous.reset(true);
    let out = compiled
        .execute_without_credentials(&[Series::new("r".into(), &rows)])
        .unwrap();
    let threads = compiled.rendezvous.threads();
    assert!(threads > 1, "256 rows ran on {threads} thread(s)");
    for (i, row) in rows.iter().enumerate() {
        // Each row must equal the same row executed alone.
        let alone = compiled
            .execute_without_credentials(&[Series::new("r".into(), std::slice::from_ref(row))])
            .unwrap();
        assert_eq!(
            out.binary().unwrap().get(i),
            alone.binary().unwrap().get(0),
            "row {i}"
        );
    }
}

/// Run `during` while `calls` one-row calls of `compiled` are running,
/// each held inside its row on a thread of its own, then release them.
fn while_calls_run<R>(compiled: &CompiledGraph, calls: usize, during: impl FnOnce() -> R) -> R {
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..calls)
            .map(|_| {
                scope.spawn(|| {
                    crate::row_split::exclusive::admit_current_thread();
                    compiled
                        .held
                        .lock()
                        .unwrap()
                        .insert(std::thread::current().id());
                    let row = vec![vec![7u8; 64]];
                    let out = compiled
                        .execute_without_credentials(&[Series::new("r".into(), &row)])
                        .unwrap();
                    assert_eq!(out.len(), 1);
                })
            })
            .collect();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while compiled.held_rows.load(Ordering::SeqCst) < calls {
            assert!(
                std::time::Instant::now() < deadline,
                "held calls never started"
            );
            std::thread::yield_now();
        }
        let out = during();
        compiled.held.lock().unwrap().clear();
        compiled.released.notify_all();
        for handle in handles {
            handle.join().unwrap();
        }
        out
    })
}

/// Whether a call spreads depends on what runs now, never on what ran
/// before: a lone call after calls that overlapped (a streaming query's
/// morsels) spreads. It used to inherit the last call's overlap, so an
/// eager query after a streaming one ran on one thread (3.9x slower).
#[test]
fn a_lone_call_spreads_whatever_ran_before() {
    let _pool = crate::row_split::exclusive_pool();
    use pyo3_polars::export::polars_core::runtime::THREAD_POOL;
    if THREAD_POOL.current_num_threads() < 2 {
        eprintln!("skipped: the pool has a single thread");
        return;
    }
    let compiled = CompiledGraph::compile_json(RAW_CHAIN_GRAPH).unwrap();
    // Two calls that overlap, as a streaming query's morsels do.
    while_calls_run(&compiled, 1, || threads_of_a_call(&compiled, false));
    let threads = threads_of_a_call(&compiled, true);
    assert!(threads > 1, "a lone call ran on {threads} thread(s)");
}

/// A call that starts while a smaller call of its graph runs (a large
/// row group's morsel beside a small one) still takes the pool's idle
/// threads: overlapping is not the same as the cores being busy.
#[test]
fn a_call_beside_a_small_call_takes_the_idle_threads() {
    let _pool = crate::row_split::exclusive_pool();
    use pyo3_polars::export::polars_core::runtime::THREAD_POOL;
    if THREAD_POOL.current_num_threads() < 2 {
        eprintln!("skipped: the pool has a single thread");
        return;
    }
    let compiled = CompiledGraph::compile_json(RAW_CHAIN_GRAPH).unwrap();
    let threads = while_calls_run(&compiled, 1, || threads_of_a_call(&compiled, true));
    assert!(threads > 1, "the call ran on {threads} thread(s)");
}

/// While as many calls run as the pool has threads (the streaming
/// engine's steady state), a call runs its rows on its own thread: the
/// cores are busy, and handing its rows to the pool would only move
/// every row's buffers between threads.
#[test]
fn a_call_runs_inline_while_the_pool_is_busy() {
    let _pool = crate::row_split::exclusive_pool();
    use pyo3_polars::export::polars_core::runtime::THREAD_POOL;
    let busy = THREAD_POOL.current_num_threads();
    let compiled = CompiledGraph::compile_json(RAW_CHAIN_GRAPH).unwrap();
    let threads = while_calls_run(&compiled, busy, || threads_of_a_call(&compiled, false));
    assert_eq!(threads, 1);
}

/// How many threads ran rows of one 256-row call; with `rendezvous`, a
/// spreading call's second row waits for a second thread.
fn threads_of_a_call(compiled: &CompiledGraph, rendezvous: bool) -> usize {
    let rows: Vec<Vec<u8>> = (0..256u32).map(|i| vec![i as u8; 64]).collect();
    compiled.rendezvous.reset(rendezvous);
    let out = compiled
        .execute_without_credentials(&[Series::new("r".into(), &rows)])
        .unwrap();
    assert_eq!(out.len(), rows.len());
    compiled.rendezvous.threads()
}

/// A segment with a per-row parameter is planned every row.
#[test]
fn dynamic_segments_are_not_cached() {
    let compiled = CompiledGraph::compile_json(DYNAMIC_GRAPH).unwrap();
    let buf = ViewBuffer::from_vec_with_shape(vec![1.0f32, 2.0], vec![2]);
    let blobs = Series::new("b".into(), &[buf.to_blob(), buf.to_blob(), buf.to_blob()]);
    let factors = Series::new("f".into(), &[1.0f64, 2.0, 3.0]);
    let mut out = None;
    let plans = plans_during(&compiled, || {
        out = Some(
            compiled
                .execute_without_credentials(&[blobs, factors])
                .unwrap(),
        )
    });
    assert_eq!(plans, 3);
    let out = out.unwrap();
    let third = ViewBuffer::from_blob(out.binary().unwrap().get(2).unwrap()).unwrap();
    assert_eq!(third.as_slice::<f32>(), &[3.0, 6.0]);
}

#[test]
fn static_ops_are_precompiled_and_dynamic_are_not() {
    let compiled = CompiledGraph::compile_json(SIMPLE_GRAPH).unwrap();
    assert!(matches!(
        compiled.node_plan("n0").steps[0].resolver,
        OpResolver::Static(_)
    ));

    let compiled = CompiledGraph::compile_json(DYNAMIC_GRAPH).unwrap();
    assert!(matches!(
        compiled.node_plan("n0").steps[0].resolver,
        OpResolver::Dynamic(_)
    ));
    // The dynamic op's expr param must have been bound to a slot:
    // 1 source column + position 0 → absolute slot 1.
    match &compiled.node_plan("n0").steps[0].resolver {
        OpResolver::Dynamic(op) => {
            let mut slots = Vec::new();
            op.visit_inputs(&mut |name, input| slots.push((name, input)));
            let factor =
                view_buffer::mode::RowInput::Value(1, view_buffer::naming::WireKind::Float);
            assert_eq!(slots, [("factor", factor)]);
        }
        _ => panic!("expected a dynamic typed op"),
    }
}

#[test]
fn a_slot_beyond_the_call_inputs_is_an_error() {
    // DYNAMIC_GRAPH reads its factor from input 1; a call with only the
    // image column must fail up front, not index past the inputs per row.
    let compiled = CompiledGraph::compile_json(DYNAMIC_GRAPH).unwrap();
    let buf = ViewBuffer::from_vec_with_shape(vec![1.0f32], vec![1]);
    let err = compiled
        .execute_without_credentials(&[Series::new("b".into(), &[buf.to_blob()])])
        .unwrap_err();
    assert!(err.to_string().contains("reads 2 input columns"), "{err}");
}
// --- Compile-time structural validation ---
//
// Each case used to fail late (per-row error), silently (all-null
// output), or with a panic. They must now be clear compile errors.

fn compile_err(graph_json: &str) -> String {
    CompiledGraph::compile_json(graph_json)
        .err()
        .expect("malformed graph must fail to compile")
        .to_string()
}

#[test]
fn output_referencing_unknown_node_is_a_compile_error() {
    // Previously: silent all-null output column.
    let err = compile_err(
        r#"{
            "version": 2,
            "nodes": {"n0": {"input": {"decode": {"column": 0, "source": {"format": "blob"}}}}},
            "outputs": {"_output": {"node": "nope", "sink": {"format": "blob"}}}
        }"#,
    );
    assert!(err.contains("unknown node 'nope'"), "{err}");
}

#[test]
fn unknown_input_node_is_a_compile_error() {
    let err = compile_err(
        r#"{
            "version": 2,
            "nodes": {
                "n0": {"input": {"decode": {"column": 0, "source": {"format": "blob"}}}},
                "n1": {"input": {"node": "ghost"}}
            },
            "outputs": {"_output": {"node": "n1", "sink": {"format": "blob"}}}
        }"#,
    );
    assert!(
        err.contains("node 'n1' reads node 'ghost', which is not in the graph"),
        "{err}"
    );
}

#[test]
fn unknown_source_format_is_a_compile_error() {
    let err = compile_err(
        r#"{
            "version": 2,
            "nodes": {"n0": {"input": {"decode": {"column": 0, "source": {"format": "carrier_pigeon"}}}}},
            "outputs": {"_output": {"node": "n0", "sink": {"format": "blob"}}}
        }"#,
    );
    assert!(
        err.contains("unknown source format 'carrier_pigeon'"),
        "{err}"
    );
}

// --- One operand path ---

/// Every registered op that reads another node, with its operands renamed
/// to `to`, and the domain its own input and its operands are in.
fn operand_reading_samples(to: &str) -> Vec<(TypedOp, Domain, Domain)> {
    let samples: Vec<_> = TypedOp::samples()
        .into_iter()
        .filter(|op| !op.operands().is_empty())
        .map(|mut op| {
            for node in op.operands_mut() {
                node.0 = to.to_string();
            }
            let input = op.input_domains()[0];
            let operand = op.operand_domains()[0];
            (op, input, operand)
        })
        .collect();
    // Binary ops, apply_mask, channel_merge, the region ops, rasterize.
    assert!(
        samples.len() >= 10,
        "only {} operand-reading samples: the filter matches nothing it should",
        samples.len()
    );
    samples
}

/// A node reference that no node answers is refused when the graph
/// compiles, by one check with one message for every op that reads a
/// node, whatever kind of operand it is (another image, a mask, merged
/// channels, a canvas). Driven by the catalogue's samples, so a new
/// operand-reading op is covered by being registered.
#[test]
fn a_dangling_node_reference_is_one_compile_error_for_every_reading_op() {
    for (op, _, _) in operand_reading_samples("ghost") {
        let name = op.name();
        let graph = format!(
            r#"{{"version": 2, "nodes": {{"n0": {{"input": {{"decode": {{"column": 0, "source": {{"format": "blob"}}}}}}}},
                      "n1": {{"input": {{"node": "n0"}}, "ops": [{op}]}}}},
                    "outputs": {{"_output": {{"node": "n1", "sink": {{"format": "blob"}}}}}}}}"#,
            op = serde_json::to_string(&op).unwrap()
        );
        let err = compile_err(&graph);
        let expected = format!("node 'n1': {name}() reads node 'ghost', which is not in the graph");
        assert!(err.contains(&expected), "{name}: {err}");
    }
}

/// A null operand nulls the node reading it, for every op that reads a
/// node: the row's other outputs are untouched and nothing errors. The
/// executor reads operands at one place, so this holds for all of them or
/// for none; the sweep is what would show a step that reads its operand
/// another way.
#[test]
fn a_null_operand_nulls_the_node_for_every_reading_op() {
    let contour = view_buffer::geometry::Contour::from_tuples(&[
        (0.0, 0.0),
        (3.0, 0.0),
        (3.0, 3.0),
        (0.0, 3.0),
    ]);
    let inner = Series::from_any_values(
        "".into(),
        &[crate::namespaces::contour::contour_to_anyvalue(&contour)],
        false,
    )
    .unwrap();
    let contours = Series::from_any_values("c".into(), &[AnyValue::List(inner)], false).unwrap();
    let column = |domain: Domain, null: bool| -> (Series, &'static str) {
        match (domain, null) {
            (Domain::Buffer, false) => (Series::new("b".into(), &[mask_blob()]), "blob"),
            (Domain::Buffer, true) => (Series::full_null("b".into(), 1, &DataType::Binary), "blob"),
            (Domain::Contour, false) => (contours.clone(), "contour"),
            (Domain::Contour, true) => (
                Series::full_null("c".into(), 1, contours.dtype()),
                "contour",
            ),
            (other, _) => panic!("no test column for the {other:?} domain"),
        }
    };
    for (op, input, operand) in operand_reading_samples("n2") {
        let name = op.name();
        let (input_col, input_source) = column(input, false);
        let (operand_col, operand_source) = column(operand, true);
        let graph = format!(
            r#"{{"version": 2,
                    "nodes": {{"n0": {{"input": {{"decode": {{"column": 0, "source": {{"format": "{input_source}"}}}}}}}},
                      "n2": {{"input": {{"decode": {{"column": 1, "source": {{"format": "{operand_source}"}}}}}}}},
                      "n1": {{"input": {{"node": "n0"}}, "ops": [{op}]}}}},
                    "outputs": {{"read": {{"node": "n1", "sink": {sink}}},
                                 "input": {{"node": "n0", "sink": {input_sink}}}}}}}"#,
            op = serde_json::to_string(&op).unwrap(),
            // A contour set's own type (`null`: no sink given), else a blob.
            sink = if op.output_domain(input) == Domain::Contour {
                "null"
            } else {
                r#"{"format": "blob"}"#
            },
            input_sink = if input == Domain::Contour {
                "null"
            } else {
                r#"{"format": "blob"}"#
            },
        );
        let out = CompiledGraph::compile_json(&graph)
            .unwrap_or_else(|e| panic!("{name}: {e}"))
            .execute_without_credentials(&[input_col, operand_col])
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        let out = out.struct_().unwrap();
        let field = |n: &str| out.field_by_name(n).unwrap().null_count();
        assert_eq!(
            field("read"),
            1,
            "{name}: a null operand must null the node"
        );
        assert_eq!(
            field("input"),
            0,
            "{name}: the input's own output is not null"
        );
    }
}

// --- What a node's leading steps let its decode approximate, or leave out ---

const APPROX: &str = r#"{"format": "image_bytes", "decode_from_plan": "approximate"}"#;
const OFF: &str = r#"{"format": "image_bytes"}"#;

/// A graph of one root decoding through `source`, whose own steps are `ops`,
/// with a node for each of `readers` that reads it (their ops; all JSON).
/// Each reader is an output, or the root if there are none or `output`.
fn decoding_graph(source: &str, ops: &str, readers: &[&str], output: bool) -> CompiledGraph {
    let nodes: String = readers
        .iter()
        .enumerate()
        .map(|(i, ops)| format!(r#", "r{i}": {{"input": {{"node": "n0"}}, "ops": {ops}}}"#))
        .collect();
    let mut outputs: Vec<String> = (0..readers.len())
        .map(|i| format!(r#""o{i}": {{"node": "r{i}", "sink": {{"format": "blob"}}}}"#))
        .collect();
    if output || readers.is_empty() {
        outputs.push(r#""whole": {"node": "n0", "sink": {"format": "blob"}}"#.to_string());
    }
    let graph = format!(
        r#"{{
            "version": 2,
            "nodes": {{"n0": {{"input": {{"decode": {{"column": 0, "source": {source}}}}},
                              "ops": {ops}}}{nodes}}},
            "outputs": {{{}}}
        }}"#,
        outputs.join(", ")
    );
    CompiledGraph::compile_json(&graph).expect("graph must compile")
}

/// The decode of a [`decoding_graph`]'s root.
fn root(compiled: &CompiledGraph) -> &super::compile::PlannedDecode {
    let root = compiled.node_index["n0"];
    compiled.plan[root].input.decode().expect("a root")
}

#[test]
fn decode_hints_follow_the_leading_static_steps() {
    use crate::execute::DecodeHint;
    const RESIZE: &str = r#"{"op": "resize", "height": 224, "width": 300}"#;
    const GRAY: &str = r#"{"op": "grayscale", "keepdims": false}"#;
    let hint = |scale_to, luma| DecodeHint { scale_to, luma };
    let cases = [
        // Approximate: a leading resize, a leading grayscale, and both.
        (APPROX, format!("[{RESIZE}]"), hint(Some((300, 224)), false)),
        (APPROX, format!("[{GRAY}]"), hint(None, true)),
        (
            APPROX,
            format!("[{GRAY}, {RESIZE}]"),
            hint(Some((300, 224)), true),
        ),
        // A resize after anything but a leading grayscale is not the decode's.
        (
            APPROX,
            format!(r#"[{{"op": "blur", "sigma": 1.0}}, {RESIZE}]"#),
            hint(None, false),
        ),
        (
            APPROX,
            format!("[{RESIZE}, {GRAY}]"),
            hint(Some((300, 224)), false),
        ),
        // A per-row resize is not known before its row decodes.
        (
            APPROX,
            r#"[{"op": "resize", "height": {"$slot": 1}, "width": 300}]"#.to_string(),
            hint(None, false),
        ),
        // A cast before grayscale: no luma (its luma would be fractional).
        (
            r#"{"format": "image_bytes", "decode_from_plan": "approximate", "dtype": "f32"}"#,
            format!("[{GRAY}, {RESIZE}]"),
            hint(Some((300, 224)), false),
        ),
        // Off: no approximate hint, whatever the steps.
        (OFF, format!("[{GRAY}, {RESIZE}]"), hint(None, false)),
    ];
    for (source, ops, want) in cases {
        let compiled = decoding_graph(source, &ops, &[], false);
        assert_eq!(root(&compiled).hint, want, "{source} {ops}");
    }
}

/// What a row's crops read of a 20 x 30 image, as rows and columns.
#[test]
fn a_leading_crop_says_what_it_reads() {
    type Read = Option<[std::ops::Range<usize>; 2]>;
    let read = |rows, columns| -> Read { Some([rows, columns]) };
    let cases: [(&str, Read); 22] = [
        (
            r#"{"op": "crop", "top": 2, "left": 0, "height": 5}"#,
            read(2..7, 0..30),
        ),
        (
            r#"{"op": "crop", "top": 0, "left": 3, "height": 5, "width": 4}"#,
            read(0..5, 3..7),
        ),
        (r#"{"op": "crop", "top": 6}"#, read(6..20, 0..30)),
        (
            r#"{"op": "crop_clip", "top": -2, "left": 3, "height": 6, "width": 4}"#,
            read(0..4, 3..7),
        ),
        (
            r#"{"op": "crop_clip", "top": 1, "left": -3, "height": 6, "width": 9}"#,
            read(1..7, 0..6),
        ),
        (
            r#"{"op": "crop_clip", "top": 1, "left": 0, "width": 4}"#,
            read(1..20, 0..4),
        ),
        (
            r#"{"op": "crop_clip", "top": 17, "left": 28, "height": 9, "width": 9}"#,
            read(17..20, 28..30),
        ),
        // A padded one reads what of it is inside.
        (
            r#"{"op": "crop_pad", "top": -4, "left": 25, "height": 8, "width": 8}"#,
            read(0..4, 25..30),
        ),
        // A halo reads its own rows and columns past the window's.
        (
            r#"{"op": "crop_halo", "top": 1, "left": 9, "height": 6, "width": 4, "clip": false, "halo": 5}"#,
            read(0..12, 4..18),
        ),
        (
            r#"{"op": "crop_halo", "top": 1, "left": 9, "height": 6, "width": 4, "clip": true, "halo": 5}"#,
            read(0..12, 4..18),
        ),
        // Per row, from a column or the image's own shape.
        (
            r#"{"op": "crop", "top": {"$slot": 1}, "left": {"$slot": 2}, "height": 5, "width": 4}"#,
            read(3..8, 7..11),
        ),
        (
            r#"{"op": "crop", "top": {"$this": ["//", "height", 2]}}"#,
            read(10..20, 0..30),
        ),
        // What is refused is decoded whole, for the refusal to name the image:
        // past an edge, or wholly outside,
        (r#"{"op": "crop", "top": 16, "height": 5}"#, None),
        (r#"{"op": "crop", "left": 27, "width": 4}"#, None),
        (r#"{"op": "crop_clip", "top": -6, "height": 6}"#, None),
        (r#"{"op": "crop_clip", "left": -4, "width": 4}"#, None),
        (
            r#"{"op": "crop_halo", "top": 1, "left": 28, "height": 6, "width": 4, "clip": false, "halo": 5}"#,
            None,
        ),
        // or empty, or without a value for this row.
        (r#"{"op": "crop_clip", "height": 6, "width": 0}"#, None),
        (
            r#"{"op": "crop_pad", "top": 40, "left": 0, "height": 8, "width": 8}"#,
            None,
        ),
        (r#"{"op": "crop", "top": {"$slot": 3}, "height": 5}"#, None),
        // Any other step reads all of the image.
        (r#"{"op": "blur", "sigma": 1.0}"#, None),
        (r#"{"op": "flip", "axes": [0]}"#, None),
    ];
    let column = |name: &str, value: Option<i64>| Series::new(name.into(), [value]);
    let inputs = [
        column("img", None),
        column("top", Some(3)),
        column("left", Some(7)),
        column("null", None),
    ];
    let ctx = crate::params::ParamCtx::with_null_policy(&inputs, Default::default());
    for (op, want) in cases {
        for (ops, want) in [
            (format!("[{op}]"), &want),
            // Whatever comes after it.
            (format!(r#"[{op}, {{"op": "grayscale"}}]"#), &want),
            // It reads the output of a step before it, not the image.
            (format!(r#"[{{"op": "flip", "axes": [1]}}, {op}]"#), &None),
        ] {
            // Whether the source says "approximate" makes no difference.
            for source in [APPROX, OFF] {
                let compiled = decoding_graph(source, &ops, &[], false);
                let crops = &root(&compiled).crops;
                assert_eq!(compiled.reads(crops, &ctx, 0, &[20, 30, 3]), *want, "{ops}");
            }
        }
    }
}

/// A JPEG's decode makes what the leading crops read and nothing else, where the
/// processor has the kernels for it: it never holds an image's worth of pixels.
#[test]
fn a_leading_crop_of_a_jpeg_is_decoded_alone() {
    let (height, width) = (1000, 1200);
    let pixels = (0..height * width * 3).map(|i| (i / 7 % 251) as u8);
    let image = ViewBuffer::from_vec_with_shape(pixels.collect(), vec![height, width, 3]);
    let jpeg = view_buffer::ImageAdapter::encode(&image, image::ImageFormat::Jpeg).unwrap();
    let inputs = [
        Series::new("img".into(), [jpeg.as_slice()]),
        Series::new("top".into(), [700_i64]),
    ];
    let whole_images = |ops: &str, readers: &[&str]| {
        let compiled = decoding_graph(OFF, ops, readers, false);
        let (out, count) = crate::test_alloc::large_allocations(height * width * 3, || {
            compiled.execute_without_credentials(&inputs).unwrap()
        });
        assert_eq!(out.null_count(), 0);
        count
    };
    let makes_parts = view_buffer::Jpeg::decodes_windows();
    let literal = r#"[{"op": "crop", "top": 90, "left": 40, "height": 300, "width": 500}]"#;
    let per_row = r#"[{"op": "crop_clip", "top": {"$slot": 1}, "left": 900}, {"op": "invert"}]"#;
    let padded = r#"[{"op": "crop_pad", "top": -5, "left": 1100, "height": 224, "width": 224}]"#;
    for ops in [literal, per_row, padded] {
        assert_eq!(whole_images(ops, &[]) == 0, makes_parts, "{ops}");
    }
    assert_eq!(whole_images("[]", &[literal, padded]) == 0, makes_parts);
    // Behind a step that reads all of it.
    let mirrored = literal.replacen('[', r#"[{"op": "flip", "axes": [1]}, "#, 1);
    assert!(whole_images(&mirrored, &[]) > 0);
    assert!(whole_images("[]", &[literal, &mirrored]) > 0);
}

#[test]
fn a_shared_decode_reads_what_all_its_readers_do() {
    const TOP: &str = r#"[{"op": "crop", "top": 2, "left": 0, "height": 5, "width": 4}]"#;
    const LOWER: &str = r#"[{"op": "crop_clip", "top": 6, "left": 8, "height": 3, "width": 2}]"#;
    const PER_ROW: &str = r#"[{"op": "crop", "top": {"$slot": 1}, "height": 1, "width": 1}]"#;
    const BLUR: &str = r#"[{"op": "blur", "sigma": 1.0}]"#;
    let inputs = [Some(0), Some(15)].map(|value: Option<i64>| Series::new("c".into(), [value]));
    let ctx = crate::params::ParamCtx::with_null_policy(&inputs, Default::default());
    let read = |readers: &[&str], output: bool| {
        let compiled = decoding_graph(OFF, "[]", readers, output);
        compiled.reads(&root(&compiled).crops, &ctx, 0, &[20, 30, 3])
    };
    assert_eq!(read(&[TOP, LOWER], false), Some([2..9, 0..10]));
    assert_eq!(read(&[LOWER, TOP, TOP], false), Some([2..9, 0..10]));
    assert_eq!(read(&[PER_ROW, LOWER], false), Some([6..16, 0..10]));
    // One that is refused, and a reader of the whole image, as a node or as an
    // output.
    let refused = r#"[{"op": "crop", "top": 2, "height": 50}]"#;
    assert_eq!(read(&[TOP, refused], false), None);
    assert_eq!(read(&[TOP, BLUR], false), None);
    assert_eq!(read(&[TOP, LOWER], true), None);
    // Read as an operand as well: `resize_like` reads its size.
    let operand = r#"[{"op": "crop", "top": 0, "left": 0, "height": 5, "width": 4},
                      {"op": "resize_like", "like": "n0", "filter": "nearest"}]"#;
    assert_eq!(read(&[TOP, operand], false), None);
}

/// A scalar's dtype is held to the plan, as a buffer's is: its column would
/// take an f32 planned as an f64, already rounded, without a word.
#[test]
fn a_scalar_of_another_dtype_than_planned_is_refused() {
    use view_buffer::{DType, PlannedDType};
    let spec = |expected_dtype| OutputSpec {
        node: "n".to_string(),
        sink: None,
        expected_domain: Domain::Scalar,
        expected_dtype,
        expected_shape: None,
        expected_ndim: None,
        expected_channels: None,
    };
    let one = NodeOutput::from_one_value(ViewBuffer::from_vec(vec![0.1f32])).unwrap();
    let check = |dtype| validate_output_schema("_output", &spec(dtype), &one);
    check(PlannedDType::Known(DType::F32)).unwrap();
    check(PlannedDType::SomeFloat).unwrap();
    check(PlannedDType::Unknown).unwrap();
    let refused = check(PlannedDType::Known(DType::F64)).unwrap_err();
    assert!(
        refused.contains("planned dtype f64 but execution produced F32"),
        "{refused}"
    );
}
