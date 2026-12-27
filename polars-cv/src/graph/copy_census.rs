//! What a view costs each op: the copies a crop, flip or transpose makes an
//! op pay, counted for every op in the typed catalogue.
//!
//! A view is free to make (`crop`, `flip`, `transpose` move no bytes), but an
//! op that cannot read its layout packs it first, and that copy is invisible
//! in every output. This census makes it visible. Each op runs on a view of a
//! base image and on a contiguous image of the view's exact shape, both from a
//! blob read in place. Every allocation at least the view's size is counted,
//! and the difference between the two runs is the copies the *view* cost. The
//! op's own working buffers appear in both runs and cancel.
//!
//! **Registry-driven, both ways.** The ops are `TypedOp::samples()` that read a
//! buffer (an op reading only contours is out by its `input_domains`), so a
//! new op is measured the day it is added. An op the census cannot run is listed in
//! [`EXEMPT`] with the reason, and an exemption for an op that does run, or that
//! no longer exists, fails. A view-caused copy must be listed in [`KNOWN`] with
//! the reason it is paid. An unlisted one fails, and so does a listed one that
//! no longer happens, so the table cannot go stale in either direction.
//!
//! Limits: the exact table ([`KNOWN`]) is u8 only (every dtype is held to its
//! op's declared memory effect instead), one base size, and the samples' own
//! parameters. An op whose copies depend on a parameter the sample does not
//! exercise is not seen through that parameter.

use polars::prelude::*;
use view_buffer::ops::{Domain, MemoryEffect};
use view_buffer::{DType, ViewBuffer};

use super::compiled::CompiledGraph;
use crate::catalog::TypedOp;

/// The base image the views are cut from: `[H, W, C]`.
const H: usize = 64;
const W: usize = 48;

/// The views, by name: the ops that make one from the base, and its shape.
///
/// `crop` and `vflip` keep each row's elements packed (a row stride wider
/// than, or the negative of, a row), `transpose` and `hflip` do not, and
/// `rows` (whole rows from an offset) is contiguous: the control, which no op
/// may pay for.
fn layouts(c: usize) -> [(&'static str, String, [usize; 3]); 5] {
    [
        (
            "crop",
            r#"{"op": "crop", "top": 4, "left": 4, "height": 56, "width": 40}"#.into(),
            [56, 40, c],
        ),
        ("vflip", r#"{"op": "flip", "axes": [0]}"#.into(), [H, W, c]),
        (
            "rows",
            r#"{"op": "crop", "top": 4, "left": 0, "height": 56, "width": 48}"#.into(),
            [56, W, c],
        ),
        (
            "transpose",
            r#"{"op": "transpose", "axes": [1, 0, 2]}"#.into(),
            [W, H, c],
        ),
        ("hflip", r#"{"op": "flip", "axes": [1]}"#.into(), [H, W, c]),
    ]
}

/// The layouts a [`KNOWN`] row counts, in its order. `rows` is not one of
/// them: it is contiguous, and every op must read it for free.
const COUNTED: [&str; 4] = ["crop", "vflip", "transpose", "hflip"];

/// An op that declares `RequiresContiguous`: the planner packs any input that
/// is not contiguous before the kernel runs (`materialize_if_needed`).
const PACKED_FIRST: &str =
    "declares RequiresContiguous, so the planner packs any non-contiguous input";

/// An op that reads packed rows (`RequiresDenseRows`, or `PacksOwnRows` for
/// the resizes' own row readers): a crop or a vertical flip is read in place,
/// a transpose or a horizontal flip, which has no packed rows, is not.
const PACKED_ROWS_ONLY: &str =
    "reads packed rows only; a transpose or horizontal flip has none and is packed";

/// View-caused copies an op is known to pay, per [`COUNTED`] layout, and why.
///
/// Each is a debt or a limit of what reads the input, not a target. Removing
/// a copy means changing its row here, and the census fails until you do.
const KNOWN: &[(&str, [usize; 4], &str)] = &[
    ("blur", [0, 0, 1, 1], PACKED_ROWS_ONLY),
    ("canny", [0, 0, 1, 1], PACKED_ROWS_ONLY),
    ("dilate", [0, 0, 1, 1], PACKED_ROWS_ONLY),
    ("distance_transform", [0, 0, 1, 1], PACKED_ROWS_ONLY),
    ("erode", [0, 0, 1, 1], PACKED_ROWS_ONLY),
    ("extract_contours", [1, 1, 1, 1], PACKED_FIRST),
    ("histogram", [1, 1, 1, 1], PACKED_FIRST),
    ("morphology_gradient", [0, 0, 1, 1], PACKED_ROWS_ONLY),
    ("pad", [0, 0, 1, 1], PACKED_ROWS_ONLY),
    ("crop_pad", [0, 0, 1, 1], PACKED_ROWS_ONLY),
    ("pad_to_size", [0, 0, 1, 1], PACKED_ROWS_ONLY),
    ("perceptual_hash", [1, 1, 1, 1], PACKED_FIRST),
    ("block_reduce", [1, 1, 1, 1], PACKED_FIRST),
    ("rank_filter", [0, 0, 1, 1], PACKED_ROWS_ONLY),
    ("reduce", [1, 1, 1, 1], PACKED_FIRST),
    ("reduce_argmax", [1, 1, 1, 1], PACKED_FIRST),
    ("reduce_argmin", [1, 1, 1, 1], PACKED_FIRST),
    ("reduce_popcount", [1, 1, 1, 1], PACKED_FIRST),
    ("rotate", [1, 1, 1, 1], PACKED_FIRST),
    ("rotate_and_scale", [1, 1, 1, 1], PACKED_FIRST),
    ("warp_affine", [1, 1, 1, 1], PACKED_FIRST),
    ("letterbox", [0, 0, 1, 1], PACKED_ROWS_ONLY),
    ("resize", [0, 0, 1, 1], PACKED_ROWS_ONLY),
    (
        "resize_like",
        [1, 1, 1, 1],
        "the census resizes the image to its own size: the image itself, for \
         no copy, or packed when it is a view",
    ),
    ("resize_max", [0, 0, 1, 1], PACKED_ROWS_ONLY),
    ("resize_min", [0, 0, 1, 1], PACKED_ROWS_ONLY),
    ("resize_scale", [0, 0, 1, 1], PACKED_ROWS_ONLY),
    ("resize_to_height", [0, 0, 1, 1], PACKED_ROWS_ONLY),
    ("resize_to_width", [0, 0, 1, 1], PACKED_ROWS_ONLY),
];

/// Catalogue ops the census does not run, and why.
const EXEMPT: &[(&str, &str)] = &[
    (
        "assert_shape",
        "its sample asserts a [8, ?, 2] shape no census input has; it moves no data",
    ),
    (
        "reshape",
        "its sample reshapes to 4 elements, which no census input holds",
    ),
    (
        "channel_merge",
        "its sample merges nodes n0 and n1, and the census builds one viewed node",
    ),
    (
        "label_reduce",
        "it reads a second input column (the labels), which the census does not supply",
    ),
    (
        "crops",
        "it reads a second input column (the regions), which the census does not supply",
    ),
    (
        "apply_lut",
        "its sample is a two-row palette and the census images hold values up \
         to 250; view-buffer's copy_counts.rs pins what a view costs it",
    ),
];

/// A `dtype` blob of `shape` with a recognisable pattern.
fn blob(shape: [usize; 3], dtype: DType) -> Series {
    let n = shape.iter().product::<usize>();
    let data: Vec<u8> = (0..n).map(|i| (i * 31 % 251) as u8).collect();
    let blob = ViewBuffer::from_vec_with_shape(data, shape.to_vec())
        .cast(dtype)
        .to_blob();
    Series::new("b".into(), std::slice::from_ref(&blob))
}

/// The graph running `op` after the `prefix` view ops, into `sink`. A binary
/// op (one reading node `n0`) reads the viewed node as both operands.
fn graph(op: &str, prefix: &str, sink: &str, dtype: DType) -> String {
    let source = format!(r#"{{"format": "blob", "dtype": "{}"}}"#, dtype.short_name());
    if op.contains(r#""n0""#) {
        format!(
            r#"{{"version": 2, "nodes": {{"n0": {{"input": {{"decode": {{"column": 0, "source": {source}}}}}, "ops": [{prefix}]}},
                 "n1": {{"input": {{"node": "n0"}}, "ops": [{op}]}}}},
               "outputs": {{"_output": {{"node": "n1", "sink": {sink}}}}}}}"#
        )
    } else {
        let ops = if prefix.is_empty() {
            op.to_string()
        } else {
            format!("{prefix}, {op}")
        };
        format!(
            r#"{{"version": 2, "nodes": {{"n0": {{"input": {{"decode": {{"column": 0, "source": {source}}}}}, "ops": [{ops}]}}}},
               "outputs": {{"_output": {{"node": "n0", "sink": {sink}}}}}}}"#
        )
    }
}

/// Allocations of at least `threshold` bytes one row of `graph` makes, or
/// why it did not run. The row runs inline, on this thread.
fn copies(graph: &str, input: &Series, threshold: usize) -> Result<usize, String> {
    let compiled = CompiledGraph::compile_json(graph).map_err(|e| e.to_string())?;
    let (out, count) = crate::test_alloc::large_allocations(threshold, || {
        compiled.execute_without_credentials(std::slice::from_ref(input))
    });
    match out {
        Ok(s) if s.null_count() == 0 => Ok(count),
        Ok(_) => Err("a null row".into()),
        Err(e) => Err(e.to_string()),
    }
}

/// Allocations of at least this many bytes are counted for a view of
/// `shape`: one byte per element, whatever the dtype, so a copy made after a
/// narrowing conversion (a u8 working copy of an f32 view) is counted too.
fn threshold(shape: [usize; 3]) -> usize {
    shape.iter().product()
}

/// How an op fared on a contiguous input of a dtype.
enum Run {
    /// It ran, with this channel count and sink.
    Ran(usize, &'static str),
    /// Every channel count and sink was refused; the last refusal.
    Refused(String),
    /// The engine panicked: a bug, never a refusal.
    Panicked(String),
}

/// The sink and channel count an op runs with: three channels unless it only
/// takes one, and the tensor sink unless its output is not a buffer.
fn runnable(op: &str, dtype: DType) -> Run {
    let mut refusal = String::new();
    for c in [3, 1] {
        // The tensor sink, or (`null`) the output's own type.
        for sink in [r#"{"format": "tensor"}"#, "null"] {
            let shape = [H, W, c];
            match copies(
                &graph(op, "", sink, dtype),
                &blob(shape, dtype),
                threshold(shape),
            ) {
                Ok(_) => return Run::Ran(c, sink),
                Err(e) if e.contains("the engine panicked") => return Run::Panicked(e),
                Err(e) => refusal = e,
            }
        }
    }
    Run::Refused(refusal)
}

/// A census of one dtype: each op's view-caused copies per layout, the ops
/// that ran, the ops refused (with why) and the ops that panicked.
struct Census {
    measured: Vec<(String, &'static str, usize)>,
    ran: Vec<String>,
    refused: Vec<(String, String)>,
    panicked: Vec<(String, String)>,
}

/// The catalogue's samples a view can reach: those whose step consumes a
/// buffer. An op reading only contours (or other non-buffer domains) is out
/// of the census by its contract (`GraphStep::input_domains`), not by a
/// hand-written exemption.
fn buffer_samples() -> Vec<TypedOp> {
    TypedOp::samples()
        .into_iter()
        .filter(|s| s.input_domains().contains(&Domain::Buffer))
        .collect()
}

/// Every op's view-caused copies per layout on `dtype` input.
fn census(dtype: DType) -> Census {
    let mut census = Census {
        measured: Vec::new(),
        ran: Vec::new(),
        refused: Vec::new(),
        panicked: Vec::new(),
    };
    for sample in buffer_samples() {
        let name = sample.name().to_string();
        let op = serde_json::to_string(&sample).unwrap();
        let (c, sink) = match runnable(&op, dtype) {
            Run::Ran(c, sink) => (c, sink),
            Run::Refused(why) => {
                census.refused.push((name, why));
                continue;
            }
            Run::Panicked(why) => {
                census.panicked.push((name, why));
                continue;
            }
        };
        census.ran.push(name.clone());
        let base = blob([H, W, c], dtype);
        for (layout, prefix, shape) in layouts(c) {
            let threshold = threshold(shape);
            let viewed = copies(&graph(&op, &prefix, sink, dtype), &base, threshold)
                .unwrap_or_else(|e| panic!("{name} on a {layout} view: {e}"));
            let dense = copies(&graph(&op, "", sink, dtype), &blob(shape, dtype), threshold)
                .unwrap_or_else(|e| panic!("{name} on a contiguous {shape:?}: {e}"));
            census
                .measured
                .push((name.clone(), layout, viewed.saturating_sub(dense)));
        }
    }
    census
}

#[test]
fn a_view_costs_each_op_only_its_known_copies() {
    let Census {
        measured,
        ran,
        panicked,
        ..
    } = census(DType::U8);
    assert!(
        ran.len() > 40,
        "only {} ops ran; the census is not measuring the catalogue",
        ran.len()
    );

    let mut problems: Vec<String> = panicked
        .iter()
        .map(|(op, why)| format!("{op} panicked on u8: {why}"))
        .collect();
    for (op, layout, extra) in &measured {
        let known = match COUNTED.iter().position(|l| l == layout) {
            None => 0,
            Some(i) => KNOWN.iter().find(|(o, _, _)| o == op).map_or(0, |k| k.1[i]),
        };
        if *extra != known {
            problems.push(format!(
                "{op} on a {layout} view: {extra} extra copies, KNOWN says {known}"
            ));
        }
    }
    for (op, copies, why) in KNOWN {
        assert!(why.len() > 20, "{op}: a KNOWN row needs its reason");
        if copies.iter().all(|&c| c == 0) {
            problems.push(format!("KNOWN lists {op} with no copies; drop the row"));
        }
        if !ran.iter().any(|o| o == op) {
            problems.push(format!("KNOWN lists {op}, which the census did not run"));
        }
    }
    let names: Vec<String> = buffer_samples()
        .iter()
        .map(|s| s.name().to_string())
        .collect();
    for name in &names {
        let exempt = EXEMPT.iter().any(|(e, _)| e == name);
        match (ran.contains(name), exempt) {
            (false, false) => problems.push(format!("{name} did not run and is not EXEMPT")),
            (true, true) => problems.push(format!("{name} is EXEMPT but runs; measure it")),
            _ => {}
        }
    }
    for (name, why) in EXEMPT {
        assert!(why.len() > 20, "{name}: an exemption needs its reason");
        if !names.iter().any(|n| n == name) {
            problems.push(format!(
                "EXEMPT lists {name}, which is not a catalogue op that reads a buffer"
            ));
        }
    }
    assert!(problems.is_empty(), "\n{}", problems.join("\n"));
}

/// An image without a pixel costs no op memory, however many rows or columns it
/// says it has: a VIEW blob of 100 bytes can say 2^60, and an allocation that fails
/// ends the process.
///
/// Every op that a view can reach runs on such images. None may make an allocation
/// of as much as a byte a row or column, unless what comes out has that size (a
/// `pad`, or the sum of each row).
#[test]
fn an_image_of_nothing_costs_no_op_memory() {
    const MANY: usize = 1 << 20;
    let mut ran = std::collections::BTreeSet::new();
    let mut problems = Vec::new();
    for sample in buffer_samples() {
        let op = serde_json::to_string(&sample).unwrap();
        for c in [3, 1] {
            for shape in [[MANY, 0, c], [0, MANY, c], [MANY, 4, 0]] {
                for (sink, dtype) in [
                    (r#"{"format": "blob"}"#, DType::U8),
                    (r#"{"format": "blob"}"#, DType::F32),
                    ("null", DType::U8),
                ] {
                    let graph = graph(&op, "", sink, dtype);
                    let Ok(compiled) = CompiledGraph::compile_json(&graph) else {
                        continue;
                    };
                    let input = blob(shape, dtype);
                    let (out, count) = crate::test_alloc::large_allocations(MANY, || {
                        compiled.execute_without_credentials(std::slice::from_ref(&input))
                    });
                    match out {
                        Ok(out) if out.estimated_size() < MANY => {
                            ran.insert(sample.name().to_string());
                            if count > 0 {
                                problems.push(format!("{op} on {shape:?} of {dtype:?}: {count}"));
                            }
                        }
                        Err(e) if e.to_string().contains("panicked") => {
                            problems.push(format!("{op} on {shape:?} of {dtype:?}: {e}"));
                        }
                        _ => {}
                    }
                }
            }
        }
    }
    assert!(ran.len() > 40, "only {} ops ran: {ran:?}", ran.len());
    assert!(problems.is_empty(), "\n{}", problems.join("\n"));
}

/// Ops that declare no [`MemoryEffect`] (graph ops other than the binary
/// ones, which run outside the engine's planner), so only [`KNOWN`] holds
/// their copies, and on u8 only. Listing one is checked both ways, like
/// [`EXEMPT`].
const UNDECLARED: &[(&str, &str)] = &[
    (
        "apply_mask",
        "a graph op run by the executor itself; KNOWN holds its u8 copies",
    ),
    (
        "resize_like",
        "a graph op run by the executor, which resizes through the engine",
    ),
    (
        "normalize_percentile_masked",
        "a graph op run by the executor itself: a masked_select, then the window kernel",
    ),
    (
        "masked_select",
        "a graph op run by the executor itself, gathering the masked values once",
    ),
    (
        "reduce_masked",
        "a graph op run by the executor itself, reading both inputs as f64",
    ),
    (
        "extract_shape",
        "a graph op reading only the shape; KNOWN would list any copy",
    ),
];

/// Whether an op declaring `effect` may pay a view-caused copy on `layout`,
/// and whether it must: nothing on a layout it reads in place, at least one
/// on a layout it packs. `(may, must)`.
fn bounds(effect: MemoryEffect, layout: &str) -> (bool, bool) {
    let dense_rows = matches!(layout, "crop" | "vflip");
    match effect {
        MemoryEffect::View | MemoryEffect::StridePreserving => (false, false),
        MemoryEffect::RequiresDenseRows | MemoryEffect::PacksOwnRows => (!dense_rows, !dense_rows),
        MemoryEffect::RequiresContiguous | MemoryEffect::ViewOfContiguous => (true, true),
    }
}

/// An op's `memory_effect` is its account of which input layouts cost it a
/// copy. Held on every dtype an op accepts, since a kernel's paths split by
/// dtype (resize takes fast_image_resize for u8/u16/f32, a cast for i8/i16,
/// an f64 resampler for the rest):
///
/// - on every dtype, an op pays no copy on a layout its declaration reads in
///   place (`StridePreserving` on a kernel that packs a crop fails);
/// - on u8, it also pays one where its declaration packs (`StridePreserving`
///   on a kernel that packs a transpose fails). Only on u8, because a dtype
///   path may read a layout in place that the declaration allows it to pack.
///
/// Who makes a copy (`RequiresDenseRows` vs `PacksOwnRows`) is the same count
/// either way, so this cannot tell those two apart.
#[test]
fn each_op_pays_the_copies_its_memory_effect_declares() {
    let samples = buffer_samples();
    let mut problems = Vec::new();
    let mut undeclared = Vec::new();
    let ran_u8 = census(DType::U8).ran;
    for &dtype in DType::ALL {
        let Census {
            measured,
            ran,
            refused,
            panicked,
        } = census(dtype);
        for (op, why) in &panicked {
            problems.push(format!("{op} panicked on {}: {why}", dtype.short_name()));
        }
        let mut compared = 0;
        for sample in &samples {
            let name = sample.name();
            if !ran.iter().any(|r| r == name) {
                // An op that runs on u8 and whose contract accepts this dtype
                // must run on it too: a failure here is a bug, not a refusal.
                let accepts = sample
                    .declared_input_dtypes()
                    .is_some_and(|accepted| accepted.accepts(dtype));
                let panicked_here = panicked.iter().any(|(o, _)| o == name);
                if accepts && !panicked_here && ran_u8.iter().any(|r| r == name) {
                    let why = refused.iter().find(|(o, _)| o == name).map_or("", |r| &r.1);
                    problems.push(format!(
                        "{name} accepts {} but did not run on it: {why}",
                        dtype.short_name()
                    ));
                }
                continue;
            }
            let Some(effect) = sample.declared_memory_effect() else {
                if !undeclared.contains(&name) {
                    undeclared.push(name);
                }
                continue;
            };
            for (op, layout, extra) in &measured {
                if op != name || !COUNTED.contains(layout) {
                    continue;
                }
                compared += 1;
                let (may, must) = bounds(effect, layout);
                let paid = *extra > 0;
                if (paid && !may) || (dtype == DType::U8 && must && !paid) {
                    problems.push(format!(
                        "{name} declares {effect:?} but pays {extra} copies on a {} {layout} view",
                        dtype.short_name()
                    ));
                }
                // No dtype pays more than the u8 count KNOWN holds exactly.
                let i = COUNTED
                    .iter()
                    .position(|l| l == layout)
                    .expect("a counted layout");
                let known = KNOWN
                    .iter()
                    .find(|(o, _, _)| *o == name)
                    .map_or(0, |k| k.1[i]);
                if *extra > known {
                    problems.push(format!(
                        "{name} pays {extra} copies on a {} {layout} view, {known} on u8",
                        dtype.short_name()
                    ));
                }
            }
        }
        // Every dtype some ops accept: a census that compared nothing is a
        // census that stopped measuring, not a pass.
        assert!(
            compared >= 4 * 10,
            "{} compared only {compared} (op, layout) pairs",
            dtype.short_name()
        );
    }
    for name in &undeclared {
        if !UNDECLARED.iter().any(|(u, _)| u == name) {
            problems.push(format!(
                "{name} declares no memory effect and is not UNDECLARED"
            ));
        }
    }
    for (name, why) in UNDECLARED {
        assert!(why.len() > 20, "{name}: an UNDECLARED row needs its reason");
        if !undeclared.contains(name) {
            problems.push(format!(
                "UNDECLARED lists {name}, which declares an effect or never ran"
            ));
        }
    }
    assert!(problems.is_empty(), "\n{}", problems.join("\n"));
}
