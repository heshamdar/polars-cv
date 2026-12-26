//! Every image-sized allocation of typical pipelines, from the file to the
//! column: `tests/golden/copy_trail.md`.
//!
//! [`copy_census`](super::copy_census) counts what a *view* costs each op. This
//! follows whole pipelines instead: an allocation the size of the image is
//! either new pixels or a copy of some, and its call stack says which code made
//! it. Every place that makes one is listed in [`PLACES`] with what it is for, so
//! a new one fails here until somebody has said why it is needed.
//!
//! The table is for reading. `output` is what the pipeline is for; `layout`,
//! `format` and `codec` are the ones to question. After a change on purpose,
//! `POLARS_CV_BLESS=1 cargo test -p polars-cv copy_trail` rewrites it.
//!
//! Limits: one row a call, on the calling thread, after a first call that leaves
//! what a thread keeps for the next one. Memory of under a third of the image (one
//! of its three channels) is not seen, nor what Polars or NumPy does with the
//! column afterwards.

use std::fmt::Write as _;

use polars::prelude::*;
use view_buffer::{ChromaResolution, ImageAdapter, ViewBuffer};

use super::compiled::CompiledGraph;
use crate::test_alloc::{trail, Allocation};

/// The image, RGB in `u8`: large enough that a decoder's tables are not counted.
const H: usize = 384;
const W: usize = 512;

const GOLDEN: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/golden/copy_trail.md");

/// Where an allocation is made (its stage and module, or how those start), what kind
/// it is, and what for. The first that matches counts.
const PLACES: &[(&str, &str, &str)] = &[
    (
        "decode: ",
        "output",
        "the decoded pixels, and what the codec works in",
    ),
    (
        "step: core::buffer",
        "layout",
        "a flipped image, packed for an op that reads whole rows",
    ),
    ("step: ", "output", "the op's new pixels"),
    (
        "encode: core::buffer",
        "format",
        "a blob: its header and the pixels in one piece",
    ),
    (
        "encode: interop::tiff",
        "codec",
        "differences of neighbours, which compress better",
    ),
    (
        "encode: ",
        "codec",
        "what the encoder works in, and the file as it grows",
    ),
    (
        "column: ",
        "format",
        "the column, which holds all rows in one piece",
    ),
];

fn image() -> ViewBuffer {
    let value = |i: usize| (i / 3 % W + i / (W * 3)) as u8;
    let data: Vec<u8> = (0..H * W * 3).map(value).collect();
    ViewBuffer::from_vec_with_shape(data, vec![H, W, 3])
}

/// A column of one image as `source` has it, and the source's JSON.
fn column(source: &str) -> (Series, String) {
    let binary = |bytes: Vec<u8>| Series::new("a".into(), std::slice::from_ref(&bytes));
    let file = |format| binary(ImageAdapter::encode(&image(), format).unwrap());
    let nested = || {
        let flat = Series::new("a".into(), image().as_slice::<u8>());
        let shape = [1, H, W, 3].map(|n| ReshapeDimension::new(n as i64));
        flat.reshape_array(&shape).unwrap()
    };
    let list = |inner| DataType::List(Box::new(inner));
    let column = match source {
        "jpeg" => binary(ImageAdapter::encode_jpeg(&image(), 90, ChromaResolution::Half).unwrap()),
        "png" => file(image::ImageFormat::Png),
        "webp" => file(image::ImageFormat::WebP),
        "tiff" => binary(ImageAdapter::encode_tiff(&image()).unwrap()),
        "blob" => binary(image().to_blob()),
        "array" => nested(),
        "list" => nested().cast(&list(list(list(DataType::UInt8)))).unwrap(),
        other => panic!("no source {other}"),
    };
    let json = match source {
        "blob" | "array" | "list" => format!(r#"{{"format": "{source}", "dtype": "u8"}}"#),
        _ => r#"{"format": "image_bytes"}"#.to_string(),
    };
    (column, json)
}

/// The crates whose code a stack is followed through.
const CRATES: [&str; 7] = [
    "polars_cv",
    "view_buffer",
    "zune_jpeg",
    "png",
    "fdeflate",
    "image_webp",
    "fast_image_resize",
];

/// The module that a line of a stack is in (`kernels::blur`, or the name of a
/// crate that is not of this repository's own), if it is one of [`CRATES`].
fn module(line: &str) -> Option<String> {
    // `12: <view_buffer::core::buffer::ViewBuffer>::packed`
    let (_, function) = line.trim().split_once(": ")?;
    let path = function.trim_start_matches('<');
    let path = path
        .split(|c: char| !(c.is_alphanumeric() || "_:".contains(c)))
        .next()?;
    let mut parts = path.trim_end_matches(':').split("::");
    let name = parts.next().filter(|name| CRATES.contains(name))?;
    if !matches!(name, "polars_cv" | "view_buffer") {
        return Some(name.to_string());
    }
    // Down to the type, or without the function.
    let parts: Vec<&str> = parts.collect();
    let is_type = |part: &str| part.starts_with(char::is_uppercase);
    let end = parts.iter().position(|part| is_type(part));
    Some(parts[..end.unwrap_or(parts.len().saturating_sub(1))].join("::"))
}

/// `stage: module` of an allocation.
fn place(stack: &str) -> String {
    let stages = [
        ("column", "encode::ArrayValues>::"),
        ("column", "encode::build_series_from_spec"),
        ("encode", "encode::encode_node_output"),
        ("decode", "execute::decode_image_bytes"),
        ("step", ""),
    ];
    let (stage, _) = stages
        .iter()
        .find(|(_, called)| stack.contains(called))
        .unwrap();
    // What every kernel goes through says nothing.
    let shared = ["test_alloc", "core::dispatch", "core::map", "core::strided"];
    let mut modules = stack.lines().filter_map(module);
    let first = modules.find(|module| !shared.contains(&module.as_str()));
    format!("{stage}: {}", first.unwrap_or_else(|| "?".into()))
}

/// The pipelines: a name, the source, the ops and the sink.
fn pipelines() -> Vec<(String, &'static str, String, String)> {
    let normalise = r#"{"op": "cast", "dtype": "f32"}, {"op": "scale", "factor": 0.5}"#;
    let planes = r#"{"op": "transpose", "axes": [2, 0, 1]}"#;
    let blur = r#"{"op": "blur", "sigma": 1.0}"#;
    let flip = r#"{"op": "flip", "axes": [1]}"#;
    let tensor = r#"{"format": "tensor"}"#;
    let array = |shape: [usize; 3]| format!(r#"{{"format": "array", "shape": {shape:?}}}"#);
    let sink = |name: &str| match name {
        "array" => array([H, W, 3]),
        _ => format!(r#"{{"format": "{name}"}}"#),
    };
    let mut all = Vec::new();
    for source in ["jpeg", "png", "webp", "tiff", "blob", "array", "list"] {
        all.push((
            format!("{source} → tensor"),
            source,
            String::new(),
            tensor.into(),
        ));
    }
    for name in [
        "tensor", "array", "list", "blob", "png", "jpeg", "webp", "tiff",
    ] {
        let invert = r#"{"op": "invert"}"#.to_string();
        all.push((
            format!("blob → invert → {name}"),
            "blob",
            invert,
            sink(name),
        ));
    }
    let chw = format!("{normalise}, {planes}");
    for (name, sink) in [("array", array([3, H, W])), ("tensor", tensor.into())] {
        all.push((
            format!("jpeg → normalise → planes → {name}"),
            "jpeg",
            chw.clone(),
            sink,
        ));
    }
    all.push((
        "blob → planes → blob".into(),
        "blob",
        planes.into(),
        sink("blob"),
    ));
    for (name, ops) in [
        (
            "crop",
            r#"{"op": "crop", "top": 1, "left": 1, "height": 380, "width": 508}"#.into(),
        ),
        ("flip", flip.to_string()),
        (
            "resize",
            r#"{"op": "resize", "height": 380, "width": 500, "filter": "bilinear"}"#.into(),
        ),
        ("grayscale", r#"{"op": "grayscale"}"#.into()),
        ("blur", blur.into()),
        ("rotate", r#"{"op": "rotate", "angle": 30.0}"#.into()),
        ("flip → blur", format!("{flip}, {blur}")),
        (
            "flip → rotate",
            format!(r#"{flip}, {{"op": "rotate", "angle": 30.0}}"#),
        ),
        ("blur → normalise", format!("{blur}, {normalise}")),
        (
            "normalise → invert",
            format!(r#"{normalise}, {{"op": "invert"}}"#),
        ),
        (
            "erode → dilate",
            r#"{"op": "erode", "ksize": 3}, {"op": "dilate", "ksize": 3}"#.into(),
        ),
    ] {
        all.push((
            format!("jpeg → {name} → tensor"),
            "jpeg",
            ops,
            tensor.into(),
        ));
    }
    all
}

#[test]
fn every_large_allocation_is_accounted_for() {
    let mut table = String::from(
        "| Pipeline | Memory, in images | Made in | Kind | For |\n|---|---:|---|---|---|\n",
    );
    let mut unknown = Vec::new();
    for (name, source, ops, sink) in pipelines() {
        let (column, source) = column(source);
        let graph = format!(
            r#"{{"version": 2, "nodes": {{"n0": {{"input": {{"decode": {{"column": 0, "source": {source}}}}},
               "ops": [{ops}]}}}}, "outputs": {{"_output": {{"node": "n0", "sink": {sink}}}}}}}"#
        );
        let compiled =
            CompiledGraph::compile_json(&graph).unwrap_or_else(|e| panic!("{name}: {e}"));
        let run = || compiled.execute_without_credentials(std::slice::from_ref(&column));
        let _warm = run().unwrap_or_else(|e| panic!("{name}: {e}"));
        let (_, made) = trail(H * W, run);
        if made.is_empty() {
            writeln!(table, "| {name} | 0 | | | |").unwrap();
        }
        for Allocation { bytes, stack } in made {
            let place = place(&stack);
            let known = PLACES.iter().find(|(prefix, ..)| place.starts_with(prefix));
            let Some((_, kind, what)) = known else {
                unknown.push(format!("{name}: {place}\n{stack}"));
                continue;
            };
            let images = bytes as f64 / (H * W * 3) as f64;
            writeln!(
                table,
                "| {name} | {images:.2} | {place} | {kind} | {what} |"
            )
            .unwrap();
        }
    }
    assert!(unknown.is_empty(), "not in PLACES:\n{}", unknown.join("\n"));
    if std::env::var_os("POLARS_CV_BLESS").is_some() {
        std::fs::write(GOLDEN, &table).unwrap();
    }
    // Decoders and kernels differ by processor, and so do their modules.
    if cfg!(all(target_vendor = "apple", target_arch = "aarch64")) {
        assert_eq!(
            table,
            std::fs::read_to_string(GOLDEN).unwrap_or_default(),
            "tests/golden/copy_trail.md is stale: look at what changed, then rewrite it \
             with POLARS_CV_BLESS=1 cargo test -p polars-cv copy_trail"
        );
    }
}
