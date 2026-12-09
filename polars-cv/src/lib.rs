//! The plugin crate root: the one `#[pymodule]` (`_lib`), the `vb_graph`
//! expression function with its plan-time dtype inference, and the catalogue
//! and check FFI the Python builder reads.
//!
//! The `#[pymodule]` registers every class and function the Python side sees,
//! wherever it is defined (`Plan`/`PlanState` in `plan.rs`, `pass_catalog` in
//! `passes.rs`, `ArrowBytes`/`binary_rows` in `output.rs`).
//!
//! This crate provides expression functions for applying image and array
//! processing pipelines to Polars DataFrame columns, powered by view-buffer.

mod allocator;
mod catalog;
mod cloud;
mod cloud_auth;
mod execute;
mod ext_types;
mod fetch;
mod formats;
mod graph;
mod image_metadata;
mod namespaces;
mod naming;
mod output;
mod params;
mod passes;
mod plan;
mod read_bytes;
mod row_ref;
mod row_split;
mod wire;
// The build script's source hash, included as the same file `build.rs` runs so
// its unit test checks that function, not a copy.
#[cfg(test)]
#[path = "../source_hash.rs"]
mod source_hash;
#[cfg(test)]
mod source_hash_fixture;
#[cfg(test)]
mod test_alloc;

use polars::prelude::*;
use pyo3::prelude::*;
use pyo3_polars::derive::polars_expr;

use crate::passes::pass_catalog;
use crate::plan::{_plan_from_json, _plan_state_from_json};
use serde::Deserialize;

/// Python module entry point for maturin.
/// The module name `_lib` must match pyproject.toml's `module-name = "polars_cv._lib"`.
#[pymodule]
#[pyo3(name = "_lib")]
fn polars_cv_lib(_py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    // Baked in at compile time so a stale extension is detectable. The install is
    // editable, so the Python sources are always the working tree's while this
    // extension stays at its last `maturin develop`; `polars_cv.build_info()`
    // compares the two.
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    // A content hash of both crates' sources, from `build.rs`. The version
    // above cannot detect staleness *within* a release cycle -- it is the same
    // literal until the next bump, which is the whole window the check exists
    // for. This moves whenever the built artifact could differ.
    m.add("__source_hash__", env!("POLARS_CV_SOURCE_HASH"))?;
    // Whether this extension is an unoptimised (debug) build. The benchmark
    // harness refuses one: its numbers look plausible and measure nothing.
    m.add("__debug_assertions__", cfg!(debug_assertions))?;
    // The Cargo profile it was built with (`debug`, `release`, `benchmark`):
    // benchmark results from two different profiles must not be compared.
    m.add("__build_profile__", env!("POLARS_CV_BUILD_PROFILE"))?;
    // The allocator the plugin's allocations actually go to.
    m.add("__allocator__", allocator::allocator_name())?;
    m.add_class::<plan::State>()?;
    m.add_class::<plan::Plan>()?;
    m.add_function(wrap_pyfunction!(_plan_from_json, m)?)?;
    m.add_function(wrap_pyfunction!(_plan_state_from_json, m)?)?;
    m.add_function(wrap_pyfunction!(pass_catalog, m)?)?;
    m.add_function(wrap_pyfunction!(op_catalog, m)?)?;
    m.add_function(wrap_pyfunction!(io_catalog, m)?)?;
    m.add_function(wrap_pyfunction!(enum_catalog, m)?)?;
    m.add_function(wrap_pyfunction!(_check_cloud_access, m)?)?;
    m.add_function(wrap_pyfunction!(_this_repr, m)?)?;
    m.add_function(wrap_pyfunction!(check_graph, m)?)?;
    m.add_function(wrap_pyfunction!(explain_graph, m)?)?;
    m.add_function(wrap_pyfunction!(_share_graph, m)?)?;
    m.add_function(wrap_pyfunction!(_optimize_nodes, m)?)?;
    m.add_function(wrap_pyfunction!(describe_graph, m)?)?;
    m.add_function(wrap_pyfunction!(check_geom_call, m)?)?;
    m.add_function(wrap_pyfunction!(geom_catalog, m)?)?;
    m.add_function(wrap_pyfunction!(point_schema, m)?)?;
    m.add_function(wrap_pyfunction!(contour_schema, m)?)?;
    m.add_function(wrap_pyfunction!(bbox_schema, m)?)?;
    m.add_function(wrap_pyfunction!(extension_types, m)?)?;
    m.add_class::<output::ArrowBytes>()?;
    m.add_function(wrap_pyfunction!(output::binary_rows, m)?)?;
    m.add_function(wrap_pyfunction!(_last_split_workers, m)?)?;
    m.add_function(wrap_pyfunction!(set_row_parallelism, m)?)?;
    m.add_function(wrap_pyfunction!(row_parallelism, m)?)?;
    m.add_function(wrap_pyfunction!(_take_max_split_rows, m)?)?;
    m.add_function(wrap_pyfunction!(_last_fetch_peak_resident, m)?)?;
    Ok(())
}

/// Turn the plugin's row splitting on or off process-wide; returns the
/// previous setting (`row_split::ENABLED`).
#[pyfunction]
fn set_row_parallelism(enabled: bool) -> bool {
    row_split::set_enabled(enabled)
}

/// Whether plugin calls split their rows over the plugin's pool.
#[pyfunction]
fn row_parallelism() -> bool {
    row_split::enabled()
}

/// How many workers ran the rows of the most recent split call (the calling
/// thread and each pool thread that helped): lets a Python test check a
/// call's parallelism at the user-facing entry point
/// (`row_split::LAST_SPLIT_WORKERS`).
#[pyfunction]
fn _last_split_workers() -> usize {
    row_split::last_split_workers()
}

/// The most rows one plugin call ran since this was last read (and reset):
/// the largest morsel the streaming engine handed the plugin.
#[pyfunction]
fn _take_max_split_rows() -> usize {
    row_split::take_max_split_rows()
}

/// The most fetched remote bodies the most recent fetching call held at once
/// (`fetch`): lets a Python test bound a call's memory at the user-facing
/// entry point.
#[pyfunction]
fn _last_fetch_peak_resident() -> usize {
    fetch::last_peak_resident()
}

// ============================================================================
// Contract introspection (single-authority bridge for the Python schema layer)
// ============================================================================

/// A planner error (a plain message, so the planning core needs no
/// interpreter) as the `ValueError` Python sees.
pub(crate) fn py_value_error(msg: String) -> PyErr {
    pyo3::exceptions::PyValueError::new_err(msg)
}

/// The field names of the `{x, y}` point struct the geometry surfaces publish.
///
/// A runtime accessor plus a Python parity test, rather than a generated module. That
/// keeps `polars_cv.geometry` importable with no compiled extension present,
/// which a generated file would also do but at the cost of a generator and a
/// regenerate-and-diff guard for two field names.
///
/// Read by `test_point_schema_matches_the_rust_declaration`, which holds
/// `geometry.schemas.POINT_SCHEMA` to this in both directions. Without that
/// test this accessor is decoration — Python would still carry its own
/// spelling and the two could drift apart unnoticed.
#[pyfunction]
fn point_schema() -> Vec<String> {
    crate::namespaces::schema::POINT_FIELD_NAMES
        .iter()
        .map(|s| (*s).to_string())
        .collect()
}

/// The contour `{exterior, holes, is_closed}` field names, in wire order.
///
/// The sibling of [`point_schema`] for contours: read by
/// `test_contour_schema_matches_the_rust_declaration`, which holds
/// `geometry.schemas.CONTOUR_SCHEMA` to `namespaces::schema::CONTOUR_FIELD_NAMES` in
/// both directions.
#[pyfunction]
fn contour_schema() -> Vec<String> {
    crate::namespaces::schema::CONTOUR_FIELD_NAMES
        .iter()
        .map(|s| (*s).to_string())
        .collect()
}

/// The bbox `{x, y, width, height}` field names, in wire order.
///
/// The sibling of [`point_schema`] for bounding boxes: read by
/// `test_bbox_schema_matches_the_rust_declaration`, which holds
/// `geometry.schemas.BBOX_SCHEMA` to `namespaces::schema::BBOX_FIELD_NAMES` in both
/// directions.
#[pyfunction]
fn bbox_schema() -> Vec<String> {
    crate::namespaces::schema::BBOX_FIELD_NAMES
        .iter()
        .map(|s| (*s).to_string())
        .collect()
}

/// Every polars-cv extension type as `(name, empty storage Series)`, in
/// [`ext_types::ExtType::ALL`] order.
///
/// Read by `test_python_types_match_the_rust_declaration`, which holds
/// `polars_cv.extension_types.EXTENSION_TYPES` to this in both directions. The
/// storage crosses as a zero-length Series rather than field names so the whole
/// dtype — nesting, element types, field order — is compared, not just the
/// top-level names `point_schema` and its siblings publish.
#[pyfunction]
fn extension_types() -> Vec<(&'static str, pyo3_polars::PySeries)> {
    ext_types::ExtType::ALL
        .iter()
        .map(|t| {
            let empty = Series::new_empty(PlSmallStr::from_static(t.name()), &t.storage());
            (t.name(), pyo3_polars::PySeries(empty))
        })
        .collect()
}

/// The typed op catalogue as JSON: every typed op's name, Python method name,
/// visibility, docs and fields. The same text is committed as
/// `tests/golden/op_catalog.json`, which `scripts/gen_ops.py` reads; Python
/// tests compare the two so a stale commit cannot pass against a newer build.
#[pyfunction]
fn op_catalog() -> String {
    crate::catalog::catalog_json()
}

/// The geometry accessor catalogue as JSON (`tests/golden/geom_catalog.json`):
/// every `.contour`/`.point`/`.bbox` function's definition, which
/// `scripts/gen_ops.py` generates the accessor methods from.
#[pyfunction]
fn geom_catalog() -> String {
    namespaces::fns::geom_catalog_json()
}

/// The source/sink catalogue as JSON (`tests/golden/io_catalog.json`): every
/// format and the fields it reads, which `scripts/gen_ops.py` generates
/// `SourceFormat`/`SinkFormat` from.
#[pyfunction]
fn io_catalog() -> String {
    crate::formats::io_catalog_json()
}

/// The enum catalogue as JSON (`tests/golden/enum_catalog.json`): every
/// registered enum's name, doc and spellings, which `scripts/gen_ops.py`
/// generates the Python enum classes from.
#[pyfunction]
fn enum_catalog() -> String {
    crate::naming::enum_catalog_json()
}

/// Resolve and exercise the credential a read of `path` would use
/// (`polars_cv.check_cloud_access`): `{backend, credential_source, status,
/// error}`. A credential failure is reported, not raised, so the Python side
/// can raise it with the credential named; a malformed path or option raises
/// `ValueError`.
#[pyfunction]
#[pyo3(signature = (path, options=None))]
fn _check_cloud_access(
    py: Python<'_>,
    path: &str,
    options: Option<std::collections::HashMap<String, String>>,
) -> PyResult<std::collections::HashMap<&'static str, Option<String>>> {
    let options = options
        .map(|m| cloud::CloudOptions::from_map(&m))
        .transpose()
        .map_err(pyo3::exceptions::PyValueError::new_err)?;
    let report = py
        .detach(|| cloud::check_access(path, options.as_ref()))
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
    Ok([
        ("backend", Some(report.backend)),
        ("credential_source", Some(report.credential_source)),
        ("status", Some(report.access.status().to_string())),
        (
            "error",
            match report.access {
                cloud::Access::Error(e) => Some(e),
                cloud::Access::Ok | cloud::Access::NotFound => None,
            },
        ),
    ]
    .into_iter()
    .collect())
}

/// A `this` expression's text, from its wire tree (JSON): the engine's
/// `Display`, which errors quote, is also Python's `repr`, so there is one
/// renderer.
#[pyfunction]
fn _this_repr(tree_json: &str) -> PyResult<String> {
    let tree: serde_json::Value = wire::from_str(tree_json).map_err(py_value_error)?;
    view_buffer::mode::ThisExpr::from_json(&tree)
        .map(|expr| expr.to_string())
        .map_err(pyo3::exceptions::PyValueError::new_err)
}

// ============================================================================
// Graph Execution
// ============================================================================

/// Kwargs for the graph-based pipeline function.
///
/// Closed: a kwarg Python emits and Rust does not declare is a drift bug, and
/// this is the outermost struct of the plugin boundary.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GraphKwargs {
    /// JSON-serialized pipeline graph specification. Expression parameters
    /// in it are positional slots into the call's input series.
    pub graph_json: String,
}

/// Shared implementation for graph execution.
///
/// Handles both single-output and multi-output graphs uniformly. The compiled
/// form of the graph (parsed spec, topological order, slot-bound params,
/// pre-resolved static ops) is fetched from the process-wide cache, so under
/// the streaming engine repeated per-morsel invocations skip re-compilation.
/// Everything data-dependent ("auto" dtype resolution, per-row decode/params)
/// happens inside `CompiledGraph::execute` per call.
fn execute_graph(inputs: &[Series], kwargs: &GraphKwargs) -> PolarsResult<Series> {
    let (compiled, credentials) = crate::graph::get_or_compile(&kwargs.graph_json)?;
    compiled.execute(inputs, &credentials)
}

/// Unified pipeline graph execution for single output.
///
/// This function handles single-output graph execution using the unified
/// graph format. Returns appropriately typed column based on domain/dtype.
///
/// Use this when you know the graph has only one output ("_output" key).
#[polars_expr(output_type_func_with_kwargs=unified_output_dtype)]
fn vb_graph(inputs: &[Series], kwargs: GraphKwargs) -> PolarsResult<Series> {
    execute_graph(inputs, &kwargs)
}

/// Validate a graph the way the plugin will load it, so `.sink()` raises where
/// it is written rather than at `collect()`: compile it (structure, ops,
/// planning) and resolve every output's `(domain, sink)` pair and schema.
///
/// A fact an output leaves unknown only because a root that takes it from
/// its column (element type, rank and, for a fixed-size `Array` column,
/// sizes) has not seen that column is left to the column
/// (`compiled::column_facts_pending`): they
/// are decided when Polars plans the query, by the same code
/// (`decode::ColumnFacts`); everything else is checked here.
/// Refuse a geometry accessor call the plugin would refuse, as it is built:
/// its arguments parsed against the function's definition (`namespaces::fns`).
#[pyfunction]
fn check_geom_call(function: &str, args_json: &str) -> PyResult<()> {
    let args: serde_json::Value = wire::from_str(args_json).map_err(py_value_error)?;
    namespaces::fns::check_call(function, args).map_err(py_value_error)
}

#[pyfunction]
fn check_graph(graph_json: &str) -> PyResult<()> {
    let fail = |e: PolarsError| py_value_error(e.to_string());
    let (compiled, _) = crate::graph::get_or_compile(graph_json).map_err(fail)?;
    let graph = compiled.graph();
    let pending = crate::graph::compiled::column_facts_pending(graph).map_err(fail)?;
    for (alias, spec) in crate::graph::resolved_output_specs(graph, &[]).map_err(fail)? {
        let checked = match pending[&spec.node] {
            Some(facts) => crate::graph::encode::check_output_before_column(&spec, facts),
            None => crate::graph::dtype_for_output(&spec).map(|_| ()),
        };
        checked.map_err(|e| py_value_error(format!("output '{alias}': {e}")))?;
    }
    Ok(())
}

/// Common-subexpression elimination's decision for a graph as written
/// (`{"nodes": [[id, node], ...], "outputs": [id, ...]}`): the runs of
/// [`graph::share::share`], as JSON.
#[pyfunction]
fn _share_graph(written_json: &str) -> PyResult<String> {
    let written: crate::graph::share::Written =
        wire::from_str(written_json).map_err(py_value_error)?;
    let runs =
        crate::graph::share::share(&written.nodes, &written.outputs).map_err(py_value_error)?;
    Ok(serde_json::to_string(&runs).expect("runs serialize"))
}

/// A graph as written, with the named logical passes applied
/// ([`graph::optimize`]): `{"nodes": [[id, node], ...], "outputs": [id, ...]}`
/// in and out.
#[pyfunction]
fn _optimize_nodes(written_json: &str, passes: Vec<String>) -> PyResult<String> {
    use crate::graph::optimize::{optimize, Nodes, Passes};
    let written: crate::graph::share::Written =
        wire::from_str(written_json).map_err(py_value_error)?;
    let mut chosen = Passes::default();
    for name in &passes {
        match view_buffer::naming::lookup(crate::passes::LogicalPass::NAMED, name) {
            Some(pass) => chosen.node.push(pass),
            None if name == "common_subexpression_elimination" => chosen.share = true,
            None => return Err(py_value_error(format!("unknown pass {name:?}"))),
        }
    }
    let graph = Nodes {
        nodes: written.nodes,
        outputs: written.outputs,
    };
    let graph = optimize(graph, &chosen).map_err(py_value_error)?;
    let nodes: Vec<_> = graph
        .nodes
        .iter()
        .map(|(id, node)| {
            let ops: Vec<_> = node.ops.iter().map(crate::plan::wire).collect();
            serde_json::json!([id, {"input": crate::plan::wire(&node.input), "ops": ops}])
        })
        .collect();
    Ok(serde_json::json!({"nodes": nodes, "outputs": graph.outputs}).to_string())
}

/// The graph as text (`PipelineGraph.explain()`): the
/// [`Description`](crate::graph::explain::Description)'s `Display`.
/// `inputs[i]` names plugin input `i`.
#[pyfunction]
fn explain_graph(graph_json: &str, inputs: Vec<String>) -> PyResult<String> {
    crate::graph::explain::describe(graph_json, &inputs)
        .map(|d| d.to_string())
        .map_err(|e| py_value_error(e.to_string()))
}

/// The same description as JSON, which `PipelineGraph.show_graph()` draws.
#[pyfunction]
fn describe_graph(graph_json: &str, inputs: Vec<String>) -> PyResult<String> {
    let description = crate::graph::explain::describe(graph_json, &inputs)
        .map_err(|e| py_value_error(e.to_string()))?;
    Ok(serde_json::to_string(&description).expect("a description serializes"))
}

/// Whether `dtype` holds an `Array` with a zero-size dimension at any level.
fn has_zero_width_array(dtype: &DataType) -> bool {
    match dtype {
        DataType::Array(_, 0) => true,
        DataType::Array(inner, _) | DataType::List(inner) => has_zero_width_array(inner),
        DataType::Struct(fields) => fields.iter().any(|f| has_zero_width_array(f.dtype())),
        _ => false,
    }
}

/// Compute the output dtype for unified graph (single or multi-output).
///
/// This function receives kwargs and parses the graph JSON to determine
/// the exact output type based on domain and dtype information:
/// - Single output: Returns appropriate typed column (Binary, Float64, List, etc.)
/// - Multi-output: Returns Struct with appropriately typed fields
fn unified_output_dtype(input_fields: &[Field], kwargs: GraphKwargs) -> PolarsResult<Field> {
    // A zero-width `Array` loses its rows crossing into the plugin: polars'
    // FFI import (`FixedSizeListArray::try_from_ffi`) sets the length of an
    // array whose values are empty to 0 and then slices it to the real row
    // count, which panics. Refuse it at planning, before any data crosses.
    if let Some(f) = input_fields
        .iter()
        .find(|f| has_zero_width_array(f.dtype()))
    {
        polars_bail!(
            ComputeError: "column {:?} is {}, an Array with a zero-size dimension, which \
            cannot cross the plugin boundary (polars' FFI import drops its rows); filter \
            out the empty images first",
            f.name(), f.dtype()
        );
    }
    let name = if !input_fields.is_empty() {
        input_fields[0].name().clone()
    } else {
        PlSmallStr::from_static("output")
    };

    // The compiled graph is fetched from the same cache the execution path
    // uses, and `"auto"` sentinels are resolved by the same
    // `resolved_output_specs` — the planned and executed schema are computed
    // by exactly one piece of logic and cannot diverge.
    let (compiled, _) = crate::graph::get_or_compile(&kwargs.graph_json)?;
    let graph = compiled.graph();
    let resolved = crate::graph::resolved_output_specs(
        graph,
        &input_fields
            .iter()
            .map(|f| f.dtype().clone())
            .collect::<Vec<_>>(),
    )?;

    // The null_with_message error policy appends a reserved `_error` field,
    // which forces struct output even for single-output graphs. This mirrors
    // the execution path exactly (same compiled graph, same resolved specs).
    if !graph.returns_struct() {
        // Single output mode - return typed field based on domain/sink/dtype
        let (_, spec) = resolved
            .first()
            .ok_or_else(|| polars_err!(ComputeError: "Single output graph missing _output key"))?;
        let dtype = crate::graph::dtype_for_output(spec)?;
        Ok(Field::new(name, dtype))
    } else {
        // Multi-output mode - build Struct with typed fields (alias-sorted)
        let mut fields: Vec<Field> = Vec::with_capacity(resolved.len() + 1);
        for (alias, spec) in &resolved {
            let dtype = crate::graph::dtype_for_output(spec)?;
            fields.push(Field::new(PlSmallStr::from(alias.as_str()), dtype));
        }
        if graph.adds_error_field() {
            fields.push(Field::new(
                PlSmallStr::from_static(crate::graph::types::ERROR_FIELD),
                DataType::String,
            ));
        }

        Ok(Field::new(name, DataType::Struct(fields)))
    }
}
