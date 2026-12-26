//! Running a compiled graph over one call's columns: the row loop, each
//! node's steps (fused engine segments and their per-layout plan cache).

use polars::prelude::*;
use std::borrow::Cow;
use std::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, RwLock};

use crate::graph::node_output::NodeOutput;
use view_buffer::ops::Domain;
use view_buffer::{ViewBuffer, ViewDto, ViewExpr};

use crate::formats::source::Source;
use crate::params::ParamCtx;

use crate::graph::row::{run_step, RowOutputs, RowShared};
use crate::graph::step::GraphStep;

use crate::graph::decode::{decode_source_row, RowFetch};
use crate::graph::encode::{
    build_series_from_spec, encode_node_output, null_row_result_for_spec, ArrayValues, RowParts,
};
use crate::graph::types::{OutputSpec, OutputValue, RowErrorPolicy, RowResult};

use super::compile::{
    resolved_output_specs, CompiledGraph, NodePlan, OpResolver, PlannedDecode, PlannedInput,
};
use super::credentials::Credentials;

/// Per-call execution state: everything derived from the actual input series.
pub(super) struct ExecState<'a> {
    pub(super) inputs: &'a [Series],
    /// How many rows this call (one batch under streaming) holds.
    pub(super) rows: usize,
    /// Output specs with `"auto"` dtype/ndim resolved from the input column
    /// type, sorted by alias.
    pub(super) resolved_outputs: Vec<(String, OutputSpec)>,
    /// Each path-reading (`file_path`, or `"auto"` over a `String` column)
    /// node's fetch window over this call's column, aligned with `plan`.
    /// Per-path errors surface at their row so the usual error policies
    /// apply.
    pub(super) fetchers: Vec<Option<crate::fetch::Fetcher<'a>>>,
    /// The concrete source each `"auto"` source node reads this batch's column
    /// as ([`Source::route`]), aligned with `plan`. The column dtype is
    /// constant across rows, so this is taken once per batch; a routing error
    /// is stored and surfaced at its row so the usual error policies apply.
    /// `None` for a concrete source.
    pub(super) routed_sources: Vec<Option<Result<Source, String>>>,
    /// Position in `plan` of each resolved output's node (aligned with
    /// `resolved_outputs`).
    pub(super) output_nodes: Vec<Option<usize>>,
    /// The columns that rows are written into as they are computed, aligned
    /// with `resolved_outputs`; `None` for one that is built once all are.
    pub(super) values: Vec<Option<ArrayValues>>,
}

impl CompiledGraph {
    /// Which pipeline this is, in the user's words, for a failure's message:
    /// the columns it decodes and what it sinks to (`column 'img' to the
    /// tensor sink`, or `column 'img' to outputs 'thumb' (jpeg), 'x'
    /// (tensor)`). Polars names a failing plugin call by its library path
    /// and function, which is the same text for every pipeline in a query.
    /// The name a result is given afterwards (`.alias(...)`, a `select`
    /// keyword) is applied outside the plugin and is not known here.
    fn described(&self, inputs: &[Series]) -> String {
        // In the order the columns were bound, which is the order they were
        // written in; the plan's order is the optimiser's.
        let mut read: Vec<usize> = self
            .plan
            .iter()
            .filter_map(|np| np.input.decode())
            .map(|decode| decode.column)
            .collect();
        read.sort_unstable();
        let mut columns: Vec<String> = Vec::new();
        for column in read {
            let name = format!("'{}'", inputs[column].name());
            if !columns.contains(&name) {
                columns.push(name);
            }
        }
        let reads = match columns.len() {
            1 => format!("column {}", columns[0]),
            _ => format!("columns {}", columns.join(", ")),
        };
        if self.graph.is_single_output() {
            let sink = self
                .graph
                .outputs
                .values()
                .next()
                .map(|out| super::super::types::sink_label(&out.sink));
            return format!("{reads} to the {} sink", sink.unwrap_or("?"));
        }
        let mut outputs: Vec<String> = self
            .graph
            .outputs
            .iter()
            .map(|(alias, out)| {
                format!("'{alias}' ({})", super::super::types::sink_label(&out.sink))
            })
            .collect();
        outputs.sort();
        let noun = if outputs.len() == 1 {
            "output"
        } else {
            "outputs"
        };
        format!("{reads} to {noun} {}", outputs.join(", "))
    }

    /// Execute the graph on input series.
    ///
    /// Returns:
    /// - Binary/typed column if single output ("_output" only)
    /// - Struct column with named fields if multiple outputs
    ///
    /// A panic anywhere in the call (a row's is caught at the row, so this is
    /// one from the code around the rows: setting the call up, or building
    /// the output Series) is the call's error, naming the pipeline. Left to
    /// pyo3-polars' FFI catch it reaches Python as a bare `PanicException`
    /// with no message.
    /// `credentials` are this call's, from [`get_or_compile`](super::get_or_compile)
    /// beside the graph: the compiled graph holds none.
    pub(crate) fn execute(
        &self,
        inputs: &[Series],
        credentials: &Credentials,
    ) -> PolarsResult<Series> {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            self.execute_call(inputs, credentials)
        }))
        .unwrap_or_else(|payload| {
            Err(polars_err!(ComputeError:
                    "Pipeline batch failed ({}): internal error: the engine panicked: {}",
                    self.described(inputs), panic_message(payload.as_ref())))
        })
    }

    /// [`execute`](Self::execute) with no cloud options (tests that read no
    /// cloud path).
    #[cfg(test)]
    pub(crate) fn execute_without_credentials(&self, inputs: &[Series]) -> PolarsResult<Series> {
        self.execute(inputs, &Credentials::default())
    }

    /// [`execute`](Self::execute)'s body.
    fn execute_call(&self, inputs: &[Series], credentials: &Credentials) -> PolarsResult<Series> {
        let len = if !inputs.is_empty() {
            inputs[0].len()
        } else {
            return Err(polars_err!(ComputeError : "No input columns provided"));
        };
        // Slots and column bindings are compile-time data but their bounds
        // depend on this call's inputs: check once here instead of per row.
        if inputs.len() < self.min_inputs {
            return Err(polars_err!(ComputeError:
                "graph reads {} input columns but the call supplied {}",
                self.min_inputs, inputs.len()
            ));
        }
        // A contour column no row can be read as is the column's error, under
        // every policy: `on_error("null")` would otherwise null each row.
        for np in &self.plan {
            if let Some(PlannedDecode {
                source: Source::Contour { .. },
                column: col,
                ..
            }) = np.input.decode()
            {
                if inputs[*col].dtype() != &DataType::Null {
                    crate::namespaces::columns::ContourColumn::new(&inputs[*col]).check_layout()?;
                }
            }
        }
        let resolved_outputs = resolved_output_specs(
            &self.graph,
            &inputs.iter().map(|s| s.dtype().clone()).collect::<Vec<_>>(),
        )?;
        let output_nodes = resolved_outputs
            .iter()
            .map(|(_, spec)| self.node_index.get(&spec.node).copied())
            .collect();
        let values = resolved_outputs
            .iter()
            .map(|(_, spec)| ArrayValues::planned(spec, len))
            .collect::<PolarsResult<_>>()?;
        let mut state = ExecState {
            inputs,
            rows: len,
            resolved_outputs,
            fetchers: self.fetchers(inputs, credentials)?,
            routed_sources: self.route_auto_sources(inputs),
            output_nodes,
            values,
        };

        // Rows are independent: the call's rows run in contiguous ranges on
        // this thread and on whatever pool threads are idle
        // (`row_split::split`, shared with the geometry accessors).
        let plan_cache = PlanCache::new(&self.plan);
        let first_failure = AtomicUsize::new(usize::MAX);
        // A panic outside a row's own catch unwinds through `split.run` (it
        // re-raises a range's panic on this thread) to `execute`'s catch.
        let run_range = |range_idx: usize, rows: Range<usize>| -> RangeOutcome {
            self.execute_rows(&state, rows, range_idx, &plan_cache, &first_failure)
                .map_err(|msg| {
                    polars_err!(ComputeError : "Pipeline execution failed ({}): {}",
                        self.described(inputs), msg)
                })
        };
        // Held until the columns are built: filling them splits the same way.
        let split = crate::row_split::split();
        let outcomes = split.run(len, run_range);

        // Concatenate in row order. Under `on_error="raise"` the first failing
        // range holds the earliest failing row, so its error is the one a
        // sequential run would have reported. Each output keeps its ranges'
        // parts, which the column builder converts in order: concatenating
        // them first was a serial, call-sized copy of every row result.
        let mut results: Vec<RowParts> = (0..state.resolved_outputs.len())
            .map(|_| Vec::new())
            .collect();
        let mut error_messages: Vec<Option<String>> = Vec::new();
        for outcome in outcomes {
            let (range_results, range_messages) = outcome?;
            for (parts, part) in results.iter_mut().zip(range_results) {
                parts.push(part);
            }
            error_messages.extend(range_messages);
        }

        #[cfg(test)]
        if self.build_panics.load(Ordering::SeqCst) {
            panic!("a panic while building the output Series");
        }
        let mut values = std::mem::take(&mut state.values).into_iter();
        if !self.graph.returns_struct() {
            let (_, spec) = &state.resolved_outputs[0];
            let values = values.next().flatten();
            // Take ownership of the row results so the encoder can move each
            // row's bytes/buffers into Arrow instead of copying them.
            let data = results.swap_remove(0);
            build_series_from_spec(inputs[0].name().clone(), spec, data, values, Some(&split))
        } else {
            let mut fields: Vec<Series> = Vec::with_capacity(state.resolved_outputs.len() + 1);
            let outputs = state.resolved_outputs.iter().zip(results).zip(values);
            for (((alias, spec), data), values) in outputs {
                let alias = PlSmallStr::from_str(alias);
                let field_series = build_series_from_spec(alias, spec, data, values, Some(&split))?;
                fields.push(field_series);
            }
            if self.graph.adds_error_field() {
                fields.push(Series::new(
                    PlSmallStr::from_static(crate::graph::types::ERROR_FIELD),
                    error_messages,
                ));
            }
            let output_name = inputs[0].name().clone();
            StructChunked::from_series(output_name, len, fields.iter()).map(|sc| sc.into_series())
        }
    }

    /// The per-row loop over one row range: decode sources, run ops, encode
    /// outputs.
    ///
    /// Applies the graph's [`RowErrorPolicy`] to per-row errors and returns
    /// this range's rows (one vector per resolved output) plus one
    /// error-message slot per row when the policy is `NullWithMessage` (an
    /// empty Vec otherwise). Errors are `String` so the surrounding
    /// `catch_unwind`/`PolarsError` wrapping stays in one place.
    ///
    /// Under `Raise` a failing range records its index in `first_failure`,
    /// and a range after it stops early: its rows would be discarded, since
    /// the earlier error is the one reported.
    pub(super) fn execute_rows(
        &self,
        state: &ExecState<'_>,
        rows: Range<usize>,
        range_idx: usize,
        plan_cache: &PlanCache,
        first_failure: &AtomicUsize,
    ) -> Result<RangeRows, String> {
        let policy = self.graph.on_error;
        let with_message = policy == RowErrorPolicy::NullWithMessage;
        let mut results: Vec<Vec<RowResult>> = (0..state.resolved_outputs.len())
            .map(|_| Vec::with_capacity(rows.len()))
            .collect();
        let mut error_messages: Vec<Option<String>> = if with_message {
            Vec::with_capacity(rows.len())
        } else {
            Vec::new()
        };
        // Per range, not per call: `ParamCtx` carries this thread's
        // null-parameter flag in a `Cell`.
        let ctx = ParamCtx::with_null_policy(state.inputs, self.graph.on_null_param);
        // Allocated once and reused across rows/nodes to avoid per-row churn.
        let mut node_outputs = RowOutputs::new(self.plan.len());
        let mut dto_scratch: Vec<Cow<'_, GraphStep>> = Vec::new();
        let start = rows.start;
        for row_idx in rows {
            if first_failure.load(Ordering::Relaxed) < range_idx {
                break;
            }
            node_outputs.clear();
            // Panics are caught per row, so they reach the row policy like any
            // other row error. view-buffer reports some data-dependent failures
            // (e.g. operands that cannot broadcast) by panicking. Caught only
            // once per call, one such row failed the whole batch even under
            // `on_error="null"`, and under streaming how much of the query it
            // took down depended on the morsel size. The per-row state
            // is rebuilt from scratch every row (`node_outputs` is reset, and the
            // null policies truncate `results` back to this row), so nothing a
            // panicking row half-wrote survives it.
            let row_result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                self.execute_one_row(
                    state,
                    &ctx,
                    row_idx,
                    &mut node_outputs,
                    &mut dto_scratch,
                    plan_cache,
                    &mut results,
                )
            }))
            .unwrap_or_else(|payload| {
                // Labelled so a user (and the no-panic sweep in
                // `tests/test_engine_no_panics.py`) can tell an engine bug
                // from an input the engine rejected with a proper error.
                Err(format!(
                    "internal error: the engine panicked: {}",
                    panic_message(payload.as_ref())
                ))
            });
            match row_result {
                Ok(()) => {
                    if with_message {
                        error_messages.push(None);
                    }
                }
                Err(msg) => match policy {
                    RowErrorPolicy::Raise => {
                        first_failure.fetch_min(range_idx, Ordering::Relaxed);
                        // The row, named here only (`row_ref`).
                        return Err(crate::row_ref::at_row(msg, row_idx, state.rows));
                    }
                    RowErrorPolicy::Null | RowErrorPolicy::NullWithMessage => {
                        // All-or-nothing per row: drop anything this row may
                        // have pushed before failing, then null every output.
                        for ((_, spec), out) in
                            state.resolved_outputs.iter().zip(results.iter_mut())
                        {
                            out.truncate(row_idx - start);
                            out.push(null_row_result_for_spec(spec).map_err(|e| e.to_string())?);
                        }
                        if with_message {
                            error_messages.push(Some(msg));
                        }
                    }
                },
            }
        }
        Ok((results, error_messages))
    }

    /// Execute every node and encode every output for one row.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn execute_one_row<'g>(
        &'g self,
        state: &ExecState<'_>,
        ctx: &ParamCtx<'_>,
        row_idx: usize,
        node_outputs: &mut RowOutputs,
        dto_scratch: &mut Vec<Cow<'g, GraphStep>>,
        plan_cache: &PlanCache,
        results: &mut [Vec<RowResult>],
    ) -> Result<(), String> {
        #[cfg(test)]
        {
            // A held thread's rows wait here, before they are recorded, so
            // a held call stays running without counting as a row thread.
            let held = self.held.lock().unwrap();
            let me = std::thread::current().id();
            if held.contains(&me) {
                self.held_rows.fetch_add(1, Ordering::SeqCst);
                drop(self.released.wait_while(held, |h| h.contains(&me)).unwrap());
                self.held_rows.fetch_sub(1, Ordering::SeqCst);
            } else {
                drop(held);
            }
            self.rendezvous.visit();
        }
        self.run_row_nodes(state, ctx, row_idx, node_outputs, dto_scratch, plan_cache)?;
        for ((((alias, spec), node), values), rows) in state
            .resolved_outputs
            .iter()
            .zip(&state.output_nodes)
            .zip(&state.values)
            .zip(results.iter_mut())
        {
            if let Some(output) = node.and_then(|i| node_outputs.output(i)) {
                validate_output_schema(alias, spec, output)?;
                match encode_node_output(output, spec) {
                    Ok(encoded) => {
                        let row_result = match encoded {
                            OutputValue::Binary(bytes) => RowResult::Binary(Some(bytes)),
                            OutputValue::Scalar(val) => RowResult::Scalar(Some(val)),
                            OutputValue::Vector(vals) => RowResult::Vector(Some((*vals).clone())),
                            OutputValue::Contours(contours) => {
                                RowResult::Contours(Some((*contours).clone()))
                            }
                            OutputValue::TypedList(buf) => RowResult::TypedList(Some(buf)),
                            OutputValue::TypedArray(buf) => match values {
                                Some(values) => {
                                    // SAFETY: a row runs once, on one thread.
                                    unsafe { values.place(row_idx, &buf) }?;
                                    RowResult::Placed
                                }
                                None => RowResult::TypedArray(Some(buf)),
                            },
                            OutputValue::NumpyStruct(buf) => RowResult::NumpyStruct(Some(buf)),
                            OutputValue::Long(row) => RowResult::Long(Some(row)),
                            OutputValue::HistogramBuckets(buckets) => {
                                RowResult::HistogramBuckets(Some(buckets))
                            }
                        };
                        rows.push(row_result);
                    }
                    Err(e) => {
                        return Err(format!("Encode error for '{alias}': {e}"));
                    }
                }
            } else {
                let null_result = null_row_result_for_spec(spec).map_err(|e| e.to_string())?;
                rows.push(null_result);
            }
        }
        Ok(())
    }

    /// Run every node of the graph for one row, leaving each node's output in
    /// `node_outputs` (no output encoding).
    pub(super) fn run_row_nodes<'g>(
        &'g self,
        state: &ExecState<'_>,
        ctx: &ParamCtx<'_>,
        row_idx: usize,
        node_outputs: &mut RowOutputs,
        dto_scratch: &mut Vec<Cow<'g, GraphStep>>,
        plan_cache: &PlanCache,
    ) -> Result<(), String> {
        // A row that fails reports the first node to fail in the order they
        // run. Which that is among several follows the schedule, and so what
        // the optimiser merged: the row fails either way, and only that is
        // the same optimised and as written.
        for (idx, np) in self.plan.iter().enumerate() {
            self.run_node(
                idx,
                np,
                state,
                ctx,
                row_idx,
                node_outputs,
                dto_scratch,
                plan_cache,
            )?;
        }
        Ok(())
    }

    /// Run node `idx` for one row, leaving its output in `node_outputs`, or
    /// none: a null input, a null per-row parameter or a null operand leaves
    /// the node without an output, which is how a null propagates.
    #[allow(clippy::too_many_arguments)]
    fn run_node<'g>(
        &'g self,
        idx: usize,
        np: &'g NodePlan,
        state: &ExecState<'_>,
        ctx: &ParamCtx<'_>,
        row_idx: usize,
        node_outputs: &mut RowOutputs,
        dto_scratch: &mut Vec<Cow<'g, GraphStep>>,
        plan_cache: &PlanCache,
    ) -> Result<(), String> {
        let inputs = state.inputs;
        let node_input: Option<NodeOutput> = match &np.input {
            PlannedInput::Decode(decode) => {
                let PlannedDecode {
                    column,
                    source,
                    source_null,
                    hint,
                    crops,
                    ..
                } = decode.as_ref();
                // An `"auto"` source reads as the concrete source it was
                // routed to once per batch (`route_auto_sources`).
                let decode_result = match state.routed_sources[idx].as_ref() {
                    Some(Ok(routed)) => Ok(routed),
                    Some(Err(e)) => Err(e.clone()),
                    None => Ok(source),
                }
                .and_then(|source| {
                    // Bounds are validated once per call in `execute()`.
                    decode_source_row(
                        &np.id,
                        source,
                        &inputs[*column],
                        row_idx,
                        RowFetch {
                            fetcher: state.fetchers[idx].as_ref(),
                        },
                        hint,
                        &|shape| self.reads(crops, ctx, row_idx, shape),
                    )
                });
                match decode_result {
                    Ok(output) => output,
                    Err(_e) if *source_null => None,
                    Err(e) => return Err(e),
                }
            }
            PlannedInput::Node { upstream, take } => node_outputs.input(*upstream, *take),
        };
        let Some(input) = node_input else {
            return Ok(());
        };
        // Of an image that was decoded in part, the first step is a crop that
        // reads no more than that: it is placed where the part lies.
        let (mut current_output, place) = match input {
            NodeOutput::Part(pixels, place) if !np.steps.is_empty() => {
                (NodeOutput::Buffer(pixels), Some(place))
            }
            input => (input, None),
        };
        // Engine-tier optimization toggles for this graph (Tier-2).
        // `OptConfig` is `Copy`, so the closure captures a value and does
        // not borrow `self`.
        let opt_cfg = self.graph.opt;
        let node_cache = &plan_cache.slots[idx];
        let flush_buffer_ops =
            |output: NodeOutput, pending: &mut PendingSegment<'_>| -> Result<NodeOutput, String> {
                let slot = match pending.start {
                    Some(start) if pending.cacheable => Some(&node_cache[start]),
                    _ => None,
                };
                let result = run_segment(output, &pending.ops, slot, &opt_cfg);
                pending.clear();
                let (output, _planned) = result?;
                #[cfg(test)]
                if _planned {
                    self.plan_builds.fetch_add(1, Ordering::Relaxed);
                }
                Ok(output)
            };
        // The steps run in order, a stretch at a time: buffer ops up to the
        // next step that is not one, which run as one fused segment, then
        // that step. A stretch is resolved, then run, before anything after
        // it is looked at, so the node gives what its steps would give as
        // separate nodes: a step that fails does so before a later step's
        // null parameter or null operand ends the row, and a `this`
        // parameter reads the shape the step is really given.
        let mut next = 0;
        while next < np.steps.len() {
            let first = next;
            // Static ops are borrowed from the compiled graph; dynamic ops
            // are re-resolved for this row through typed slot reads. The
            // scratch Vec is reused so steady-state rows allocate nothing.
            dto_scratch.clear();
            // What ends the node at the step after this stretch: a null
            // per-row parameter (`None`, under `on_null_param="null"`: the
            // node has no output for this row) or the step's refusal.
            let mut ends: Option<Option<String>> = None;
            while next < np.steps.len() {
                let step = &np.steps[next];
                let place = place.as_deref().filter(|_| next == 0);
                let mut resolved = match &step.resolver {
                    OpResolver::Static(resolved) => Cow::Borrowed(resolved),
                    OpResolver::Dynamic(spec) => {
                        // `this` is the shape of what the step is given,
                        // which exists once the stretch before it has run.
                        if step.reads_shape && next > first {
                            break;
                        }
                        let shape = match place {
                            Some(place) => Some(&place.shape[..]),
                            None => current_output.as_buffer().map(|b| b.shape()),
                        };
                        ctx.clear_null();
                        match spec.resolve_on(row_idx, ctx, shape) {
                            Ok(resolved) => Cow::Owned(resolved),
                            Err(_) if ctx.took_null() => {
                                ends = Some(None);
                                break;
                            }
                            // The op named once (`ResolveError::named`).
                            Err(e) => {
                                ends = Some(Some(format!(
                                    "Op resolution error: {}",
                                    e.named(step.name)
                                )));
                                break;
                            }
                        }
                    }
                };
                if let Some(place) = place.filter(|place| place.origin != [0, 0]) {
                    let moved = resolved.moved_to(place.origin);
                    resolved = Cow::Owned(moved.ok_or_else(|| {
                        format!("internal: {} reads a part of an image", step.name)
                    })?);
                }
                let fuses = matches!(resolved.as_ref(), GraphStep::Buffer(_));
                dto_scratch.push(resolved);
                next += 1;
                if !fuses {
                    break;
                }
            }
            let mut pending_buffer_ops = PendingSegment::default();
            for (offset, resolved) in dto_scratch.iter().enumerate() {
                let step_idx = first + offset;
                let compiled = &np.steps[step_idx];
                match resolved.as_ref() {
                    // Fusable single-buffer engine ops accumulate and run as
                    // one ViewExpr chain at the flush.
                    GraphStep::Buffer(dto) => {
                        let is_static = matches!(resolved, Cow::Borrowed(_));
                        pending_buffer_ops.push(step_idx, dto, is_static);
                    }
                    step => {
                        current_output = flush_buffer_ops(current_output, &mut pending_buffer_ops)?;
                        // A null operand: the node has no output for this
                        // row.
                        let Some(operands) = node_outputs.operands(&compiled.operands) else {
                            return Ok(());
                        };
                        // The node's first step reads its input as the
                        // upstream node left it.
                        let sum = match np.input {
                            PlannedInput::Node { upstream, .. } if step_idx == 0 => {
                                Some(node_outputs.sum(upstream))
                            }
                            _ => None,
                        };
                        current_output = run_step(
                            step,
                            compiled.name,
                            current_output,
                            &operands,
                            ctx,
                            row_idx,
                            RowShared {
                                regions: node_outputs.regions(),
                                sum,
                            },
                        )?;
                    }
                }
            }
            current_output = flush_buffer_ops(current_output, &mut pending_buffer_ops)?;
            match ends {
                Some(Some(error)) => return Err(error),
                Some(None) => return Ok(()),
                None => {}
            }
        }
        node_outputs.set(idx, current_output);
        for &read in &np.release {
            node_outputs.release(read);
        }
        Ok(())
    }

    /// The rows and columns of a decoded image of `shape` that the row reads:
    /// the least that hold what each of the `crops` that read it does. `None`,
    /// for the whole image, if there are none, and where one has a null
    /// parameter, does not resolve or is refused: the row then ends at that
    /// step, once the image has been decoded, or has failed to.
    pub(super) fn reads(
        &self,
        crops: &[usize],
        ctx: &ParamCtx<'_>,
        row_idx: usize,
        shape: &[usize],
    ) -> Option<[Range<usize>; 2]> {
        let read = |&node: &usize| {
            let resolved = match &self.plan[node].steps.first()?.resolver {
                OpResolver::Static(resolved) => Cow::Borrowed(resolved),
                OpResolver::Dynamic(spec) => {
                    Cow::Owned(spec.resolve_on(row_idx, ctx, Some(shape)).ok()?)
                }
            };
            resolved.crop()?.reads(shape)
        };
        let (first, others) = crops.split_first()?;
        let mut all = read(first)?;
        for node in others {
            for (all, own) in all.iter_mut().zip(read(node)?) {
                *all = all.start.min(own.start)..all.end.max(own.end);
            }
        }
        Some(all)
    }

    /// Route each `"auto"` source node to its concrete source once per batch
    /// ([`Source::route`]).
    ///
    /// The route depends only on the bound input column's dtype, which is
    /// constant across rows, so taking it here (rather than per row) avoids
    /// repeated work — including the O(n) magic-byte scan for `Binary` columns.
    /// Errors are stored per node and re-surfaced at their row so the batch's
    /// row-error policy still applies. Aligned with `plan`; concrete sources
    /// are `None`.
    pub(super) fn route_auto_sources(
        &self,
        inputs: &[Series],
    ) -> Vec<Option<Result<Source, String>>> {
        self.plan
            .iter()
            .map(|np| {
                let decode = np.input.decode()?;
                decode.source.route(inputs.get(decode.column)?)
            })
            .collect()
    }

    /// The fetch window of every path-reading node over this call's column.
    ///
    /// Per call (per morsel) and derived only from this call's path values —
    /// nothing here is cached on the compiled graph. Building one makes no
    /// request; rows fetch ahead as they run (`crate::fetch`). Wrong-dtype
    /// columns get none, so the row loop reports them with its usual error
    /// message. `"auto"` nodes are included too: an auto source over a
    /// `String` column resolves to `file_path`, and the `series.str()` check
    /// below skips auto nodes bound to any other column type. Aligned with
    /// `plan`.
    ///
    /// Cloud options are `credentials`, this call's, by node id.
    ///
    /// A path column whose source has no usable `allowed_roots` is the
    /// call's error, under every `on_error` policy: `"null"` would otherwise
    /// turn a missing sandbox into a column of nulls.
    pub(super) fn fetchers<'a>(
        &'a self,
        inputs: &'a [Series],
        credentials: &Credentials,
    ) -> PolarsResult<Vec<Option<crate::fetch::Fetcher<'a>>>> {
        self.plan
            .iter()
            .map(|np| {
                let Some(PlannedDecode {
                    column,
                    source: Source::FilePath { .. } | Source::Auto { .. },
                    path_policy,
                    ..
                }) = np.input.decode()
                else {
                    return Ok(None);
                };
                let Some(ca) = inputs.get(*column).and_then(|s| s.str().ok()) else {
                    return Ok(None);
                };
                let policy = path_policy
                    .as_ref()
                    .map_err(|e| polars_err!(ComputeError: "{}: {}", np.id, e))?;
                Ok(Some(crate::fetch::Fetcher::new(
                    ca,
                    credentials.for_node(&np.id),
                    policy,
                )))
            })
            .collect()
    }
}

/// A run of consecutive single-buffer engine ops awaiting one fused
/// `ViewExpr` execution.
#[derive(Default)]
pub(super) struct PendingSegment<'s> {
    /// The ops, borrowed from the row's resolved steps; cloned only when the
    /// segment has to be planned. Inline, since one is built per node per row.
    pub(super) ops: smallvec::SmallVec<[&'s ViewDto; 8]>,
    /// Index of the segment's first op in the node's op list: its cache slot.
    pub(super) start: Option<usize>,
    /// Every op is static (all-literal), so its plan is the same for every
    /// row with the same source layout.
    pub(super) cacheable: bool,
}

impl<'s> PendingSegment<'s> {
    pub(super) fn push(&mut self, step_idx: usize, op: &'s ViewDto, is_static: bool) {
        if self.ops.is_empty() {
            self.start = Some(step_idx);
            self.cacheable = true;
        }
        self.cacheable &= is_static;
        self.ops.push(op);
    }

    pub(super) fn clear(&mut self) {
        self.ops.clear();
        self.start = None;
        self.cacheable = false;
    }
}

/// The planned steps of a static op segment, valid for sources of exactly
/// this dtype, shape and strides.
///
/// Those are the only facts about the source that planning reads:
/// `ViewExpr::new_source` records them, and `build_plan` consults the source
/// only for contiguity, which they determine. Data and offset are never read,
/// so replaying the steps on another buffer with the same three facts yields
/// the plan planning it afresh would.
pub(super) struct CachedPlan {
    pub(super) dtype: view_buffer::DType,
    pub(super) shape: Vec<usize>,
    pub(super) strides: Vec<isize>,
    /// Shared, so a hit hands the list out without copying it.
    pub(super) steps: Arc<[view_buffer::execution::PlanStep]>,
}

/// Distinct source layouts remembered per segment. A column whose rows keep
/// changing shape stops being cached once this many are held, so a call's
/// cache stays small; such segments plan per row, as an uncached segment does.
pub(super) const PLAN_CACHE_LAYOUTS: usize = 16;

/// The plans of every static buffer-op segment for one call, shared by the
/// row ranges that call runs in parallel: a segment is planned once per
/// distinct source layout per call, whichever thread meets it first.
/// Per call, so nothing data-derived outlives it.
pub(super) struct PlanCache {
    /// Per node, per segment start: the layouts planned so far.
    pub(super) slots: Vec<Vec<RwLock<Vec<CachedPlan>>>>,
}

impl PlanCache {
    pub(super) fn new(plan: &[NodePlan]) -> Self {
        PlanCache {
            slots: plan
                .iter()
                .map(|np| np.steps.iter().map(|_| RwLock::default()).collect())
                .collect(),
        }
    }
}

/// The steps planned for `source`'s layout, if `plans` holds them.
pub(super) fn cached_steps(
    plans: &[CachedPlan],
    source: &ViewBuffer,
) -> Option<Arc<[view_buffer::execution::PlanStep]>> {
    plans
        .iter()
        .find(|p| {
            p.dtype == source.dtype()
                && p.shape == source.shape()
                && p.strides == source.strides_bytes()
        })
        .map(|p| p.steps.clone())
}

/// Plan (or replay the cached plan of) one op segment and execute it.
/// Returns the output and whether the segment had to be planned.
pub(super) fn run_segment(
    output: NodeOutput,
    ops: &[&ViewDto],
    cache: Option<&RwLock<Vec<CachedPlan>>>,
    cfg: &view_buffer::OptConfig,
) -> Result<(NodeOutput, bool), String> {
    if ops.is_empty() {
        return Ok((output, false));
    }
    // A scalar runs as a one-value buffer and comes back a scalar: the
    // planner admits only ops that map it value by value
    // (`GraphStep::input_domains`).
    if let NodeOutput::Scalar(one) = output {
        let (out, planned) = run_segment(NodeOutput::Buffer(one), ops, cache, cfg)?;
        return match out {
            NodeOutput::Buffer(one) => Ok((NodeOutput::Scalar(one), planned)),
            other => Err(format!(
                "internal: a segment over a scalar gave a {:?}",
                other.domain()
            )),
        };
    }
    // Taken by value, so a buffer nothing else holds reaches the segment as
    // its sole owner and a fused kernel can write it in place. Cloning it out
    // of a still-live `output` held a second reference for the whole run,
    // and in place was never possible.
    let source = match output {
        NodeOutput::Buffer(buf) => Arc::try_unwrap(buf).unwrap_or_else(|shared| (*shared).clone()),
        NodeOutput::Vector(values) => {
            ViewBuffer::from_vec(Arc::try_unwrap(values).unwrap_or_else(|shared| (*shared).clone()))
        }
        other => {
            return Err(format!(
                "Expected Buffer for pending ops, got {:?}",
                other.domain()
            ))
        }
    };
    let execute = |source: ViewBuffer, steps: &[view_buffer::execution::PlanStep]| {
        NodeOutput::from_buffer(view_buffer::execution::ExecutionPlan::execute_steps(
            source, steps,
        ))
    };
    let plan = |source: ViewBuffer| -> Result<Arc<[view_buffer::execution::PlanStep]>, String> {
        let mut expr = ViewExpr::new_source(source);
        for op in ops {
            // The validated entry point: an op that cannot run on the
            // shape reaching it is this row's error, not a kernel panic.
            // It also holds the op's output to the size budget, before the
            // node is built: nothing is allocated until the plan executes.
            let contract = op.as_op();
            expr = expr
                .try_apply_op((*op).clone())
                .map_err(|e| format!("{}: {e}", contract.name()))?;
        }
        Ok(expr.plan_with(cfg).steps.into())
    };
    let cached = |plans: &[CachedPlan]| cached_steps(plans, &source);

    let Some(cache) = cache else {
        let steps = plan(source.clone())?;
        return Ok((execute(source, &steps), true));
    };
    // Through a poisoned lock too: a plan is pushed whole, after planning
    // succeeded, so a row that panicked while planning under the write lock
    // left the list as it found it. Unwrapping the poison made that one row's
    // panic every later row's.
    if let Some(steps) = cached(&cache.read().unwrap_or_else(|p| p.into_inner())) {
        return Ok((execute(source, &steps), false));
    }
    // Planned under the write lock: a range that misses on the same layout
    // meanwhile waits here and then finds this plan, rather than planning
    // its own. Only planning is serialised; execution happens after release.
    let mut plans = cache.write().unwrap_or_else(|p| p.into_inner());
    if let Some(steps) = cached(&plans) {
        drop(plans);
        return Ok((execute(source, &steps), false));
    }
    let steps = plan(source.clone())?;
    if plans.len() < PLAN_CACHE_LAYOUTS {
        plans.push(CachedPlan {
            dtype: source.dtype(),
            shape: source.shape().to_vec(),
            strides: source.strides_bytes().to_vec(),
            steps: Arc::clone(&steps),
        });
    }
    drop(plans);
    Ok((execute(source, &steps), true))
}

/// One row range's rows (one vector per resolved output) and error messages.
pub(super) type RangeRows = (Vec<Vec<RowResult>>, Vec<Option<String>>);
/// A row range's result, with its failure already in `PolarsError` form.
pub(super) type RangeOutcome = PolarsResult<RangeRows>;

/// The message a caught panic carried.
pub(super) fn panic_message(payload: &(dyn std::any::Any + Send)) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_string()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "unknown panic".to_string()
    }
}

/// Validate that a buffer's or a scalar's produced schema matches the plan.
///
/// This is the runtime `plan == data` guard: the schema the Python planner
/// inferred from the ops' view-buffer contracts (dtype, rank, per-dim shape)
/// must equal what execution actually produced. A divergence is a contract bug
/// (a rule that lies about its transform, or a source that guessed), not a data
/// condition — so it hard-errors.
///
/// Only known facts are checked (`"auto"`/`None` = genuinely unknown, skipped).
/// Rank and shape are checked of buffer-domain outputs only: no other domain
/// has a planned shape ([`OutputSpec::planned`]), and a scalar, of rank 0 in the
/// plan, is a buffer of one element.
pub(super) fn validate_output_schema(
    alias: &str,
    spec: &OutputSpec,
    output: &NodeOutput,
) -> Result<(), String> {
    let (NodeOutput::Buffer(buf) | NodeOutput::Scalar(buf)) = output else {
        return Ok(());
    };

    // Dtype: the produced dtype must be one the plan allows (the exact one
    // when known, a float when only that is known).
    let expected = spec.expected_dtype;
    let actual = buf.dtype();
    if !expected.candidates().is_empty() && !expected.candidates().contains(&actual) {
        return Err(format!(
            "Output '{alias}': planned dtype {} but execution produced {actual:?}. \
             This indicates a mismatch between the planner's view-buffer contract and \
             the Rust implementation.",
            expected.as_str()
        ));
    }

    // Rank + per-dim shape, for plain buffer outputs only.
    if spec.expected_domain == Domain::Buffer {
        let actual_shape = buf.shape();
        if let Some(expected_ndim) = spec.expected_ndim {
            if actual_shape.len() != expected_ndim {
                return Err(format!(
                    "Output '{alias}': planned rank {expected_ndim} but execution \
                     produced a {}-D buffer (shape {actual_shape:?}). The planner's \
                     rank contract disagrees with the Rust implementation.",
                    actual_shape.len()
                ));
            }
        }
        if let Some(expected_shape) = spec.expected_shape.as_ref() {
            // A user's `assert_shape` is checked where it was written, so a
            // divergence here is always an op's contract disagreeing with its
            // implementation.
            if actual_shape != expected_shape.as_slice() {
                return Err(format!(
                    "Output '{alias}': planned shape {expected_shape:?} but execution \
                     produced {actual_shape:?}. The planner's shape contract disagrees \
                     with the Rust implementation."
                ));
            }
        }
    }
    Ok(())
}
