//! Compiling a graph: parse, bind every parameter to its slot, plan the
//! outputs, and resolve every all-literal op once.

use polars::prelude::*;
use std::collections::HashMap;
#[cfg(test)]
use std::sync::{atomic::AtomicUsize, Mutex};

use view_buffer::PlannedDType;

use crate::catalog::TypedOp;
use crate::formats::source::{DecodeFromPlan, Source};
use crate::params::ParamCtx;

use crate::graph::step::GraphStep;
use smallvec::SmallVec;

use crate::graph::decode::dtype_from_polars_leaf;
use crate::graph::types::{NodeInput, OutputSpec, UnifiedGraph};
use crate::plan::State;

use super::credentials::RedactedGraph;

/// The redacted graph JSON a graph was compiled from (every `cloud_options`
/// value a placeholder). Stored on the compiled graph so cache hits are
/// validated by full equality, never by hash alone.
pub(super) struct GraphKwargsKey {
    pub(super) graph_json: String,
}

/// A per-op resolver, fixed at graph-compile time.
pub(crate) enum OpResolver {
    /// All params literal: the `GraphStep` is resolved once and borrowed per row.
    Static(GraphStep),
    /// Has at least one dynamic (slot-bound) param: re-resolved per row with
    /// direct typed slot reads (no string-keyed lookups, no `AnyValue`).
    Dynamic(TypedOp),
}

/// One op of a node's chain, prepared at compile time.
pub(super) struct CompiledStep {
    pub(super) resolver: OpResolver,
    /// The op's wire name, which prefixes the errors it raises per row.
    pub(super) name: &'static str,
    /// Position in `plan` of each node the op reads, in
    /// [`GraphStep::operands`] order: the one list a step's other-node reads
    /// come from ([`RowOutputs::operands`]), so ids are never hashed per row.
    pub(super) operands: SmallVec<[usize; 2]>,
}

/// One executed node, prepared at compile time.
pub(super) struct NodePlan {
    pub(super) id: String,
    /// What the node reads.
    pub(super) input: PlannedInput,
    /// The node's ops, compiled.
    pub(super) steps: Vec<CompiledStep>,
    /// A step reads its input's shape through `this`, so each row carries the
    /// shape through the steps as they resolve ([`Carried`]).
    pub(super) reads_shape: bool,
    /// The nodes this one reads as operands and is the last to read
    /// ([`last_readers`]): their outputs are dropped once it has run, not
    /// held to the end of the row.
    pub(super) release: SmallVec<[usize; 2]>,
    /// Where the node stands in the walk from the outputs
    /// ([`UnifiedGraph::walk_positions`]): of a row's failures the first in
    /// the walk is the one reported.
    pub(super) walk: usize,
}

/// A node's input ([`NodeInput`]), prepared for the row loop.
pub(super) enum PlannedInput {
    /// A root, decoding a plugin input (boxed: a source's settings are large
    /// beside a node reference).
    Decode(Box<PlannedDecode>),
    /// Reads the node at `plan` position `upstream`. `take`: this node is the
    /// last to read it ([`last_readers`]) and reads it nowhere else, so it
    /// moves the output out instead of sharing it: the buffer is then freed
    /// with this node's work, and written in place when nothing else holds
    /// its storage.
    Node { upstream: usize, take: bool },
}

/// A root's decode: plugin input `column` through `source`; an `auto` source
/// is routed to a concrete one once per batch.
pub(super) struct PlannedDecode {
    pub(super) column: usize,
    pub(super) source: Source,
    /// The source declared `on_error: "null"`: a decode error becomes a null
    /// node output instead of failing the row.
    pub(super) source_null: bool,
    /// The path allowlist the source's `allowed_roots` resolve to, or why they
    /// do not (none given, `[]`, `"*"` beside roots). Kept as the outcome
    /// rather than raised here: an `auto` source only reads paths when its
    /// column holds them, and the refusal is made where a path column is
    /// about to be read ([`CompiledGraph::fetchers`]).
    pub(super) path_policy: Result<crate::fetch::PathPolicy, String>,
    /// What the node's leading static steps let its image decode skip
    /// ([`decode_hint`]). Every step still runs, so the hint never changes
    /// the output's shape or dtype.
    pub(super) hint: crate::execute::DecodeHint,
}

/// What a node's leading steps let its image decode skip: the one place a
/// decode is shaped by the plan.
///
/// All of it only under the source's `decode_from_plan="approximate"`:
///
/// - `rows_needed`: a leading literal window ([`window_need`]) reads rows up
///   to its last, and columns up to `cols_needed`. Exact on a sound PNG, but
///   the rows below are never read, so damage or truncation there no longer
///   fails the row: why it is opt-in. A root with no step of its own takes
///   the widest need of the nodes that read it ([`shared_window_need`]).
/// - `scale_to` and `luma` (approximate): a leading `grayscale` sets `luma`
///   when the decode stays u8 (a cast first would make the grayscale's luma
///   fractional, which a u8 Y channel cannot match), and a literal `resize`
///   first, or right after that `grayscale`, sets `scale_to`.
///
/// Only static (all-literal) steps count: a per-row step is not known before
/// its row decodes, and a step after a per-row one may see any size.
pub(super) fn decode_hint(steps: &[CompiledStep], source: &Source) -> crate::execute::DecodeHint {
    use view_buffer::ops::image::ImageOpKind;
    use view_buffer::ViewDto;
    let leading = |i: usize| match steps.get(i).map(|s| &s.resolver) {
        Some(OpResolver::Static(GraphStep::Buffer(dto))) => Some(dto),
        _ => None,
    };
    let (rows_needed, cols_needed) = match window_need(steps) {
        Some((rows, cols)) => (Some(rows), cols),
        None => (None, 0),
    };
    if source.decode_from_plan() != DecodeFromPlan::Approximate {
        return crate::execute::DecodeHint::default();
    }
    let mut hint = crate::execute::DecodeHint {
        rows_needed,
        cols_needed,
        ..Default::default()
    };
    let image = |i: usize| match leading(i) {
        Some(ViewDto::Image(op)) => Some(&op.kind),
        _ => None,
    };
    let grayscale = matches!(image(0), Some(ImageOpKind::Grayscale { .. }));
    hint.luma = grayscale && source.dtype().is_none_or(|d| d == view_buffer::DType::U8);
    if let Some(ImageOpKind::Resize { width, height, .. }) = image(usize::from(grayscale)) {
        hint.scale_to = Some((*width, *height));
    }
    hint
}

/// The rows and columns a node's leading static window reads of its input,
/// as `(rows_needed, cols_needed)` ([`DecodeHint`]); `None` when the node
/// does not start with one, or the window may be refused.
///
/// A decode shortened to `rows_needed` must leave the window's result and
/// any refusal as the full decode gives them. `crop` is refused past an
/// edge, naming the input's shape: the decoder declines (decodes in full)
/// when `rows_needed` reaches the image's last row or `cols_needed` passes
/// its width. `crop_clip` is refused only with nothing inside the input, so
/// a window that is empty or wholly above or left of the origin gives no
/// need, and `cols_needed` is one past its left edge.
fn window_need(steps: &[CompiledStep]) -> Option<(u32, u32)> {
    use view_buffer::ops::view::ViewOp;
    use view_buffer::ViewDto;
    let Some(OpResolver::Static(GraphStep::Buffer(ViewDto::View(op)))) =
        steps.first().map(|s| &s.resolver)
    else {
        return None;
    };
    match op {
        ViewOp::Crop {
            top,
            left,
            height: Some(height),
            width,
        } => Some((
            top.checked_add(*height)?,
            left.checked_add(width.unwrap_or(0)).unwrap_or(u32::MAX),
        )),
        ViewOp::CropClip {
            top,
            left,
            height: Some(height),
            width,
        } => {
            let bottom = top.checked_add(i64::from(*height))?;
            let right = width.map(|w| left.saturating_add(i64::from(w)));
            if *height == 0 || bottom <= 0 || *width == Some(0) || right.is_some_and(|r| r <= 0) {
                return None;
            }
            let cols = u32::try_from(left.saturating_add(1).max(0)).unwrap_or(u32::MAX);
            Some((u32::try_from(bottom).ok()?, cols))
        }
        _ => None,
    }
}

/// The widest [`window_need`] of the nodes that read root `root`, for a root
/// with no step of its own: sharing one decode among several windows leaves
/// the root nothing to read a need from. `None` unless every reader is a
/// node starting with such a window: an output or an operand reads the whole
/// image (`readers` counts those too, [`node_readers`]).
fn shared_window_need(plan: &[NodePlan], root: usize, readers: usize) -> Option<(u32, u32)> {
    let needs: Vec<(u32, u32)> = plan
        .iter()
        .filter(|np| matches!(np.input, PlannedInput::Node { upstream, .. } if upstream == root))
        .map(|np| window_need(&np.steps))
        .collect::<Option<_>>()?;
    if needs.len() != readers {
        return None;
    }
    needs
        .into_iter()
        .reduce(|a, b| (a.0.max(b.0), a.1.max(b.1)))
}

impl PlannedInput {
    /// A root's decode.
    pub(super) fn decode(&self) -> Option<&PlannedDecode> {
        match self {
            PlannedInput::Decode(decode) => Some(decode),
            PlannedInput::Node { .. } => None,
        }
    }
}

/// A pipeline graph compiled for repeated execution.
///
/// See the module docs for what may and may not live in here.
pub struct CompiledGraph {
    /// Parsed graph with every expression param bound to an input slot.
    pub(super) graph: UnifiedGraph,
    /// The executed nodes in topological order, each with everything the row
    /// loop needs about it. Rows address nodes by position here, never by
    /// hashing their id: the id-keyed maps this replaced cost about a third
    /// of the per-row executor time.
    pub(super) plan: Vec<NodePlan>,
    /// Node id → position in `plan`, for cross-node operand reads (`Binary`,
    /// `ApplyMask`, `ChannelMerge`, shape references), which name a node.
    pub(super) node_index: HashMap<String, usize>,
    /// How many plugin inputs this graph reads: one past the highest slot or
    /// column binding. Checked against each call's inputs.
    pub(super) min_inputs: usize,
    /// The redacted kwargs this graph was compiled from, kept for exact-match
    /// cache validation.
    pub(super) key: GraphKwargsKey,
    /// Which threads executed rows of this graph and, when armed, a wait
    /// for a second one (test instrumentation).
    #[cfg(test)]
    pub(super) rendezvous: crate::row_split::Rendezvous,
    /// Threads whose rows wait until they are released, so a test can keep
    /// calls running while another starts (test instrumentation).
    #[cfg(test)]
    pub(super) held: Mutex<std::collections::HashSet<std::thread::ThreadId>>,
    /// Signalled when `held` is emptied (test instrumentation).
    #[cfg(test)]
    pub(super) released: std::sync::Condvar,
    /// Rows waiting on `held` now (test instrumentation).
    #[cfg(test)]
    pub(super) held_rows: AtomicUsize,
    /// Panic where the output Series are built (test instrumentation).
    #[cfg(test)]
    pub(super) build_panics: std::sync::atomic::AtomicBool,
    /// How many times a buffer-op segment was planned (test instrumentation).
    #[cfg(test)]
    pub(super) plan_builds: AtomicUsize,
}

impl CompiledGraph {
    /// Compile a graph from the plugin kwargs, redacted: taking only the
    /// redacted form is what keeps credentials out of the compiled graph.
    pub(crate) fn compile(redacted: &RedactedGraph<'_>) -> PolarsResult<Self> {
        let graph_json = redacted.json();
        let mut graph = UnifiedGraph::from_json(graph_json)?;
        let min_inputs = prepare_graph_params(&mut graph)?;
        // A graph that does not plan is refused whole, before any row runs.
        resolved_output_specs(&graph, &[])?;

        // `_error` is reserved for the error-message field of the
        // null_with_message policy; an output alias would collide with it.
        if graph.adds_error_field() && graph.outputs.contains_key(crate::graph::types::ERROR_FIELD)
        {
            return Err(polars_err!(ComputeError:
                "Output alias '_error' is reserved when on_error='null_with_message'"
            ));
        }

        // Resolve all-literal ops once; anything slot-bound re-resolves per row.
        let empty_ctx = ParamCtx::empty();
        let order = graph.topological_order().to_vec();
        let node_index: HashMap<String, usize> = order
            .iter()
            .enumerate()
            .map(|(i, id)| (id.clone(), i))
            .collect();
        let readers = node_readers(&graph, &order, &node_index);
        let last = last_readers(&graph, &order, &node_index);
        let mut plan: Vec<NodePlan> = Vec::with_capacity(order.len());
        for (node_id, &walk) in order.iter().zip(graph.walk_positions()) {
            let node = &graph.nodes[node_id];
            let mut steps: Vec<CompiledStep> = Vec::with_capacity(node.ops.len());
            for spec in &node.ops {
                let resolver = if spec.is_static() {
                    OpResolver::Static(spec.resolve(0, &empty_ctx)?)
                } else {
                    OpResolver::Dynamic(spec.clone())
                };
                // Parsing refused a reference to a node the graph does not
                // have, and every node an executed node reads is executed
                // before it.
                let operands = spec
                    .operands()
                    .iter()
                    .map(|node| node_index[&node.0])
                    .collect();
                steps.push(CompiledStep {
                    resolver,
                    name: spec.name(),
                    operands,
                });
            }
            let input = match &node.input {
                NodeInput::Decode { column, source } => {
                    PlannedInput::Decode(Box::new(PlannedDecode {
                        column: *column,
                        source: source.clone(),
                        source_null: source.nulls_on_error(),
                        path_policy: crate::fetch::PathPolicy::resolve(source.path_settings().1),
                        hint: decode_hint(&steps, source),
                    }))
                }
                NodeInput::Node(up) => {
                    let upstream = node_index[up];
                    let reads = node.dependencies().filter(|d| *d == up.as_str()).count();
                    PlannedInput::Node {
                        upstream,
                        take: last[upstream] == Some(plan.len()) && reads == 1,
                    }
                }
            };
            let taken = match input {
                PlannedInput::Node {
                    upstream,
                    take: true,
                } => Some(upstream),
                _ => None,
            };
            let mut release: SmallVec<[usize; 2]> = SmallVec::new();
            for dependency in node.dependencies() {
                let read = node_index[dependency];
                if last[read] == Some(plan.len()) && Some(read) != taken && !release.contains(&read)
                {
                    release.push(read);
                }
            }
            plan.push(NodePlan {
                id: node_id.clone(),
                input,
                steps,
                reads_shape: node.ops.iter().any(TypedOp::reads_shape),
                release,
                walk,
            });
        }

        // A root shared by several windows: the widest of them.
        for root in 0..plan.len() {
            let shared = match &plan[root] {
                NodePlan {
                    input: PlannedInput::Decode(decode),
                    steps,
                    ..
                } if steps.is_empty()
                    && decode.source.decode_from_plan() == DecodeFromPlan::Approximate =>
                {
                    shared_window_need(&plan, root, readers[root])
                }
                _ => None,
            };
            if let (Some((rows, cols)), PlannedInput::Decode(decode)) =
                (shared, &mut plan[root].input)
            {
                decode.hint.rows_needed = Some(rows);
                decode.hint.cols_needed = cols;
            }
        }

        Ok(CompiledGraph {
            graph,
            plan,
            node_index,
            min_inputs,
            key: GraphKwargsKey {
                graph_json: graph_json.to_string(),
            },
            #[cfg(test)]
            rendezvous: crate::row_split::Rendezvous::new(false),
            #[cfg(test)]
            held: Mutex::default(),
            #[cfg(test)]
            released: std::sync::Condvar::new(),
            #[cfg(test)]
            held_rows: AtomicUsize::new(0),
            #[cfg(test)]
            build_panics: std::sync::atomic::AtomicBool::new(false),
            #[cfg(test)]
            plan_builds: AtomicUsize::new(0),
        })
    }

    /// Compile `graph_json`, dropping its credentials (tests that read no
    /// cloud path).
    #[cfg(test)]
    pub(crate) fn compile_json(graph_json: &str) -> PolarsResult<Self> {
        Self::compile(&super::credentials::split(graph_json)?.0)
    }

    /// The compiled form of one node, by id.
    #[cfg(test)]
    pub(super) fn node_plan(&self, node_id: &str) -> &NodePlan {
        &self.plan[self.node_index[node_id]]
    }

    /// The parsed (compile-time) graph.
    pub fn graph(&self) -> &UnifiedGraph {
        &self.graph
    }
}

/// Prepare every parameter in the graph for execution, returning how many
/// plugin inputs the graph reads (one past the highest slot or column binding).
///
/// Slots arrive already positional, so nothing is bound by name; this only
/// finds the highest one.
pub(super) fn prepare_graph_params(graph: &mut UnifiedGraph) -> PolarsResult<usize> {
    let mut inputs = 1;
    for node in graph.nodes.values_mut() {
        if let NodeInput::Decode { column, source } = &node.input {
            inputs = inputs.max(column + 1);
            source.visit_inputs(&mut |_, input| {
                if let view_buffer::mode::RowInput::Slot(slot) = input {
                    inputs = inputs.max(slot + 1);
                }
            });
        }
        for op in &node.ops {
            inputs = inputs.max(op.min_inputs());
        }
    }
    Ok(inputs)
}

/// Plan every node of `graph` and return each output's spec, sorted by alias.
///
/// The one planner: each node starts from its source's state (a root) or its
/// primary upstream's final state, and each op is applied by [`plan::step`] —
/// the function the Python builder calls per append — with the states planned
/// so far as the nodes an op may read by id. With `input_dtypes`, a root whose
/// source resolves its element type or rank from the input column
/// ([`Source::resolves_from_column`]) starts from what that column reveals.
///
/// Shared by the schema (`unified_output_dtype`) and execution entry points,
/// so the published schema and the executed one cannot diverge. Per call,
/// never cached: the column refinement depends on the input dtypes.
pub(crate) fn resolved_output_specs(
    graph: &UnifiedGraph,
    input_dtypes: &[DataType],
) -> PolarsResult<Vec<(String, OutputSpec)>> {
    let states = planned_node_states(graph, input_dtypes, |_, _, _| Ok(()))?;

    let mut specs: Vec<(String, OutputSpec)> = graph
        .outputs
        .iter()
        // Every output's node was planned: parsing refused an unknown one,
        // and the topological order starts from the outputs.
        .map(|(alias, out)| {
            (
                alias.clone(),
                OutputSpec::planned(
                    out,
                    &states[&out.node],
                    graph.ends_in_histogram_buckets(&out.node),
                ),
            )
        })
        .collect();
    specs.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(specs)
}

/// For each node, what of its final state is unknown only because a root
/// that takes it from its column has not seen that column: the facts
/// `.sink()` leaves to the column ([`ColumnFacts::Pending`]), `None` where
/// there are none. Planned without columns, as `.sink()` checks a graph.
///
/// Each fact — element type, rank, sizes — is tracked on its own, through
/// every op: a root owes a fact its column supplies and the source leaves
/// unknown; an op's unknown result is owed when at least one of its inputs
/// (its own, then each operand) has the fact unknown and every such input
/// owes it. So an unknown an op makes itself, or one a root that never reads
/// a column left (an `image_bytes` dtype), is refused now, wherever in the
/// graph the column-reading root sits.
///
/// [`ColumnFacts::Pending`]: crate::graph::encode::ColumnFacts::Pending
pub(crate) fn column_facts_pending(
    graph: &UnifiedGraph,
) -> PolarsResult<HashMap<String, Option<crate::graph::encode::ColumnFacts>>> {
    use crate::plan::State;

    /// Which facts are unknown in a state, and which of those are owed.
    #[derive(Clone, Copy, Default)]
    struct Facts {
        dtype: bool,
        rank: bool,
        sizes: bool,
    }
    fn unknown(state: &State) -> Facts {
        Facts {
            dtype: !state.dtype.is_concrete(),
            rank: state.shape.rank().is_none(),
            sizes: state.shape.concrete().is_none(),
        }
    }
    fn owed_after(after: Facts, inputs: &[(Facts, Facts)]) -> Facts {
        let one = |fact: fn(&Facts) -> bool| {
            fact(&after)
                && inputs.iter().any(|(unknown, _)| fact(unknown))
                && inputs
                    .iter()
                    .all(|(unknown, owed)| !fact(unknown) || fact(owed))
        };
        Facts {
            dtype: one(|f| f.dtype),
            rank: one(|f| f.rank),
            sizes: one(|f| f.sizes),
        }
    }

    let mut owed: HashMap<String, Facts> = HashMap::new();
    let mut finals: HashMap<String, State> = HashMap::new();
    let mut current: Option<(State, Facts)> = None;
    planned_node_states(graph, &[], |node_id, op_index, state| {
        let node = &graph.nodes[node_id];
        let facts = match op_index {
            None => match &node.input {
                NodeInput::Decode { source, .. } => {
                    let unknown = unknown(state);
                    let column = source.resolves_from_column();
                    Facts {
                        dtype: column && unknown.dtype,
                        rank: column && unknown.rank,
                        sizes: column && source.column_may_fix_sizes() && unknown.sizes,
                    }
                }
                NodeInput::Node(up) => owed[up],
            },
            Some(i) => {
                let (before, before_owed) =
                    current.take().expect("a node's entry is visited first");
                let mut inputs = vec![(unknown(&before), before_owed)];
                for operand in node.ops[i].operands() {
                    inputs.push((unknown(&finals[&operand.0]), owed[&operand.0]));
                }
                owed_after(unknown(state), &inputs)
            }
        };
        current = Some((state.clone(), facts));
        if op_index.map_or(node.ops.is_empty(), |i| i + 1 == node.ops.len()) {
            owed.insert(node_id.to_string(), facts);
            finals.insert(node_id.to_string(), state.clone());
        }
        Ok(())
    })?;
    Ok(owed
        .into_iter()
        .map(|(node, f)| {
            let pending = (f.dtype || f.rank || f.sizes).then_some(
                crate::graph::encode::ColumnFacts::Pending {
                    dtype: f.dtype,
                    rank: f.rank,
                    sizes: f.sizes,
                },
            );
            (node, pending)
        })
        .collect())
}

/// Plan every node of `graph` in execution order, returning the state each
/// leaves. `visit(node_id, op_index, state)` sees the state entering a node
/// (`op_index` `None`) and the state after each of its ops (an error it
/// returns stops the planning), which is how
/// [`explain`](crate::graph::explain) describes the plan this function makes
/// rather than planning it a second time.
pub(crate) fn planned_node_states(
    graph: &UnifiedGraph,
    input_dtypes: &[DataType],
    mut visit: impl FnMut(&str, Option<usize>, &State) -> PolarsResult<()>,
) -> PolarsResult<crate::plan::Refs> {
    let mut states = crate::plan::Refs::new();
    for node_id in graph.topological_order() {
        let node = &graph.nodes[node_id];
        let mut state = match &node.input {
            NodeInput::Decode { column, source } => {
                let state = crate::plan::source_state(source);
                match input_dtypes.get(*column) {
                    Some(dt) if source.resolves_from_column() => {
                        source
                            .check_column(dt)
                            .map_err(|e| polars_err!(ComputeError: "node '{}': {}", node_id, e))?;
                        refine_by_column(state, dt)
                    }
                    _ => state,
                }
            }
            NodeInput::Node(up) => states[up].clone(),
        };
        visit(node_id, None, &state)?;
        for (i, op) in node.ops.iter().enumerate() {
            state = crate::plan::step(op, &state, &states)
                .map_err(|e| polars_err!(ComputeError: "node '{}': {}", node_id, e))?;
            visit(node_id, Some(i), &state)?;
        }
        states.insert(node_id.clone(), state);
    }
    Ok(states)
}

/// A root's state with what its input column reveals: a `List`/`Array`
/// column's nesting depth is the rank, and its leaf type (when it maps to a
/// buffer element) the dtype. A binary or string column reveals neither — a
/// PNG decodes u8 or u16 — so its state is left as the source planned it.
pub(super) fn refine_by_column(mut state: State, column: &DataType) -> State {
    use crate::plan::PlannedShape;

    let (leaf, sizes) = peel_nesting(column);
    if sizes.is_empty() {
        return state;
    }
    // Every size the column's type fixes (an `Array` level) is known; a
    // `List` level's varies per row. Known facts are planned, never dropped.
    match &state.shape {
        PlannedShape::Unranked { .. } => state.shape = PlannedShape::Ranked(sizes),
        PlannedShape::Ranked(planned) if planned.len() == sizes.len() => {
            state.shape =
                PlannedShape::Ranked(planned.iter().zip(&sizes).map(|(p, c)| p.or(*c)).collect());
        }
        PlannedShape::Ranked(_) => {}
    }
    if !state.dtype.is_concrete() {
        if let Some(dtype) = dtype_from_polars_leaf(&leaf) {
            state.dtype = PlannedDType::Known(dtype);
        }
    }
    state
}

/// Peel List/Array nesting: the leaf dtype, and each level's size, outermost
/// first — `Some(n)` for a fixed-size `Array`, `None` for a `List`.
pub(super) fn peel_nesting(dt: &DataType) -> (DataType, Vec<Option<usize>>) {
    let (inner, size) = match dt {
        DataType::List(inner) => (inner, None),
        DataType::Array(inner, n) => (inner, Some(*n)),
        other => return (other.clone(), Vec::new()),
    };
    let (leaf, mut sizes) = peel_nesting(inner);
    sizes.insert(0, size);
    (leaf, sizes)
}

/// How many times each node's output is read, by position in `order`: as a
/// node's input (its first upstream), as an operand of a step
/// ([`GraphStep::operands`], the one list of the other nodes a step reads)
/// and as a graph output.
///
/// A node read exactly once, as another node's input, is that node's to
/// consume: nothing reads it afterwards, so its buffer can be moved rather
/// than shared. Anything else keeps it shared, so an unrecognised reader can
/// only cost a copy, never corrupt a value another reader sees.
/// For each node, the `plan` position of the last node to read it, as its
/// input or an operand; `None` for a graph output, which is read when the
/// row's outputs are encoded, after every node has run.
pub(super) fn last_readers(
    graph: &UnifiedGraph,
    order: &[String],
    node_index: &HashMap<String, usize>,
) -> Vec<Option<usize>> {
    let mut last = vec![None; order.len()];
    for (position, node_id) in order.iter().enumerate() {
        for dependency in graph.nodes[node_id].dependencies() {
            last[node_index[dependency]] = Some(position);
        }
    }
    for spec in graph.outputs.values() {
        if let Some(&i) = node_index.get(spec.node.as_str()) {
            last[i] = None;
        }
    }
    last
}

pub(super) fn node_readers(
    graph: &UnifiedGraph,
    order: &[String],
    node_index: &HashMap<String, usize>,
) -> Vec<usize> {
    let mut readers = vec![0usize; order.len()];
    let mut read = |id: &str| {
        if let Some(&i) = node_index.get(id) {
            readers[i] += 1;
        }
    };
    for node_id in order {
        for dependency in graph.nodes[node_id].dependencies() {
            read(dependency);
        }
    }
    for spec in graph.outputs.values() {
        read(&spec.node);
    }
    readers
}
