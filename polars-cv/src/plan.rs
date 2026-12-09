//! The planner: a pipeline's [`Plan`] and the step that extends it.
//!
//! [`step`] takes the state at one op boundary and one typed op and returns
//! the state after it — the input-domain check, the op's own validation over
//! what the plan knows, and the schema fold (domain, dtype, and the shape the
//! op's symbolic `shape` gives, one size per dimension of its rank). One call
//! cannot be half-applied.
//!
//! [`Plan`] is a pipeline's source, its typed ops and the state at every op
//! boundary, and the only record of them: Python holds the plan object, and
//! every change to it (an append, a slice, a reorder, a pass, a rebase onto an
//! upstream node) is a method here that plans each op it keeps with [`step`].
//!
//! An op that reads other graph nodes (`GraphStep::operands`: a binary op's
//! other operand, a mask, merged channels, a canvas node) plans over them all:
//! each one's planned state is a further input to its `shape` and `validate`,
//! read from the states the caller passes by node id, and a node with no
//! planned state is refused rather than planned around.

use pyo3::prelude::*;

use crate::formats::Format as _;
use crate::py_value_error;
use view_buffer::ops::{Dim, Domain, HistogramOutput};
use view_buffer::PlannedDType;

use crate::graph::step::GraphStep;

/// What the planner knows about a buffer's shape: the one representation of
/// its rank and sizes, so a size past the rank cannot be held.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum PlannedShape {
    /// The rank is known: one entry per axis, `None` where the size is not
    /// (a per-row size is unknown at plan time).
    Ranked(Vec<Option<usize>>),
    /// The rank is not known. `leading[i]` is the size axis `i` has *if the
    /// data has that axis* (an `assert_shape(height=...)` over a list column);
    /// trailing unknowns are trimmed, so equal knowledge compares equal.
    Unranked { leading: Vec<Option<usize>> },
}

impl PlannedShape {
    /// Nothing known, not even the rank.
    pub(crate) fn unknown() -> Self {
        PlannedShape::Unranked {
            leading: Vec::new(),
        }
    }

    /// A known rank (or none) with no sizes known.
    pub(crate) fn of_rank(rank: Option<usize>) -> Self {
        match rank {
            Some(n) => PlannedShape::Ranked(vec![None; n]),
            None => PlannedShape::unknown(),
        }
    }

    /// Leading sizes over an unknown rank, trailing unknowns trimmed.
    fn unranked(mut leading: Vec<Option<usize>>) -> Self {
        while leading.last() == Some(&None) {
            leading.pop();
        }
        PlannedShape::Unranked { leading }
    }

    pub(crate) fn rank(&self) -> Option<usize> {
        match self {
            PlannedShape::Ranked(sizes) => Some(sizes.len()),
            PlannedShape::Unranked { .. } => None,
        }
    }

    /// The sizes held: one per axis when ranked, the leading ones otherwise.
    pub(crate) fn sizes(&self) -> &[Option<usize>] {
        match self {
            PlannedShape::Ranked(sizes) | PlannedShape::Unranked { leading: sizes } => sizes,
        }
    }

    /// The whole shape, when the rank and every size are known.
    pub(crate) fn concrete(&self) -> Option<Vec<usize>> {
        match self {
            PlannedShape::Ranked(sizes) => sizes.iter().copied().collect(),
            PlannedShape::Unranked { .. } => None,
        }
    }

    /// The shape an op consumes, symbolically: each known size, and
    /// `Input(k)` for an unknown one. `None` when the rank is unknown.
    fn symbolic(&self) -> Option<Vec<Dim>> {
        match self {
            PlannedShape::Ranked(sizes) => Some(
                sizes
                    .iter()
                    .enumerate()
                    .map(|(axis, size)| size.map_or(Dim::Input(axis), Dim::Known))
                    .collect(),
            ),
            PlannedShape::Unranked { .. } => None,
        }
    }

    /// The wire form: `{"ndim": n | null, "dims": [...]}` (the pickle's).
    fn wire(&self) -> serde_json::Value {
        serde_json::json!({"ndim": self.rank(), "dims": self.sizes()})
    }
}

/// The planner's state at one op boundary — the one representation of it.
///
/// Typed throughout: a [`Domain`], a [`PlannedDType`] (the dtype lattice the
/// execution side resolves with too), and a [`PlannedShape`]. Python holds
/// these objects as they are (`polars_cv._lib.PlanState`) and reads the wire
/// spellings through its getters; it never builds or edits one. Nothing about
/// it crosses the graph wire: the graph loader plans the graph itself
/// ([`resolved_output_specs`](crate::graph::resolved_output_specs)).
#[pyclass(frozen, from_py_object, module = "polars_cv._lib", name = "PlanState")]
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct State {
    pub domain: Domain,
    pub dtype: PlannedDType,
    pub shape: PlannedShape,
}

/// A [`State`]'s pickle form, read strictly (an unknown field is refused).
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct WireState {
    #[serde(deserialize_with = "wire_domain")]
    domain: Domain,
    #[serde(deserialize_with = "wire_dtype")]
    dtype: PlannedDType,
    #[serde(default)]
    ndim: Option<usize>,
    #[serde(default)]
    dims: Vec<Option<usize>>,
}

impl<'de> serde::Deserialize<'de> for State {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        State::from_wire(WireState::deserialize(d)?).map_err(serde::de::Error::custom)
    }
}

impl State {
    fn from_wire(w: WireState) -> Result<State, String> {
        let shape = match w.ndim {
            Some(n) if w.dims.len() == n => PlannedShape::Ranked(w.dims),
            Some(n) => {
                return Err(format!(
                    "a rank-{n} state carries {} sizes: {:?}",
                    w.dims.len(),
                    w.dims
                ))
            }
            None => PlannedShape::unranked(w.dims),
        };
        Ok(State {
            domain: w.domain,
            dtype: w.dtype,
            shape,
        })
    }
}

fn wire_domain<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Domain, D::Error> {
    crate::catalog::param::literal_field(d)
}

fn wire_dtype<'de, D: serde::Deserializer<'de>>(d: D) -> Result<PlannedDType, D::Error> {
    use serde::de::Error;
    let name = <String as serde::Deserialize>::deserialize(d)?;
    PlannedDType::parse(&name).ok_or_else(|| D::Error::custom(format!("unknown dtype {name:?}")))
}

#[pymethods]
impl State {
    /// The placeholder state of a pipeline with no source and no op yet: a
    /// buffer, nothing known. Its first op replaces it with the domain that op
    /// reads (`Plan::pushed`), so it never refuses a continuation's first op.
    #[new]
    fn unsourced() -> Self {
        State::new(
            Domain::Buffer,
            PlannedDType::Unknown,
            PlannedShape::unknown(),
        )
    }

    /// ``buffer``, ``contour``, ``scalar`` or ``vector``.
    #[getter(domain)]
    fn py_domain(&self) -> &'static str {
        self.domain.name()
    }

    /// The element dtype (``u8``, ``f32``, …), ``auto_float`` when only known
    /// to be a float, or ``auto`` when not known until decode.
    #[getter(dtype)]
    fn py_dtype(&self) -> &'static str {
        self.dtype.as_str()
    }

    /// The rank, or ``None`` when not known at plan time.
    #[getter(ndim)]
    fn py_ndim(&self) -> Option<usize> {
        self.shape.rank()
    }

    /// Known sizes, one per dimension when the rank is known (``None`` is
    /// unknown or per-row); over an unknown rank, the sizes declared for the
    /// leading dimensions.
    #[getter(dims)]
    fn py_dims<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, pyo3::types::PyTuple>> {
        pyo3::types::PyTuple::new(py, self.shape.sizes())
    }

    fn __eq__(&self, other: &Self) -> bool {
        self == other
    }

    fn __repr__(&self) -> String {
        format!(
            "PlanState(domain={:?}, dtype={:?}, ndim={:?}, dims={:?})",
            self.domain.name(),
            self.dtype.as_str(),
            self.shape.rank(),
            self.shape.sizes(),
        )
    }

    fn __copy__(slf: Py<Self>) -> Py<Self> {
        slf
    }

    fn __deepcopy__(slf: Py<Self>, _memo: &Bound<'_, PyAny>) -> Py<Self> {
        slf
    }

    /// The pickled form (JSON).
    fn _wire(&self) -> String {
        let mut wire = self.shape.wire();
        wire["domain"] = self.domain.name().into();
        wire["dtype"] = self.dtype.as_str().into();
        wire.to_string()
    }

    /// Pickled by value, through the wire form.
    fn __reduce__(slf: &Bound<'_, Self>) -> PyResult<(Py<PyAny>, (String,))> {
        let restore = slf
            .py()
            .import("polars_cv._lib")?
            .getattr("_plan_state_from_json")?;
        Ok((restore.unbind(), (slf.get()._wire(),)))
    }
}

/// Unpickle a [`State`] (see `State::__reduce__`).
#[pyfunction]
pub(crate) fn _plan_state_from_json(wire: &str) -> PyResult<State> {
    crate::wire::from_str(wire).map_err(py_value_error)
}

/// The keyword names `assert_shape` gives dimensions 0, 1 and 2.
pub(crate) const DIM_NAMES: [&str; 3] = ["height", "width", "channels"];

/// How an `assert_shape` names dimension `axis`: its keyword for a leading
/// (keyword) declaration, its position in `dims=` otherwise.
pub(crate) fn declared_name(axis: usize, exact: bool) -> String {
    match DIM_NAMES.get(axis) {
        Some(name) if !exact => (*name).to_string(),
        _ => format!("dims[{axis}]"),
    }
}

/// Where an `assert_shape` declaration and a shape disagree.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Mismatch {
    /// `dims=` pins a rank the shape does not have.
    Rank { declared: usize, have: usize },
    /// A declared size names an axis the shape does not have.
    MissingAxis { axis: usize, rank: usize },
    /// A declared size differs from the shape's.
    Size {
        axis: usize,
        declared: usize,
        have: usize,
    },
}

/// `shape` with the declaration applied: `dims` are the declared sizes
/// (`None` declares nothing about that axis, a per-row size included) and
/// `exact` pins the rank to their count; otherwise they are the leading axes'.
/// The first way the two disagree is refused.
///
/// The one reading of a declaration: the planner applies it to the planned
/// shape, and execution checks each row by applying it to the row's shape.
pub(crate) fn apply_declaration(
    shape: &PlannedShape,
    dims: &[Option<usize>],
    exact: bool,
) -> Result<PlannedShape, Mismatch> {
    let mut sizes = match shape {
        PlannedShape::Ranked(have) => {
            if exact && have.len() != dims.len() {
                return Err(Mismatch::Rank {
                    declared: dims.len(),
                    have: have.len(),
                });
            }
            if let Some(axis) = (have.len()..dims.len()).find(|&a| dims[a].is_some()) {
                return Err(Mismatch::MissingAxis {
                    axis,
                    rank: have.len(),
                });
            }
            have.clone()
        }
        // An exact declaration pins the rank; the sizes held for axes past
        // it described data that does not exist, so they go.
        PlannedShape::Unranked { leading } if exact => (0..dims.len())
            .map(|axis| leading.get(axis).copied().flatten())
            .collect(),
        PlannedShape::Unranked { leading } => {
            let mut leading = leading.clone();
            leading.resize(leading.len().max(dims.len()), None);
            leading
        }
    };
    for (axis, declared) in dims.iter().enumerate() {
        let Some(declared) = *declared else { continue };
        match sizes[axis] {
            Some(have) if have != declared => {
                return Err(Mismatch::Size {
                    axis,
                    declared,
                    have,
                })
            }
            _ => sizes[axis] = Some(declared),
        }
    }
    Ok(match shape {
        PlannedShape::Ranked(_) => PlannedShape::Ranked(sizes),
        PlannedShape::Unranked { .. } if exact => PlannedShape::Ranked(sizes),
        PlannedShape::Unranked { .. } => PlannedShape::unranked(sizes),
    })
}

/// The planned states of the other graph nodes an op may read by id (a binary
/// op's `other`, a canvas taken from another node). The builder passes the
/// referenced lazy expressions' states; the graph loader passes every node
/// planned so far. An op naming a node with no planned state is refused.
pub(crate) type Refs = std::collections::HashMap<String, State>;

fn referenced<'a>(refs: &'a Refs, op: &str, node: &str) -> Result<&'a State, String> {
    refs.get(node)
        .ok_or_else(|| format!("{op}() reads node '{node}', which has no planned state"))
}

/// Apply an `assert_shape` declaration to `state`, refusing one the state
/// contradicts: a rank that is already known differently, a dimension the
/// rank does not have, or a size that disagrees with a known one. A per-row
/// size is declared but is no plan-time fact.
fn declare(
    state: &State,
    dims: &[Option<crate::catalog::Param<u32>>],
    exact: bool,
) -> Result<State, String> {
    use crate::catalog::Param;

    let sizes: Vec<Option<usize>> = dims
        .iter()
        .map(|d| match d {
            Some(Param::Lit(size)) => Some(*size as usize),
            Some(Param::Slot(_) | Param::This(_)) | None => None,
        })
        .collect();
    let shape = apply_declaration(&state.shape, &sizes, exact).map_err(|m| match m {
        Mismatch::Rank { declared, have } => format!(
            "assert_shape(dims=...) declares a rank-{declared} output, but this pipeline is \
             already known to produce rank {have}. Drop the assertion, or correct its length."
        ),
        Mismatch::MissingAxis { axis, rank } => format!(
            "assert_shape({}=...) names dimension {axis}, which a rank-{rank} output does not \
             have. The shape keywords are positional — {} are dimensions 0, 1 and 2 — so use \
             assert_shape(dims=[...]) for anything that is not an [H, W, C] image.",
            declared_name(axis, exact),
            DIM_NAMES.join(", ")
        ),
        Mismatch::Size {
            axis,
            declared,
            have,
        } => {
            let name = declared_name(axis, exact);
            let what = match DIM_NAMES.get(axis) {
                Some(keyword) if !exact => format!("{keyword} {have}"),
                _ => format!("size {have} of dimension {axis}"),
            };
            format!(
                "assert_shape({name}={declared}) contradicts the {what} the pipeline already \
                 establishes at this point. An assertion cannot change what the data is — \
                 remove it, or fix the value."
            )
        }
    })?;
    Ok(State {
        shape,
        ..state.clone()
    })
}

/// `op` entering `state`, with each `this` parameter whose sizes the plan
/// knows replaced by its value: the op the rules read ([`step`]) and the op
/// the graph is given ([`Plan::wire_ops`]), so a fully bound op resolves once
/// at execution rather than per row. `this` is refused where the op is given
/// no buffer. The plan keeps the op as written, so a pipeline replanned onto
/// another input binds again; execution evaluates whatever is still unbound
/// per row.
pub(crate) fn bound<'o>(
    op: &'o crate::catalog::TypedOp,
    state: &State,
) -> Result<std::borrow::Cow<'o, crate::catalog::TypedOp>, String> {
    if !op.reads_shape() {
        return Ok(std::borrow::Cow::Borrowed(op));
    }
    if state.domain != Domain::Buffer {
        return Err(format!(
            "{}(): `this` reads the buffer an op is given, and this op's input \
             is in the {} domain",
            op.name(),
            state.domain.name()
        ));
    }
    let mut b = op.clone();
    let planned = view_buffer::mode::PlannedThis {
        rank: state.shape.rank(),
        dims: state.shape.sizes(),
    };
    b.bind_this(&planned)
        .map_err(|e| format!("{}: {e}", op.name()))?;
    Ok(std::borrow::Cow::Owned(b))
}

/// The state after appending `op` to `state`. See the module docs.
pub(crate) fn step(
    op: &crate::catalog::TypedOp,
    state: &State,
    refs: &Refs,
) -> Result<State, String> {
    use crate::catalog::TypedOp;
    use view_buffer::ops::PlannedInput;

    // `this` bound wherever the plan knows the sizes it reads, so the rules
    // below see a literal.
    let op = &*bound(op, state)?;

    // The op is read as it is: every rule below is the step's own, over its
    // literal values, and a per-row value is unknown — never stood in for.
    // A check's message names its op (`blur: sigma -1 is ...`), as the
    // per-row resolve reports it: no second prefix here.
    op.check()?;
    let step = op;

    // Input domain, from the step's own contract.
    let accepted = step.input_domains();
    if !accepted.contains(&state.domain) {
        let expected: Vec<&str> = accepted.iter().map(|d| d.name()).collect();
        return Err(format!(
            "{}() expects {} input but pipeline is currently in {} domain. Add a \
             domain-converting operation (e.g., rasterize() for contour→buffer, \
             extract_contours() for buffer→contour).",
            op.name(),
            expected.join(" or "),
            state.domain.name()
        ));
    }
    // A declaration's whole effect is on the plan.
    if let TypedOp::Graph(crate::catalog::graph::GraphOp::AssertShape { dims, exact }) = op {
        return declare(state, dims, exact.get());
    }

    // The nodes this step reads by id, as the plan holds them: its further
    // inputs, after its own.
    let operands: Vec<&State> = step
        .operands()
        .into_iter()
        .map(|node| referenced(refs, op.name(), &node.0))
        .collect::<Result<_, _>>()?;
    let readable = step.operand_domains();
    if let Some((node, other)) = step
        .operands()
        .into_iter()
        .zip(&operands)
        .find(|(_, other)| !readable.contains(&other.domain))
    {
        let expected: Vec<&str> = readable.iter().map(|d| d.name()).collect();
        return Err(format!(
            "{}() reads node '{}' as {} input, but that node is in the {} domain.",
            op.name(),
            node.0,
            expected.join(" or "),
            other.domain.name()
        ));
    }
    let binary = match step {
        GraphStep::Graph(graph) => graph.binary().map(|(binary, _)| binary),
        _ => None,
    };
    // A scalar meets only a scalar: its one value has no shape to hold a
    // buffer or vector to, even one whose rank the plan does not know.
    if binary.is_some() {
        if let Some(other) = operands
            .iter()
            .find(|o| (o.domain == Domain::Scalar) != (state.domain == Domain::Scalar))
        {
            return Err(format!(
                "{}() combines a {} with a {}: a scalar combines only with a \
                 scalar (reduce the other side first)",
                op.name(),
                state.domain.name(),
                other.domain.name()
            ));
        }
    }
    let dtype = match (binary, operands.first()) {
        (Some(binary), Some(other)) => binary_dtype(binary, state.dtype, other.dtype),
        _ => single_input_dtype(step, state.dtype),
    };

    // Every input's shape, symbolically where its rank is known.
    let shape = step.shape();
    let own = input_dims(step, state);
    let ranked: Vec<Option<Vec<Dim>>> = std::iter::once(own)
        .chain(operands.iter().map(|o| o.shape.symbolic()))
        .collect();
    let held: Vec<&[Option<usize>]> = std::iter::once(state.shape.sizes())
        .chain(operands.iter().map(|o| o.shape.sizes()))
        .collect();

    // The step's own validation over what the plan knows of its inputs: every
    // error is a verdict on a known fact, so each is raised. An input of
    // unknown rank gives it nothing to decide.
    if let Some(inputs) = ranked
        .iter()
        .map(Option::as_deref)
        .collect::<Option<Vec<&[Dim]>>>()
    {
        let dtypes: Vec<PlannedDType> = std::iter::once(state.dtype)
            .chain(operands.iter().map(|o| o.dtype))
            .collect();
        step.validate(&inputs, &dtypes)
            .map_err(|e| format!("{}(): {e}", op.name()))?;
    }

    let ranks: Vec<Option<usize>> = ranked.iter().map(|d| d.as_ref().map(Vec::len)).collect();
    let out_domain = step.output_domain(state.domain);
    // Scalar and vector domains pin the rank whatever the shape says.
    let ndim = match out_domain {
        Domain::Scalar => Some(0),
        Domain::Vector => Some(1),
        Domain::Buffer | Domain::Contour => shape.rank(&ranks),
    };
    let inputs: Vec<PlannedInput<'_>> = ranked
        .iter()
        .zip(&held)
        .map(|(dims, sizes)| match dims {
            Some(dims) => PlannedInput::Ranked(dims),
            None => PlannedInput::Unranked(sizes),
        })
        .collect();
    let sizes = shape.dims_over(&inputs);
    // The rank decides which sizes exist: a scalar has none, a vector its one.
    let planned = match ndim {
        Some(n) => PlannedShape::Ranked(
            (0..n)
                .map(|axis| sizes.get(axis).copied().flatten())
                .collect(),
        ),
        None => PlannedShape::unranked(sizes),
    };

    Ok(State {
        domain: out_domain,
        dtype,
        shape: planned,
    })
}

/// An op's output dtype from its own one-input rule, over the planned input
/// dtype — the one dtype lattice ([`OutputDTypeRule::resolve_planned`]).
///
/// Histogram buckets are struct-encoded by the sink, so their element dtype is
/// an encoding concern, not a schema one: unknown.
///
/// [`OutputDTypeRule::resolve_planned`]: view_buffer::OutputDTypeRule::resolve_planned
fn single_input_dtype(step: &crate::catalog::TypedOp, dtype: PlannedDType) -> PlannedDType {
    match step {
        GraphStep::Histogram(h) if h.output.get() == HistogramOutput::Buckets => {
            PlannedDType::Unknown
        }
        _ => step.output_dtype_rule().resolve_planned(dtype),
    }
}

impl State {
    pub(crate) fn new(domain: Domain, dtype: PlannedDType, shape: PlannedShape) -> State {
        State {
            domain,
            dtype,
            shape,
        }
    }

    /// What an unsourced pipeline's first op tells of the state before it:
    /// only its domain, read off the op's own contract (a buffer when it
    /// reads one, else the domain it reads), and nothing about dtype or shape.
    /// The node it is finally attached to plans it again from the real state.
    fn entering(op: &crate::catalog::TypedOp) -> State {
        let accepted = op.input_domains();
        let domain = if accepted.contains(&Domain::Buffer) {
            Domain::Buffer
        } else {
            match accepted.as_slice() {
                [only] => *only,
                // No op reads several domains without buffer among them; if
                // one ever does, its first op cannot say which it follows,
                // and the buffer placeholder is refused as before.
                _ => Domain::Buffer,
            }
        };
        State::new(domain, PlannedDType::Unknown, PlannedShape::unknown())
    }
}

/// The state a source hands the first op.
///
/// Exhaustive over the formats: what each decodes to is a fact about the
/// format.
pub(crate) fn source_state(source: &crate::formats::source::Source) -> State {
    use crate::formats::source::{ChannelLayout, Source};

    let buffer = |dtype: Option<view_buffer::DType>, ndim: Option<usize>| {
        let dtype = dtype.map_or(PlannedDType::Unknown, PlannedDType::Known);
        State::new(Domain::Buffer, dtype, PlannedShape::of_rank(ndim))
    };
    let dtype = source.dtype();
    match source {
        // Raw bytes decode to a flat 1-D buffer of the declared dtype.
        Source::Raw { .. } => buffer(dtype, Some(1)),
        // Decoded images are always `[H, W, C]`; the dtype is the caller's
        // assertion or unknown until decode (PNG u8, 16-bit PNG u16, TIFF ...),
        // and `C` the file's unless the source fixes the layout. An `auto`
        // source that fixes it routes only to an image decode
        // (`Source::route`), so it plans the same.
        Source::ImageBytes { .. } | Source::FilePath { .. } | Source::Auto { .. }
            if source.channel_layout() == Some(ChannelLayout::Rgb) =>
        {
            let dtype = dtype.map_or(PlannedDType::Unknown, PlannedDType::Known);
            State::new(
                Domain::Buffer,
                dtype,
                PlannedShape::Ranked(vec![None, None, Some(3)]),
            )
        }
        Source::ImageBytes { .. } | Source::FilePath { .. } => buffer(dtype, Some(3)),
        // Rank follows the column (nesting depth, blob header, or the path the
        // column's dtype routes to), known only with the input.
        // A tensor row carries its own shape, as a blob does.
        Source::Auto { .. }
        | Source::Blob { .. }
        | Source::List { .. }
        | Source::Array { .. }
        | Source::Tensor { .. } => buffer(dtype, None),
        // The column's contour set, as `extract_contours` publishes one:
        // f64 coordinates, no rank. Rasterizing is the `rasterize` op's.
        Source::Contour { .. } => State::new(
            Domain::Contour,
            PlannedDType::Known(view_buffer::DType::F64),
            PlannedShape::unknown(),
        ),
    }
}

/// The shape an op consumes, symbolically: each known size, and `Input(k)`
/// for an unknown one. `None` when the rank is unknown, so there is no shape
/// to reason about — except for a step that *builds* a buffer from another
/// domain (`rasterize`), which consumes no buffer at all.
pub(crate) fn input_dims(step: &crate::catalog::TypedOp, state: &State) -> Option<Vec<Dim>> {
    match state.shape.symbolic() {
        // A scalar's rank is 0, known: a binary op holds its operand to it.
        Some(dims) if !dims.is_empty() || state.domain == Domain::Scalar => Some(dims),
        _ if !step.input_domains().contains(&Domain::Buffer)
            && step.output_domain(state.domain) == Domain::Buffer =>
        {
            Some(Vec::new())
        }
        _ => None,
    }
}

/// A binary op's output dtype over both operands; unknown unless both are
/// known.
fn binary_dtype(
    op: view_buffer::BinaryOp,
    left: PlannedDType,
    right: PlannedDType,
) -> PlannedDType {
    match (left, right) {
        (PlannedDType::Known(l), PlannedDType::Known(r)) => {
            PlannedDType::Known(op.output_dtype(l, r))
        }
        _ => PlannedDType::Unknown,
    }
}

/// One appended op with what it was planned against: the state entering it
/// and the states of the nodes it reads by id. A rewrite plans it again from
/// these, so no per-position fact is ever carried across by hand.
#[derive(Debug, Clone)]
struct Planned {
    op: crate::catalog::TypedOp,
    entering: State,
    refs: Refs,
}

/// A pipeline's plan: its source, its typed ops and the state at every op
/// boundary — the one record of a `Pipeline`'s ops (Python holds only this,
/// its expression table and its node references).
///
/// Immutable: every rewrite (an append, a slice, a reorder, a deletion, a
/// rebase onto an upstream) returns a new plan whose every state was planned
/// by [`step`], so an op cannot be appended or moved with part of its
/// plan-time effect skipped. Expression parameters are `{"$slot": i}` over
/// the pipeline's own expression table; [`Plan::to_spec`] maps them onto a
/// graph's inputs.
#[pyclass(frozen, skip_from_py_object, module = "polars_cv._lib", name = "Plan")]
#[derive(Debug, Clone)]
pub(crate) struct Plan {
    source: Option<crate::formats::source::Source>,
    start: State,
    ops: Vec<Planned>,
    state: State,
    /// No source and no op yet, so nothing says what this pipeline follows:
    /// `start` is a placeholder until the first op, whose own input domain
    /// anchors it ([`Plan::pushed`]). A continuation (`Plan::continuing`)
    /// starts from a real upstream state and is never open; the source or
    /// upstream it is finally attached to plans every op again
    /// (`with_source`, `rebased`), so nothing goes unchecked.
    open: bool,
}

impl Plan {
    /// `ops` planned again from `start`, in order.
    fn replanned(
        source: Option<crate::formats::source::Source>,
        start: State,
        ops: impl IntoIterator<Item = (crate::catalog::TypedOp, Refs)>,
    ) -> Result<Plan, String> {
        let mut plan = Plan {
            source,
            start: start.clone(),
            ops: Vec::new(),
            state: start,
            open: false,
        };
        for (op, refs) in ops {
            plan = plan.pushed(op, refs)?;
        }
        Ok(plan)
    }

    fn pushed(mut self, op: crate::catalog::TypedOp, refs: Refs) -> Result<Plan, String> {
        if self.open {
            self.start = State::entering(&op);
            self.state = self.start.clone();
            self.open = false;
        }
        let next = step(&op, &self.state, &refs)?;
        let entering = std::mem::replace(&mut self.state, next);
        self.ops.push(Planned { op, entering, refs });
        Ok(self)
    }

    fn states(&self) -> Vec<State> {
        self.ops
            .iter()
            .map(|p| p.entering.clone())
            .chain(std::iter::once(self.state.clone()))
            .collect()
    }

    fn typed_ops(&self) -> Vec<crate::catalog::TypedOp> {
        self.ops.iter().map(|p| p.op.clone()).collect()
    }

    /// The state at op boundary `position`: entering that op, or the final
    /// state at the end.
    fn state_before(&self, position: usize) -> Result<State, String> {
        match position.cmp(&self.ops.len()) {
            std::cmp::Ordering::Less => Ok(self.ops[position].entering.clone()),
            std::cmp::Ordering::Equal => Ok(self.state.clone()),
            std::cmp::Ordering::Greater => Err(format!(
                "position {position} is past the plan's {} ops",
                self.ops.len()
            )),
        }
    }

    /// The ops at `positions`, in that order, planned again from the state at
    /// boundary `start` (default: entering the first of them).
    fn selected(&self, positions: &[usize], start: Option<usize>) -> Result<Plan, String> {
        let at = start.or(positions.first().copied()).unwrap_or(0);
        let start = self.state_before(at)?;
        let ops = positions
            .iter()
            .map(|&i| {
                self.ops
                    .get(i)
                    .map(|p| (p.op.clone(), p.refs.clone()))
                    .ok_or_else(|| format!("no op at position {i}"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut plan = Plan::replanned(self.source.clone(), start, ops)?;
        // An open plan has no ops, so selecting from it selects nothing.
        plan.open = self.open;
        Ok(plan)
    }

    /// A plan from its pickle wire (see `Plan::__reduce__`).
    fn from_wire(wire: &str) -> Result<Plan, String> {
        #[derive(serde::Deserialize)]
        #[serde(deny_unknown_fields)]
        struct WireOp {
            op: crate::catalog::TypedOp,
            refs: Refs,
        }
        #[derive(serde::Deserialize)]
        #[serde(deny_unknown_fields)]
        struct WirePlan {
            source: Option<crate::formats::source::Source>,
            start: State,
            #[serde(default)]
            open: bool,
            ops: Vec<WireOp>,
        }
        let plan: WirePlan = crate::wire::from_str(wire)?;
        if plan.open && (plan.source.is_some() || !plan.ops.is_empty()) {
            return Err("only an empty, sourceless plan is open".into());
        }
        let mut back = Plan::replanned(
            plan.source,
            plan.start,
            plan.ops.into_iter().map(|o| (o.op, o.refs)),
        )?;
        back.open = plan.open;
        Ok(back)
    }
}

/// A graph's node ids as the wire names them, keyed by build-time id.
pub(crate) type NodeMap = std::collections::HashMap<String, String>;

impl Plan {
    /// The node spec a graph serializes, with slot `i` renumbered to graph
    /// input `slot_map[i]` and each node an op reads (its
    /// [`operands`](crate::graph::step::GraphStep::operands)) renamed by
    /// `nodes`. Build-time node ids are generated per build, so the graph
    /// names nodes by position instead; then the same pipeline built twice
    /// serializes the same, which is what lets polars' CSE merge the plugin
    /// calls and the compiled-graph cache reuse an entry. A reference `nodes`
    /// does not name is refused rather than emitted under its build-time id.
    pub(crate) fn spec(
        &self,
        slot_map: &[usize],
        nodes: &NodeMap,
    ) -> Result<serde_json::Value, String> {
        let mut spec = serde_json::json!({
            "source": self.source.as_ref().map(wire),
            "ops": self.wire_ops(nodes, true)?,
        });
        remap_slots(&mut spec, slot_map)?;
        Ok(spec)
    }

    /// The graph node this plan is (`{"input": ..., "ops": [...]}`), reading
    /// `reads`, with slots and node references mapped as [`spec`](Self::spec)
    /// maps them. The one writer of a node's wire form: a root decodes its
    /// column through this plan's source, and a continuation reads a node and
    /// has no source, so a plan whose source contradicts its input is refused
    /// rather than written with a source nothing reads.
    pub(crate) fn node_spec(
        &self,
        slot_map: &[usize],
        nodes: &NodeMap,
        reads: Reads,
        bind: bool,
    ) -> Result<serde_json::Value, String> {
        let input = match (reads, &self.source) {
            (Reads::Column(column), Some(source)) => crate::graph::types::NodeInput::Decode {
                column,
                source: source.clone(),
            },
            (Reads::Node(node), None) => crate::graph::types::NodeInput::Node(node),
            (Reads::Column(column), None) => {
                return Err(format!(
                    "a node decoding input column {column} needs a source, and this plan \
                     has no source"
                ))
            }
            (Reads::Node(node), Some(_)) => {
                return Err(format!(
                    "a node reading node '{node}' has a source of its own, which nothing \
                     would read; continue the node without a source"
                ))
            }
        };
        let mut spec = serde_json::json!({
            "input": wire(&input),
            "ops": self.wire_ops(nodes, bind)?,
        });
        remap_slots(&mut spec, slot_map)?;
        Ok(spec)
    }

    /// Each op on the wire, with every node it reads renamed by `nodes`:
    /// as [`bound`] over the state it enters (`bind`), or as written.
    fn wire_ops(&self, nodes: &NodeMap, bind: bool) -> Result<Vec<serde_json::Value>, String> {
        let mut ops = Vec::with_capacity(self.ops.len());
        for planned in &self.ops {
            // As the rules read it: a `this` the plan decided is a literal.
            let mut op = if bind {
                bound(&planned.op, &planned.entering)?.into_owned()
            } else {
                planned.op.clone()
            };
            for node in op.operands_mut() {
                let named = nodes.get(&node.0).ok_or_else(|| {
                    format!(
                        "{}() reads node '{}', which is not in the graph",
                        planned.op.name(),
                        node.0
                    )
                })?;
                node.0.clone_from(named);
            }
            ops.push(wire(&op));
        }
        Ok(ops)
    }
}

/// What a graph node reads: plugin input `Column(i)`, or another node by its
/// wire id.
#[derive(Debug, FromPyObject)]
pub(crate) enum Reads {
    Column(usize),
    Node(String),
}

/// `value` with every `{"$slot": i}` replaced by `{"$slot": map[i]}`.
fn remap_slots(value: &mut serde_json::Value, map: &[usize]) -> Result<(), String> {
    use crate::catalog::param::SLOT_KEY;
    use serde_json::Value;
    match value {
        Value::Object(obj) if obj.len() == 1 && obj.contains_key(SLOT_KEY) => {
            let local = obj[SLOT_KEY]
                .as_u64()
                .and_then(|i| usize::try_from(i).ok())
                .ok_or_else(|| format!("a slot is a non-negative int, got {value}"))?;
            let global = *map
                .get(local)
                .ok_or_else(|| format!("slot {local} has no graph input (map of {})", map.len()))?;
            *value = serde_json::json!({ SLOT_KEY: global });
        }
        Value::Object(obj) => {
            for v in obj.values_mut() {
                remap_slots(v, map)?;
            }
        }
        Value::Array(items) => {
            for v in items {
                remap_slots(v, map)?;
            }
        }
        _ => {}
    }
    Ok(())
}

/// `value` on the wire: an object field that is `null` (an absent optional
/// setting) is left out, so an unset setting and an omitted one serialize
/// alike, and the graph JSON (the compiled-graph cache key) carries only what
/// was set.
pub(crate) fn wire<T: serde::Serialize>(value: &T) -> serde_json::Value {
    let mut value = serde_json::to_value(value).expect("a plan value always serializes");
    if let serde_json::Value::Object(obj) = &mut value {
        obj.retain(|_, v| !v.is_null());
    }
    value
}

fn parse_op(op_json: &str) -> PyResult<crate::catalog::TypedOp> {
    crate::wire::from_str(op_json).map_err(py_value_error)
}

#[pymethods]
impl Plan {
    /// The plan of a pipeline with no source and no ops.
    #[new]
    fn empty() -> Self {
        let start = State::unsourced();
        Plan {
            source: None,
            start: start.clone(),
            ops: Vec::new(),
            state: start,
            open: true,
        }
    }

    /// The plan of a sourceless pipeline that continues from `start`, the
    /// output state of the node it will follow (`LazyPipelineExpr`'s
    /// builders validate against it).
    #[staticmethod]
    fn continuing(start: State) -> Self {
        Plan {
            source: None,
            start: start.clone(),
            ops: Vec::new(),
            state: start,
            open: false,
        }
    }

    /// This plan with `source_json` as its source (validated against the
    /// format's typed definition) and its ops planned again from the state the
    /// source starts them in.
    fn with_source(&self, source_json: &str) -> PyResult<Plan> {
        let source: crate::formats::source::Source =
            crate::wire::from_str(source_json).map_err(py_value_error)?;
        let start = source_state(&source);
        let ops = self.ops.iter().map(|p| (p.op.clone(), p.refs.clone()));
        Plan::replanned(Some(source), start, ops).map_err(py_value_error)
    }

    /// This plan's ops planned again from `start`, the output state of the
    /// node they now follow. A node that follows another has no source.
    fn rebased(&self, start: State) -> PyResult<Plan> {
        let ops = self.ops.iter().map(|p| (p.op.clone(), p.refs.clone()));
        Plan::replanned(None, start, ops).map_err(py_value_error)
    }

    /// This plan with `op_json` appended. `refs` are the states of the nodes
    /// it reads by id.
    #[pyo3(signature = (op_json, refs=None))]
    fn push(&self, op_json: &str, refs: Option<Refs>) -> PyResult<Plan> {
        self.clone()
            .pushed(parse_op(op_json)?, refs.unwrap_or_default())
            .map_err(py_value_error)
    }

    /// The ops at `positions`, in that order, planned again from the state
    /// entering the first of them (`positions` empty: the state at `start`).
    /// A slice, a reorder and a deletion are each one call.
    #[pyo3(signature = (positions, start=None))]
    fn select(&self, positions: Vec<usize>, start: Option<usize>) -> PyResult<Plan> {
        self.selected(&positions, start).map_err(py_value_error)
    }

    /// The node-scope pass `pass_name` applied: the new plan, or `None` when
    /// it changes nothing.
    fn run_pass(&self, pass_name: &str) -> PyResult<Option<Plan>> {
        use crate::passes::{run, LogicalPass, Node};
        let pass = view_buffer::naming::lookup(LogicalPass::NAMED, pass_name)
            .ok_or_else(|| py_value_error(format!("unknown pass {pass_name:?}")))?;
        let (ops, states) = (self.typed_ops(), self.states());
        let order = run(
            pass,
            &Node {
                ops: &ops,
                states: &states,
            },
        )
        .map_err(py_value_error)?;
        order
            .map(|order| {
                let ops = order
                    .iter()
                    .map(|&i| (self.ops[i].op.clone(), self.ops[i].refs.clone()));
                Plan::replanned(self.source.clone(), self.start.clone(), ops)
            })
            .transpose()
            .map_err(py_value_error)
    }

    /// The state at op boundary `position`: entering that op, or the final
    /// state at the end.
    fn state_at(&self, position: usize) -> PyResult<State> {
        self.state_before(position).map_err(py_value_error)
    }

    /// The state after the last op.
    #[getter]
    fn state(&self) -> State {
        self.state.clone()
    }

    /// Whether the plan has a source.
    #[getter]
    fn has_source(&self) -> bool {
        self.source.is_some()
    }

    /// The source's format name, if any.
    #[getter]
    fn source_format(&self) -> Option<&'static str> {
        self.source.as_ref().map(|s| s.name())
    }

    fn __len__(&self) -> usize {
        self.ops.len()
    }

    /// The nodes this plan's ops read (each op's
    /// [`operands`](crate::graph::step::GraphStep::operands)), by build-time
    /// id, each once, in op order: the dependencies a node has beside its
    /// input, read from the same authority the graph executor reads.
    fn operands(&self) -> Vec<String> {
        let mut ids: Vec<String> = Vec::new();
        for planned in &self.ops {
            for node in planned.op.operands() {
                if !ids.contains(&node.0) {
                    ids.push(node.0.clone());
                }
            }
        }
        ids
    }

    /// Each op's wire JSON, with the pipeline's own slot numbers.
    fn ops_json(&self) -> Vec<String> {
        self.ops.iter().map(|p| wire(&p.op).to_string()).collect()
    }

    /// The source's wire JSON, with the pipeline's own slot numbers.
    fn source_json(&self) -> Option<String> {
        self.source.as_ref().map(|s| wire(s).to_string())
    }

    /// The node spec a graph serializes (`{"source": ..., "ops": [...]}`) with
    /// slot `i` renumbered to graph input `slot_map[i]` and every node it
    /// reads named by `node_map` (see [`Plan::spec`]).
    fn to_spec(&self, slot_map: Vec<usize>, node_map: NodeMap) -> PyResult<String> {
        self.spec(&slot_map, &node_map)
            .map(|spec| spec.to_string())
            .map_err(py_value_error)
    }

    /// The graph node this plan serializes as (`{"input": ..., "ops": [...]}`),
    /// reading `reads` — a plugin input position for a root, the wire id of
    /// the node it follows otherwise (see [`Plan::node_spec`]).
    #[pyo3(signature = (slot_map, node_map, reads, bind=true))]
    fn to_node(
        &self,
        slot_map: Vec<usize>,
        node_map: NodeMap,
        reads: Reads,
        bind: bool,
    ) -> PyResult<String> {
        self.node_spec(&slot_map, &node_map, reads, bind)
            .map(|spec| spec.to_string())
            .map_err(py_value_error)
    }

    fn __copy__(slf: Py<Self>) -> Py<Self> {
        slf
    }

    fn __deepcopy__(slf: Py<Self>, _memo: &Bound<'_, PyAny>) -> Py<Self> {
        slf
    }

    /// Pickled as its source and ops (with the states they read), and planned
    /// again when loaded.
    fn __reduce__(slf: &Bound<'_, Self>) -> PyResult<(Py<PyAny>, (String,))> {
        let plan = slf.get();
        let refs = |r: &Refs| -> serde_json::Value {
            r.iter()
                .map(|(k, v)| {
                    (
                        k.clone(),
                        crate::wire::from_str(&v._wire()).expect("wire state"),
                    )
                })
                .collect::<serde_json::Map<_, _>>()
                .into()
        };
        let wire = serde_json::json!({
            "source": plan.source,
            "start": crate::wire::from_str::<serde_json::Value>(&plan.start._wire()).expect("wire state"),
            "open": plan.open,
            "ops": plan.ops.iter().map(|p| serde_json::json!({"op": p.op, "refs": refs(&p.refs)})).collect::<Vec<_>>(),
        });
        let restore = slf
            .py()
            .import("polars_cv._lib")?
            .getattr("_plan_from_json")?;
        Ok((restore.unbind(), (wire.to_string(),)))
    }
}

/// Unpickle a [`Plan`] (see `Plan::__reduce__`).
#[pyfunction]
pub(crate) fn _plan_from_json(wire: &str) -> PyResult<Plan> {
    Plan::from_wire(wire).map_err(py_value_error)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn remap_slots_renumbers_every_slot_and_refuses_an_unmapped_one() {
        let mut v = json!({"op": "x", "a": {"$slot": 0}, "b": [1, {"$slot": 1}]});
        remap_slots(&mut v, &[5, 7]).unwrap();
        assert_eq!(
            v,
            json!({"op": "x", "a": {"$slot": 5}, "b": [1, {"$slot": 7}]})
        );
        let mut v = json!({"a": {"$slot": 2}});
        assert!(remap_slots(&mut v, &[0]).unwrap_err().contains("slot 2"));
    }

    #[test]
    fn a_spec_names_every_node_reference_by_its_wire_id() {
        let refs: Refs = [("node_3f2a".to_string(), image())].into();
        let plan = Plan::continuing(image())
            .pushed(op(json!({"op": "add", "other": "node_3f2a"})), refs.clone())
            .unwrap()
            .pushed(op(json!({"op": "apply_mask", "mask": "node_3f2a"})), refs)
            .unwrap();
        let nodes = [("node_3f2a".to_string(), "n1".to_string())].into();
        let spec = plan.spec(&[], &nodes).unwrap();
        assert_eq!(spec["ops"][0]["other"], "n1");
        assert_eq!(spec["ops"][1]["mask"], "n1");
        // A reference the map does not name is refused, never emitted raw.
        let err = plan.spec(&[], &NodeMap::new()).unwrap_err();
        assert!(err.contains("node_3f2a"), "{err}");
    }

    /// A plan writes its own node wire form: a root decodes its column
    /// through its source, a continuation reads a node and has no source.
    /// Neither mismatch can be written, so no dummy source reaches the wire.
    #[test]
    fn a_plan_writes_its_node_and_refuses_an_input_its_source_contradicts() {
        let source: crate::formats::source::Source =
            serde_json::from_value(json!({"format": "image_bytes"})).unwrap();
        let root = Plan::replanned(Some(source.clone()), source_state(&source), [])
            .unwrap()
            .pushed(op(json!({"op": "grayscale"})), Refs::new())
            .unwrap();
        let spec = root
            .node_spec(&[], &NodeMap::new(), Reads::Column(3), true)
            .unwrap();
        assert_eq!(spec["input"]["decode"]["column"], 3);
        assert_eq!(spec["input"]["decode"]["source"]["format"], "image_bytes");
        assert_eq!(spec["ops"][0]["op"], "grayscale");
        assert_eq!(spec.as_object().unwrap().len(), 2, "{spec}");

        let follow = Plan::continuing(image())
            .pushed(op(json!({"op": "grayscale"})), Refs::new())
            .unwrap();
        let spec = follow
            .node_spec(&[], &NodeMap::new(), Reads::Node("n0".into()), true)
            .unwrap();
        assert_eq!(spec["input"], json!({"node": "n0"}));

        let err = follow
            .node_spec(&[], &NodeMap::new(), Reads::Column(0), true)
            .unwrap_err();
        assert!(err.contains("has no source"), "{err}");
        let err = root
            .node_spec(&[], &NodeMap::new(), Reads::Node("n0".into()), true)
            .unwrap_err();
        assert!(err.contains("has a source"), "{err}");
    }

    #[test]
    fn wire_leaves_out_unset_fields_but_keeps_nulls_inside_values() {
        let v = wire(&json!({"a": null, "b": [null, 1], "c": {"d": null}}));
        assert_eq!(v, json!({"b": [null, 1], "c": {"d": null}}));
    }

    fn pushed(plan: Plan, op: serde_json::Value) -> Plan {
        plan.pushed(serde_json::from_value(op).unwrap(), Refs::new())
            .unwrap()
    }

    #[test]
    fn select_plans_the_kept_ops_again_from_the_state_entering_them() {
        let start = state("buffer", "u8", Some(3), [Some(10), Some(20), Some(3)]);
        let mut plan = Plan::continuing(start.clone());
        plan = pushed(
            plan,
            json!({"op": "resize", "height": 4, "width": 6, "filter": "bilinear"}),
        );
        plan = pushed(plan, json!({"op": "grayscale"}));
        plan = pushed(plan, json!({"op": "cast", "dtype": "f32"}));
        let whole = plan.selected(&[0, 1, 2], None).unwrap();
        assert_eq!(whole.states(), plan.states());
        // A suffix starts from the state entering it, even when it is empty.
        let tail = plan.selected(&[2], None).unwrap();
        assert_eq!(tail.state_before(0).unwrap(), plan.state_before(2).unwrap());
        assert_eq!(tail.state, plan.state);
        let empty = plan.selected(&[], Some(3)).unwrap();
        assert_eq!(empty.state, plan.state);
        // A reorder is planned, not carried: cast then grayscale.
        let reordered = plan.selected(&[0, 2, 1], None).unwrap();
        assert_eq!(reordered.state.dtype, plan.state.dtype);
        assert!(plan.selected(&[3], None).is_err());
    }

    #[test]
    fn a_plan_survives_its_pickle_wire() {
        let plan = pushed(
            Plan::continuing(state("buffer", "u8", Some(3), [None; 3])),
            json!({"op": "resize", "height": 4, "width": 6, "filter": "bilinear"}),
        );
        let wire = json!({
            "source": null,
            "start": crate::wire::from_str::<serde_json::Value>(&plan.start._wire()).unwrap(),
            "ops": [{"op": crate::wire::from_str::<serde_json::Value>(&plan.ops_json()[0]).unwrap(), "refs": {}}],
        });
        let back = Plan::from_wire(&wire.to_string()).unwrap();
        assert_eq!(back.states(), plan.states());
        assert_eq!(back.ops_json(), plan.ops_json());
    }

    #[test]
    fn an_unsourced_plan_enters_in_the_domain_its_first_op_reads() {
        // Nothing precedes a sourceless pipeline yet, so its first op says
        // what it must follow: a contour op starts it in the contour domain.
        let plan = pushed(
            Plan::empty(),
            json!({"op": "contour_simplify", "tolerance": 2.0}),
        );
        assert_eq!(plan.start.domain, Domain::Contour);
        assert_eq!(plan.start.dtype, PlannedDType::Unknown);
        assert_eq!(plan.state.domain, Domain::Contour);
        // A buffer op keeps the buffer entry it always had.
        let plan = pushed(Plan::empty(), json!({"op": "grayscale"}));
        assert_eq!(plan.start.domain, Domain::Buffer);
        // Only the first op anchors it: the second is checked against it.
        let err = plan
            .pushed(
                serde_json::from_value(json!({"op": "contour_simplify", "tolerance": 2.0}))
                    .unwrap(),
                Refs::new(),
            )
            .unwrap_err();
        assert!(err.contains("buffer domain"), "{err}");
    }

    #[test]
    fn a_continuing_plan_keeps_the_state_it_continues() {
        // A real upstream state is a fact, not an opening: it is never re-seeded.
        let plan = Plan::continuing(state("buffer", "auto", None, [None; 3]));
        let err = plan
            .pushed(
                serde_json::from_value(json!({"op": "contour_simplify", "tolerance": 2.0}))
                    .unwrap(),
                Refs::new(),
            )
            .unwrap_err();
        assert!(err.contains("buffer domain"), "{err}");
    }

    #[test]
    fn an_empty_unsourced_plan_survives_its_pickle_wire_still_open() {
        let wire = json!({
            "source": null,
            "start": crate::wire::from_str::<serde_json::Value>(&State::unsourced()._wire()).unwrap(),
            "open": true,
            "ops": [],
        });
        let back = Plan::from_wire(&wire.to_string()).unwrap();
        let plan = pushed(back, json!({"op": "contour_simplify", "tolerance": 2.0}));
        assert_eq!(plan.start.domain, Domain::Contour);
    }

    /// A state of rank `ndim` (or unknown) whose first sizes are `dims`.
    fn state(domain: &str, dtype: &str, ndim: Option<usize>, dims: [Option<usize>; 3]) -> State {
        let shape = match ndim {
            Some(n) => PlannedShape::Ranked(
                (0..n)
                    .map(|axis| dims.get(axis).copied().flatten())
                    .collect(),
            ),
            None => PlannedShape::unranked(dims.to_vec()),
        };
        State::new(
            view_buffer::naming::lookup(Domain::NAMED, domain).unwrap(),
            PlannedDType::parse(dtype).unwrap(),
            shape,
        )
    }

    /// The sizes of dimensions 0, 1 and 2 (`None` unknown or absent).
    fn dims3(s: &State) -> [Option<usize>; 3] {
        std::array::from_fn(|axis| s.shape.sizes().get(axis).copied().flatten())
    }

    fn image() -> State {
        state("buffer", "u8", Some(3), [Some(100), Some(50), Some(3)])
    }

    fn op(v: serde_json::Value) -> crate::catalog::TypedOp {
        serde_json::from_value(v).unwrap()
    }

    fn run(v: serde_json::Value, s: &State) -> Result<State, String> {
        step(&op(v), s, &Refs::new())
    }

    fn run_with(v: serde_json::Value, s: &State, refs: &[(&str, State)]) -> Result<State, String> {
        let refs: Refs = refs
            .iter()
            .map(|(k, v)| (k.to_string(), v.clone()))
            .collect();
        step(&op(v), s, &refs)
    }

    #[test]
    fn a_resize_replaces_hw_and_keeps_channels() {
        let out = run(
            json!({"op": "resize", "height": 4, "width": 6, "filter": "bilinear"}),
            &image(),
        )
        .unwrap();
        assert_eq!(dims3(&out), [Some(4), Some(6), Some(3)]);
        assert_eq!(
            (out.domain.name(), out.dtype.as_str(), out.shape.rank()),
            ("buffer", "u8", Some(3))
        );
    }

    #[test]
    fn an_op_that_keeps_hw_keeps_a_size_over_an_unknown_rank() {
        // H is a declared size over an unknown rank (assert_shape on a list).
        let s = state("buffer", "u8", None, [Some(7), None, None]);
        let out = run(json!({"op": "grayscale"}), &s).unwrap();
        assert_eq!(
            dims3(&out)[..2],
            [Some(7), None],
            "grayscale keeps H/W, so a declared H survives"
        );
    }

    #[test]
    fn a_size_an_op_changes_is_not_carried_over_an_unknown_rank() {
        // The declared H cannot survive a resize to 4, whatever the rank.
        let s = state("buffer", "u8", None, [Some(7), None, None]);
        let out = run(
            json!({"op": "resize", "height": 4, "width": 6, "filter": "bilinear"}),
            &s,
        )
        .unwrap();
        assert_ne!(
            dims3(&out)[0],
            Some(7),
            "a stale size was carried across a resize"
        );
    }

    #[test]
    fn hints_beyond_the_output_rank_are_cleared() {
        let out = run(
            json!({"op": "channel_select", "index": 0, "keepdims": false}),
            &image(),
        )
        .unwrap();
        assert_eq!(out.shape.rank(), Some(2));
        assert_eq!(out.shape.sizes().len(), 2);
    }

    #[test]
    fn a_wrong_input_domain_is_refused_naming_the_op() {
        let s = state("contour", "f64", None, [None; 3]);
        let err = run(json!({"op": "grayscale"}), &s).unwrap_err();
        assert!(err.contains("grayscale() expects buffer input"), "{err}");
    }

    #[test]
    fn a_binary_op_reads_its_other_operand_by_id() {
        let add = json!({"op": "divide", "other": "n0"});
        let err = run(add.clone(), &image()).unwrap_err();
        assert!(
            err.contains("reads node 'n0', which has no planned state"),
            "{err}"
        );
        let out = run_with(add.clone(), &image(), &[("n0", image())]).unwrap();
        assert_eq!(out.dtype.as_str(), "f32");
        // The operands have one shape, so an operand of unknown rank takes
        // the sizes the other one knows (it is checked against them per row).
        let unranked = state("buffer", "u8", None, [None; 3]);
        let out = run_with(add, &image(), &[("n0", unranked)]).unwrap();
        assert_eq!(dims3(&out)[..2], [Some(100), Some(50)]);
    }

    #[test]
    fn a_binary_op_keeps_a_vector_operand_a_vector() {
        let hash = state("vector", "u8", Some(1), [Some(8), None, None]);
        let out = run_with(
            json!({"op": "bitwise_xor", "other": "n0"}),
            &hash,
            &[("n0", hash.clone())],
        )
        .unwrap();
        assert_eq!((out.domain, out.shape.rank()), (Domain::Vector, Some(1)));
    }

    #[test]
    fn rasterize_takes_its_canvas_from_its_size_or_the_node_it_names() {
        let s = state("contour", "f64", None, [None; 3]);
        let raster =
            |size| json!({"op": "rasterize", "size": size, "fill_value": 255, "background": 0});
        let out = run(raster(json!([8, 6])), &s).unwrap();
        assert_eq!(out.domain, Domain::Buffer);
        assert_eq!(dims3(&out), [Some(8), Some(6), Some(1)]);
        let out = run_with(raster(json!("n0")), &s, &[("n0", image())]).unwrap();
        assert_eq!(dims3(&out), [Some(100), Some(50), Some(1)]);
        let err = run(raster(json!("n0")), &s).unwrap_err();
        assert!(err.contains("reads node 'n0'"), "{err}");
    }

    #[test]
    fn a_step_plans_and_validates_over_the_nodes_it_reads() {
        let gray = |h, w| state("buffer", "u8", Some(2), [Some(h), Some(w), None]);
        let merge = json!({"op": "channel_merge", "others": ["g", "b"]});
        // The stacked shape takes H and W from whichever input knows them.
        let unknown = state("buffer", "u8", Some(2), [None; 3]);
        let out = run_with(
            merge.clone(),
            &unknown,
            &[("g", gray(8, 6)), ("b", gray(8, 6))],
        )
        .unwrap();
        assert_eq!(dims3(&out), [Some(8), Some(6), Some(3)]);
        // Two known H that differ: no row can run it.
        let err =
            run_with(merge, &gray(8, 6), &[("g", gray(8, 6)), ("b", gray(7, 6))]).unwrap_err();
        assert!(err.contains("channel_merge(): Shape requirement"), "{err}");
        // A mask that cannot broadcast against the buffer.
        let mask = json!({"op": "apply_mask", "mask": "m"});
        let err = run_with(mask.clone(), &image(), &[("m", gray(4, 4))]).unwrap_err();
        assert!(err.contains("apply_mask(): "), "{err}");
        assert!(run_with(mask, &image(), &[("m", gray(100, 50))]).is_ok());
        // A canvas of unknown rank gives the H and W declared for it.
        let contour = state("contour", "f64", None, [None; 3]);
        let hinted = state("buffer", "u8", None, [Some(4), Some(5), None]);
        let raster = json!({"op": "rasterize", "size": "c", "fill_value": 255, "background": 0});
        let out = run_with(raster, &contour, &[("c", hinted)]).unwrap();
        assert_eq!(dims3(&out), [Some(4), Some(5), Some(1)]);
    }

    fn declare_op(exact: bool, dims: serde_json::Value) -> serde_json::Value {
        json!({"op": "assert_shape", "dims": dims, "exact": exact})
    }

    #[test]
    fn a_declaration_sets_what_is_unknown() {
        let s = state("buffer", "u8", None, [None; 3]);
        let out = run(declare_op(true, json!([8, null, {"$slot": 1}])), &s).unwrap();
        assert_eq!(out.shape.rank(), Some(3));
        // A per-row size is declared, but no plan-time fact.
        assert_eq!(dims3(&out), [Some(8), None, None]);
    }

    #[test]
    fn a_declaration_of_any_rank_is_planned() {
        let s = state("buffer", "u8", None, [None; 3]);
        let out = run(declare_op(true, json!([2, 3, 4, 5])), &s).unwrap();
        assert_eq!(
            out.shape,
            PlannedShape::Ranked(vec![Some(2), Some(3), Some(4), Some(5)])
        );
        // A rank-4 shape carries its fourth size through an op that keeps it.
        let out = run(json!({"op": "cast", "dtype": "f32"}), &out).unwrap();
        assert_eq!(out.shape.concrete(), Some(vec![2, 3, 4, 5]));
        // Leading sizes over an unknown rank, then the rank: an exact
        // declaration keeps what it agrees with and drops what its rank lacks.
        let hinted = run(declare_op(false, json!([null, null, 3])), &s).unwrap();
        assert_eq!(
            hinted.shape,
            PlannedShape::unranked(vec![None, None, Some(3)])
        );
        let out = run(declare_op(true, json!([4, 5])), &hinted).unwrap();
        assert_eq!(out.shape, PlannedShape::Ranked(vec![Some(4), Some(5)]));
    }

    #[test]
    fn a_per_row_declaration_keeps_a_known_size() {
        let image = state("buffer", "u8", Some(3), [Some(10), Some(20), Some(3)]);
        let out = run(declare_op(false, json!([{"$slot": 0}])), &image).unwrap();
        assert_eq!(dims3(&out), [Some(10), Some(20), Some(3)]);
    }

    #[test]
    fn a_declaration_the_state_contradicts_is_refused() {
        let image = state("buffer", "u8", Some(3), [Some(10), Some(20), Some(3)]);
        let err = run(declare_op(false, json!([11])), &image).unwrap_err();
        assert!(
            err.contains("assert_shape(height=11) contradicts the height 10"),
            "{err}"
        );
        let err = run(declare_op(true, json!([10, 21, 3])), &image).unwrap_err();
        assert!(
            err.contains("assert_shape(dims[1]=21) contradicts the size 20 of dimension 1"),
            "{err}"
        );
        let err = run(declare_op(true, json!([null, null])), &image).unwrap_err();
        assert!(
            err.contains(
                "declares a rank-2 output, but this pipeline is already known to produce rank 3"
            ),
            "{err}"
        );
        let flat = state("buffer", "u8", Some(2), [None; 3]);
        let err = run(declare_op(false, json!([null, null, 3])), &flat).unwrap_err();
        assert!(
            err.contains("assert_shape(channels=...) names dimension 2, which a rank-2 output"),
            "{err}"
        );
        let err = run(declare_op(false, json!([0])), &flat).unwrap_err();
        assert!(err.contains("positive int"), "{err}");
        let err = run(declare_op(false, json!([null])), &flat).unwrap_err();
        assert!(err.contains("declares nothing"), "{err}");
        let err = run(declare_op(true, json!([null, null, null, null])), &flat).unwrap_err();
        assert!(err.contains("declares a rank-4 output"), "{err}");
        // Agreeing is fine.
        let ok = run(declare_op(false, json!([10])), &image).unwrap();
        assert_eq!(dims3(&ok), [Some(10), Some(20), Some(3)]);
    }

    #[test]
    fn each_source_format_plans_its_own_state() {
        let plan = |v: serde_json::Value| {
            let s = source_state(&serde_json::from_value(v).unwrap());
            (s.domain.name(), s.dtype.as_str(), s.shape.rank(), dims3(&s))
        };
        let buffer = |dtype, ndim| ("buffer", dtype, ndim, [None; 3]);
        assert_eq!(
            plan(json!({"format": "raw", "dtype": "u16"})),
            buffer("u16", Some(1))
        );
        assert_eq!(
            plan(json!({"format": "image_bytes"})),
            buffer("auto", Some(3))
        );
        assert_eq!(
            plan(json!({"format": "file_path", "dtype": "f32"})),
            buffer("f32", Some(3))
        );
        assert_eq!(plan(json!({"format": "auto"})), buffer("auto", None));
        // A fixed channel layout fixes `C`, for every image source.
        let rgb = |dtype| ("buffer", dtype, Some(3), [None, None, Some(3)]);
        for format in ["image_bytes", "file_path", "auto"] {
            assert_eq!(
                plan(json!({"format": format, "channels": "rgb"})),
                rgb("auto")
            );
        }
        assert_eq!(
            plan(json!({"format": "image_bytes", "channels": "rgb", "dtype": "u16"})),
            rgb("u16")
        );
        assert_eq!(
            plan(json!({"format": "list", "dtype": "f32"})),
            buffer("f32", None)
        );
        // A contour source decodes the set; rasterizing is an op.
        assert_eq!(
            plan(json!({"format": "contour"})),
            ("contour", "f64", None, [None; 3])
        );
    }

    /// The H/W `step` plans from the op's symbolic shape: literal params and
    /// known sizes give exact dims, and a per-row param or unknown size leaves
    /// only the axes it decides unknown — no placeholder value is involved.
    #[test]
    fn shapes_are_planned_symbolically() {
        let hw = |v: serde_json::Value, s: &State| {
            let out = run(v, s).unwrap();
            (dims3(&out)[0], dims3(&out)[1])
        };
        let unknown = state("buffer", "u8", Some(3), [None, None, Some(3)]);
        let resize = |h: serde_json::Value| json!({"op": "resize", "height": h, "width": 100, "filter": "bilinear"});
        assert_eq!(hw(resize(json!(224)), &unknown), (Some(224), Some(100)));
        assert_eq!(hw(resize(json!({"$slot": 0})), &unknown), (None, Some(100)));
        let pad = json!({"op": "pad", "top": 1, "bottom": 2, "left": 3, "right": 4, "value": 0.0, "mode": "constant"});
        let square = state("buffer", "u8", Some(3), [Some(10), Some(10), Some(3)]);
        assert_eq!(hw(pad, &square), (Some(13), Some(17)));
        let rotate = |angle: serde_json::Value| json!({"op": "rotate", "angle": angle, "expand": false, "interpolation": "nearest", "border_value": 0.0});
        // A literal 90 swaps H/W; a per-row angle might, so H/W are unknown —
        // unless the image is square, where a swap changes nothing.
        assert_eq!(hw(rotate(json!(90.0)), &image()), (Some(50), Some(100)));
        assert_eq!(hw(rotate(json!({"$slot": 0})), &image()), (None, None));
        assert_eq!(
            hw(rotate(json!({"$slot": 0})), &square),
            (Some(10), Some(10))
        );
    }
}

/// Plan-time validation is sound: a refusal over what the plan knows is a
/// verdict every row would reach. For every catalogue op and every way of
/// knowing only part of an input's shape, a refusal over the partly known
/// shape implies a refusal over each whole shape it could be.
#[cfg(test)]
mod validation_soundness {
    use super::*;
    use view_buffer::ops::validation::ValidationError;

    /// Every shape of rank `1..=max_rank` whose sizes are drawn from `sizes`.
    fn shapes(max_rank: usize, sizes: &[usize]) -> Vec<Vec<usize>> {
        let mut out: Vec<Vec<usize>> = vec![Vec::new()];
        let mut all = Vec::new();
        for _ in 0..max_rank {
            out = out
                .iter()
                .flat_map(|s| {
                    sizes.iter().map(move |&n| {
                        let mut s = s.clone();
                        s.push(n);
                        s
                    })
                })
                .collect();
            all.extend(out.iter().cloned());
        }
        all
    }

    /// `shape` with the sizes `mask` selects unknown.
    fn masked(shape: &[usize], mask: u32) -> Vec<Dim> {
        shape
            .iter()
            .enumerate()
            .map(|(axis, &n)| {
                if mask & (1 << axis) != 0 {
                    Dim::Input(axis)
                } else {
                    Dim::Known(n)
                }
            })
            .collect()
    }

    type Validate<'a> = &'a dyn Fn(&[&[Dim]]) -> Result<(), ValidationError>;

    /// The partly known inputs `validate` refuses while some whole shape they
    /// could be is accepted, as `(partly known, whole)` — empty when sound.
    /// `inputs` is the op's input count (its own, then each operand's); the
    /// more there are, the smaller the ranks and sizes enumerated.
    fn unsound_verdicts(validate: Validate<'_>, inputs: usize) -> Vec<String> {
        let known = |shapes: &[&[usize]]| {
            let dims: Vec<Vec<Dim>> = shapes
                .iter()
                .map(|s| view_buffer::ops::shape_rule::known_dims(s))
                .collect();
            let dims: Vec<&[Dim]> = dims.iter().map(Vec::as_slice).collect();
            validate(&dims).is_ok()
        };
        let mut found = Vec::new();
        let mut check = |whole: &[&[usize]], partial: &[Vec<Dim>]| {
            let partial_refs: Vec<&[Dim]> = partial.iter().map(Vec::as_slice).collect();
            if validate(&partial_refs).is_err() && known(whole) && found.len() < 5 {
                found.push(format!("refused {partial:?}, but {whole:?} is accepted"));
            }
        };
        let all = match inputs {
            1 => shapes(4, &[1, 2, 3, 5]),
            2 => shapes(3, &[1, 2, 3]),
            _ => shapes(2, &[1, 2]),
        };
        // Every tuple of `inputs` shapes.
        let mut tuples: Vec<Vec<&Vec<usize>>> = vec![Vec::new()];
        for _ in 0..inputs {
            tuples = tuples
                .into_iter()
                .flat_map(|t| {
                    all.iter().map(move |s| {
                        let mut t = t.clone();
                        t.push(s);
                        t
                    })
                })
                .collect();
        }
        for tuple in &tuples {
            let whole: Vec<&[usize]> = tuple.iter().map(|s| s.as_slice()).collect();
            let bits: usize = tuple.iter().map(|s| s.len()).sum();
            for mask in 1..(1u32 << bits) {
                let mut offset = 0;
                let partial: Vec<Vec<Dim>> = tuple
                    .iter()
                    .map(|s| {
                        let m = (mask >> offset) & ((1 << s.len()) - 1);
                        offset += s.len();
                        masked(s, m)
                    })
                    .collect();
                check(&whole, &partial);
            }
        }
        found
    }

    /// Ops whose verdicts turn on sizes, beyond each op's one catalogue
    /// sample.
    fn size_sensitive() -> Vec<crate::catalog::TypedOp> {
        [
            serde_json::json!({"op": "channel_select", "index": 2}),
            serde_json::json!({"op": "channel_swap", "order": [1, 0]}),
            serde_json::json!({"op": "normalize_preset",
                               "mean": [0.5, 0.5, 0.5], "std": [0.2, 0.2, 0.2]}),
            serde_json::json!({"op": "crop", "top": 2, "left": 0, "height": 1}),
            serde_json::json!({"op": "reshape", "shape": [3, 5]}),
            serde_json::json!({"op": "transpose", "axes": [1, 0]}),
            serde_json::json!({"op": "reduce", "reduction": "max", "axis": 3}),
        ]
        .into_iter()
        .map(|v| serde_json::from_value(v).unwrap())
        .collect()
    }

    #[test]
    fn a_refusal_over_what_the_plan_knows_holds_for_every_row() {
        let mut unsound = Vec::new();
        for op in crate::catalog::TypedOp::samples()
            .into_iter()
            .chain(size_sensitive())
        {
            let inputs = 1 + op.operands().len();
            let validate = |shapes: &[&[Dim]]| op.validate(shapes, &[]);
            let found = unsound_verdicts(&validate, inputs);
            if !found.is_empty() {
                unsound.push(format!("{}: {found:?}", op.name()));
            }
        }
        assert!(
            unsound.is_empty(),
            "unsound plan-time verdicts:\n{unsound:#?}"
        );
    }

    /// The checker, on a three-channel check that reads an unknown channel
    /// count as 1 (the placeholder the planner used to pass), and on the same
    /// check saying nothing about an unknown one.
    #[test]
    fn the_checker_catches_a_placeholder_and_passes_the_real_check() {
        let refuse = || {
            Err(ValidationError::Generic {
                message: "three channels are required".into(),
            })
        };
        let placeholder = |shapes: &[&[Dim]]| match shapes[0] {
            [_, _, c] if c.known().unwrap_or(1) == 3 => Ok(()),
            _ => refuse(),
        };
        assert!(
            !unsound_verdicts(&placeholder, 1).is_empty(),
            "the checker missed a verdict read off a placeholder size"
        );
        let real = |shapes: &[&[Dim]]| match shapes[0] {
            [_, _, c] if c.known().is_none_or(|c| c == 3) => Ok(()),
            _ => refuse(),
        };
        assert_eq!(unsound_verdicts(&real, 1), Vec::<String>::new());
    }
}
