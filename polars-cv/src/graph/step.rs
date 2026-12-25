//! `GraphStep` — the executor's operation vocabulary, and the typed op.
//!
//! A step is a fusable single-buffer engine op (`Buffer(ViewDto)`, executed
//! through `ViewExpr`), an engine op that changes the data domain (geometry,
//! reduction, histogram, perceptual hash), or a **graph-level op**
//! ([`GraphOp`]): one that reads other nodes' buffers or an input column.
//!
//! Generic over the [`Mode`] like every family it holds: `GraphStep<Wire>` is
//! the typed op ([`TypedOp`](crate::catalog::TypedOp)) — what a plan holds and
//! reads every rule below from, with a per-row value unknown rather than
//! stood in for — and resolving it for a row gives the `GraphStep<Exec>` that
//! runs. The step's math lives in view-buffer (`BinaryOp::execute`,
//! `apply_mask`, `ReductionOp::execute`, …); the executor's arms are wiring.

use polars_cv_macros::Resolve;
use view_buffer::core::dtype::OutputDTypeRule;
use view_buffer::mode::{Exec, Mode, NodeRef};
use view_buffer::ops::phash::PerceptualHashOp;
use view_buffer::ops::view::ViewOp;
use view_buffer::ops::{Dim, Domain, OpShape, SpatialDependency};
use view_buffer::ops::{HistogramOp, LutOp, ReductionOp};
use view_buffer::{GeometryOp, IdentityRule, Op, PlannedDType, ViewDto};

use crate::catalog::graph::GraphOp;

/// One operation of a graph node (see the module docs).
#[derive(Debug, Clone, PartialEq, Resolve)]
pub enum GraphStep<M: Mode = Exec> {
    /// A fusable single-buffer engine op, executed via `ViewExpr::apply_op`.
    Buffer(ViewDto<M>),
    /// Geometry op (extract_contours, rasterize, measures, transforms) —
    /// changes or consumes the contour domain.
    Geometry(GeometryOp<M>),
    /// Reduction: global → scalar, axis → smaller buffer.
    Reduction(ReductionOp<M>),
    /// Histogram: quantized → buffer, buckets → their own kind, other modes →
    /// vector.
    Histogram(HistogramOp<M>),
    /// Lookup table: u8/u16 buffer → buffer, refusing a value past the table
    /// per row (a data error, which a `Buffer` op cannot report).
    Lut(LutOp<M>),
    /// Perceptual hash: image buffer → 1-D u8 fingerprint (vector domain).
    PerceptualHash(PerceptualHashOp<M>),
    /// A graph-level op: reads other nodes or an input column.
    Graph(GraphOp<M>),
}

/// Whether a single-buffer engine op reads a scalar: one whose every output
/// value depends on the input value at the same place alone, in a buffer of
/// the same shape. Such an op maps a scalar as it maps each pixel, so its
/// contract, not a list, decides: an op that reads neighbours, a statistic or
/// a shape change does not take one.
fn reads_a_scalar(op: &dyn Op) -> bool {
    op.spatial_dependency() == SpatialDependency::Pointwise && op.shape() == OpShape::Preserve
}

/// Whether a single-buffer engine op reads a vector: one that maps each value
/// of a 1-D buffer to one of the same length, from that value alone or from a
/// statistic of them all. Its contract decides, as for a scalar.
fn reads_a_vector(op: &dyn Op) -> bool {
    let of_values = match op.spatial_dependency() {
        SpatialDependency::Pointwise | SpatialDependency::Global => true,
        SpatialDependency::Neighborhood(_) | SpatialDependency::Geometric(_) => false,
    };
    of_values
        && op.shape() == OpShape::Preserve
        && op
            .validate(&[&[Dim::Input(0)]], &[PlannedDType::Unknown])
            .is_ok()
}

impl<M: Mode> GraphStep<M> {
    /// Whose contract this step's rules are: the engine op's, or the graph
    /// op's own.
    fn rules(&self) -> Rules<'_, M> {
        match self {
            GraphStep::Buffer(dto) => Rules::Engine(dto.as_op()),
            GraphStep::Geometry(op) => Rules::Engine(op),
            GraphStep::Reduction(op) => Rules::Engine(op),
            GraphStep::Histogram(op) => Rules::Engine(op),
            GraphStep::Lut(op) => Rules::Engine(op),
            GraphStep::PerceptualHash(op) => Rules::Engine(op),
            GraphStep::Graph(op) => Rules::Graph(op),
        }
    }

    /// The crop this step is, if it is one.
    pub(crate) fn crop(&self) -> Option<&ViewOp<M>> {
        match self {
            GraphStep::Buffer(ViewDto::View(op)) if op.is_crop() => Some(op),
            _ => None,
        }
    }

    /// Refuse a parameter combination no row can run, from the values this
    /// step knows: all of them once resolved, the literals on the wire.
    pub fn check(&self) -> Result<(), String> {
        match self {
            GraphStep::Buffer(dto) => dto.check(),
            GraphStep::Geometry(op) => op.check(),
            GraphStep::Reduction(op) => op.check(),
            GraphStep::Histogram(op) => op.check(),
            GraphStep::Lut(op) => op.check(),
            GraphStep::PerceptualHash(op) => op.check(),
            GraphStep::Graph(op) => op.check(),
        }
    }

    /// Every domain this step can consume (see [`GraphOp::input_domains`]
    /// for the ones that take more than one).
    pub fn input_domains(&self) -> Vec<Domain> {
        match self {
            // Reductions consume any numeric container: a perceptual hash is
            // a 1-D u8 buffer encoded as a vector, and `hash_a ^ hash_b ->
            // reduce_popcount` is the library's own hamming distance.
            GraphStep::Reduction(_) => vec![Domain::Buffer, Domain::Vector],
            GraphStep::Graph(op) => op.input_domains(),
            GraphStep::Buffer(dto) => {
                let op = dto.as_op();
                let mut domains = vec![Domain::Buffer];
                domains.extend(reads_a_vector(op).then_some(Domain::Vector));
                domains.extend(reads_a_scalar(op).then_some(Domain::Scalar));
                domains
            }
            GraphStep::Histogram(_) | GraphStep::Lut(_) | GraphStep::PerceptualHash(_) => {
                vec![Domain::Buffer]
            }
            GraphStep::Geometry(op) => vec![op.input_domain()],
        }
    }

    /// The domain this step produces from an `input` in its accepted domains.
    pub fn output_domain(&self, input: Domain) -> Domain {
        match self {
            // A single-buffer op maps a buffer to a buffer, a vector or a
            // scalar (when it reads one) to its own kind.
            GraphStep::Buffer(_) => input,
            GraphStep::Geometry(op) => op.output_domain(),
            GraphStep::Reduction(op) => op.output_domain(),
            GraphStep::Histogram(op) => op.output_domain(),
            GraphStep::Lut(op) => op.output_domain(),
            // Perceptual hash produces a fixed-length 1-D fingerprint.
            GraphStep::PerceptualHash(_) => Domain::Vector,
            GraphStep::Graph(op) => op.output_domain(input),
        }
    }

    /// The rule that determines this step's output element dtype.
    pub fn output_dtype_rule(&self) -> OutputDTypeRule {
        match self.rules() {
            Rules::Engine(op) => op.output_dtype_rule(),
            Rules::Graph(op) => op.output_dtype_rule(),
        }
    }

    /// How this step's output depends on the spatial extent of its input — the
    /// plan-time authority for whether a spatial window may commute with it.
    pub fn spatial_dependency(&self) -> SpatialDependency {
        match self.rules() {
            Rules::Engine(op) => op.spatial_dependency(),
            Rules::Graph(op) => op.spatial_dependency(),
        }
    }

    /// What about its input can make this step refuse a row
    /// ([`view_buffer::ops::Refusal`]).
    pub fn refusal(&self) -> view_buffer::ops::Refusal {
        match self.rules() {
            Rules::Engine(op) => op.refusal(),
            Rules::Graph(op) => op.refusal(),
        }
    }

    /// Under what condition this step is a removable no-op — the plan-time
    /// authority an identity-elimination pass reads.
    pub fn identity_rule(&self) -> IdentityRule {
        match self.rules() {
            Rules::Engine(op) => op.identity_rule(),
            Rules::Graph(op) => op.identity_rule(),
        }
    }

    /// Whether this step reads another graph node (its [`operands`](Self::operands)),
    /// so a spatial window hoisted past it would crop only this operand.
    pub fn reads_other_nodes(&self) -> bool {
        !self.operands().is_empty()
    }

    /// Whether the step can run on inputs of these shapes and dtypes (its
    /// input, then any operand it reads by id), over what is known of them:
    /// every error is a verdict on a known fact, so the planner raises each
    /// one and execution calls it with everything known.
    pub fn validate(
        &self,
        inputs: &[&[view_buffer::ops::Dim]],
        dtypes: &[view_buffer::PlannedDType],
    ) -> Result<(), view_buffer::ops::validation::ValidationError> {
        match self.rules() {
            Rules::Engine(op) => op.validate(inputs, dtypes),
            Rules::Graph(op) => op.validate(inputs, dtypes),
        }
    }

    /// [`validate`](Self::validate) over inputs whose every size and dtype is
    /// known, then the engine's output-size budget on the step's own shape
    /// rule (`validation::check_output_size`, as the engine's
    /// `validate_concrete` applies it to its ops) — execution's call, before
    /// the step runs on a row.
    pub fn validate_concrete(
        &self,
        shapes: &[&[usize]],
        dtypes: &[view_buffer::DType],
    ) -> Result<(), view_buffer::ops::validation::ValidationError> {
        let known: Vec<Vec<view_buffer::ops::Dim>> = shapes
            .iter()
            .map(|s| view_buffer::ops::shape_rule::known_dims(s))
            .collect();
        let known: Vec<&[view_buffer::ops::Dim]> = known.iter().map(Vec::as_slice).collect();
        let planned: Vec<view_buffer::PlannedDType> = dtypes
            .iter()
            .map(|&d| view_buffer::PlannedDType::Known(d))
            .collect();
        self.validate(&known, &planned)?;
        view_buffer::ops::validation::check_output_size(
            &self.shape(),
            self.output_dtype_rule(),
            shapes,
            dtypes,
        )
    }

    /// The other graph nodes this step reads by id, in input order after its
    /// own input: a binary op's other operand, a mask, the channels a merge
    /// stacks, a canvas taken from another node. The planner passes each
    /// one's planned shape to [`shape`](Self::shape) and
    /// [`validate`](Self::validate) as further inputs.
    pub fn operands(&self) -> Vec<&NodeRef> {
        match self {
            GraphStep::Graph(op) => op.operands(),
            GraphStep::Geometry(view_buffer::GeometryOp::Rasterize {
                size: view_buffer::geometry::ops::RasterSize::FromNode(node),
                ..
            }) => vec![node],
            GraphStep::Buffer(_)
            | GraphStep::Geometry(_)
            | GraphStep::Reduction(_)
            | GraphStep::Histogram(_)
            | GraphStep::Lut(_)
            | GraphStep::PerceptualHash(_) => Vec::new(),
        }
    }

    /// [`operands`](Self::operands), writable (see [`GraphOp::operands_mut`]).
    pub fn operands_mut(&mut self) -> Vec<&mut NodeRef> {
        match self {
            GraphStep::Graph(op) => op.operands_mut(),
            GraphStep::Geometry(view_buffer::GeometryOp::Rasterize {
                size: view_buffer::geometry::ops::RasterSize::FromNode(node),
                ..
            }) => vec![node],
            GraphStep::Buffer(_)
            | GraphStep::Geometry(_)
            | GraphStep::Reduction(_)
            | GraphStep::Histogram(_)
            | GraphStep::Lut(_)
            | GraphStep::PerceptualHash(_) => Vec::new(),
        }
    }

    /// The domains a node this step reads (an [`operand`](Self::operands))
    /// may be in. The planner refuses any other at build; execution reads the
    /// same operands through [`input_domains`](Self::input_domains), which a
    /// graph op's operands share with its own input.
    pub fn operand_domains(&self) -> Vec<Domain> {
        match self {
            GraphStep::Graph(op) => op.input_domains(),
            // A canvas is read for its height and width.
            GraphStep::Geometry(_) => vec![Domain::Buffer],
            GraphStep::Buffer(_)
            | GraphStep::Reduction(_)
            | GraphStep::Histogram(_)
            | GraphStep::Lut(_)
            | GraphStep::PerceptualHash(_) => Vec::new(),
        }
    }

    /// How the step's output shape follows from its inputs — every step has
    /// one, and the planner reads the output rank (its length), channel count
    /// (its axis 2) and sizes from it. A per-row value is `Sym::PerRow`.
    pub fn shape(&self) -> OpShape {
        match self.rules() {
            Rules::Engine(op) => op.shape(),
            Rules::Graph(op) => op.shape(),
        }
    }

    /// The memory effect an engine op or a binary graph op declares, for the
    /// copy census to hold against what the op measurably pays. The other
    /// graph ops declare none: they run outside the engine's planner.
    #[cfg(test)]
    pub(crate) fn declared_memory_effect(&self) -> Option<view_buffer::ops::MemoryEffect> {
        match self.rules() {
            Rules::Engine(op) => Some(op.memory_effect()),
            Rules::Graph(op) => op.binary().map(|(op, _)| op.memory_effect()),
        }
    }

    /// The input dtypes an engine op or a binary graph op declares it accepts,
    /// for the copy census to require that it runs on each of them.
    #[cfg(test)]
    pub(crate) fn declared_input_dtypes(&self) -> Option<view_buffer::core::dtype::DTypeCategory> {
        match self.rules() {
            Rules::Engine(op) => Some(op.accepted_input_dtypes()),
            Rules::Graph(op) => op.binary().map(|(op, _)| op.accepted_input_dtypes()),
        }
    }

    /// Whether this step is a hoistable H/W spatial window (a crop/ROI) — the
    /// plan-time authority the spatial-window pushdown reads.
    pub fn is_spatial_window(&self) -> bool {
        match self.rules() {
            Rules::Engine(op) => op.is_spatial_window(),
            // A graph-level op is never an H/W crop over a single buffer.
            Rules::Graph(_) => false,
        }
    }
}

impl GraphStep {
    /// A crop for a part of its input ([`ViewOp::moved_to`]); `None` for any
    /// other step.
    pub(crate) fn moved_to(&self, origin: [usize; 2]) -> Option<GraphStep> {
        let moved = self.crop()?.moved_to(origin)?;
        Some(GraphStep::Buffer(ViewDto::View(moved)))
    }
}

impl GraphStep<view_buffer::mode::Wire> {
    /// The wire name of the op a pipeline names to get this step, which its
    /// refusals give (`ViewOp::written_name`).
    pub fn written_name(&self) -> &'static str {
        match self {
            GraphStep::Buffer(ViewDto::View(view)) => view.written_name(),
            _ => None,
        }
        .unwrap_or(self.name())
    }

    /// This step as a window taken through an op reading `radius` pixels
    /// around each one: the window before that op and the window after it
    /// (`ViewOp::dilated`). `None` for a step that is not such a window.
    pub fn dilated_window(&self, radius: usize) -> Option<(Self, Self)> {
        let GraphStep::Buffer(ViewDto::View(window)) = self else {
            return None;
        };
        let wrap = |op| GraphStep::Buffer(ViewDto::View(op));
        window
            .dilated(radius)
            .map(|(before, after)| (wrap(before), wrap(after)))
    }

    /// Whether this step, a window, keeps everything the window `earlier`
    /// let through (`ViewOp::keeps_all_of`); `false` unless both are windows
    /// and it is proven.
    pub fn keeps_all_of(&self, earlier: &Self) -> bool {
        match (self, earlier) {
            (GraphStep::Buffer(ViewDto::View(this)), GraphStep::Buffer(ViewDto::View(earlier))) => {
                this.keeps_all_of(earlier)
            }
            _ => false,
        }
    }
}

/// A step's contract: an engine op's [`Op`] impl, or a graph op's own rules.
enum Rules<'a, M: Mode> {
    Engine(&'a dyn Op),
    Graph(&'a GraphOp<M>),
}
