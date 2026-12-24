//! The `Op` trait, the contract every op declares, and the vocabulary its
//! rules answer in: `MemoryEffect` (the materialisation authority),
//! `InputLayout` and `IdentityRule`.

use crate::core::dtype::{DType, DTypeCategory, OutputDTypeRule, PlannedDType};
use crate::ops::shape_rule::{Dim, OpShape};
use crate::ops::spatial_rule::{Refusal, SpatialDependency};
use crate::ops::validation::ValidationError;

/// What an operation needs from its input's memory layout.
///
/// **This is the materialisation authority**, not a legacy label: `build_plan`
/// matches on it to decide whether to insert a `MaterializeContiguous` step
/// before an op, and `calc_strides` reads it to decide whether an output can
/// keep its input's strides. It was previously documented as legacy in favour
/// of an `OpCost` that could not replace it — the `MemoryEffect -> OpCost`
/// conversion collapsed `StridePreserving` and `RequiresContiguous` into a
/// single `Allocating`, losing exactly the distinction the planner needs. That
/// cost-reporting surface had no consumer and has been removed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryEffect {
    /// Metadata-only: the output is a view over the input's buffer.
    View,
    /// Allocates, but can read a strided input directly.
    StridePreserving,
    /// Allocates, and needs its input contiguous first.
    RequiresContiguous,
    /// Allocates, and reads its input one packed row at a time
    /// ([`ViewBuffer::dense_rows`](crate::ViewBuffer)): a rank-2/3 view whose
    /// rows are each packed (a crop, a vertical flip: any row stride) is read
    /// where it lies, and any other layout is packed first.
    RequiresDenseRows,
    /// Allocates, reads a view whose rows are each packed where it lies, as
    /// [`RequiresDenseRows`](Self::RequiresDenseRows) does, but packs any other
    /// layout itself, so the planner adds no step. For a kernel that hands its
    /// input to a reader with its own layout rule (fast_image_resize): the
    /// copies are the same, and the declaration says who makes them.
    PacksOwnRows,
    /// Metadata-only over a contiguous input (`reshape`: row-major order is
    /// what it reinterprets); a strided input is packed first.
    ViewOfContiguous,
}

/// The layout an op needs its input in, which the planner supplies.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InputLayout {
    /// Any layout: the op reads strides itself, or moves no data.
    Any,
    /// Row-major contiguous.
    Contiguous,
    /// Each row packed, at any row stride.
    DenseRows,
}

impl MemoryEffect {
    /// The layout the planner must hand this op — the one rule
    /// `ViewExpr::build_plan` reads for every kind of step.
    pub fn input_layout(self) -> InputLayout {
        match self {
            MemoryEffect::View | MemoryEffect::StridePreserving | MemoryEffect::PacksOwnRows => {
                InputLayout::Any
            }
            MemoryEffect::RequiresContiguous | MemoryEffect::ViewOfContiguous => {
                InputLayout::Contiguous
            }
            MemoryEffect::RequiresDenseRows => InputLayout::DenseRows,
        }
    }
}

/// Under what condition an operation is a no-op — value-, dtype-, shape- and
/// channel-preserving, so a plan-time pass may delete it without changing any
/// output byte.
///
/// This is the **algebraic-identity authority**, the counterpart to
/// [`SpatialDependency`](crate::ops::spatial_rule::SpatialDependency) for
/// "does this op do anything at all". Value-preservation is op-*semantic* and
/// cannot be read off the shape/dtype rules — a `resize` to the same size
/// changes nothing, a `flip` of a square still flips — so each op declares the
/// condition under which it collapses to a copy, and the planner evaluates that
/// condition against the op's entering shape/dtype. The contextual variants
/// are strictly opt-in: an op that changes pixel positions must stay
/// [`Never`](IdentityRule::Never) even when it happens to preserve shape.
///
/// A rule never depends on a parameter's value: whether a pad or crop is a
/// no-op for *these* parameters is decided by its [`OpShape`] (`preserves`),
/// where a per-row parameter is [`Sym::PerRow`](crate::ops::Sym) and so can
/// never prove it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IdentityRule {
    /// The op computes; it is never removable. The conservative answer for any
    /// op that transforms its input.
    Never,
    /// The op is an identity exactly when it provably hands every element
    /// through in place — [`OpShape::preserves`] over its entering shape.
    /// Sound only for ops that move no pixels when that holds: a pure view
    /// (`reshape`, a crop at the origin) or a pad that added nothing.
    WhenShapePreserved,
    /// As [`WhenShapePreserved`](Self::WhenShapePreserved), and every size of
    /// the entering shape is known: for an op that refuses some shapes even
    /// so (a resize, an empty image or one of five channels), whose refusal
    /// must not go with it. The plan has already asked it about a known shape.
    WhenKnownShapePreserved,
    /// The op is an identity exactly when its output dtype equals its input
    /// dtype — the same-dtype `cast`, which copies rather than converts.
    WhenDtypePreserved,
}

/// Trait for all operations in the pipeline.
///
/// Operations must provide shape/dtype inference, their memory effect,
/// and optional validation for plan-time error checking.
///
/// ## Dtype Contract
///
/// Operations declare their dtype requirements through three methods:
/// - `accepted_input_dtypes()`: What input types the operation can work with
/// - `working_dtype()`: The dtype used for internal computation (accumulator)
/// - `output_dtype_rule()`: How the output dtype is determined
///
/// This separates semantic operations from dtype mechanics, allowing the
/// execution layer to handle automatic casting.
///
/// Every contract method (`shape`, `output_dtype_rule`, `memory_effect`,
/// `spatial_dependency`, `identity_rule`, `validate`, `accepted_input_dtypes`,
/// `working_dtype`) is required, with no default: an impl that omits one does
/// not compile, so "accepts anything" or "works on the input dtype" is always
/// a choice an op states, never one it inherits.
pub trait Op {
    /// Returns the name of this operation for display/debugging.
    fn name(&self) -> &'static str;

    /// How the output shape follows from the input shapes: the one authority
    /// for this op's shape arithmetic, evaluated on known sizes at execution
    /// ([`OpShape::concrete`]) and symbolically by the planner
    /// ([`OpShape::dims`]).
    ///
    /// Required (no default): an op that inherited `Preserve` would lie about
    /// every shape it changes.
    fn shape(&self) -> OpShape;

    /// Declares what this operation needs from its input's memory layout.
    ///
    /// Required (no default): an op that allocates but claims `View` would be
    /// planned as zero-copy.
    fn memory_effect(&self) -> MemoryEffect;

    /// Declares how this operation's output depends on the *spatial* extent of
    /// its input — the plan-time authority for whether a spatial window (a crop
    /// / ROI) may commute with the op.
    ///
    /// The structural, plan-time-inspectable counterpart to
    /// [`shape`](Op::shape) for spatial locality. See [`SpatialDependency`]
    /// for the four closed variants.
    ///
    /// Required (no default): an op that omits it would silently inherit a
    /// dependency it does not have. Unlike the shape and dtype rules there is
    /// no `shape`-style authority to parity-check this against, so the
    /// conservative, always-correct answer for any op whose dependence cannot be
    /// reasoned about is [`SpatialDependency::Global`] (it permits no reorder).
    /// A bounded radius is a promise of the exact bits, not of a close value:
    /// a crop is taken ahead of the op on the strength of it.
    fn spatial_dependency(&self) -> SpatialDependency;

    /// Declares what about its input can make this op refuse a row whose
    /// parameters it accepts: the plan-time authority, beside
    /// [`spatial_dependency`](Op::spatial_dependency), for whether a spatial
    /// window may be taken before the op instead of after it. See
    /// [`Refusal`].
    ///
    /// Required (no default): an op that inherited `OnLayout` would let a
    /// window hide the size or the value it refuses. The conservative,
    /// always-correct answer is [`Refusal::OnContent`] (it permits no
    /// reorder).
    fn refusal(&self) -> Refusal;

    /// Declares under what condition this op is a no-op — the plan-time
    /// authority for whether an identity-elimination pass may delete it.
    ///
    /// See [`IdentityRule`] for the three closed variants. Required (no default):
    /// an op that omits it would silently inherit a claim it may not deserve.
    /// The conservative, always-correct answer for any computing op is
    /// [`IdentityRule::Never`]. The two contextual variants are value-semantic
    /// opt-ins — an op must return them only when preserving the named property
    /// genuinely means it copied its input unchanged.
    fn identity_rule(&self) -> IdentityRule;

    /// Whether this op is a *spatial window* — an axis-aligned crop/ROI over the
    /// H/W plane that the spatial-window pushdown may hoist earlier past ops it
    /// commutes with. The plan-time authority for "which op is a hoistable
    /// window", the counterpart to [`spatial_dependency`](Op::spatial_dependency)
    /// (which decides what a window may *cross*).
    ///
    /// Required (no default): "is a window" is an op-identity fact the pushdown
    /// must not re-decide by name in the planner. Only an op that selects an
    /// H/W sub-rectangle **without touching the channel axis** — so it commutes
    /// with channel-changing pointwise ops — may return `true`; every other op,
    /// including geometric resamplers and channel slicers, returns `false`. The
    /// conservative answer is `false`.
    fn is_spatial_window(&self) -> bool;

    /// Infers output strides given input shape and strides.
    ///
    /// Returns None if strides cannot be inferred or if the operation
    /// requires materialization that makes input strides irrelevant.
    fn infer_strides(&self, input_shape: &[usize], input_strides: &[isize]) -> Option<Vec<isize>>;

    /// Whether the op can run on inputs of these shapes and dtypes, over what
    /// is known of them: a size is a [`Dim`] (known, or not until a row runs)
    /// and a dtype a [`PlannedDType`].
    ///
    /// **An error is only ever a verdict on a known fact.** A check that reads
    /// a size or dtype the caller does not know says nothing; a rank check
    /// always decides (an input's rank is the length of its shape). So the
    /// planner raises every error this returns, over planned shapes, and the
    /// executor calls it with everything known
    /// ([`validate_concrete`](crate::ops::validation::validate_concrete)), so
    /// one definition serves both and nothing classifies an error afterwards.
    ///
    /// **Required, with no default**: the executor calls it against
    /// the concrete input before running the op, so a shape the plan could not
    /// see becomes a row error instead of an index-out-of-bounds panic. An op
    /// that accepts anything says so with an explicit `Ok(())`; a new op cannot
    /// inherit "accepts anything" by omission.
    fn validate(
        &self,
        input_shapes: &[&[Dim]],
        input_dtypes: &[PlannedDType],
    ) -> Result<(), ValidationError>;

    // --- Dtype Contract Methods ---

    /// Returns the categories of dtypes this operation accepts as input.
    ///
    /// The execution layer will automatically cast inputs to the working dtype
    /// if the input dtype is accepted but different from the working dtype.
    ///
    /// Required, with no default: an op that accepts every dtype says
    /// `DTypeCategory::Any` and why, so it cannot inherit that by omission.
    fn accepted_input_dtypes(&self) -> DTypeCategory;

    /// Returns the dtype used for internal computation (accumulator).
    ///
    /// If Some(dtype), the execution layer will cast input to this dtype
    /// before performing the operation. This ensures numerical stability
    /// (e.g., using f32 for accumulation to avoid integer overflow).
    ///
    /// If None, the operation works directly with the input dtype.
    ///
    /// Required, with no default: an op that works directly on the input dtype
    /// says `None` and why, so it cannot inherit that by omission.
    fn working_dtype(&self) -> Option<DType>;

    /// Returns the rule for determining output dtype.
    ///
    /// This allows operations to declare whether they:
    /// - Preserve input dtype
    /// - Always output a fixed dtype
    /// - Have a configurable output dtype
    /// - Promote integers to floats
    ///
    /// Required (no default): every op must state its dtype rule so a new op
    /// cannot silently inherit `PreserveInput` and mis-report its output dtype.
    fn output_dtype_rule(&self) -> OutputDTypeRule;

    /// Resolves the actual output dtype given input dtype.
    ///
    /// This is a convenience method that uses `output_dtype_rule()`.
    fn resolve_output_dtype(&self, input_dtype: DType) -> DType {
        self.output_dtype_rule().resolve(input_dtype)
    }

    /// Validate that a produced buffer matches this operation's dtype contract.
    ///
    /// Returns `Ok(())` when the output dtype matches the declared
    /// [`output_dtype_rule`](Op::output_dtype_rule) for the given
    /// `input_dtype`, or an `Err` with a human-readable description of the
    /// mismatch.
    ///
    /// This is intended to be called after execution as a runtime guardrail.
    fn validate_output_dtype(&self, input_dtype: DType, output_dtype: DType) -> Result<(), String> {
        let expected = self.output_dtype_rule().resolve(input_dtype);
        if output_dtype != expected {
            return Err(format!(
                "{}: expected output dtype {:?} (rule {:?} with input {:?}), but got {:?}",
                self.name(),
                expected,
                self.output_dtype_rule(),
                input_dtype,
                output_dtype,
            ));
        }
        Ok(())
    }
}
