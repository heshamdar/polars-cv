//! `ViewDto`: the engine's buffer-op vocabulary, one variant per op family,
//! and the one dispatch from a plan step to its family's entry.
//!
//! Every variant is executable through `ViewExpr::apply_op`; graph-level
//! concerns (several inputs, node references, domain changes) live in the
//! polars-cv plugin's `GraphStep`, never here.

use crate::core::buffer::ViewBuffer;
use crate::core::dtype::with_dtype;
use crate::mode::{Exec, Mode};
use crate::ops::color::apply_color_convert;
use crate::ops::color::ColorConvertOp;
use crate::ops::compute::{apply_compute_inner, ComputeOp};
use crate::ops::filter::{apply_convolve2d, ConvolveOp};
use crate::ops::image::{apply_image_inner, ImageOp};
use crate::ops::traits::{IdentityRule, Op};
use crate::ops::view::{apply_view, ViewOp};
use polars_cv_macros::Resolve;

/// A pure Data Transfer Object (DTO) for single-buffer operation plans.
///
/// Every variant is backed by an [`Op`] implementation and is executable via
/// [`ViewExpr::apply_op`](crate::expr::ViewExpr::apply_op) — the enum contains
/// exactly what the engine can run, nothing more (guarded by the
/// `apply_op_executes_every_view_dto_variant` coverage test). Graph-level
/// concerns — multi-input operations, node references, expression columns,
/// domain transitions — live in the polars-cv plugin's `GraphStep`, not here.
///
/// Generic over the [`Mode`] like its ops: the `Wire` form is what a plan
/// holds and reads its rules from, the `Exec` form what runs.
#[derive(Debug, Clone, PartialEq, Resolve)]
pub enum ViewDto<M: Mode = Exec> {
    /// Zero-copy layout operation (transpose, reshape, flip, crop, …).
    View(ViewOp<M>),
    /// Element-wise compute operation (cast, scale, clamp, affine, …).
    Compute(ComputeOp<M>),
    /// Image-processing operation (resize family, blur, pad family, …).
    Image(ImageOp<M>),
    /// Color space conversion (RGB ↔ HSV, LAB, YCbCr, BGR, Gray).
    Color(ColorConvertOp<M>),
    /// Generic 2D convolution with arbitrary kernel.
    Filter(ConvolveOp<M>),
}

// PadMode/PadPosition live with the padding kernels; re-exported here
// for the existing `ops::dto::PadMode` import paths.
pub use crate::ops::pad::{PadMode, PadPosition};

impl<M: Mode> ViewDto<M> {
    /// The backing [`Op`] implementation — the single delegation point for
    /// every per-op contract (name, shape, dtype, rank, channel rules).
    /// Adding a variant without an `Op` impl fails to compile here.
    pub fn as_op(&self) -> &dyn Op {
        match self {
            ViewDto::View(op) => op,
            ViewDto::Compute(op) => op,
            ViewDto::Image(op) => op,
            ViewDto::Color(op) => op,
            ViewDto::Filter(op) => op,
        }
    }

    /// Refuse a parameter combination no row can run, from the values this
    /// op knows (all of them once resolved, the literals on the wire).
    pub fn check(&self) -> Result<(), String> {
        match self {
            ViewDto::View(op) => op.check(),
            ViewDto::Compute(op) => op.check(),
            ViewDto::Image(op) => op.kind.check(),
            ViewDto::Color(op) => op.check(),
            ViewDto::Filter(op) => op.check(),
        }
    }

    /// The rule that determines this operation's output dtype.
    pub fn output_dtype_rule(&self) -> crate::core::dtype::OutputDTypeRule {
        self.as_op().output_dtype_rule()
    }

    /// How this operation's output depends on the spatial extent of its input.
    pub fn spatial_dependency(&self) -> crate::ops::spatial_rule::SpatialDependency {
        self.as_op().spatial_dependency()
    }

    /// What about its input can make this operation refuse a row.
    pub fn refusal(&self) -> crate::ops::spatial_rule::Refusal {
        self.as_op().refusal()
    }

    /// Under what condition this operation is a removable no-op.
    pub fn identity_rule(&self) -> IdentityRule {
        self.as_op().identity_rule()
    }

    /// Whether this operation is a hoistable H/W spatial window (a crop/ROI).
    pub fn is_spatial_window(&self) -> bool {
        self.as_op().is_spatial_window()
    }

    /// Get the name of this operation for error messages.
    pub fn name(&self) -> &'static str {
        self.as_op().name()
    }
}

/// Each family's op is a [`ViewDto`] by its own variant: the one place that
/// pairing is written, so a caller holding a family op converts with `.into()`
/// instead of naming the variant.
macro_rules! family_into_dto {
    ($($variant:ident: $op:ident),+ $(,)?) => {$(
        impl<M: Mode> From<$op<M>> for ViewDto<M> {
            fn from(op: $op<M>) -> Self {
                ViewDto::$variant(op)
            }
        }
    )+};
}

family_into_dto! {
    View: ViewOp,
    Compute: ComputeOp,
    Image: ImageOp,
    Color: ColorConvertOp,
    Filter: ConvolveOp,
}

impl ViewDto {
    /// Run this op on `buf`: the one dispatch from a plan step to its family's
    /// entry. Adding a variant without an entry fails to compile here.
    pub(crate) fn execute(self, buf: ViewBuffer) -> ViewBuffer {
        if let Some(empty) = self.empty_output(&buf) {
            return empty;
        }
        let out = match self {
            ViewDto::View(op) => return apply_view(buf, op),
            ViewDto::Compute(op) => apply_compute_inner(buf, op),
            ViewDto::Image(op) => apply_image_inner(buf, op),
            ViewDto::Color(op) => apply_color_convert(&buf, &op),
            ViewDto::Filter(op) => apply_convolve2d(&buf, &op),
        };
        // The planner packs after a view only (`materialize_if_needed`). An op with
        // nothing to do (an erosion of size 1) gives its input back, strides and all.
        out.to_contiguous()
    }

    /// What this op makes of an empty buffer, if that is an empty one too, by its
    /// own shape and dtype rules.
    ///
    /// No kernel runs then: some make room for every row, whether or not there is
    /// anything in it, and a buffer of 2^40 empty rows costs nothing to ask for (a
    /// VIEW blob of 96 bytes is one). An allocation that fails ends the process.
    fn empty_output(&self, buf: &ViewBuffer) -> Option<ViewBuffer> {
        if matches!(self, ViewDto::View(_)) || !buf.shape().contains(&0) {
            return None;
        }
        let op = self.as_op();
        let shape = op.shape().concrete(&[buf.shape()])?;
        shape.contains(&0).then(|| {
            with_dtype!(op.resolve_output_dtype(buf.dtype()), T => {
                ViewBuffer::from_vec_with_shape(Vec::<T>::new(), shape)
            })
        })
    }

    /// This op as the engine executes it: a compute op that is another op in
    /// disguise (a lattice rotation is a view, any other rotation a warp)
    /// becomes that op ([`ComputeOp::lowered`]); every other op is itself.
    pub(crate) fn lowered(self) -> Self {
        match self {
            ViewDto::Compute(op) => op.lowered(),
            ViewDto::View(_) | ViewDto::Image(_) | ViewDto::Color(_) | ViewDto::Filter(_) => self,
        }
    }
}
