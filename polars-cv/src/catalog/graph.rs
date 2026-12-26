//! The graph-level ops: steps that read other graph nodes or input columns,
//! or that produce no buffer the engine's families describe. One variant per
//! wire op, in the same two modes as the engine families (see
//! `view_buffer::mode`), with the rules the planner reads from it.

use view_buffer::core::dtype::OutputDTypeRule;
use view_buffer::geometry::label::LabelRegionMode;
use view_buffer::geometry::transforms::RegionOp;
use view_buffer::mode::holds::{Contours, Regions};
use view_buffer::mode::{ColumnRef, Exec, Mode, NodeRef};
use view_buffer::ops::{ComputeOp, Percent, Reduction};
use view_buffer::ops::{Domain, OpShape, Refusal, SpatialDependency, Sym};
use view_buffer::{BinaryOp, DType, IdentityRule, Op};

use polars_cv_macros::{Ops, Resolve};

#[derive(Debug, Clone, PartialEq, Ops, Resolve)]
pub enum GraphOp<M: Mode = Exec> {
    /// Element-wise addition with another array.
    ///
    /// For u8/u16: saturating addition (clamps to the maximum, e.g. 255 for
    /// u8). For f32/f64: standard addition.
    ///
    /// Example:
    ///     ```python
    ///     >>> a = pl.col("image1").cv.pipe(pipe1)
    ///     >>> b = pl.col("image2").cv.pipe(pipe2)
    ///     >>> result = a.add(b).sink("tensor")
    ///     ```
    #[op(name = "add", visibility = LazyOnly, sample = {"other": "n0"})]
    Add {
        /// The expression to combine with, element-wise.
        other: NodeRef,
    },
    /// Element-wise subtraction.
    ///
    /// For u8/u16: saturating subtraction (clamps to 0). For f32/f64:
    /// standard subtraction.
    ///
    /// Example:
    ///     ```python
    ///     >>> a = pl.col("image1").cv.pipe(pipe1)
    ///     >>> b = pl.col("image2").cv.pipe(pipe2)
    ///     >>> result = a.subtract(b).sink("tensor")
    ///     ```
    #[op(name = "subtract", visibility = LazyOnly, sample = {"other": "n0"})]
    Subtract {
        /// The expression to combine with, element-wise.
        other: NodeRef,
    },
    /// Element-wise multiplication.
    ///
    /// For u8/u16: saturating multiplication (clamps to the maximum). For
    /// f32/f64: standard multiplication. For normalized image blending
    /// (values treated as [0, 1]), use ``blend`` instead.
    ///
    /// Example:
    ///     ```python
    ///     >>> a = pl.col("image1").cv.pipe(pipe1)
    ///     >>> b = pl.col("image2").cv.pipe(pipe2)
    ///     >>> result = a.multiply(b).sink("tensor")
    ///     ```
    #[op(name = "multiply", visibility = LazyOnly, sample = {"other": "n0"})]
    Multiply {
        /// The expression to combine with, element-wise.
        other: NodeRef,
    },
    /// Element-wise true division, into a float.
    ///
    /// The operands promote as NumPy's do and divide in float: ``f64`` when
    /// that promotion is ``f64`` or a 32/64-bit integer, else ``f32``. ``a / b``
    /// follows IEEE 754, as NumPy's ``true_divide``:
    /// ``x / 0`` is ``inf`` (``-inf`` for negative ``x``) and ``0 / 0`` is
    /// ``nan``.
    ///
    /// Example:
    ///     ```python
    ///     >>> a = pl.col("image1").cv.pipe(pipe1)
    ///     >>> b = pl.col("image2").cv.pipe(pipe2)
    ///     >>> result = a.divide(b).sink("tensor")
    ///     ```
    #[op(name = "divide", visibility = LazyOnly, sample = {"other": "n0"})]
    Divide {
        /// The expression to combine with, element-wise.
        other: NodeRef,
    },
    /// Normalized blend (element-wise), for image blending/compositing.
    ///
    /// For u8: (a/255) * (b/255) * 255. For u16: (a/65535) * (b/65535) *
    /// 65535. For f32/f64: standard multiplication.
    ///
    /// Example:
    ///     ```python
    ///     >>> a = pl.col("image1").cv.pipe(pipe1)
    ///     >>> b = pl.col("image2").cv.pipe(pipe2)
    ///     >>> result = a.blend(b).sink("tensor")
    ///     ```
    #[op(name = "blend", visibility = LazyOnly, sample = {"other": "n0"})]
    Blend {
        /// The expression to combine with, element-wise.
        other: NodeRef,
    },
    /// Element-wise maximum of two arrays, for compositing, clamping and
    /// non-linear image processing.
    ///
    /// Example:
    ///     ```python
    ///     >>> a = pl.col("image1").cv.pipe(pipe1)
    ///     >>> b = pl.col("image2").cv.pipe(pipe2)
    ///     >>> result = a.maximum(b).sink("tensor")
    ///     ```
    #[op(name = "maximum", visibility = LazyOnly, sample = {"other": "n0"})]
    Maximum {
        /// The expression to combine with, element-wise.
        other: NodeRef,
    },
    /// Element-wise minimum of two arrays, for compositing, clamping and
    /// non-linear image processing.
    ///
    /// Example:
    ///     ```python
    ///     >>> a = pl.col("image1").cv.pipe(pipe1)
    ///     >>> b = pl.col("image2").cv.pipe(pipe2)
    ///     >>> result = a.minimum(b).sink("tensor")
    ///     ```
    #[op(name = "minimum", visibility = LazyOnly, sample = {"other": "n0"})]
    Minimum {
        /// The expression to combine with, element-wise.
        other: NodeRef,
    },
    /// Element-wise bitwise AND: for binary masks (0/255), the intersection.
    ///
    /// Example:
    ///     ```python
    ///     >>> a = pl.col("image1").cv.pipe(pipe1)
    ///     >>> b = pl.col("image2").cv.pipe(pipe2)
    ///     >>> result = a.bitwise_and(b).sink("tensor")
    ///     ```
    #[op(name = "bitwise_and", visibility = LazyOnly, sample = {"other": "n0"})]
    BitwiseAnd {
        /// The expression to combine with, element-wise.
        other: NodeRef,
    },
    /// Element-wise bitwise OR: for binary masks (0/255), the union.
    ///
    /// Example:
    ///     ```python
    ///     >>> a = pl.col("image1").cv.pipe(pipe1)
    ///     >>> b = pl.col("image2").cv.pipe(pipe2)
    ///     >>> result = a.bitwise_or(b).sink("tensor")
    ///     ```
    #[op(name = "bitwise_or", visibility = LazyOnly, sample = {"other": "n0"})]
    BitwiseOr {
        /// The expression to combine with, element-wise.
        other: NodeRef,
    },
    /// Element-wise bitwise XOR: for binary masks (0/255), the symmetric
    /// difference.
    ///
    /// Example:
    ///     ```python
    ///     >>> a = pl.col("image1").cv.pipe(pipe1)
    ///     >>> b = pl.col("image2").cv.pipe(pipe2)
    ///     >>> result = a.bitwise_xor(b).sink("tensor")
    ///     ```
    #[op(name = "bitwise_xor", visibility = LazyOnly, sample = {"other": "n0"})]
    BitwiseXor {
        /// The expression to combine with, element-wise.
        other: NodeRef,
    },
    /// Inside either: the union of this contour set's regions and *other*'s.
    ///
    /// Each side is read as the union of its set (a single contour is a set
    /// of one), and the result is disjoint regions — always a set, since
    /// combining shapes can split or merge them. An open contour (a line) on
    /// either side is refused, and a null on either side nulls the row. One
    /// definition for both surfaces: in a pipeline *other* is another
    /// contour-domain expression; ``.contour.union`` takes a contour column
    /// and runs this op.
    ///
    /// Example:
    ///     ```python
    ///     >>> a = pl.col("pred").cv.pipe(Pipeline().source("contour"))
    ///     >>> b = pl.col("truth").cv.pipe(Pipeline().source("contour"))
    ///     >>> result = a.union(b).sink()
    ///     >>> same = pl.col("pred").contour.union(pl.col("truth"))
    ///     ```
    #[op(name = "union", visibility = LazyOnly, sample = {"other": "n0"})]
    Union {
        /// The other contour set: a contour-domain expression (a contour
        /// column, through ``.contour``).
        other: NodeRef,
    },
    /// Inside both: where this contour set's regions overlap *other*'s.
    ///
    /// Each side is read as the union of its set (a single contour is a set
    /// of one), and the result is disjoint regions — always a set, since
    /// combining shapes can split or merge them. An open contour (a line) on
    /// either side is refused, and a null on either side nulls the row. One
    /// definition for both surfaces: in a pipeline *other* is another
    /// contour-domain expression; ``.contour.intersection`` takes a contour column
    /// and runs this op.
    ///
    /// Example:
    ///     ```python
    ///     >>> a = pl.col("pred").cv.pipe(Pipeline().source("contour"))
    ///     >>> b = pl.col("truth").cv.pipe(Pipeline().source("contour"))
    ///     >>> result = a.intersection(b).sink()
    ///     >>> same = pl.col("pred").contour.intersection(pl.col("truth"))
    ///     ```
    #[op(name = "intersection", visibility = LazyOnly, sample = {"other": "n0"})]
    Intersection {
        /// The other contour set: a contour-domain expression (a contour
        /// column, through ``.contour``).
        other: NodeRef,
    },
    /// Inside this set and not *other*: this contour set's regions with *other*'s cut away.
    ///
    /// Each side is read as the union of its set (a single contour is a set
    /// of one), and the result is disjoint regions — always a set, since
    /// combining shapes can split or merge them. An open contour (a line) on
    /// either side is refused, and a null on either side nulls the row. One
    /// definition for both surfaces: in a pipeline *other* is another
    /// contour-domain expression; ``.contour.difference`` takes a contour column
    /// and runs this op.
    ///
    /// Example:
    ///     ```python
    ///     >>> a = pl.col("pred").cv.pipe(Pipeline().source("contour"))
    ///     >>> b = pl.col("truth").cv.pipe(Pipeline().source("contour"))
    ///     >>> result = a.difference(b).sink()
    ///     >>> same = pl.col("pred").contour.difference(pl.col("truth"))
    ///     ```
    #[op(name = "difference", visibility = LazyOnly, sample = {"other": "n0"})]
    Difference {
        /// The other contour set: a contour-domain expression (a contour
        /// column, through ``.contour``).
        other: NodeRef,
    },
    /// Inside exactly one: where this contour set's regions and *other*'s do not overlap.
    ///
    /// Each side is read as the union of its set (a single contour is a set
    /// of one), and the result is disjoint regions — always a set, since
    /// combining shapes can split or merge them. An open contour (a line) on
    /// either side is refused, and a null on either side nulls the row. One
    /// definition for both surfaces: in a pipeline *other* is another
    /// contour-domain expression; ``.contour.symmetric_difference`` takes a contour column
    /// and runs this op.
    ///
    /// Example:
    ///     ```python
    ///     >>> a = pl.col("pred").cv.pipe(Pipeline().source("contour"))
    ///     >>> b = pl.col("truth").cv.pipe(Pipeline().source("contour"))
    ///     >>> result = a.symmetric_difference(b).sink()
    ///     >>> same = pl.col("pred").contour.symmetric_difference(pl.col("truth"))
    ///     ```
    #[op(name = "symmetric_difference", visibility = LazyOnly, sample = {"other": "n0"})]
    SymmetricDifference {
        /// The other contour set: a contour-domain expression (a contour
        /// column, through ``.contour``).
        other: NodeRef,
    },
    /// Weigh this image by a mask.
    ///
    /// The mask's own dtype says its scale, whatever the image's: a u8 mask
    /// weighs each pixel by ``m / 255`` (a ``rasterize`` or ``threshold``
    /// mask: 255 keeps, 0 hides), a float mask by ``m`` in ``[0, 1]``. The
    /// result keeps the image's dtype. A mask of any other dtype is refused;
    /// cast or scale it first. A single-channel mask spreads over the
    /// image's channels.
    #[op(name = "apply_mask", visibility = LazyOnly, sample = {"mask": "n0", "invert": true})]
    ApplyMask {
        /// The mask's node.
        mask: NodeRef,
        /// If True, invert the mask (keep exterior, zero interior).
        #[param(default = false)]
        invert: M::V<bool>,
    },
    /// ``reduce(reduction, axis=, mask=)``: this image reduced over the
    /// pixels a mask selects, all of them (one value), or along ``axis`` 0
    /// (one value per column) or 1 (per row).
    ///
    /// A pixel counts where the mask (u8 or float, ``[H, W]`` or
    /// ``[H, W, 1]`` of the image's size) is > 0, so ``apply_mask``'s
    /// zeros are not counted. Channels are reduced together, or kept along
    /// an axis. A line with no masked pixel is NaN (0 for "sum" and
    /// "count"). Over every masked pixel (``axis=None``) it is
    /// ``masked_select(mask)`` then ``reduce(reduction)``, which it runs.
    #[op(name = "reduce_masked", visibility = LazyOnly, mask_of = "reduce",
         sample = {"mask": "n0", "reduction": "p75", "axis": 1})]
    ReduceMasked {
        /// Reduce only the pixels this mask selects (u8 or float, ``[H, W]``
        /// or ``[H, W, 1]`` of the image's size, set where > 0): every one,
        /// or along ``axis`` 0 or 1. A line with no masked pixel is NaN (0
        /// for "sum" and "count").
        mask: NodeRef,
        /// As ``reduce``'s.
        reduction: M::V<Reduction>,
        /// As ``reduce``'s; under a mask, 0 or 1 of an ``[H, W]`` or
        /// ``[H, W, C]`` image.
        axis: Option<M::L<u32>>,
    },
    /// The values of this image where a mask is set, as a 1-D buffer of the
    /// image's dtype: row-major, every channel of a selected pixel together
    /// (NumPy's ``image[mask > 0].ravel()``).
    ///
    /// A pixel is selected where the mask (u8 or float, ``[H, W]`` or
    /// ``[H, W, 1]`` of the image's size) is > 0. Its length is the number of
    /// selected values, so it is known only per row. Reduce it as any buffer
    /// (``.pipe(Pipeline().reduce("p90"))``); ``statistics(mask=)`` gathers
    /// through it once for every statistic.
    ///
    /// Example:
    ///     >>> heat.masked_select(breast).pipe(Pipeline().histogram(bins=32))
    #[op(name = "masked_select", visibility = LazyOnly, sample = {"mask": "n0"})]
    MaskedSelect {
        /// The mask's node.
        mask: NodeRef,
    },
    /// ``normalize_percentile(low=, high=, mask=)``: the window from the
    /// pixels a mask selects, the ``low`` and ``high`` percentiles of the
    /// masked values (a lesion's 1st-99th), mapped to [0, 1] across the whole
    /// image, clipped outside it.
    #[op(name = "normalize_percentile_masked", visibility = LazyOnly,
         mask_of = "normalize_percentile",
         sample = {"mask": "n0", "low": 2.0, "high": 98.0})]
    NormalizePercentileMasked {
        /// Take the window from the pixels this mask selects (u8 or float,
        /// ``[H, W]`` or ``[H, W, 1]`` of the image's size, set where > 0,
        /// every channel together, as ``masked_select`` selects them), then
        /// apply it to the whole image. A constant selection gives the empty
        /// window's zeros, and no selected pixel an unknown (NaN) window.
        mask: NodeRef,
        /// The window's lower percentile, in [0, 100]. Accepts a Polars
        /// expression.
        low: M::V<Percent>,
        /// The window's upper percentile, in [0, 100] and above ``low``.
        /// Accepts a Polars expression.
        high: M::V<Percent>,
        /// Output dtype (default f32), as ``normalize``'s.
        out_dtype: Option<M::L<DType>>,
    },
    /// Resize this image onto another node's grid: to that buffer's height
    /// and width, row by row, keeping this image's channels and dtype (a
    /// heatmap and the image it came from, compared cell by cell).
    ///
    /// Example:
    ///     >>> img.resize_like(heat, filter="area")
    #[op(name = "resize_like", visibility = LazyOnly,
         sample = {"like": "n0", "filter": "area"})]
    ResizeLike {
        /// The node whose height and width this image takes.
        like: NodeRef,
        /// Resampling filter, as ``resize``'s (default "lanczos3"; "area" when
        /// shrinking by a large factor).
        #[param(default = "lanczos3")]
        filter: M::V<view_buffer::ops::FilterType>,
    },
    /// Join this buffer's channels with the operands', in order.
    ///
    /// Each ``[H, W]`` operand brings one channel and each ``[H, W, C]``
    /// operand its ``C``: an RGB image and an ``[H, W]`` mask give RGBA, and
    /// single channels stack into a multi-channel image (the inverse of
    /// ``Pipeline.channel_select``). Every operand has this buffer's
    /// height, width and dtype.
    ///
    /// Example:
    ///     ```python
    ///     >>> photo = pl.col("img").cv.pipe(Pipeline().source("image_bytes"))
    ///     >>> alpha = photo.pipe(Pipeline().grayscale())
    ///     >>> rgba = photo.channel_merge(alpha)
    ///     >>> sel = lambda i: photo.channel_select(i)
    ///     >>> bgr = sel(2).channel_merge(sel(1), sel(0))
    ///     ```
    #[op(name = "channel_merge", visibility = LazyOnly, sample = {"others": ["n0", "n1"]})]
    ChannelMerge {
        /// The other operands' nodes (``[H, W]`` or ``[H, W, C]``), in channel
        /// order after this one.
        others: Vec<NodeRef>,
    },
    /// Declare the shape of the data at this point: sizes of its dimensions,
    /// and with them its rank when the declaration is exact.
    ///
    /// The planner applies the declaration (refusing one it contradicts), and
    /// execution checks it against every row, so everything downstream rests on a
    /// checked fact. The public `Pipeline.assert_shape` is sugar over this op.
    #[op(name = "assert_shape", visibility = Internal, sample = {"dims": [8, null, 2]})]
    AssertShape {
        /// The size of each dimension from the first; `None` declares nothing
        /// about that dimension. A per-row size is checked per row and is no
        /// plan-time fact.
        dims: Vec<Option<M::V<u32>>>,
        /// Whether `dims` is the whole shape, so the rank is its length
        /// (`assert_shape(dims=[...])`), or only its leading dimensions
        /// (`assert_shape(height=, width=, channels=)`).
        #[param(default = true)]
        exact: M::L<bool>,
    },
    /// Extract the buffer's shape: one Float64 per dimension, in order
    /// (``[height, width, channels]`` for an image), as a vector.
    ///
    /// Returns:
    ///     ``List(Float64)`` of the dimension sizes.
    #[op(name = "extract_shape", sample = {})]
    ExtractShape,
    /// Score contour regions against the current buffer values.
    ///
    /// This is the buffer-space variant of label reduction. It accepts contours
    /// via a Polars expression and returns one score per contour.
    ///
    /// Pixels are sampled at their centres. A contour with no area (a point or
    /// a line) or whose region catches no pixel centre (a sub-pixel contour) is
    /// scored on the pixels its outline passes through, in every region mode,
    /// rather than as 0.0.
    #[op(name = "label_reduce",
         sample = {"contours": {"$slot": 1}, "reduction": "mean", "region_mode": "bbox"})]
    LabelReduce {
        /// Contour-set expression (`List[Contour]`) to score.
        contours: ColumnRef<Contours>,
        /// Reduction over each region's pixel values: "sum", "mean", "min",
        /// "max" (default), "std", "sample_std", "median", "count", or a
        /// percentile "pNN" ("p90", "p62.5").
        #[param(default = "max")]
        reduction: M::V<Reduction>,
        /// Region selection mode. ``"interior"`` — only pixels strictly inside the
        /// contour polygon. ``"boundary"`` — interior pixels *plus* pixels whose
        /// centre lies on the contour boundary.
        /// ``"bbox"`` — all pixels within the bounding box.
        #[param(default = "interior")]
        region_mode: M::V<LabelRegionMode>,
    },
    /// Crop every region of the row from this image, each resized to
    /// ``height`` x ``width``, and stack the crops: ``[H, W, C]`` becomes
    /// ``[K, height, width, C]`` (``[K, height, width]`` from ``[H, W]``),
    /// ``K`` being that row's number of regions. The image is decoded once
    /// for all of them.
    ///
    /// A region is a bbox (``{x, y, width, height}``) or a contour (a region
    /// or a line, cropped by its bounding box), one per row or a list per row.
    /// Its edges are rounded outwards to whole pixels and clipped to the
    /// image; a region with no pixel inside the image is the row's error. A
    /// null row has no crops (``K = 0``).
    ///
    /// One row per crop: ``sink("list")`` and ``explode``, or
    /// ``sink("tensor")`` and ``numpy_from_column``.
    #[op(name = "crops",
         sample = {"regions": {"$slot": 1}, "height": 64, "width": 64})]
    Crops {
        /// The regions to crop: a bbox or contour expression, one or a list
        /// per row (``polars_cv.bbox``, ``polars_cv.contour``, or their sets).
        regions: ColumnRef<Regions>,
        /// Height of every crop.
        height: M::V<u32>,
        /// Width of every crop.
        width: M::V<u32>,
        /// Interpolation, as ``resize``'s: "nearest", "bilinear", "lanczos3"
        /// (default).
        #[param(default = "lanczos3")]
        filter: M::V<view_buffer::ops::FilterType>,
    },
}

impl<M: Mode> GraphOp<M> {
    /// The element-wise arithmetic and its other operand, for a binary op.
    pub fn binary(&self) -> Option<(BinaryOp, &NodeRef)> {
        match self.role() {
            Role::Binary(op, other) => Some((op, other)),
            _ => None,
        }
    }

    /// What this op does, with its operands: the one exhaustive match
    /// over the ops, which every rule below and the executor read — a new op
    /// must be given a role, and each of those then fails to compile until it
    /// says what that role does.
    pub fn role(&self) -> Role<'_, M> {
        match self {
            GraphOp::Add { other } => Role::Binary(BinaryOp::Add, other),
            GraphOp::Subtract { other } => Role::Binary(BinaryOp::Subtract, other),
            GraphOp::Multiply { other } => Role::Binary(BinaryOp::Multiply, other),
            GraphOp::Divide { other } => Role::Binary(BinaryOp::Divide, other),
            GraphOp::Blend { other } => Role::Binary(BinaryOp::Blend, other),
            GraphOp::Maximum { other } => Role::Binary(BinaryOp::Maximum, other),
            GraphOp::Minimum { other } => Role::Binary(BinaryOp::Minimum, other),
            GraphOp::BitwiseAnd { other } => Role::Binary(BinaryOp::BitwiseAnd, other),
            GraphOp::BitwiseOr { other } => Role::Binary(BinaryOp::BitwiseOr, other),
            GraphOp::BitwiseXor { other } => Role::Binary(BinaryOp::BitwiseXor, other),
            GraphOp::Union { other } => Role::Regions(RegionOp::Union, other),
            GraphOp::Intersection { other } => Role::Regions(RegionOp::Intersection, other),
            GraphOp::Difference { other } => Role::Regions(RegionOp::Difference, other),
            GraphOp::SymmetricDifference { other } => {
                Role::Regions(RegionOp::SymmetricDifference, other)
            }
            GraphOp::ApplyMask { mask, invert } => Role::ApplyMask { mask, invert },
            GraphOp::ReduceMasked {
                mask,
                reduction,
                axis,
            } => Role::ReduceMasked {
                mask,
                reduction,
                axis: axis.as_ref().map(|a| M::lit(a) as usize),
            },
            GraphOp::MaskedSelect { mask } => Role::MaskedSelect { mask },
            GraphOp::NormalizePercentileMasked {
                mask,
                low,
                high,
                out_dtype,
            } => Role::NormalizePercentileMasked {
                mask,
                low,
                high,
                out_dtype,
            },
            GraphOp::ResizeLike { like, filter } => Role::ResizeLike { like, filter },
            GraphOp::ChannelMerge { others } => Role::ChannelMerge { others },
            GraphOp::AssertShape { dims, exact } => Role::AssertShape { dims, exact },
            GraphOp::ExtractShape => Role::ExtractShape,
            GraphOp::LabelReduce {
                contours,
                reduction,
                region_mode,
            } => Role::LabelReduce {
                contours,
                reduction,
                region_mode,
            },
            GraphOp::Crops {
                regions,
                height,
                width,
                filter,
            } => Role::Crops {
                regions,
                height,
                width,
                filter,
            },
        }
    }

    /// Every domain this op can consume.
    ///
    /// A set rather than a single domain because binary ops consume any
    /// numeric container: `buffer`, `vector` (a perceptual hash is a 1-D u8
    /// buffer encoded as a vector — `hash_a ^ hash_b` is how the library's
    /// own hamming distance starts) and `scalar` (`inter / union`, two
    /// reductions). Declaring a single `Buffer` read as "images only" and was
    /// wrong; accepting every domain would stop rejecting
    /// `extract_contours()` into an element-wise op. Both operands are held to
    /// one shape, so a scalar meets only a scalar.
    pub fn input_domains(&self) -> Vec<Domain> {
        match self.role() {
            Role::Binary(..) => vec![Domain::Buffer, Domain::Vector, Domain::Scalar],
            // A declaration describes whatever numeric container it follows.
            Role::AssertShape { .. } => vec![Domain::Buffer, Domain::Vector],
            // Both sides are contour sets: the planner holds the operand to
            // this list too.
            Role::Regions(..) => vec![Domain::Contour],
            Role::ApplyMask { .. }
            | Role::ReduceMasked { .. }
            | Role::MaskedSelect { .. }
            | Role::NormalizePercentileMasked { .. }
            | Role::ResizeLike { .. }
            | Role::ChannelMerge { .. }
            | Role::ExtractShape
            | Role::LabelReduce { .. }
            | Role::Crops { .. } => {
                vec![Domain::Buffer]
            }
        }
    }

    /// The domain this op produces from an `input` in its accepted domains.
    pub fn output_domain(&self, input: Domain) -> Domain {
        match self.role() {
            // Same container as its operands (`hash_a ^ hash_b` stays a
            // vector); a declaration describes the data, not its kind.
            Role::Binary(..) | Role::AssertShape { .. } => input,
            Role::ApplyMask { .. }
            | Role::MaskedSelect { .. }
            | Role::NormalizePercentileMasked { .. }
            | Role::ChannelMerge { .. }
            | Role::ResizeLike { .. }
            | Role::Crops { .. } => Domain::Buffer,
            // One value, as a global reduction; a buffer along an axis.
            Role::ReduceMasked { axis: None, .. } => Domain::Scalar,
            Role::ReduceMasked { axis: Some(_), .. } => Domain::Buffer,
            Role::ExtractShape | Role::LabelReduce { .. } => Domain::Vector,
            Role::Regions(..) => Domain::Contour,
        }
    }

    /// The rule that determines this op's output element dtype.
    pub fn output_dtype_rule(&self) -> OutputDTypeRule {
        match self.role() {
            Role::Binary(op, _) => op.output_dtype_rule(),
            Role::ApplyMask { .. }
            | Role::MaskedSelect { .. }
            | Role::ChannelMerge { .. }
            | Role::AssertShape { .. }
            | Role::ResizeLike { .. }
            | Role::Crops { .. } => OutputDTypeRule::PreserveInput,
            // `normalize_percentile`'s, whose window this is.
            Role::NormalizePercentileMasked {
                low,
                high,
                out_dtype,
                ..
            } => whole_window::<M>(low, high, out_dtype).output_dtype_rule(),
            // Dimension reads, region scores and masked reductions are f64.
            Role::ExtractShape | Role::LabelReduce { .. } | Role::ReduceMasked { .. } => {
                OutputDTypeRule::ForceF64
            }
            // Coordinates, as every contour op's.
            Role::Regions(..) => OutputDTypeRule::Fixed(DType::F64),
        }
    }

    /// How this op's output depends on the spatial extent of its input.
    pub fn spatial_dependency(&self) -> SpatialDependency {
        match self.role() {
            Role::Binary(op, _) => op.spatial_dependency(),
            // Mask blending and channel merge combine aligned buffers pixel
            // for pixel — spatially per-element.
            Role::ApplyMask { .. } | Role::ChannelMerge { .. } => SpatialDependency::Pointwise,
            // Dimension reads and region reductions aggregate over the whole
            // input, and a declaration is about the whole shape at this
            // point: a window moved across any of them changes what it reads.
            // Combining regions reads every coordinate of both sets.
            // A resample reads a neighbourhood that scales with the size.
            // Which values a selection keeps, and where each lands, depends
            // on every pixel before it.
            Role::ExtractShape
            | Role::LabelReduce { .. }
            | Role::ReduceMasked { .. }
            | Role::MaskedSelect { .. }
            | Role::NormalizePercentileMasked { .. }
            | Role::ResizeLike { .. }
            | Role::AssertShape { .. }
            | Role::Regions(..) => SpatialDependency::Global,
            // Each crop reads the pixels its region names, wherever the row
            // puts them.
            Role::Crops { .. } => SpatialDependency::Global,
        }
    }

    /// What about its input can make this op refuse a row.
    pub fn refusal(&self) -> Refusal {
        match self.role() {
            Role::Binary(op, _) => op.refusal(),
            // Each reads another node, whose shape its input must agree
            // with, or its input's whole shape or content; no window moves
            // across any of them.
            Role::ApplyMask { .. }
            | Role::ChannelMerge { .. }
            | Role::ExtractShape
            | Role::LabelReduce { .. }
            | Role::ReduceMasked { .. }
            | Role::MaskedSelect { .. }
            | Role::NormalizePercentileMasked { .. }
            | Role::ResizeLike { .. }
            | Role::AssertShape { .. }
            | Role::Regions(..)
            | Role::Crops { .. } => Refusal::OnContent,
        }
    }

    /// Under what condition this op is a removable no-op.
    pub fn identity_rule(&self) -> IdentityRule {
        match self.role() {
            Role::Binary(op, _) => op.identity_rule(),
            // Masks, merges, dimension reads and region reductions combine or
            // derive from their inputs, and removing a declaration would
            // remove its check.
            Role::ApplyMask { .. }
            | Role::ReduceMasked { .. }
            | Role::MaskedSelect { .. }
            | Role::NormalizePercentileMasked { .. }
            | Role::ResizeLike { .. }
            | Role::ChannelMerge { .. }
            | Role::ExtractShape
            | Role::LabelReduce { .. }
            | Role::AssertShape { .. }
            | Role::Regions(..)
            | Role::Crops { .. } => IdentityRule::Never,
        }
    }

    /// Whether the op can run on inputs of these shapes and dtypes — this
    /// op's input first, then the operands it reads by id — over what is known
    /// of them: an error is only ever a verdict on a known fact (the engine
    /// ops' [`Op::validate`] contract).
    pub fn validate(
        &self,
        inputs: &[&[view_buffer::ops::Dim]],
        dtypes: &[view_buffer::PlannedDType],
    ) -> Result<(), view_buffer::ops::validation::ValidationError> {
        match self.role() {
            Role::Binary(op, _) => op.validate(inputs, dtypes),
            Role::ApplyMask { .. } => match inputs {
                [buffer, mask, ..] => view_buffer::validate_mask(
                    buffer,
                    mask,
                    dtypes
                        .get(1)
                        .copied()
                        .unwrap_or(view_buffer::PlannedDType::Unknown),
                ),
                _ => Ok(()),
            },
            Role::ReduceMasked { .. }
            | Role::MaskedSelect { .. }
            | Role::NormalizePercentileMasked { .. } => match inputs {
                [buffer, mask, ..] => view_buffer::ops::validate_masked_reduce(
                    buffer,
                    mask,
                    dtypes
                        .get(1)
                        .copied()
                        .unwrap_or(view_buffer::PlannedDType::Unknown),
                ),
                _ => Ok(()),
            },
            // Both are images; the resize's own contract (channel count, an
            // empty input) is checked when the row runs it.
            Role::ResizeLike { .. } => {
                for shape in inputs.iter().take(2) {
                    view_buffer::ops::validation::require_hw_or_hwc(shape)?;
                }
                Ok(())
            }
            Role::ChannelMerge { .. } => view_buffer::validate_channel_merge(inputs, dtypes),
            // An image; each crop's resize is checked by its own contract
            // when the row runs it.
            Role::Crops { .. } => match inputs {
                [image, ..] => view_buffer::ops::validation::require_hw_or_hwc(image),
                _ => Ok(()),
            },
            // A declaration is applied by the planner and checked per row;
            // the others read no size.
            Role::AssertShape { .. }
            | Role::ExtractShape
            | Role::LabelReduce { .. }
            | Role::Regions(..) => Ok(()),
        }
    }

    /// The other graph nodes this op reads by id, in input order after its
    /// own input (see [`GraphStep::operands`](crate::graph::step::GraphStep::operands)).
    pub fn operands(&self) -> Vec<&NodeRef> {
        match self.role() {
            Role::Binary(_, other) | Role::Regions(_, other) => vec![other],
            Role::ApplyMask { mask, .. }
            | Role::ReduceMasked { mask, .. }
            | Role::MaskedSelect { mask }
            | Role::NormalizePercentileMasked { mask, .. } => vec![mask],
            Role::ResizeLike { like, .. } => vec![like],
            Role::ChannelMerge { others } => others.iter().collect(),
            Role::AssertShape { .. }
            | Role::ExtractShape
            | Role::LabelReduce { .. }
            | Role::Crops { .. } => Vec::new(),
        }
    }

    /// [`operands`](Self::operands), writable: how a plan renames the nodes
    /// it reads to their wire ids (`Plan::spec`). A second match over the ops
    /// only because [`role`](Self::role) borrows them shared;
    /// `operands_mut_reaches_exactly_the_operands` holds the two together.
    pub fn operands_mut(&mut self) -> Vec<&mut NodeRef> {
        match self {
            GraphOp::Add { other }
            | GraphOp::Subtract { other }
            | GraphOp::Multiply { other }
            | GraphOp::Divide { other }
            | GraphOp::Blend { other }
            | GraphOp::Maximum { other }
            | GraphOp::Minimum { other }
            | GraphOp::BitwiseAnd { other }
            | GraphOp::BitwiseOr { other }
            | GraphOp::BitwiseXor { other }
            | GraphOp::Union { other }
            | GraphOp::Intersection { other }
            | GraphOp::Difference { other }
            | GraphOp::SymmetricDifference { other } => vec![other],
            GraphOp::ApplyMask { mask, .. }
            | GraphOp::ReduceMasked { mask, .. }
            | GraphOp::MaskedSelect { mask }
            | GraphOp::NormalizePercentileMasked { mask, .. } => vec![mask],
            GraphOp::ResizeLike { like, .. } => vec![like],
            GraphOp::ChannelMerge { others } => others.iter_mut().collect(),
            GraphOp::AssertShape { .. }
            | GraphOp::ExtractShape
            | GraphOp::LabelReduce { .. }
            | GraphOp::Crops { .. } => Vec::new(),
        }
    }

    /// How the op's output shape follows from its inputs.
    pub fn shape(&self) -> OpShape {
        match self.role() {
            Role::Binary(op, _) => op.shape(),
            // The mask is blended into this buffer in place.
            Role::ApplyMask { .. } => OpShape::Preserve,
            // An axis reduction's shape: the axis removed, or one value.
            Role::ReduceMasked { axis, .. } => OpShape::Reduce { axis },
            // One axis, as long as the row's selection.
            Role::MaskedSelect { .. } => OpShape::Fixed(vec![Sym::PerRow]),
            // Every pixel, normalized in place.
            Role::NormalizePercentileMasked { .. } => OpShape::Preserve,
            // The other node's height and width; this image's channels.
            Role::ResizeLike { .. } => OpShape::HwOf { of: 1 },
            // This `[H, W]` buffer and one per merged operand.
            Role::ChannelMerge { .. } => OpShape::JoinChannels,
            Role::ExtractShape => OpShape::InputRank,
            // One score per contour: as many as the row holds.
            Role::LabelReduce { .. } => OpShape::Dynamic,
            // As many regions as the combination leaves.
            Role::Regions(..) => OpShape::Dynamic,
            // A declaration's sizes are applied by the planner (`plan::declare`).
            Role::AssertShape { .. } => OpShape::Preserve,
            // As many crops as the row has regions, each `height` x `width`.
            Role::Crops { height, width, .. } => OpShape::Stack {
                h: view_buffer::mode::size::<M>(height),
                w: view_buffer::mode::size::<M>(width),
            },
        }
    }

    /// Refuse a parameter combination no row can execute: a channel merge
    /// needs at least one other channel.
    pub fn check(&self) -> Result<(), String> {
        match self {
            GraphOp::ChannelMerge { others } if others.is_empty() => {
                Err("channel_merge requires at least one other channel expression".into())
            }
            GraphOp::AssertShape { dims, exact } => {
                let exact = M::lit(exact);
                if dims.iter().all(Option::is_none) && !(exact && !dims.is_empty()) {
                    return Err("assert_shape: declares nothing; give dims=[...] or \
                                height=/width=/channels="
                        .into());
                }
                for (axis, d) in dims.iter().enumerate() {
                    if d.as_ref().and_then(view_buffer::mode::known::<M, u32>) == Some(0) {
                        return Err(format!(
                            "assert_shape: {}=0, but each size must be a positive int or None",
                            crate::plan::declared_name(axis, exact)
                        ));
                    }
                }
                Ok(())
            }
            // `normalize_percentile`'s window rules, read from it.
            GraphOp::NormalizePercentileMasked {
                low,
                high,
                out_dtype,
                ..
            } => whole_window::<M>(low, high, out_dtype).check(),
            GraphOp::Crops { height, width, .. } => {
                for (name, size) in [("height", height), ("width", width)] {
                    if view_buffer::mode::known::<M, u32>(size) == Some(0) {
                        return Err(format!(
                            "crops: {name}=0, but a crop must be at least 1 pixel"
                        ));
                    }
                }
                Ok(())
            }
            GraphOp::ReduceMasked { axis, .. } => {
                if let Some(axis) = axis.as_ref().map(M::lit).filter(|&a| a > 1) {
                    return Err(format!(
                        "reduce_masked: axis = {axis}, but a mask selects pixels of the \
                         image plane: axis 0 (per column), 1 (per row) or None"
                    ));
                }
                Ok(())
            }
            _ => Ok(()),
        }
    }
}

/// What a graph op does, with its operands (see [`GraphOp::role`]).
pub enum Role<'a, M: Mode> {
    /// Element-wise arithmetic with another node's buffer.
    Binary(BinaryOp, &'a NodeRef),
    /// A boolean combination of this contour set's regions with another
    /// node's (`transforms::boolean`).
    Regions(RegionOp, &'a NodeRef),
    ApplyMask {
        mask: &'a NodeRef,
        invert: &'a M::V<bool>,
    },
    ReduceMasked {
        mask: &'a NodeRef,
        reduction: &'a M::V<Reduction>,
        axis: Option<usize>,
    },
    MaskedSelect {
        mask: &'a NodeRef,
    },
    NormalizePercentileMasked {
        mask: &'a NodeRef,
        low: &'a M::V<Percent>,
        high: &'a M::V<Percent>,
        out_dtype: &'a Option<M::L<DType>>,
    },
    ChannelMerge {
        others: &'a [NodeRef],
    },
    ResizeLike {
        like: &'a NodeRef,
        filter: &'a M::V<view_buffer::ops::FilterType>,
    },
    AssertShape {
        dims: &'a [Option<M::V<u32>>],
        exact: &'a M::L<bool>,
    },
    ExtractShape,
    LabelReduce {
        contours: &'a ColumnRef<Contours>,
        reduction: &'a M::V<Reduction>,
        region_mode: &'a M::V<LabelRegionMode>,
    },
    Crops {
        regions: &'a ColumnRef<Regions>,
        height: &'a M::V<u32>,
        width: &'a M::V<u32>,
        filter: &'a M::V<view_buffer::ops::FilterType>,
    },
}

/// The `normalize_percentile` a masked one is over its mask's pixels: the one
/// authority for the window's checks and the output dtype.
fn whole_window<M: Mode>(
    low: &M::V<Percent>,
    high: &M::V<Percent>,
    out_dtype: &Option<M::L<DType>>,
) -> ComputeOp<M> {
    ComputeOp::NormalizePercentile {
        low: low.clone(),
        high: high.clone(),
        out_dtype: out_dtype.clone(),
    }
}
