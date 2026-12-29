# AGENTS.md — view-buffer (Core Tensor Engine)

> Read the [root AGENTS.md](../AGENTS.md) first for project-wide context.
> Update this file when you change ViewBuffer, ViewExpr, operations, execution planning, or interop.

## Purpose

`view-buffer` is the **kernel library** the polars-cv plugin executes with: a zero-copy, strided N-D buffer plus the image, codec and geometry kernels. It is not a general tensor framework. All actual image/array processing happens here.

While originally designed as an independent crate, it is currently **tightly coupled** to polars-cv in practice. Agents working on either layer typically need context from both.

### What This Crate Does

- `ViewBuffer` — strided multi-dimensional array for images, masks, feature maps
- Zero-copy view operations (transpose, flip, crop, reshape) via metadata changes only
- Compute operations (scale, normalize, cast, clamp, relu, contrast, gamma, invert, affine warp, rotate-via-affine)
- Image operations (resize, blur, grayscale, threshold, canny, histogram equalize, erode, dilate, morphological gradient, distance transform)
- Color space conversions (RGB, BGR, HSV, LAB, YCbCr, Gray)
- Spatial filtering (2D convolution with configurable border modes)
- Geometry operations (contour extraction, rasterization, measures, pairwise matching)
- `ViewExpr` — lazy expression graph builder
- `ExecutionPlan` — optimized execution with kernel fusion
- Interop with ndarray, image, and Polars-arrow

### What This Crate Does NOT Do

- No Python bindings (those are in `polars-cv`)
- No Polars expression registration or JSON graph parsing
- No cloud I/O

## Module Structure

What each module is for is in [`MODULES.md`](../MODULES.md), generated from the
modules' `//!` headers (first sentence = summary); the rest of each header says
more. A new module needs one.

### Where code goes

One rule decides where a new kernel lives:

- **`ops/<family>.rs` owns the op**: its contract (`shape`, `output_dtype_rule`,
  `validate`, …), its parameters, and its `execute` entry, the function
  `ViewDto::execute` calls (`apply_view`, `apply_compute_inner`,
  `apply_image_inner`, `apply_color_convert`, `apply_convolve2d`; for the ops
  outside `ViewDto`, `apply_mask`, `apply_perceptual_hash`, …). An entry
  prepares the input (the op's working dtype, its layout) and calls the
  kernel; a zero-copy view op is its own entry.
- **`kernels/<kind>.rs` holds the kernel bodies**: the loops that compute
  the output, with their helper types and unit tests, one module per kind of
  computation (`blur`, `canny`, `color`, `filter`, `morph`, `pixel`, `rank`, `resize`,
  `warp`, …). A kernel is `pub(crate)` (the narrowest visibility that
  compiles) and is called from an entry, never from the planner. The JPEG
  encoder (`jpeg_encode`) is one too; its entry is `ImageAdapter::encode_jpeg`.
- **`execution/runner.rs` runs plans**, and `ViewDto::execute` (`ops/dto.rs`)
  is the one dispatch from a plan step to its family's entry. Neither holds a
  kernel body.

A new kernel that fits no existing module is a new `kernels/<kind>.rs` module,
not a function in an `ops/` file or in the runner.

## Core Concepts

### ViewBuffer

Strided multi-dimensional array backed by a Rust `Vec` or a polars-arrow buffer.

- **Shape:** `[height, width, channels]` for images, arbitrary for other data
- **Strides:** Byte strides per dimension — enables zero-copy transpose, flip, crop
- **DType:** Element type (U8, I8, U16, ..., F64)
- **Offset:** Byte offset into the backing buffer

### ViewExpr (Lazy Expression Graph)

```rust
let result = ViewExpr::new_source(buffer)
    .resize(224, 224, FilterType::Lanczos3)
    .normalize(NormalizeMethod::MinMax, DType::F32)
    .plan().execute();
```

Each method appends a node. `plan()` compiles into `ExecutionPlan`, `execute()` runs it.

### ViewDto (Data Transfer Object)

Serializable enum of exactly the operations `ViewExpr` can execute — every
variant is buffer-in/buffer-out and Op-backed (contracts delegate through
`as_op()`). Graph-level concerns (binary ops between nodes, masks, channel
merge, geometry, reductions, histograms, perceptual hash) live in polars-cv's
`GraphStep` (`polars-cv/src/graph/step.rs`), not here — including anything that
changes the data domain (e.g. `perceptual_hash` → `vector`):

```rust
pub enum ViewDto {
    View(ViewOp),           // transpose, reshape, flip, crop, channel_select, pad, rotate90/180/270
    Compute(ComputeOp),     // cast, scale, normalize, clamp, relu, adjust_contrast, adjust_gamma, invert, affine, rotate_affine
    Image(ImageOp),         // resize, blur, grayscale, threshold, canny, erode, dilate, morph_gradient, equalize
    Color(ColorConvertOp),  // RGB↔HSV, RGB↔LAB, RGB↔YCbCr, RGB↔BGR, RGB↔Gray
    Filter(ConvolveOp),     // 2D spatial convolution with border handling
}
```

`tests/it/apply_op_coverage.rs` executes one probe per variant against its own
contract and fails to compile when a variant is added without a probe.

The family is `ViewDto`'s business alone. `ExprNode` is `Source` or
`Op(ViewDto, child)`, and `ExecutionPlan`'s steps are `PlanStep::Op(ViewDto)`
beside `MaterializeContiguous`/`MaterializeDenseRows`. `ViewDto::execute`
dispatches to each family's `execute` entry, `ViewExpr::op_node` builds a node's shape,
strides and dtype from the op's contract (`as_op()`), and `ViewDto::lowered`
turns a compute op that is another op in disguise into that op. Code that needs
one family (the cast/flip/transpose rewrites in `optimize_with`, view-ness in
`plan_ends_in_view`) is a pattern on `Op(ViewDto::Family(..))`; do not add a
`match` that enumerates the families, and no `_ =>` arm on `ViewDto`.

### Kernels and CPU dispatch

Published wheels target the x86-64 baseline (SSE2). A kernel that should use
AVX2 is a `core::dispatch::SimdKernel` (its whole body in an
`#[inline(always)] fn run`) called through `dispatch()`; a `SimdKernelMut`
through `dispatch_mut()` when it rewrites a slice in place; or a
`SimdKernelInto` through `dispatch_into()` when it fills memory its caller
provides (packing a view into a sink's buffer). Do not hand-roll
`is_x86_feature_detected!` + `#[target_feature]` pairs. Where a kernel is
clearly faster with instructions the compiler does not find in portable code
(the byte shuffles of `kernels::pairs`, `kernels::box_mean` and
`kernels::warp_bytes`), it is an `IntrinsicKernel`: `dispatch()` tells it which
build is running, and it keeps portable code for the baseline one (the warp's
is its `f64` kernel). Only AVX2 is enabled,
never FMA, so both builds are bit-identical (but for which of two NaNs an
operation returns), and every debug-build call asserts it. That check is meaningful under the wheels' flags, so run the suite once as
`RUSTFLAGS="-C target-cpu=x86-64" cargo test -p view-buffer --all-features`
(with its own `CARGO_TARGET_DIR`) after touching a kernel: the local
`.cargo/config.toml` builds for `x86-64-v3`, where the two builds coincide.

Element conversion between dtypes has one rule, `core::convert::CastFrom`
(integer sources `as`; float → integer round-half-away then saturate; float →
float `as`), applied in bulk by `convert_slice` (`convert_view` for a strided
view). `with_dtype!` is the one runtime `DType` → element-type match.

A view's elements are read in logical order only through `core::strided::Walk`:
it coalesces the layout once into packed units, evenly spaced rows and outer
axes, then packs them (`copy_to`, behind `to_contiguous`/`append_to`/
`write_to`) or hands out runs (`for_each_run`, behind `convert_view`).
`copy_to` packs an outer axis together with the row where the two make a plane
(`Geometry::plane_axis`: a transpose or rotation, `HWC` to `CHW` and back).
How a row or a plane of units is copied is `core::units`: member-wise loops at
constant strides, which the compiler vectorises, and transposes in register
blocks and cache tiles. A
consumer that reads two views in step, and so cannot hand either a callback,
pulls blocks from a `Walk::cursor()`: in place inside a packed unit, else
packed into its scratch by the same unit copies (the binary ops, whose two
operands have one shape: nothing broadcasts). Do not write
another index odometer over strides; a kernel that cannot read a view in place
packs it with `to_contiguous()` (or a row of it, as convolve2d's ring does)
and runs its dense path. `core::strided`, `core::map` and `core::units` are `pub(in
crate::core)`, and `kernels` is declared inside `core` (`core/mod.rs`, the
files stay in `src/kernels/`), so a traversal named from `ops/`, `geometry/`
or `execution/` does not compile.

Per-value compute ops (the scalar family, scale, relu, clamp, invert, gamma,
contrast, normalize, fused chains) run only through `kernels::elementwise::apply`:
it lowers the op to a `FusedKernel` (`lower_to_scalars`, shared with fusion),
picks integer arithmetic for an integer affine kernel over 8/16-bit input into
the same dtype (`invert`, integer shifts), a lookup table (only for work that
cannot vectorise, such as `powf`, over 8/16-bit input),
or blocks of f32 passes (a per-channel kernel's constants repeat along the block,
so it is the same loop), and writes in place when
`ViewBuffer::unique_contiguous_mut` allows. A table read is slower than a
vectorised `255 - x`, so a cheap kernel never takes one. Do not add a per-op
kernel beside it; extend the lowering.

A layout's shape and strides are `core::layout::{Dims, Strides}`, inline up
to rank 4, so cloning a `ViewBuffer` or asking its layout a question never
allocates; contiguity has one allocation-free rule (`is_c_contiguous`). Keep
it that way: the executor does both several times per row, and on small rows
a heap copy per call was most of the row (`layout_bookkeeping_allocates_nothing`).

Row-wise kernels read a view where it lies through `ViewBuffer::dense_rows`
(contiguous, crops, vertical flips) instead of calling `to_contiguous()` first.
An op whose kernel reads that way declares `MemoryEffect::RequiresDenseRows`:
the planner packs only a layout without packed rows (a transpose, a
horizontal flip) through `ViewBuffer::to_dense_rows`, and the kernel reads rows
at the view's own stride (blur, canny, erode/dilate/gradient, rank filter,
pad). Grayscale and channel swap map one pixel at a time and read any view
where it lies (`StridePreserving`).
`equalize_histogram` declares `StridePreserving` instead: a u8 input's rows
are read where they lie, one without them is packed by the kernel and that
copy becomes the output (written in place), so no layout costs an extra
buffer; any other dtype is converted to u8 straight from the view. Resize hands such
a view to fast_image_resize through `interop::fir::FirViewAdapter` and packs
any other layout itself, declaring `MemoryEffect::PacksOwnRows`: the same
copies, made by the kernel rather than the planner. (Its other dtypes read
any layout: i8/i16 through their cast to f32, the 32/64-bit integers and f64
through the f64 resampler's one read; nearest packs as fir does.)
What a view costs each op is counted by `polars-cv/src/graph/copy_census.rs`,
which also holds each op's declared effect to the copies it pays. What a whole
pipeline allocates, from the file to the column, and what for, is in
`polars-cv/tests/golden/copy_trail.md`, written by `copy_trail.rs` beside it: a
new image-sized allocation fails there until it is listed with its reason.

### Operation Categories

| Category | Zero-Copy? | Description |
|----------|-----------|-------------|
| **View** | Yes | Transpose, reshape, flip, crop, channel_select — metadata only |
| **Compute** | No | Element-wise ops (cast, scale, normalize, clamp, contrast, gamma, invert) — can be fused. Includes `ComputeOp::Affine` and `ComputeOp::RotateAffine` (not fused with scalar ops). |
| **Image** | No | Resize, blur, grayscale, threshold, canny, histogram equalize, erode, dilate, morph gradient — allocate their output; resize, grayscale and threshold read strided input, blur, canny and morphology read packed rows in place, the rest require materialization |
| **Filter** | No | 2D convolution with `Replicate`/`Zero`/`Reflect` border modes — contiguous output, promotes to the input's float (`DType::accumulator`) |
| **Color** | No | Color space conversions — route through f64 RGB internally. LAB uses D65/sRGB. HSV follows OpenCV (H=[0,180] for U8). u8 to Lab and u8 to and from HSV have kernels of their own, bit-identical to the general one |
| **Binary** | No | Pixel-wise operations between two buffers |
| **Geometry** | N/A | Contour extraction, rasterization, measures, pairwise matching |
| **Reduction** | No | Sum, mean, std, min, max, percentile → scalar/vector |

### Kernel Fusion

Consecutive compute operations (scalar element-wise: scale, relu, clamp, cast) are fused into a single pass over the data by `ExecutionPlan`.

### Op Trait

`Op` (`src/ops/traits.rs`) declares the contract every op must answer. Every
method but two derived conveniences carries **no default**, so a new op does
not compile until it states each one — it cannot inherit a lie
(`test_op_schema_rules_are_required_not_defaulted` reads the trait and
refuses a default body on any other method):

```rust
pub trait Op {
    fn name(&self) -> &'static str;
    fn infer_strides(&self, shape: &[usize], strides: &[isize]) -> Option<Vec<isize>>;

    // The contract — required rules, no defaults.
    fn shape(&self) -> OpShape; // the one authority for shape arithmetic
    fn output_dtype_rule(&self) -> OutputDTypeRule;
    fn accepted_input_dtypes(&self) -> DTypeCategory;
    fn working_dtype(&self) -> Option<DType>;
    fn memory_effect(&self) -> MemoryEffect; // View, StridePreserving, RequiresDenseRows, PacksOwnRows, RequiresContiguous, ViewOfContiguous
    fn spatial_dependency(&self) -> SpatialDependency; // Global is the safe answer
    fn identity_rule(&self) -> IdentityRule;           // Never is the safe answer
    fn is_spatial_window(&self) -> bool; // a hoistable H/W window (spatial pushdown)
    fn validate(&self, input_shapes: &[&[Dim]], input_dtypes: &[PlannedDType])
        -> Result<(), ValidationError>; // plan time and before every row

    // Derived from the rules above: the only defaulted methods.
    fn resolve_output_dtype(&self, input_dtype: DType) -> DType { .. }
    fn validate_output_dtype(&self, input_dtype: DType, output_dtype: DType) -> Result<(), String> { .. }
}
```

A required method is only as good as the `match` behind it: a `_ =>` arm in
an impl's rule is a default for every variant added after it, and so is one
in the inherent method the impl delegates to (`ComputeOp::shape`,
`HistogramOp::output_domain`, `lowered`, …). So `ops/mod.rs` and
`geometry/ops.rs` carry `#![deny(clippy::wildcard_enum_match_arm)]` for the
whole module tree (every `impl Op` block repeats it): each match over an enum
lists its variants, and a new variant does not pass clippy until every rule
says what it is. A new method is covered without remembering an attribute.
A match over an enum that is no op family opts out where it stands, with a
`reason` (`masked_select`'s mask dtype). The lint does not see `matches!`,
`if let`/`let … else`, a guard arm or a tuple pattern: review those by hand. A rule's value is held to what runs where a test can see it:
`every_op_declared_a_view_shares_its_inputs_storage`
(`tests/it/memory_effect_verification.rs`) runs every view op that declares
`MemoryEffect::View` (the catalogue's samples, and the engine-internal views)
and requires its output to share the input's storage.

`shape` returns an `OpShape` (`src/ops/shape_rule.rs`): the op's shape
transform as data. Execution evaluates it on known sizes (`OpShape::concrete`);
the plugin's planner evaluates it symbolically (`OpShape::dims`), where a size
is `Dim::Known(n)`, `Dim::Input(k)` (an unknown input axis carried through) or
`Dim::Unknown`, and a shape-deciding parameter is `Sym::Known(v)` or
`Sym::PerRow`. It is total: an unexpected rank yields unknown sizes, never a
panic. `ImageOpKind::shape` is what `apply_image_dispatch` sizes a deferred resize with.

`identity_rule` answers *under what condition* the op is a removable no-op
(`Never`, `WhenShapePreserved`, `WhenDtypePreserved`, and
`WhenKnownShapePreserved` for an op that may refuse an input of the same shape,
as a resize does one of five channels), and never depends on a parameter's
value. Whether *these* parameters make a `WhenShapePreserved` op a
no-op is `OpShape::preserves` — a zero pad, a full-frame crop at a known-zero
origin (never at any other origin: it could keep its extent only by running
past the edge), a same-shape reshape — so a per-row parameter, being
`Sym::PerRow`, can never prove one. Shape preservation alone never proves a
no-op for an op that moves pixels, which is why those stay `Never`.

The required rules are what the plugin's Rust planner (`plan::step`) and
its passes read, and **adding a default to any of them is a regression** — an op that declines to
declare its dtype rule would silently inherit `PreserveInput` and publish a
schema execution cannot produce. The root `CLAUDE.md` names the five the
planner's schema fold reads; the rule covers every required method.

### Output-size budget

`validation::validate_concrete` — the executor's call before an op runs on a
row, behind `ViewExpr::try_apply_op` — runs `Op::validate` and then
`validation::check_output_size`: the op's `OpShape` evaluated on the row's
sizes, in checked arithmetic. An output with more elements than its inputs
hold together and more bytes than `validation::output_budget()`
(`ImageAdapter::decode_budget()` by default: `image`'s default `Limits`, the
budget a decode is held to; the `POLARS_CV_MAX_OUTPUT_BYTES` environment
variable replaces it with a byte count, or removes it with `none`) is `ValidationError::OutputTooLarge`, because a failed
allocation aborts the process and no row policy sees it. An output no larger
than its inputs is never refused. `check_output_size` takes the shape and
dtype rules, not an `Op`, so the plugin's graph-only steps call the same
function (`GraphStep::validate_concrete`); an output whose size only the data
gives calls `check_output_shape` once it knows it. Guard:
`tests/it/validation.rs::output_size_budget`.

An op whose output is empty runs no kernel (`ViewDto::empty_output`), however
large its other axes are.

All this is about outputs alone. What a resize has between its two passes can be
larger: where it would go over the budget, `kernels/resample.rs::vertical_first` changes
their order if that saves more than half of it (guard:
`a_long_image_is_resized_with_nothing_large_between` in `copy_counts.rs`).

## Alpha Channel Support

Alpha channels are **always preserved** during image decoding. `from_dynamic_image()` produces:
- RGBA → `[H, W, 4]`, GrayA → `[H, W, 2]`
- RGB → `[H, W, 3]`, Gray → `[H, W, 1]`

Operations handle alpha via their `OpShape` (`ops/shape_rule.rs`), whose axis
2 is the output channel count (the planner reads it; there is no separate
channel rule):

| `OpShape` | Operations | Behavior |
|----------|-----------|----------|
| **`Preserve`** and the H/W-only shapes | resize, normalize, crop, flip, pad, threshold, erode, dilate, etc. | All channels processed uniformly |
| **`ColorChannels`** | cvt_color | Alpha split off, op on color channels, alpha re-attached |
| **`SingleChannel`** | grayscale | Alpha discarded, one output channel |
| **`Canvas { of, channels }`** | canny | `[H, W, 1]`, of an `[H, W]` image too; alpha ignored |

Key implementation points:
- `apply_color_convert()` splits the alpha off with `split_alpha()` (`kernels/color.rs`) and puts it back with `apply_channel_merge()` (`kernels/channel.rs`)
- `kernels/pixel.rs`: `grayscale_strided()` handles 4ch (BT.601 on RGB, ignore alpha) and 2ch (take intensity)
- `kernels/blur.rs`: blur dispatches via `ImageBuffer<Rgba<u8>>` and `ImageBuffer<LumaA<u8>>` for 4ch/2ch
- `interop/image.rs`: `to_dynamic_image()` accepts 1–4 channels; `encode_tiff()` supports RGBA/GrayA

## Rank Preservation Contracts

- **resize**: Preserves input rank. 2D `[H, W]` → 2D `[H_new, W_new]`; 3D stays 3D.
- **grayscale**: Preserves input rank. 2D passes through; 3D sets channel dim to 1.
- **channel_select**: `[H, W, C]` → `[H, W, 1]` (`keepdims`, the default; `OpShape::SingleChannel`) or `[H, W]` (`keepdims=False`; `OpShape::DropChannelAxis`). Requires `to_contiguous()` + reshape (non-contiguous in HWC layout).

## Implementation Notes

- **Filter** (`ops/filter.rs`): `ConvolveOp` runs as `ViewDto::Filter` (`apply_convolve2d`, through `ViewDto::execute`).
- **Canny** (`kernels/canny.rs`): `cv2.Canny(img, low, high)` exactly (3x3 Sobel with replicated border, L1 magnitude, no pre-blur → OpenCV's fixed-point NMS → 8-connected hysteresis; colour takes the strongest channel per pixel, alpha ignored). `polars-cv/tests/reference/test_canny_ref.py` holds it to OpenCV pixel for pixel. Outputs U8 binary mask (0/255). One `SimdKernel` streams the gradient and its suppression through three rows, in the narrowest arithmetic exact for the source (`CannySource`: i16 for 8-bit, i32 for 16-bit, else f64), and the hysteresis starts from the weak pixels, found a word at a time. Its tests keep the per-pixel kernel it replaced as a bit-parity oracle. `RequiresDenseRows`, `SpatialDependency::Global`.
- **HistogramEqualize** (`kernels/equalize.rs`): a 256-bin histogram per channel (`kernels/counts.rs`, one pass over all channels) → each channel's CDF map as a 256-entry table → one table read per element through the element-wise engine (`elementwise::apply_channel_tables_u8`), in place when the packed rows are their data's sole owner. U8 output. Its tests keep the per-element f64 kernel as a bit-parity oracle (every pair of values, channel counts 1–6, views, every converted dtype). `SpatialDependency::Global`.
- **Affine** (`kernels/warp.rs`): Forward-mapping 2×3 matrix with internal inversion for inverse-mapping interpolation. Supports Nearest and Bilinear interpolation with configurable `border_value`. Parameters in `ops/affine.rs` (`AffineParams`, `InterpolationType`). Two variants: `ComputeOp::Affine` (raw matrix, `apply_affine_warp()`) and `ComputeOp::RotateAffine` (deferred rotation, `warp::rotate()`: `AffineParams::from_rotation()` at execution time, and at exactly 0° — the identity lowering — the packed input itself). An `IntrinsicKernel` per channel count; loads/stores through M5. Each output row's pixels whose samples all lie inside the image are one span, found exactly by evaluating the coordinate itself (never by the inverted line alone), and run in blocks without a bounds test; only edge pixels take the general path. A u8 image's bilinear blocks are blended in 24-bit fixed point (`kernels/warp_bytes.rs`), whose error is bounded: a block with a blend within that bound of a half is run again in f64, so the bytes are the f64 kernel's. Its tests keep the pre-Phase-7 kernel as a bit-parity oracle: any change must keep them byte-identical or say why. `MemoryEffect::RequiresContiguous`.
- **Erode/Dilate** (`kernels/morph.rs`): min/max filter of each channel on its own, any channel count (alpha is one more channel): a row is its interleaved elements and a pixel step is `channels` of them, so there is one loop for every count. The square is separable, rows by tripling windows and columns by van Herk's running folds, so its cost hardly depends on `ksize`. `order_shows` scans a float input for a NaN or `-0.0`: with one, the fold keeps `ops::util`'s order (`ORDERED`); without, and for integers, a plain comparison gives the same bits and a square's `iterations=n` is one pass of radius `n * (k / 2)`. `tests/it/morph_ref.rs` holds both to an iterated naive reference per channel, bit for bit. `SpatialDependency::Neighborhood`.
- **MorphGradient** (`kernels/morph.rs`): Dilate − Erode (saturating subtract), per channel. `SpatialDependency::Neighborhood`.
- **LutOp** (`ops/lut.rs`, `apply_lut`): not a `ViewDto` op, because a value past the table is a data error only `execute -> Result` can report. One entry per row reads through `kernels::elementwise::lookup_column`, an element map over the table's own entries (`Entries`: any layout, in place when the dtype is kept, no table padded to the input domain); a K-entry palette writes its `[H, W, K]` pixels in one pass (one view-sized allocation either way, pinned in `tests/it/copy_counts.rs`). The output dtype is `out_dtype`. Shape `Preserve` for one entry per row, else `OpShape::ExpandChannels(k)`.
- **Footprint** (`ops/image.rs`, on Erode/Dilate/MorphGradient): `Square` or `Disk`. The disk (`DiskExtreme`) is a stack of row spans, half-width `isqrt(r² − dy²)`: each source row's spans are grown one pixel a side at a time and folded into the output rows they belong to, in the square's order. Iterated disks are separate passes for every dtype (two disks are not one larger disk). `tests/it/morph_ref.rs` holds it to a structure-identical naive fold (bit for bit, NaN and signed zeros) and to the order-free Euclidean-set definition.
- **Reductions** (`kernels/reduction.rs`): a sum, mean or std is the f64 sum in element order, bit for bit, but `kernels/sum.rs` adds in integers wherever it proves the result the same. An axis reduction keeps a running value per line and steps through the buffer in memory order (`kernels/axis.rs`); a median or percentile reads line by line, off value counts for an 8/16-bit line longer than its type has values, else by selecting among integer keys (`core/order.rs`).
- **Histogram** (`kernels/histogram.rs`): each edge is the least element past it (`Cut::first_above`/`first_reaching`), so a bin is a range of the dtype's values. An 8/16-bit buffer is counted by value and each bin adds its range up; any other element's nearest edge comes from f32 arithmetic and one comparison settles the side, used only when every edge is its own nearest (evenly spaced edges), else the edges are searched.
- **DistanceTransform** (`kernels/distance.rs`): exact Euclidean distance transform (Felzenszwalb–Huttenlocher lower envelopes, columns then rows), squared distances exact in f64, one `sqrt` and an f32 store. Foreground is non-zero in the input dtype (NaN included); a class with no pixel is `±inf`. Signed is `±(d − 0.5)` to the pixel-edge boundary, negative inside. Single-channel only, `RequiresDenseRows`, `SpatialDependency::Global`, f32 output. Held to scipy and OpenCV in `polars-cv/tests/reference/test_distance_transform_ref.py` and the parity suite.
- **label_reduce path fallback** (`geometry/label.rs`): A contour with no area (the point or line a one-pixel-thick region traces to) or whose region catches no pixel centre (a sub-pixel contour) is scored on the pixels its outline passes through, in every region mode, so it never scores 0 for want of a region. Zero area means below `pairwise::EPSILON`, the same threshold at which IoU calls a region degenerate. A label reduction is two halves, `region_pixels` (which pixels each region holds) then `reduce_regions` (the shared `Reduction` over them): the `.contour.label_reduce()` accessor runs them through `score_contours_on_buffer`, and the graph's `label_reduce` through the row's `RegionCache` (`polars-cv/src/graph/row.rs`), so every map scored over one row's contours shares one scan. The plugin must not carry a scorer of its own.

## Adding a New Operation

1. Define the op as a variant of the appropriate mode-generic family in `ops/`
   (`ImageOpKind<M>`, `ComputeOp<M>`, `GeometryOp<M>`, …), with its
   `#[op(name = ..., sample = ...)]` attribute and documented fields
2. Answer the `Op` contract: `shape` (an `OpShape`), `validate`, and the other
   required rules
3. Add to `ViewDto` in `ops/dto.rs` (`tests/it/apply_op_coverage.rs` requires a probe per variant)
4. Add the op's `execute` entry in its `ops/<family>.rs` and its kernel body in
   `kernels/<kind>.rs` (see "Where code goes"); `ViewDto::execute` calls the entry
5. Expose it to Python through the typed catalogue: re-bless, `gen_ops.py`,
   `maturin develop` — the full procedure is "Adding a New Operation" in the
   root `AGENTS.md`

## Feature Flags

Image codecs (`image`, `tiff`), resize (`fast_image_resize`) and perceptual
hashing (`image_hasher`) are unconditional dependencies, not features:
view-buffer is unpublished and nothing builds without them, so no op is
`cfg`-gated and there is no feature-off stub. `serde` and `serde_json` are
unconditional too (the typed op wire, `mode`), and so is every
`Serialize`/`Deserialize` derive. The remaining features gate interop
modules only; `[features]` in `view-buffer/Cargo.toml` lists them.

## Removed Subsystems

Three layers from view-buffer's original life as a standalone crate were deleted
once nothing reached them. They are listed here so the next author does not
reinvent them without a consumer:

- **Pipeline composition (`ops/io.rs`).** `SourceFormat`, `SinkFormat` and
  `PlaceholderMeta`, plus `ExprNode::LazySource` / `::Placeholder` / `::Sink`
  and their constructors. Nothing in the workspace ever called them — the
  plugin builds its own source/sink vocabulary in `polars-cv/src/formats/`.
  Their only cost was not code size: every `match` over `ExprNode` carried arms
  for them, two of which were `panic!("must be resolved before building plan")`.
  Deleting them also retired the "three-way format representation split" that
  two comments described as a known divergence to live with.
- **Cost reporting (`ops/cost.rs`).** `OpCost`, `OpCostReport`,
  `PipelineCostReport`, `ViewExpr::cost_report()`, `explain_costs()` and
  `Op::intrinsic_cost()`. Exercised only by view-buffer's own tests; no Python
  surface reached it, so every op author maintained a declaration for nobody.
  **`MemoryEffect` stayed** — it is what `build_plan` matches on to insert a
  `MaterializeContiguous`, and cost could never have replaced it because the
  `MemoryEffect -> OpCost` conversion collapsed `StridePreserving` and
  `RequiresContiguous` into one value. Its doc comment claimed the reverse.

  If a cost/allocation explain surface is wanted later, build it against
  `MemoryEffect` and wire it to a user-facing API in the same change.
- **Apache Arrow interop (the `arrow_interop` feature).** `interop/arrow.rs`
  (`FromArrow`/`ToArrow`), `interop/arrow_ffi.rs` (the C Data Interface),
  `ViewBuffer::from_arrow_buffer` and `BufferStorage::Arrow`. The plugin
  reads columns through polars-arrow (`polars_interop`) and never enabled
  it; only `--all-features` builds compiled it. Its safe constructors
  checked neither length nor alignment, and every `match` over
  `BufferStorage` carried an arm for it.

## Robustness testing

Two scheduled CI jobs (weekly and on manual dispatch, like `slow-tests`; both mirrored by `scripts/verify.sh --slow`) look for what the test suite cannot: memory-unsafety and panics on hostile input.

- **Miri** — `scripts/miri.sh` (`rustup toolchain install nightly --component miri` and `cargo install cargo-nextest --locked` first) runs the unit tests of the unsafe core (`core::strided`, `units`, `map`, `buffer`, `convert`, `bytes`, `dispatch`, `layout`, `cut`, `dtype`) and the `it` soundness modules (`alignment_soundness`, `blob_write`, `stride_contract_fixes`, `zero_copy`, `tensor_view`, `polars_interop`), and `convolve_ref::every_element_of_the_result_is_written`, in about 6 minutes on a 14-core M-series laptop: under cargo-nextest each test is its own Miri process and eight run at a time, so the time is the longest single test's (about a minute), which is why a long sweep there is several tests and not one loop. Left out: the other kernels, ops and `copy_counts`/`binary_views`/`resize_*` integration tests (minutes to hours per test under a ~100x slowdown, and safe code over the already-checked storage), `polars-cv` (a PyO3 cdylib), and the `half` f16 conversion tests (aarch64 FP16 / x86 F16C intrinsics Miri does not implement, `cfg_attr(miri, ignore)`). Property loops shrink under `cfg!(miri)`; the swept values are the same seeded prefix, so a normal run is unchanged. The runtime AVX2 dispatch (`core/dispatch.rs`) only branches on x86_64, where Miri reports no AVX2, so it interprets the portable build there and never the AVX2 one.
- **Fuzzing** — `fuzz/` is its own cargo-fuzz crate (excluded from the workspace, so clippy, deny and the sdist never see it). Targets: `parse_blob` (the VIEW blob parser, plus `to_contiguous` on what it accepts), `image_decode` (`ImageAdapter::orientation` and `ImageAdapter::decode`, bounded by `image`'s 512 MiB decode budget), `png_rows` (`decode_png_rows` with fuzzed rows) and `jpeg_scaled` (the vendored zune-jpeg at each IDCT scale, its two decodes, and a window of the image, held to each other, images of up to 4096 x 4096). Each must return `Err`/`Ok`/`None`, never panic. Run one with `cd view-buffer && cargo +nightly fuzz run parse_blob fuzz/corpus/parse_blob fuzz/seeds/parse_blob -- -max_total_time=60`, or all with `scripts/fuzz.sh [SECONDS]` (needs `cargo install cargo-fuzz`). `fuzz/seeds/` holds a few committed seeds; the working corpus and `fuzz/artifacts/` (crashing inputs) are ignored. A crash is a bug: minimise it (`cargo fuzz tmin`), fix it in `view-buffer` and commit the input as a regression test; a crash in `vendor/` is reported, and patched here only if the maintainer decides so (`vendor/patches/README.md`): the crate's `VENDORED.md` then names the upstream issue, or says that there is none yet, and when to drop the patch.

## Tiling (Removed)

A tiled execution strategy was implemented, benchmarked, and removed — it did not deliver performance gains over the simple per-op full-array passes that LLVM auto-vectorizes (`execution/tiling.rs` and the Python `configure_tiling` surface no longer exist). Treat that history as a prior for future loop-structure micro-optimizations: benchmark first.

## Performance Notes

- View operations are O(1) — metadata only
- Kernel fusion reduces memory traffic for consecutive scalar ops. The
  fusable set is `Scale`, `Relu`, `Clamp`, `AdjustGamma`, `Invert`
  (u8/u16/f32 inputs), and `Cast` — casts fold into the kernel itself:
  the kernel reads any numeric input dtype (converting to f32 during the
  gather) and converts its f32 result to `FusedKernel::out_dtype` while
  writing, so `u8 -> cast(f32) -> scale -> clamp -> relu` is a single pass
  with no cast materializations. `out_dtype` is pinned at fusion time to the
  dtype the *unfused* chain would produce (`expr.rs::try_fuse`), so fusion
  can never change the planned schema. Inputs whose `DType::accumulator` is
  f64 (f64 and the 32/64-bit integers) are excluded from the promote-family
  lowering: they compute and store in f64 unfused, and the f32 kernel would
  round them. Equivalence is guarded by `tests/it/fused_ops.rs`, which
  compares every fused chain bit-for-bit against per-op execution.
- Zero-copy interop avoids unnecessary allocations between polars-arrow, ndarray, and image
- Contiguous buffers enable SIMD-friendly iteration patterns
