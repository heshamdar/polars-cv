//! The geometry namespaces' functions: one typed definition per plugin
//! function, as the ops are defined.
//!
//! `.contour`, `.point` and `.bbox` are standalone `#[polars_expr]` functions
//! rather than graph nodes, but each is described the way an op is: a variant
//! of a mode-generic family deriving `Ops`, with the wire's fields (a per-row
//! `M::V<T>` or a data operand's `ColumnRef`), its doc comment as the Python
//! docstring, its defaults declared once with `#[param(default = ...)]`, and a
//! sample. A function that is also a pipeline op (`.contour.area` is
//! `contour_area`) is not redeclared here: it *is* that [`GeometryOp`]
//! variant ([`OP_ACCESSORS`]). Each plugin function parses its own definition
//! strictly by name ([`GeomParams::parse`](crate::namespaces::params::GeomParams::parse)),
//! and the Python accessor methods are generated from [`geom_catalog`].

use serde::Serialize;
use view_buffer::geometry::contour::{BorderArc, BoxFormat, CoordOrder, Winding};
use view_buffer::geometry::label::LabelRegionMode;
use view_buffer::mode::holds::{
    BBoxes, Contours, Grid, Numbers, OneBBox, OneContour, OnePoint, Points, Text,
};
use view_buffer::mode::{ColumnKind, ColumnRef, Exec, Mode, OpDesc, Wire, WireOps};
use view_buffer::ops::Reduction;
use view_buffer::GeometryOp;

use polars_cv_macros::Ops;

use crate::namespaces::params::GeomFamily;

/// The `.contour` accessor's functions that are not pipeline ops.
#[derive(Debug, Clone, PartialEq, Ops)]
pub enum ContourFn<M: Mode = Exec> {
    /// Convert pixel coordinates to normalized [0,1] range.
    ///
    /// Returns:
    ///     Contour with coordinates in [0,1] range, or a list of them for a
    ///     contour-set column.
    #[op(name = "contour_normalize", python = "normalize",
         sample = {"width": 640.0, "height": 480.0})]
    Normalize {
        /// Reference width for normalization (literal or expression).
        width: M::V<f64>,
        /// Reference height for normalization (literal or expression).
        height: M::V<f64>,
    },
    /// Convert normalized coordinates to pixel coordinates.
    ///
    /// Returns:
    ///     Contour with pixel coordinates, or a list of them for a
    ///     contour-set column.
    #[op(name = "contour_to_absolute", python = "to_absolute",
         sample = {"width": 640.0, "height": 480.0})]
    ToAbsolute {
        /// Reference width for scaling (literal or expression).
        width: M::V<f64>,
        /// Reference height for scaling (literal or expression).
        height: M::V<f64>,
    },
    /// Compute the exterior ring's winding direction from point order.
    ///
    /// Returns:
    ///     String 'ccw' for counter-clockwise, 'cw' for clockwise — a list of
    ///     them for a contour-set column.
    ///
    /// Note:
    ///     Winding is computed using the Shoelace formula:
    ///     - Positive signed area = CCW
    ///     - Negative signed area = CW
    ///
    ///     This is purely a report on point order. Winding does not mark a ring as
    ///     a hole — the `holes` field does — and no other operation consults it.
    #[op(name = "contour_winding", python = "winding", sample = {})]
    Winding,
    /// Check if contour is convex.
    ///
    /// Returns:
    ///     Boolean indicating convexity, or `List(Boolean)` for a contour-set
    ///     column.
    #[op(name = "contour_is_convex", python = "is_convex", sample = {})]
    IsConvex,
    /// Reverse point order (flips winding direction).
    ///
    /// Exterior and holes are reversed together. This changes only what
    /// `winding()` reports — the region the contour describes is unaffected,
    /// because no operation reads winding.
    ///
    /// Returns:
    ///     Contour with reversed point order, or a list of them for a
    ///     contour-set column.
    #[op(name = "contour_flip", python = "flip", sample = {})]
    Flip,
    /// Ensure contour has specified winding direction.
    ///
    /// Flips the contour if needed to match target winding. Use this when handing
    /// contours to an external consumer that expects a convention; polars-cv's own
    /// operations never require one.
    ///
    /// Returns:
    ///     Contour with guaranteed winding direction, or a list of them for a
    ///     contour-set column.
    #[op(name = "contour_ensure_winding", python = "ensure_winding",
         sample = {"direction": "cw"})]
    EnsureWinding {
        /// Target winding direction. Accepts a Polars expression for a per-row
        /// choice — rewinding a ring reorders its vertices and leaves the output
        /// schema untouched.
        direction: M::V<Winding>,
    },
    /// Compute Intersection over Union with another contour.
    ///
    /// Overlap is exact for arbitrary simple polygons — concave shapes and holes
    /// included, in either winding direction. Each contour is measured as its
    /// exterior minus the union of its hole rings, the same region `area()`,
    /// `contains_point()` and rasterization use.
    ///
    /// Returns:
    ///     Float64 IoU value in [0, 1] — `List(Float64)` when either side is a
    ///     contour set (see the class docstring on broadcasting).
    #[op(name = "contour_iou", python = "iou", sample = {"other": {"$slot": 1}})]
    Iou {
        /// Another contour column to compare with.
        other: ColumnRef<Contours>,
    },
    /// Compute Dice coefficient with another contour.
    ///
    /// Dice = 2 * intersection / (area1 + area2)
    ///
    /// Returns:
    ///     Float64 Dice coefficient in [0, 1] — `List(Float64)` when either
    ///     side is a contour set.
    #[op(name = "contour_dice", python = "dice", sample = {"other": {"$slot": 1}})]
    Dice {
        /// Another contour column to compare with.
        other: ColumnRef<Contours>,
    },
    /// Compute Hausdorff distance to another contour.
    ///
    /// The maximum, over every *vertex* of either contour, of the distance to the
    /// nearest vertex of the other. This is a vertex-to-vertex measure, not
    /// point-to-edge: two contours tracing the same outline with different vertex
    /// spacing have a non-zero distance. Hole vertices are included. An empty
    /// contour gives `inf`. For point-to-edge distances, see
    /// `boundary_distances`.
    ///
    /// Returns:
    ///     Float64 Hausdorff distance — `List(Float64)` when either side is a
    ///     contour set.
    #[op(name = "contour_hausdorff", python = "hausdorff_distance",
         sample = {"other": {"$slot": 1}})]
    Hausdorff {
        /// Another contour column to compare with.
        other: ColumnRef<Contours>,
    },
    /// The contour's points as plain coordinate pairs, for export — the
    /// inverse of ``polars_cv.geometry.contour_from_coords``. A contour with
    /// holes is refused: its rings have no single coordinate list.
    ///
    /// Returns:
    ///     ``List(Array(Float64, 2))`` of the exterior's (or polyline's)
    ///     points in ``order`` — a ``List`` of them for a contour set.
    #[op(name = "contour_to_coords", python = "to_coords", sample = {"order": "yx"})]
    ToCoords {
        /// ``"xy"`` or ``"yx"`` (row, column) (literal or expression).
        #[param(default = "xy")]
        order: M::V<CoordOrder>,
    },
    /// Close an open line whose ends lie on the image frame into a region,
    /// along the frame.
    ///
    /// A region annotated only by its boundary — a pectoral muscle edge from
    /// the top edge to the chest-wall edge, a skin line — becomes the region
    /// it bounds: each end is snapped onto its nearest frame edge, then the
    /// frame is walked from the line's last point back to its first, ``arc``
    /// deciding which way round, through every corner it passes. A straight
    /// chord would drop a corner region entirely. The input must be open
    /// (``is_closed=False``); an end farther than ``max_snap`` from the frame
    /// is refused rather than joined.
    ///
    /// Returns:
    ///     A closed contour — a ``List`` of them for a contour set.
    #[op(name = "contour_close_along_border", python = "close_along_border",
         sample = {"width": 100.0, "height": 80.0, "arc": "clockwise", "max_snap": 1.0})]
    CloseAlongBorder {
        /// Image width: the frame is ``[0, width] x [0, height]`` (literal or
        /// expression).
        width: M::V<f64>,
        /// Image height (literal or expression).
        height: M::V<f64>,
        /// ``"shortest"``, ``"clockwise"`` or ``"counterclockwise"`` (as
        /// displayed, y down), from the line's end back to its start (literal
        /// or expression).
        #[param(default = "shortest")]
        arc: M::V<BorderArc>,
        /// The farthest an end may lie from the frame to be snapped onto it,
        /// in pixels (literal or expression).
        #[param(default = 2.0)]
        max_snap: M::V<f64>,
    },
    /// Point-to-edge boundary distances to another contour, both directions.
    ///
    /// Each boundary is sampled — its vertices, plus a point every
    /// ``sample_step`` along each edge when given — and every sample is
    /// measured to the *edges* of the other contour, so two tracings of one
    /// outline at different vertex densities are distance zero apart. Open
    /// contours (``is_closed=False``) are measured as polylines, without a
    /// closing edge. For a physical unit, ``.contour.scale(sx, sy, origin="origin")``
    /// both sides by the pixel spacing first (anisotropic spacing included).
    /// A contour with no vertices gives null.
    ///
    /// An object cut off by the image edge has a frame segment in its outline
    /// that an annotation of it does not trace. With ``frame`` (a bbox per
    /// row, e.g. ``{x: 0, y: 0, width: w, height: h}``), boundary on the
    /// frame's edges or outside it is not measured: those samples are dropped
    /// from both directions. Each remaining sample is measured to the other
    /// side's *whole* boundary, so distances stay continuous as boundary
    /// approaches the edge (an annotation 1 px inside it is 1 px away). To
    /// also skip boundary *near* the edge, inset the frame (``x: 1,
    /// width: w - 2`` skips the outermost pixel). Nothing left inside the
    /// frame gives null.
    ///
    /// Returns:
    ///     ``Struct{mean_a_to_b, mean_b_to_a, assd, hd, hd95}`` (Float64):
    ///     the directed means, the average symmetric surface distance (mean
    ///     over both sample sets), the Hausdorff distance (largest sample
    ///     distance) and the larger directed 95th percentile (linear
    ///     interpolation; MONAI's ``percentile=95``) — a ``List`` of them when
    ///     either side is a contour set.
    #[op(name = "contour_boundary_distances", python = "boundary_distances",
         sample = {"other": {"$slot": 1}, "sample_step": 0.5})]
    BoundaryDistances {
        /// Another contour column to compare with.
        other: ColumnRef<Contours>,
        /// Spacing of the points sampled along every edge, > 0; ``None``
        /// samples the vertices only (literal or expression).
        sample_step: Option<M::V<f64>>,
        /// A bbox column, the image frame: boundary not strictly inside it is
        /// not measured. A null frame row gives null.
        frame: Option<ColumnRef<OneBBox>>,
    },
    /// Boundary distances between two contour sets, each measured as one
    /// boundary: the union of its contours.
    ///
    /// The surface distance of two masks with several regions (MONAI's
    /// ``compute_average_surface_distance`` / ``compute_hausdorff_distance``):
    /// every sample of either side is measured to the nearest edge of *any*
    /// contour of the other, so a region with no counterpart is measured to
    /// the nearest one there is. ``boundary_distances`` pairs contours
    /// instead (one result per contour of a set). A single-contour column is
    /// a set of one. Sampling and ``frame`` are as for
    /// ``boundary_distances``; an empty set (an empty mask) has no boundary
    /// and gives null.
    ///
    /// Returns:
    ///     ``Struct{mean_a_to_b, mean_b_to_a, assd, hd, hd95}`` (Float64), one
    ///     per row.
    #[op(name = "contour_set_boundary_distances", python = "set_boundary_distances",
         sample = {"other": {"$slot": 1}, "sample_step": 0.5})]
    SetBoundaryDistances {
        /// Another contour (or contour-set) column to compare with.
        other: ColumnRef<Contours>,
        /// Spacing of the points sampled along every edge, > 0; ``None``
        /// samples the vertices only (literal or expression).
        sample_step: Option<M::V<f64>>,
        /// A bbox column, the image frame: boundary not strictly inside it is
        /// not measured. A null frame row gives null.
        frame: Option<ColumnRef<OneBBox>>,
    },
    /// Test if contour contains a point.
    ///
    /// Returns:
    ///     Boolean indicating if point is inside contour — `List(Boolean)`, one
    ///     per contour, for a contour-set column.
    #[op(name = "contour_contains_point", python = "contains_point",
         sample = {"point": {"$slot": 1}})]
    ContainsPoint {
        /// Point column to test.
        point: ColumnRef<OnePoint>,
    },
    /// Compute full pairwise IoU matrix between contour sets.
    ///
    /// Returns:
    ///     A nested list (`List[List[Float64]]`) representing an N x M IoU matrix.
    #[op(name = "contour_pairwise_iou", python = "pairwise_iou",
         sample = {"other": {"$slot": 1}})]
    PairwiseIou {
        /// Ground-truth contour-set expression (`List[Contour]`).
        other: ColumnRef<Contours>,
    },
    /// Pair each contour with at most one contour in *other*, by overlap.
    ///
    /// Greedy and exclusive: contours are visited in *order* and each takes the
    /// highest-IoU partner not already taken, keeping it only if that IoU is at
    /// least *threshold*. A partner claimed earlier is unavailable later, so the
    /// order is what resolves contention. Exact ties go to the lowest index in
    /// *other*; the threshold bound is inclusive.
    ///
    /// The relation carries no interpretation. Contours can represent anything,
    /// and whether a pairing means a "detection" is the caller's business --
    /// as is deriving *order* from confidence, and counting pairings across a
    /// population.
    ///
    /// Returns:
    ///     A struct matching :data:`polars_cv.CORRESPONDENCE_SCHEMA`:
    ///     ``right_idx`` (index into *other*, null where unpaired) and
    ///     ``overlap`` (the IoU of the chosen pair, 0.0 where unpaired) and
    ///     ``duplicate`` (unpaired, but cleared the threshold against a
    ///     contour another one had already claimed), all positionally aligned
    ///     with this expression's contours.
    #[op(name = "contour_correspond", python = "correspond",
         sample = {"other": {"$slot": 1}, "threshold": 0.5, "order": {"$slot": 2}})]
    Correspond {
        /// Contour-set expression to pair against (`List[Contour]`).
        other: ColumnRef<Contours>,
        /// Minimum IoU for a pairing, in [0, 1]. Accepts a Polars expression
        /// for a per-row threshold.
        #[param(default = 0.5)]
        threshold: M::V<f64>,
        /// Optional per-row list of indices giving the visit sequence, a
        /// permutation of ``0..n``. Defaults to natural order.
        order: Option<ColumnRef<Numbers>>,
    },
    /// Pair each contour with at most one contour in *other*, by coverage.
    ///
    /// The rule of :meth:`correspond` — greedy, exclusive, visited in *order*,
    /// the threshold inclusive — over a different score: the fraction of each
    /// *other* contour's boundary samples that lie inside this contour (when
    /// closed) or within *tolerance* of its edges. That scores line-shaped
    /// targets, such as a polyline annotation, which IoU cannot: a polyline
    /// has no area. Open contours are read as polylines on both sides.
    ///
    /// Returns:
    ///     A struct matching :data:`polars_cv.CORRESPONDENCE_SCHEMA`, with
    ///     ``overlap`` the coverage of the chosen pair.
    #[op(name = "contour_correspond_by_coverage", python = "correspond_by_coverage",
         sample = {"other": {"$slot": 1}, "tolerance": 2.0, "threshold": 0.5,
                   "order": {"$slot": 2}, "sample_step": 1.0})]
    CorrespondByCoverage {
        /// Contour-set expression to pair against (`List[Contour]`).
        other: ColumnRef<Contours>,
        /// How far from this contour a target sample still counts as
        /// covered, in pixels, >= 0 (literal or expression).
        tolerance: M::V<f64>,
        /// Minimum coverage for a pairing, in [0, 1] (literal or expression).
        #[param(default = 0.5)]
        threshold: M::V<f64>,
        /// Optional per-row visit order, a permutation of ``0..n``.
        order: Option<ColumnRef<Numbers>>,
        /// Spacing of the samples taken along each target edge, > 0; ``None``
        /// samples its vertices only (literal or expression).
        sample_step: Option<M::V<f64>>,
    },
    /// Score each contour from an image/array expression with configurable reduction.
    ///
    /// Runs the same engine routine as :meth:`polars_cv.Pipeline.label_reduce`,
    /// so the two agree on every reduction, region mode and edge case; this
    /// accessor differs only in taking an already-materialized contour column
    /// rather than extracting one inside a pipeline.
    ///
    /// Pixels are sampled at their centres. A contour with no area (a point or
    /// a line) or whose region catches no pixel centre (a sub-pixel contour) is
    /// scored on the pixels its outline passes through, in every region mode,
    /// rather than as 0.0.
    ///
    /// Returns:
    ///     A list of float scores, aligned to the input contour order.
    #[op(name = "contour_label_reduce", python = "label_reduce",
         sample = {"image": {"$slot": 1}, "reduction": "mean", "region_mode": "bbox"})]
    LabelReduce {
        /// Image/array expression aligned by row with contour sets.
        image: ColumnRef<Grid>,
        /// Aggregation over the pixels of each contour region: "sum", "mean",
        /// "min", "max" (default), "std", "median", "count", or a percentile
        /// "pNN" ("p90", "p62.5"). Accepts a Polars expression for a per-row
        /// choice.
        #[param(default = "max")]
        reduction: M::V<Reduction>,
        /// Region selector - ``"interior"`` (pixels strictly inside),
        /// ``"boundary"`` (interior plus the contour boundary) or ``"bbox"``
        /// (everything in the bounding box). Accepts a Polars expression.
        #[param(default = "interior")]
        region_mode: M::V<LabelRegionMode>,
    },
    /// The one contour of each row's set; a set of any other size fails.
    ///
    /// For a column whose every row should hold exactly one contour (the
    /// outline extracted from an instance mask, say), where taking the first
    /// or the largest of several would silently measure a different object.
    /// The error quotes the failing row's ``label``, so it can name the image
    /// rather than a row number (which, under the streaming engine, is only a
    /// position within one batch).
    ///
    /// Returns:
    ///     A single-contour column; null where the set is null.
    #[op(name = "contour_single", python = "single", sample = {"label": {"$slot": 1}})]
    Single {
        /// String expression aligned by row, quoted in the error to identify
        /// the row (an image id, say).
        label: ColumnRef<Text>,
    },
}

/// The `.point` accessor's functions.
#[derive(Debug, Clone, PartialEq, Ops)]
pub enum PointFn<M: Mode = Exec> {
    /// Extract the X coordinate.
    ///
    /// Returns:
    ///     Float64 X coordinate.
    #[op(name = "point_x", python = "x", sample = {})]
    X,
    /// Extract the Y coordinate.
    ///
    /// Returns:
    ///     Float64 Y coordinate.
    #[op(name = "point_y", python = "y", sample = {})]
    Y,
    /// The point's coordinates as a plain pair, for export — the inverse of
    /// ``polars_cv.geometry.point_from_coords``.
    ///
    /// Returns:
    ///     ``Array(Float64, 2)`` in ``order``.
    #[op(name = "point_to_coords", python = "to_coords", sample = {"order": "yx"})]
    ToCoords {
        /// ``"xy"`` or ``"yx"`` (row, column) (literal or expression).
        #[param(default = "xy")]
        order: M::V<CoordOrder>,
    },
    /// Convert pixel coordinates to normalized [0,1] range.
    ///
    /// Returns:
    ///     Point with coordinates in [0,1] range.
    #[op(name = "point_normalize", python = "normalize",
         sample = {"width": 640.0, "height": 480.0})]
    Normalize {
        /// Reference width for normalization; non-zero (literal or expression).
        width: M::V<f64>,
        /// Reference height for normalization; non-zero (literal or expression).
        height: M::V<f64>,
    },
    /// Convert normalized coordinates to pixel coordinates.
    ///
    /// Returns:
    ///     Point with pixel coordinates.
    #[op(name = "point_to_absolute", python = "to_absolute",
         sample = {"width": 640.0, "height": 480.0})]
    ToAbsolute {
        /// Reference width for scaling (literal or expression).
        width: M::V<f64>,
        /// Reference height for scaling (literal or expression).
        height: M::V<f64>,
    },
    /// Translate point by offset.
    ///
    /// Returns:
    ///     Translated point.
    #[op(name = "point_translate", python = "translate", sample = {"dx": 1.0, "dy": -2.0})]
    Translate {
        /// X offset (literal or expression).
        dx: M::V<f64>,
        /// Y offset (literal or expression).
        dy: M::V<f64>,
    },
    /// Scale point coordinates about the coordinate origin.
    ///
    /// Returns:
    ///     Scaled point.
    #[op(name = "point_scale", python = "scale", sample = {"sx": 2.0, "sy": 0.5})]
    Scale {
        /// X scale factor (literal or expression).
        sx: M::V<f64>,
        /// Y scale factor (literal or expression).
        sy: M::V<f64>,
    },
    /// Compute Euclidean distance to another point.
    ///
    /// Returns:
    ///     Float64 distance.
    #[op(name = "point_distance", python = "distance", sample = {"other": {"$slot": 1}})]
    Distance {
        /// Another point column.
        other: ColumnRef<Points>,
    },
    /// Compute Manhattan (L1) distance to another point.
    ///
    /// Returns:
    ///     Float64 distance.
    #[op(name = "point_manhattan_distance", python = "manhattan_distance",
         sample = {"other": {"$slot": 1}})]
    ManhattanDistance {
        /// Another point column.
        other: ColumnRef<Points>,
    },
    /// Compute the minimum distance from the point to the contour boundary.
    ///
    /// Returns:
    ///     Float64 distance to the nearest edge of the contour.
    #[op(name = "point_distance_to_contour", python = "distance_to_contour",
         sample = {"contour": {"$slot": 1}})]
    DistanceToContour {
        /// Contour column.
        contour: ColumnRef<OneContour>,
    },
    /// Compute the signed distance from the point to the contour boundary.
    ///
    /// Returns:
    ///     Float64 distance: negative if the point is inside the contour,
    ///     positive if outside.
    #[op(name = "point_signed_distance_to_contour", python = "signed_distance_to_contour",
         sample = {"contour": {"$slot": 1}})]
    SignedDistanceToContour {
        /// Contour column.
        contour: ColumnRef<OneContour>,
    },
    /// Find the nearest point on the contour boundary.
    ///
    /// Returns:
    ///     The nearest point on the contour, or null for an empty contour.
    #[op(name = "point_nearest_on_contour", python = "nearest_point_on_contour",
         sample = {"contour": {"$slot": 1}})]
    NearestOnContour {
        /// Contour column.
        contour: ColumnRef<OneContour>,
    },
    /// Compute the angle from this point to another, in radians.
    ///
    /// Returns:
    ///     Float64 angle in radians, from ``atan2(dy, dx)``.
    #[op(name = "point_angle_to", python = "angle_to", sample = {"other": {"$slot": 1}})]
    AngleTo {
        /// Target point column.
        other: ColumnRef<Points>,
    },
    /// Rotate the point about an origin by an angle in radians.
    ///
    /// Returns:
    ///     Rotated point.
    #[op(name = "point_rotate", python = "rotate",
         sample = {"angle": 1.5, "origin": {"$slot": 1}})]
    Rotate {
        /// Rotation angle in radians (literal or expression); positive is
        /// counter-clockwise in a y-up frame.
        angle: M::V<f64>,
        /// Point column to rotate about; the coordinate origin ``(0, 0)`` when
        /// omitted (or null in a row).
        origin: Option<ColumnRef<OnePoint>>,
    },
    /// Compute the midpoint between two points.
    ///
    /// Returns:
    ///     The point halfway between.
    #[op(name = "point_midpoint", python = "midpoint", sample = {"other": {"$slot": 1}})]
    Midpoint {
        /// Another point column.
        other: ColumnRef<Points>,
    },
    /// Linearly interpolate between this point and another.
    ///
    /// Returns:
    ///     ``self + t * (other - self)``.
    #[op(name = "point_interpolate", python = "interpolate",
         sample = {"other": {"$slot": 1}, "t": 0.25})]
    Interpolate {
        /// Another point column.
        other: ColumnRef<Points>,
        /// Interpolation parameter: 0 gives this point, 1 gives *other*
        /// (literal or expression).
        #[param(default = 0.5)]
        t: M::V<f64>,
    },
    /// Check whether the point lies within a bounding box (edges included).
    ///
    /// Returns:
    ///     Boolean.
    #[op(name = "point_within_bbox", python = "within_bbox", sample = {"bbox": {"$slot": 1}})]
    WithinBbox {
        /// Bounding-box column.
        bbox: ColumnRef<OneBBox>,
    },
}

/// The `.bbox` accessor's functions.
#[derive(Debug, Clone, PartialEq, Ops)]
pub enum BBoxFn<M: Mode = Exec> {
    /// Compute the full pairwise IoU matrix between two bounding-box sets.
    ///
    /// Returns:
    ///     A nested list (`List[List[Float64]]`) representing an N x M IoU matrix.
    #[op(name = "bbox_pairwise_iou", python = "pairwise_iou", sample = {"other": {"$slot": 1}})]
    PairwiseIou {
        /// Ground-truth bounding-box set expression.
        other: ColumnRef<BBoxes>,
    },
    /// Pair each box with at most one box in *other*, by IoU.
    ///
    /// The bounding-box form of :meth:`ContourNamespace.correspond` — the same
    /// greedy, exclusive rule, threshold and ordering, over box overlap.
    ///
    /// Returns:
    ///     A struct matching :data:`polars_cv.CORRESPONDENCE_SCHEMA`.
    #[op(name = "bbox_correspond", python = "correspond",
         sample = {"other": {"$slot": 1}, "threshold": 0.5, "order": {"$slot": 2}})]
    Correspond {
        /// Bounding-box set expression to pair against.
        other: ColumnRef<BBoxes>,
        /// Minimum IoU for a pairing, in [0, 1]. Accepts a Polars expression
        /// for a per-row threshold.
        #[param(default = 0.5)]
        threshold: M::V<f64>,
        /// Optional per-row list of indices giving the visit sequence, a
        /// permutation of ``0..n``. Defaults to natural order.
        order: Option<ColumnRef<Numbers>>,
    },
    /// The box's area, ``width * height``.
    ///
    /// Returns:
    ///     ``Float64``, or a list of them for a box-set column.
    #[op(name = "bbox_area", python = "area", sample = {})]
    Area,
    /// The box's four numbers in ``format``: the inverse of
    /// :func:`polars_cv.geometry.bbox_from_coords`.
    ///
    /// Returns:
    ///     ``Array(Float64, 4)``, or a list of them for a box-set column.
    #[op(name = "bbox_to_coords", python = "to_coords", sample = {"format": "cxcywh"})]
    ToCoords {
        /// ``"xyxy"``, ``"xywh"`` or ``"cxcywh"`` (:class:`polars_cv.geometry.BoxFormat`);
        /// required, since the three cannot be told apart from the numbers
        /// (literal or expression).
        format: M::V<BoxFormat>,
    },
    /// The box as a closed contour (its four corners), for the ``.contour``
    /// accessors and ``rasterize``.
    ///
    /// Returns:
    ///     A contour, or a list of them for a box-set column.
    #[op(name = "bbox_to_contour", python = "to_contour", sample = {})]
    ToContour,
    /// Move the box by ``(dx, dy)``.
    ///
    /// Returns:
    ///     A box, or a list of them for a box-set column.
    #[op(name = "bbox_translate", python = "translate", sample = {"dx": 2.0, "dy": -1.0})]
    Translate {
        /// Horizontal offset (literal or expression).
        dx: M::V<f64>,
        /// Vertical offset (literal or expression).
        dy: M::V<f64>,
    },
    /// Scale the box's coordinates about the image origin, as resizing the
    /// image by ``(sx, sy)`` moves it. A negative factor is refused.
    ///
    /// Returns:
    ///     A box, or a list of them for a box-set column.
    #[op(name = "bbox_scale", python = "scale", sample = {"sx": 2.0, "sy": 0.5})]
    Scale {
        /// Horizontal factor, at least 0 (literal or expression).
        sx: M::V<f64>,
        /// Vertical factor, at least 0 (literal or expression).
        sy: M::V<f64>,
    },
    /// Convert pixel coordinates to the normalized [0, 1] range of a
    /// ``width`` x ``height`` image.
    ///
    /// Returns:
    ///     A box, or a list of them for a box-set column.
    #[op(name = "bbox_normalize", python = "normalize",
         sample = {"width": 640.0, "height": 480.0})]
    Normalize {
        /// Image width; positive (literal or expression).
        width: M::V<f64>,
        /// Image height; positive (literal or expression).
        height: M::V<f64>,
    },
    /// Convert normalized coordinates to pixel coordinates of a ``width`` x
    /// ``height`` image.
    ///
    /// Returns:
    ///     A box, or a list of them for a box-set column.
    #[op(name = "bbox_to_absolute", python = "to_absolute",
         sample = {"width": 640.0, "height": 480.0})]
    ToAbsolute {
        /// Image width; at least 0 (literal or expression).
        width: M::V<f64>,
        /// Image height; at least 0 (literal or expression).
        height: M::V<f64>,
    },
    /// The part of the box inside a ``width`` x ``height`` image. A box wholly
    /// outside becomes a zero-size box on the nearest edge.
    ///
    /// Returns:
    ///     A box, or a list of them for a box-set column.
    #[op(name = "bbox_clip", python = "clip", sample = {"width": 640.0, "height": 480.0})]
    Clip {
        /// Image width; at least 0 (literal or expression).
        width: M::V<f64>,
        /// Image height; at least 0 (literal or expression).
        height: M::V<f64>,
    },
    /// Grow the box by ``amount`` pixels on every side (shrink it for a
    /// negative ``amount``): the context around a crop. A shrink past zero
    /// size is refused.
    ///
    /// Returns:
    ///     A box, or a list of them for a box-set column.
    #[op(name = "bbox_pad", python = "pad", sample = {"amount": 8.0})]
    Pad {
        /// Pixels added to each side (literal or expression).
        amount: M::V<f64>,
    },
    /// Scale the box by ``factor`` about its centre (``1.2`` adds 10% on
    /// each side). A negative factor is refused.
    ///
    /// Returns:
    ///     A box, or a list of them for a box-set column.
    #[op(name = "bbox_expand", python = "expand", sample = {"factor": 1.2})]
    Expand {
        /// Size factor, at least 0 (literal or expression).
        factor: M::V<f64>,
    },
    /// Greedy non-maximum suppression over each row's box set: visit the
    /// boxes by decreasing score (equal scores by position), keeping each
    /// whose IoU with every box kept so far is at most ``iou_threshold`` —
    /// the rule of torchvision's ``nms`` and OpenCV's ``NMSBoxes``.
    ///
    /// Returns the kept boxes' positions rather than the boxes, so the other
    /// per-box columns (labels, scores) can be taken the same way:
    /// ``pl.col("labels").list.gather(kept)``.
    ///
    /// Returns:
    ///     ``List(UInt32)``: the kept positions, highest score first.
    #[op(name = "bbox_nms", python = "nms",
         sample = {"scores": {"$slot": 1}, "iou_threshold": 0.5})]
    Nms {
        /// Each box's score: a list per row, one finite value per box.
        scores: ColumnRef<Numbers>,
        /// Suppress a box whose IoU with a kept one is above this, in [0, 1]
        /// (literal or expression).
        #[param(default = 0.5)]
        iou_threshold: M::V<f64>,
    },
}

// The families' per-row values are read field by field where each function
// runs; a family with a per-row field reads it through `M::V`, so the mode
// parameter is always used.
const _: fn(&ContourFn<Wire>, &PointFn<Wire>, &BBoxFn<Wire>) = |_, _, _| ();

impl GeomFamily for ContourFn<Wire> {
    const COLUMN: ColumnKind = ColumnKind::Contours;
}
impl GeomFamily for PointFn<Wire> {
    const COLUMN: ColumnKind = ColumnKind::Points;
}
impl GeomFamily for BBoxFn<Wire> {
    const COLUMN: ColumnKind = ColumnKind::BBoxes;
}

pub use crate::namespaces::contour::OP_ACCESSORS;

/// One accessor method: its namespace and its function's description.
#[derive(Debug, Serialize)]
pub struct GeomDesc {
    pub namespace: &'static str,
    #[serde(flatten)]
    pub function: OpDesc,
}

/// Every geometry accessor method, by namespace then method name — what the
/// generated `.contour`/`.point`/`.bbox` methods are rendered from.
pub fn geom_catalog() -> Vec<GeomDesc> {
    let ops = GeometryOp::<Wire>::catalog();
    let op_backed = OP_ACCESSORS.iter().map(|(name, method, _)| {
        let mut desc = ops
            .iter()
            .find(|d| d.name == *name)
            .cloned()
            .unwrap_or_else(|| panic!("OP_ACCESSORS names '{name}', which is not an op"));
        desc.python = method;
        desc.visibility = view_buffer::mode::Visibility::Public;
        ("contour", desc)
    });
    let families = <ContourFn<Wire> as WireOps>::catalog()
        .into_iter()
        .map(|d| ("contour", d))
        .chain(
            <PointFn<Wire> as WireOps>::catalog()
                .into_iter()
                .map(|d| ("point", d)),
        )
        .chain(
            <BBoxFn<Wire> as WireOps>::catalog()
                .into_iter()
                .map(|d| ("bbox", d)),
        );
    let mut catalog: Vec<GeomDesc> = op_backed
        .chain(families)
        .map(|(namespace, function)| GeomDesc {
            namespace,
            function,
        })
        .collect();
    catalog.sort_by_key(|d| (d.namespace, d.function.python));
    catalog
}

/// Parse `args` as the accessor function `name`: every literal checked
/// against its definition (a per-row slot is read when its row runs). The
/// generated Python accessor calls this as the expression is built, so a
/// misspelled enum or a wrong type is refused where it was written.
pub fn check_call(name: &str, args: serde_json::Value) -> Result<(), String> {
    fn parsed<F>(r: Option<Result<F, String>>) -> Option<Result<(), String>> {
        r.map(|r| r.map(|_| ()))
    }
    let op_backed = OP_ACCESSORS.iter().any(|(op, _, _)| *op == name);
    // A parse error is named here; an op's check names its op itself.
    let named = |e: String| format!("{name}: {e}");
    if op_backed {
        if let Some(op) = <GeometryOp<Wire> as WireOps>::from_wire(name, args.clone()) {
            // An op-backed accessor is the op: its own check refuses a value
            // no row can use, here as the pipeline op's builder does.
            return op.map_err(named)?.check();
        }
    }
    if let Some(fun) = <ContourFn<Wire> as WireOps>::from_wire(name, args.clone()) {
        fun.map_err(named)?;
        return Ok(());
    }
    parsed(<PointFn<Wire> as WireOps>::from_wire(name, args.clone()))
        .or_else(|| parsed(<BBoxFn<Wire> as WireOps>::from_wire(name, args)))
        .unwrap_or_else(|| Err(format!("'{name}' is not a geometry accessor function")))
        .map_err(named)
}

/// The catalogue as committed in `tests/golden/geom_catalog.json`.
pub fn geom_catalog_json() -> String {
    let mut text = serde_json::to_string_pretty(&geom_catalog()).expect("the catalogue serializes");
    text.push('\n');
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every function's sample, re-read from its own wire fields, is itself.
    fn round_trip<F: WireOps + std::fmt::Debug + PartialEq>(
        samples: Vec<F>,
        fields: impl Fn(&F) -> serde_json::Map<String, serde_json::Value>,
    ) {
        for sample in samples {
            let name = sample.wire_name().expect("a function has a wire name");
            let back = F::from_wire(name, serde_json::Value::Object(fields(&sample)))
                .expect("registered")
                .unwrap();
            assert_eq!(back, sample, "{name}");
        }
    }

    #[test]
    fn samples_round_trip_through_the_wire() {
        round_trip(ContourFn::<Wire>::samples(), |f| f.wire_fields().unwrap());
        round_trip(PointFn::<Wire>::samples(), |f| f.wire_fields().unwrap());
        round_trip(BBoxFn::<Wire>::samples(), |f| f.wire_fields().unwrap());
    }

    /// Parse `fields` as the function `name` of whichever family has it.
    fn parse_any(name: &str, fields: serde_json::Value) -> Result<(), String> {
        fn ok<F>(r: Option<Result<F, String>>) -> Option<Result<(), String>> {
            r.map(|r| r.map(|_| ()))
        }
        ok(ContourFn::<Wire>::from_wire(name, fields.clone()))
            .or_else(|| ok(PointFn::<Wire>::from_wire(name, fields.clone())))
            .or_else(|| ok(BBoxFn::<Wire>::from_wire(name, fields.clone())))
            .or_else(|| ok(GeometryOp::<Wire>::from_wire(name, fields)))
            .unwrap_or_else(|| Err(format!("'{name}' is not catalogued")))
    }

    /// A declared default becomes the Python signature's default, so it must
    /// parse as its field.
    #[test]
    fn every_declared_default_is_a_valid_value() {
        for desc in geom_catalog() {
            let d = &desc.function;
            for field in d.fields.iter().filter(|f| f.default.is_some()) {
                let mut fields = serde_json::Map::new();
                for f in &d.fields {
                    let value = f.default.clone().unwrap_or(serde_json::json!({"$slot": 1}));
                    fields.insert(f.name.into(), value);
                }
                fields.insert(field.name.into(), field.default.clone().unwrap());
                parse_any(d.name, serde_json::Value::Object(fields))
                    .unwrap_or_else(|e| panic!("{}.{} default: {e}", d.name, field.name));
            }
        }
    }

    #[test]
    fn method_names_are_unique_per_namespace() {
        let catalog = geom_catalog();
        let mut seen = std::collections::BTreeSet::new();
        for d in &catalog {
            assert!(
                seen.insert((d.namespace, d.function.python)),
                "{} {}",
                d.namespace,
                d.function.python
            );
        }
    }

    #[test]
    fn geom_catalog_matches_the_committed_file() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/golden/geom_catalog.json"
        );
        let current = geom_catalog_json();
        if std::env::var_os("POLARS_CV_BLESS").is_some() {
            std::fs::write(path, &current).unwrap();
        }
        let committed = std::fs::read_to_string(path).unwrap_or_default();
        assert!(
            committed == current,
            "tests/golden/geom_catalog.json is stale; regenerate with \
             POLARS_CV_BLESS=1 cargo test -p polars-cv catalog_matches, then \
             python scripts/gen_ops.py"
        );
    }
}
