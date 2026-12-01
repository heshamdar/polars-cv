//! Core contour types and basic operations.

use geo::{BooleanOps, Distance, Euclidean};
#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

/// A 2D point with f64 coordinates.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct Point {
    /// X coordinate (horizontal position).
    pub x: f64,
    /// Y coordinate (vertical position).
    pub y: f64,
}

impl Point {
    /// Creates a new point.
    #[inline]
    pub fn new(x: f64, y: f64) -> Self {
        Self { x, y }
    }

    /// Returns the Euclidean distance to another point.
    #[inline]
    pub fn distance_to(&self, other: &Point) -> f64 {
        Euclidean.distance(
            &geo::Point::new(self.x, self.y),
            &geo::Point::new(other.x, other.y),
        )
    }
}

impl From<(f64, f64)> for Point {
    fn from((x, y): (f64, f64)) -> Self {
        Self { x, y }
    }
}

impl From<(i32, i32)> for Point {
    fn from((x, y): (i32, i32)) -> Self {
        Self {
            x: x as f64,
            y: y as f64,
        }
    }
}

/// Winding direction of a contour.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum Winding {
    /// Counter-clockwise (positive signed area in standard math coordinates).
    CounterClockwise,
    /// Clockwise (negative signed area in standard math coordinates).
    Clockwise,
}

// The long spellings are aliases rather than a second table: the plugin has
// always accepted them, and dropping them here to make the list tidier would
// remove working behaviour. They ride in `NAMED`, so the generated Python enum
// carries them too.
crate::naming::named_variants!(Winding: "Winding direction of a contour ring (``.contour.ensure_winding``).\n\nLong spellings included: the plugin has always accepted\n``\"clockwise\"``/``\"counterclockwise\"`` alongside the short forms." {
    "ccw" | "counterclockwise" => CounterClockwise,
    "cw" | "clockwise" => Clockwise,
});

/// The order of a point's two coordinates in a plain list: `[x, y]`, or
/// `[y, x]` (row, column — NumPy's and most mask tools' convention).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoordOrder {
    /// `[x, y]`.
    Xy,
    /// `[y, x]` (row, column).
    Yx,
}

crate::naming::named_variants!(CoordOrder: "Order of a point's coordinates in a plain list (``polars_cv.geometry.*_from_coords``, ``.to_coords``).\n\n- XY: ``[x, y]``.\n- YX: ``[y, x]`` (row, column)." {
    "xy" => Xy,
    "yx" => Yx,
});

/// The layout of a box's four numbers in a plain list. A stored box is
/// always [`BoundingBox`]'s `{x, y, width, height}`; this names the others it
/// is read from (`bbox_from_coords`) and written as (`.bbox.to_coords`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BoxFormat {
    /// `x_min, y_min, x_max, y_max`.
    Xyxy,
    /// `x_min, y_min, width, height` (COCO).
    Xywh,
    /// `x_centre, y_centre, width, height` (YOLO).
    Cxcywh,
}

crate::naming::named_variants!(BoxFormat: "Layout of a box's four numbers in a plain list (``polars_cv.geometry.bbox_from_coords``, ``.bbox.to_coords``, the metrics' ``box_format=``).\n\n- XYXY: ``x_min, y_min, x_max, y_max``.\n- XYWH: ``x_min, y_min, width, height`` (COCO).\n- CXCYWH: ``x_centre, y_centre, width, height`` (YOLO)." {
    "xyxy" => Xyxy,
    "xywh" => Xywh,
    "cxcywh" => Cxcywh,
});

impl CoordOrder {
    /// The point of a `[first, second]` pair in this order.
    pub fn point(self, [first, second]: [f64; 2]) -> Point {
        match self {
            CoordOrder::Xy => Point::new(first, second),
            CoordOrder::Yx => Point::new(second, first),
        }
    }

    /// A point's coordinates as a pair in this order.
    pub fn pair(self, p: &Point) -> [f64; 2] {
        match self {
            CoordOrder::Xy => [p.x, p.y],
            CoordOrder::Yx => [p.y, p.x],
        }
    }
}

/// Which way round the image frame `close_along_border` closes an open line,
/// travelling from the line's last point back to its first.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BorderArc {
    /// The shorter way round.
    Shortest,
    /// Clockwise as the image is displayed (y down): top edge rightward.
    Clockwise,
    /// Counter-clockwise as the image is displayed.
    Counterclockwise,
}

crate::naming::named_variants!(BorderArc: "Which way round the image frame ``.contour.close_along_border`` runs, from the line's last point back to its first.\n\n- SHORTEST: the shorter way round.\n- CLOCKWISE: clockwise as displayed (y down; along the top edge rightward).\n- COUNTERCLOCKWISE: the other way." {
    "shortest" => Shortest,
    "clockwise" => Clockwise,
    "counterclockwise" => Counterclockwise,
});

impl Winding {
    /// Returns the opposite winding direction.
    pub fn flip(self) -> Self {
        match self {
            Winding::CounterClockwise => Winding::Clockwise,
            Winding::Clockwise => Winding::CounterClockwise,
        }
    }
}

/// Axis-aligned bounding box.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct BoundingBox {
    /// X coordinate of top-left corner.
    pub x: f64,
    /// Y coordinate of top-left corner.
    pub y: f64,
    /// Width of the bounding box.
    pub width: f64,
    /// Height of the bounding box.
    pub height: f64,
}

impl BoundingBox {
    /// Creates a new bounding box.
    pub fn new(x: f64, y: f64, width: f64, height: f64) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }

    /// The pixels this box covers in a `height` x `width` image, as
    /// `[top, left, bottom, right]` (`bottom` and `right` exclusive): the
    /// smallest whole-pixel window containing the box (left and top edges
    /// rounded down, right and bottom up, as `Pipeline.crop_box` takes it),
    /// clipped to the image by the one rule for a window past the edge
    /// ([`place_axis`](crate::ops::shape_rule::place_axis), `crop_clip`'s).
    /// `None` when no pixel is left: the box lies outside the image, has a
    /// non-finite field, or has no extent on a pixel edge.
    pub fn pixel_window(&self, height: usize, width: usize) -> Option<[usize; 4]> {
        use crate::ops::shape_rule::place_axis;
        let axis = |start: f64, size: f64, dim: usize| {
            let (lo, hi) = (start.floor(), (start + size).ceil());
            if !(lo.is_finite() && hi.is_finite()) || hi <= lo {
                return None;
            }
            // `as` saturates: a box far outside the image still lies outside.
            let (a, b, _, _) = place_axis(lo as i64, Some((hi - lo) as u64), dim);
            (b > a).then_some((a, b))
        };
        let (top, bottom) = axis(self.y, self.height, height)?;
        let (left, right) = axis(self.x, self.width, width)?;
        Some([top, left, bottom, right])
    }

    /// Computes the bounding box from a set of points.
    pub fn from_points(points: &[Point]) -> Option<Self> {
        if points.is_empty() {
            return None;
        }

        let mut min_x = f64::INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut max_y = f64::NEG_INFINITY;

        for p in points {
            min_x = min_x.min(p.x);
            min_y = min_y.min(p.y);
            max_x = max_x.max(p.x);
            max_y = max_y.max(p.y);
        }

        Some(Self {
            x: min_x,
            y: min_y,
            width: max_x - min_x,
            height: max_y - min_y,
        })
    }

    /// Returns the center point of the bounding box.
    pub fn center(&self) -> Point {
        Point {
            x: self.x + self.width / 2.0,
            y: self.y + self.height / 2.0,
        }
    }

    /// Returns the area of the bounding box.
    pub fn area(&self) -> f64 {
        self.width * self.height
    }

    /// The box's four numbers in `format`.
    pub fn coords(&self, format: BoxFormat) -> [f64; 4] {
        let Self {
            x,
            y,
            width: w,
            height: h,
        } = *self;
        match format {
            BoxFormat::Xyxy => [x, y, x + w, y + h],
            BoxFormat::Xywh => [x, y, w, h],
            BoxFormat::Cxcywh => [x + w / 2.0, y + h / 2.0, w, h],
        }
    }

    /// Every coordinate scaled about the origin: `x` and `width` by `sx`,
    /// `y` and `height` by `sy` (a resize of the image the box is on).
    /// `None` for a negative factor, which would give a negative size.
    pub fn scaled(&self, sx: f64, sy: f64) -> Option<Self> {
        (sx >= 0.0 && sy >= 0.0)
            .then(|| Self::new(self.x * sx, self.y * sy, self.width * sx, self.height * sy))
    }

    /// The box moved by `(dx, dy)`.
    pub fn translated(&self, dx: f64, dy: f64) -> Self {
        Self::new(self.x + dx, self.y + dy, self.width, self.height)
    }

    /// The part of the box inside `[0, width] x [0, height]`. A box wholly
    /// outside keeps no area: it becomes a zero-size box on the nearest edge.
    pub fn clipped(&self, width: f64, height: f64) -> Self {
        let (x0, x1) = (
            self.x.clamp(0.0, width),
            (self.x + self.width).clamp(0.0, width),
        );
        let (y0, y1) = (
            self.y.clamp(0.0, height),
            (self.y + self.height).clamp(0.0, height),
        );
        Self::new(x0, y0, x1 - x0, y1 - y0)
    }

    /// The box grown by `amount` on every side (shrunk for a negative one).
    /// `None` when a shrink would leave a negative size.
    pub fn padded(&self, amount: f64) -> Option<Self> {
        let (w, h) = (self.width + 2.0 * amount, self.height + 2.0 * amount);
        (w >= 0.0 && h >= 0.0).then(|| Self::new(self.x - amount, self.y - amount, w, h))
    }

    /// The box scaled by `factor` about its centre. `None` for a negative
    /// factor.
    pub fn expanded(&self, factor: f64) -> Option<Self> {
        let c = self.center();
        let (w, h) = (self.width * factor, self.height * factor);
        (factor >= 0.0).then(|| Self::new(c.x - w / 2.0, c.y - h / 2.0, w, h))
    }

    /// The box's corners as a ring from the top-left, down the left edge
    /// first.
    pub fn corners(&self) -> Vec<Point> {
        let (x1, y1) = (self.x + self.width, self.y + self.height);
        vec![
            Point::new(self.x, self.y),
            Point::new(self.x, y1),
            Point::new(x1, y1),
            Point::new(x1, self.y),
        ]
    }

    /// Whether `p` lies strictly inside the box: not on its edges.
    pub fn contains_strictly(&self, p: &Point) -> bool {
        p.x > self.x && p.x < self.x + self.width && p.y > self.y && p.y < self.y + self.height
    }

    /// The part of segment `a`-`b` inside the closed box (Liang–Barsky), or
    /// `None` when no part of it is.
    ///
    /// `max`/`min` discard NaN, so the clip parameters stay finite; a NaN
    /// endpoint yields NaN points, which callers' bounds checks drop.
    pub fn clip_segment(&self, a: &Point, b: &Point) -> Option<(Point, Point)> {
        let (dx, dy) = (b.x - a.x, b.y - a.y);
        let (mut t0, mut t1) = (0.0f64, 1.0f64);
        for (p, q) in [
            (-dx, a.x - self.x),
            (dx, self.x + self.width - a.x),
            (-dy, a.y - self.y),
            (dy, self.y + self.height - a.y),
        ] {
            if p == 0.0 {
                // Parallel to this edge: inside or out for the whole segment.
                if q < 0.0 {
                    return None;
                }
            } else {
                let r = q / p;
                if p < 0.0 {
                    t0 = t0.max(r);
                } else {
                    t1 = t1.min(r);
                }
            }
        }
        if t0 > t1 {
            return None;
        }
        let at = |t: f64| Point::new(a.x + t * dx, a.y + t * dy);
        Some((at(t0), at(t1)))
    }

    /// Checks if this bounding box intersects with another.
    pub fn intersects(&self, other: &BoundingBox) -> bool {
        self.x < other.x + other.width
            && self.x + self.width > other.x
            && self.y < other.y + other.height
            && self.y + self.height > other.y
    }

    /// Computes the intersection of two bounding boxes.
    pub fn intersection(&self, other: &BoundingBox) -> Option<BoundingBox> {
        if !self.intersects(other) {
            return None;
        }

        let x = self.x.max(other.x);
        let y = self.y.max(other.y);
        let right = (self.x + self.width).min(other.x + other.width);
        let bottom = (self.y + self.height).min(other.y + other.height);

        Some(BoundingBox {
            x,
            y,
            width: right - x,
            height: bottom - y,
        })
    }
}

/// A polygon contour with an exterior ring and optional interior holes.
///
/// The `holes` field is the **sole** carrier of hole-ness. Point order is never
/// interpreted as a hole signal: a ring listed in `holes` is a hole whichever way it
/// is wound, and every operation here is winding-independent. Winding is only
/// *reported* (by [`measures::contour_winding`]) and *set* (by
/// [`transforms::ensure_winding`]) on request.
///
/// Rings are implicitly closed — the first point is not repeated at the end.
///
/// [`measures::contour_winding`]: super::measures::contour_winding
/// [`transforms::ensure_winding`]: super::transforms::ensure_winding
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct Contour {
    /// The exterior ring of the polygon.
    pub exterior: Vec<Point>,
    /// Interior holes (if any).
    pub holes: Vec<Vec<Point>>,
}

impl Contour {
    /// Creates a new contour with no holes.
    pub fn new(exterior: Vec<Point>) -> Self {
        Self {
            exterior,
            holes: Vec::new(),
        }
    }

    /// Creates a contour with holes.
    pub fn with_holes(exterior: Vec<Point>, holes: Vec<Vec<Point>>) -> Self {
        Self { exterior, holes }
    }

    /// Creates a contour from a slice of (x, y) tuples.
    pub fn from_tuples(points: &[(f64, f64)]) -> Self {
        let exterior = points.iter().map(|&(x, y)| Point::new(x, y)).collect();
        Self::new(exterior)
    }

    /// Returns the number of points in the exterior ring.
    pub fn len(&self) -> usize {
        self.exterior.len()
    }

    /// Returns true if the contour has no points.
    pub fn is_empty(&self) -> bool {
        self.exterior.is_empty()
    }

    /// Returns true if the contour has holes.
    pub fn has_holes(&self) -> bool {
        !self.holes.is_empty()
    }

    /// Returns the axis-aligned bounding box of the exterior ring.
    pub fn bounding_box(&self) -> Option<BoundingBox> {
        BoundingBox::from_points(&self.exterior)
    }

    /// Converts to a [`geo::Polygon`], the representation the exact geometry
    /// algorithms operate on.
    ///
    /// `geo::Polygon::new` closes each ring for us. Because every consumer treats
    /// hole-ness structurally, the rings are handed over with their point order intact.
    pub fn to_geo(&self) -> geo::Polygon<f64> {
        geo::Polygon::new(
            ring_to_geo(&self.exterior),
            self.holes.iter().map(|h| ring_to_geo(h)).collect(),
        )
    }

    /// The filled region this contour describes: the exterior minus the **union**
    /// of every hole ring.
    ///
    /// This is the representation area and overlap must use, and it is not the same
    /// as [`Self::to_geo`]. A `geo::Polygon` carries its holes as interior rings,
    /// where two independent rules disagree once rings overlap or nest:
    /// `geo::Area` subtracts each interior ring's absolute area (double-counting
    /// the shared part), while `BooleanOps` applies the even-odd rule (filling a
    /// ring nested inside another). Differencing the hole union out once leaves a
    /// region on which every operation agrees, and matches what `contains_point`
    /// and `rasterize` have always reported.
    ///
    /// Hole-free contours — the overwhelming majority — skip the boolean op.
    pub fn to_geo_region(&self) -> geo::MultiPolygon<f64> {
        let exterior = geo::Polygon::new(ring_to_geo(&self.exterior), Vec::new());

        if self.holes.is_empty() {
            return geo::MultiPolygon::new(vec![exterior]);
        }

        self.holes
            .iter()
            .fold(geo::MultiPolygon::new(vec![exterior]), |region, hole| {
                region.difference(&geo::Polygon::new(ring_to_geo(hole), Vec::new()))
            })
    }

    /// Every ring of this contour — exterior and holes alike — as open line strings.
    ///
    /// This is the contour's *boundary*, which is what the vertex-set measures
    /// operate on: a hole edge bounds the region just as the exterior does, so
    /// [`super::pairwise::hausdorff_distance`] must see it. Unlike [`Self::to_geo`]
    /// the rings are not closed, because a repeated first vertex changes no
    /// max-of-min distance and only makes the O(n*m) scan walk it twice.
    pub fn to_geo_rings(&self) -> geo::MultiLineString<f64> {
        geo::MultiLineString::new(
            std::iter::once(&self.exterior)
                .chain(&self.holes)
                .map(|ring| ring_to_geo(ring))
                .collect(),
        )
    }

    /// Converts back from a [`geo::Polygon`], dropping the repeated closing point so
    /// the result follows this crate's implicitly-closed ring convention.
    pub fn from_geo(polygon: &geo::Polygon<f64>) -> Self {
        Self::with_holes(
            ring_from_geo(polygon.exterior()),
            polygon.interiors().iter().map(ring_from_geo).collect(),
        )
    }
}

/// A contour as its boundary: a closed region's rings, or an open polyline.
///
/// [`Contour`] is always a closed region — every area, overlap and
/// containment measure takes one. An open polyline (a contour column row with
/// `is_closed = false`: an annotated skin line, a muscle edge) has no region,
/// so it is a different type, and only the measures that read a *boundary* —
/// length, distance, nearest point, vertices, point-wise transforms — accept
/// it. A region measure cannot be handed an open line by mistake: there is no
/// `Contour` to hand it.
#[derive(Debug, Clone, PartialEq)]
pub enum Outline {
    /// A closed region; its rings close back on their first vertex.
    Closed(Contour),
    /// An open polyline: its edges join consecutive vertices only. It has no
    /// holes and no region.
    Open(Vec<Point>),
}

/// Why an open contour cannot answer a region question: it bounds none. The
/// one wording, so every region op (a pipeline op or a `.contour` accessor)
/// refuses a line the same way.
pub const NO_REGION: &str = "an open contour (is_closed = false) has no region; \
                             close() or stroke() it first, or use a boundary measure";

impl Outline {
    /// The region this outline bounds: a closed outline's contour. An open
    /// polyline bounds none, which is [`NO_REGION`].
    pub fn region(&self) -> Result<&Contour, &'static str> {
        match self {
            Outline::Closed(c) => Ok(c),
            Outline::Open(_) => Err(NO_REGION),
        }
    }

    /// [`region`](Self::region), owning: the contour moved out, not copied.
    pub fn into_region(self) -> Result<Contour, &'static str> {
        match self {
            Outline::Closed(c) => Ok(c),
            Outline::Open(_) => Err(NO_REGION),
        }
    }

    /// Whether the outline closes back on its first vertex.
    pub fn is_closed(&self) -> bool {
        matches!(self, Outline::Closed(_))
    }

    /// The vertices of the first path (the exterior, or the polyline).
    pub fn exterior(&self) -> &[Point] {
        match self {
            Outline::Closed(c) => &c.exterior,
            Outline::Open(points) => points,
        }
    }

    /// The hole rings; an open polyline has none.
    pub fn holes(&self) -> &[Vec<Point>] {
        match self {
            Outline::Closed(c) => &c.holes,
            Outline::Open(_) => &[],
        }
    }

    /// Each path of the boundary with whether it closes: the exterior and
    /// every hole of a region, or the one polyline.
    pub fn paths(&self) -> impl Iterator<Item = (&[Point], bool)> {
        let closed = self.is_closed();
        std::iter::once(self.exterior())
            .chain(self.holes().iter().map(Vec::as_slice))
            .map(move |points| (points, closed))
    }

    /// Every vertex, exterior then holes.
    pub fn vertices(&self) -> impl Iterator<Item = &Point> {
        self.paths().flat_map(|(points, _)| points.iter())
    }

    /// The axis-aligned bounding box of the exterior (or the polyline).
    pub fn bounding_box(&self) -> Option<BoundingBox> {
        BoundingBox::from_points(self.exterior())
    }

    /// `f` applied to the outline's points: a region's contour as it is, an
    /// open polyline as a hole-less ring of its points (which `f` must map
    /// point by point, keeping their order or reversing it). The result keeps
    /// the outline's closedness.
    pub fn map_points(&self, f: impl FnOnce(&Contour) -> Contour) -> Outline {
        match self {
            Outline::Closed(c) => Outline::Closed(f(c)),
            Outline::Open(points) => Outline::Open(f(&Contour::new(points.clone())).exterior),
        }
    }
}

impl From<Contour> for Outline {
    fn from(contour: Contour) -> Self {
        Outline::Closed(contour)
    }
}

fn ring_to_geo(points: &[Point]) -> geo::LineString<f64> {
    geo::LineString::from(
        points
            .iter()
            .map(|p| geo::coord! { x: p.x, y: p.y })
            .collect::<Vec<_>>(),
    )
}

fn ring_from_geo(ring: &geo::LineString<f64>) -> Vec<Point> {
    let coords = ring.0.as_slice();
    // A closed `LineString` repeats its first coordinate; our rings do not.
    let coords = match coords {
        [first, .., last] if first == last => &coords[..coords.len() - 1],
        _ => coords,
    };
    coords.iter().map(|c| Point::new(c.x, c.y)).collect()
}

impl From<Vec<Point>> for Contour {
    fn from(exterior: Vec<Point>) -> Self {
        Self::new(exterior)
    }
}

impl From<Vec<(f64, f64)>> for Contour {
    fn from(points: Vec<(f64, f64)>) -> Self {
        Self::from_tuples(&points)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A box's pixels: edges rounded outwards, clipped to the image; no
    /// pixel left is `None`.
    #[test]
    fn pixel_window_rounds_outwards_and_clips() {
        let window = |x, y, w, h| BoundingBox::new(x, y, w, h).pixel_window(10, 20);
        assert_eq!(window(2.0, 3.0, 4.0, 5.0), Some([3, 2, 8, 6]));
        assert_eq!(window(2.5, 3.2, 4.0, 5.0), Some([3, 2, 9, 7]));
        assert_eq!(window(-4.0, -1.5, 10.0, 4.0), Some([0, 0, 3, 6]));
        assert_eq!(window(15.0, 8.0, 10.0, 10.0), Some([8, 15, 10, 20]));
        assert_eq!(window(2.5, 3.5, 0.0, 0.0), Some([3, 2, 4, 3]));
        assert_eq!(window(2.0, 3.0, 0.0, 4.0), None);
        assert_eq!(window(20.0, 0.0, 5.0, 5.0), None);
        assert_eq!(window(-6.0, 0.0, 5.0, 5.0), None);
        assert_eq!(window(f64::NAN, 0.0, 5.0, 5.0), None);
    }

    #[test]
    fn test_point_distance() {
        let p1 = Point::new(0.0, 0.0);
        let p2 = Point::new(3.0, 4.0);
        assert!((p1.distance_to(&p2) - 5.0).abs() < 1e-10);
    }

    #[test]
    fn test_bounding_box_from_points() {
        let points = vec![
            Point::new(10.0, 20.0),
            Point::new(30.0, 40.0),
            Point::new(20.0, 10.0),
        ];
        let bbox = BoundingBox::from_points(&points).unwrap();
        assert_eq!(bbox.x, 10.0);
        assert_eq!(bbox.y, 10.0);
        assert_eq!(bbox.width, 20.0);
        assert_eq!(bbox.height, 30.0);
    }

    #[test]
    fn test_bounding_box_intersection() {
        let b1 = BoundingBox::new(0.0, 0.0, 10.0, 10.0);
        let b2 = BoundingBox::new(5.0, 5.0, 10.0, 10.0);
        let inter = b1.intersection(&b2).unwrap();
        assert_eq!(inter.x, 5.0);
        assert_eq!(inter.y, 5.0);
        assert_eq!(inter.width, 5.0);
        assert_eq!(inter.height, 5.0);
    }

    #[test]
    fn test_contour_creation() {
        let contour = Contour::from_tuples(&[(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)]);
        assert_eq!(contour.len(), 4);
        assert!(!contour.has_holes());
    }

    #[test]
    fn test_contour_with_holes() {
        let exterior = vec![
            Point::new(0.0, 0.0),
            Point::new(100.0, 0.0),
            Point::new(100.0, 100.0),
            Point::new(0.0, 100.0),
        ];
        let hole = vec![
            Point::new(25.0, 25.0),
            Point::new(75.0, 25.0),
            Point::new(75.0, 75.0),
            Point::new(25.0, 75.0),
        ];
        let contour = Contour::with_holes(exterior, vec![hole]);
        assert!(contour.has_holes());
        assert_eq!(contour.holes.len(), 1);
    }
}

#[cfg(test)]
mod bbox_tests {
    use super::*;

    fn b() -> BoundingBox {
        BoundingBox::new(10.0, 20.0, 30.0, 40.0)
    }

    #[test]
    fn coords_in_each_format() {
        assert_eq!(b().coords(BoxFormat::Xyxy), [10.0, 20.0, 40.0, 60.0]);
        assert_eq!(b().coords(BoxFormat::Xywh), [10.0, 20.0, 30.0, 40.0]);
        assert_eq!(b().coords(BoxFormat::Cxcywh), [25.0, 40.0, 30.0, 40.0]);
    }

    #[test]
    fn transforms_keep_a_box_a_box() {
        assert_eq!(
            b().scaled(2.0, 0.5),
            Some(BoundingBox::new(20.0, 10.0, 60.0, 20.0))
        );
        assert_eq!(b().scaled(-1.0, 1.0), None);
        assert_eq!(
            b().translated(-10.0, 5.0),
            BoundingBox::new(0.0, 25.0, 30.0, 40.0)
        );
        assert_eq!(
            b().padded(5.0),
            Some(BoundingBox::new(5.0, 15.0, 40.0, 50.0))
        );
        assert_eq!(
            b().padded(-15.0),
            Some(BoundingBox::new(25.0, 35.0, 0.0, 10.0))
        );
        assert_eq!(b().padded(-15.5), None);
        assert_eq!(
            b().expanded(2.0),
            Some(BoundingBox::new(-5.0, 0.0, 60.0, 80.0))
        );
        assert_eq!(b().expanded(-1.0), None);
    }

    #[test]
    fn clipping_keeps_the_part_inside_and_a_box_outside_collapses() {
        assert_eq!(
            b().clipped(25.0, 100.0),
            BoundingBox::new(10.0, 20.0, 15.0, 40.0)
        );
        let outside = BoundingBox::new(-50.0, -50.0, 10.0, 10.0).clipped(25.0, 25.0);
        assert_eq!(outside, BoundingBox::new(0.0, 0.0, 0.0, 0.0));
        assert_eq!(b().clipped(1000.0, 1000.0), b());
    }

    #[test]
    fn corners_are_a_ring_of_the_boxs_area() {
        let ring = Contour::new(b().corners());
        assert_eq!(BoundingBox::from_points(&ring.exterior), Some(b()));
        assert!((crate::geometry::measures::area(&ring, false) - b().area()).abs() < 1e-9);
    }
}
