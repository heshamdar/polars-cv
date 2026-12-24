//! Pairwise geometric operations between contours.
//!
//! Implements IoU, Dice coefficient, and Hausdorff distance.
//!
//! Overlap is computed exactly, by handing both regions to `geo`'s boolean
//! operations. Each contour is first reduced to its filled region — exterior minus
//! the union of its hole rings, see [`Contour::to_geo_region`] — so area and
//! intersection are measured on the same thing. Results are winding-independent
//! and hole-aware, and a contour always scores 1.0 against itself regardless of
//! point order, concavity, or holes.

use super::contour::{BoundingBox, Contour, Outline};
use geo::{Area, BooleanOps, BoundingRect, HausdorffDistance, Intersects, MultiPolygon};

/// Areas below this are treated as degenerate — here and by
/// [`super::label`], which scores a region this small on its outline's pixels.
pub(crate) const EPSILON: f64 = 1e-10;

/// Areas of both regions and of their exact intersection.
///
/// Returns `None` when either region is degenerate or the two cannot possibly
/// overlap, letting the callers short-circuit to zero. The bounding-box test is
/// what keeps [`iou_matrix`] cheap: most pairs are disjoint and never reach
/// the boolean op.
///
/// Both inputs must come from [`Contour::to_geo_region`], whose output is already
/// a canonically-oriented region. That makes the result independent of the fill
/// rule — the choice that silently decided how nested rings were treated when the
/// holes were still carried as interior rings.
fn intersection_areas(a: &MultiPolygon<f64>, b: &MultiPolygon<f64>) -> Option<(f64, f64, f64)> {
    let (area_a, area_b) = (a.unsigned_area(), b.unsigned_area());

    if area_a < EPSILON || area_b < EPSILON {
        return None;
    }

    if !a.bounding_rect()?.intersects(&b.bounding_rect()?) {
        return None;
    }

    Some((area_a, area_b, a.intersection(b).unsigned_area()))
}

/// Computes Intersection over Union (IoU) between two contours.
///
/// IoU = intersection_area / union_area, computed exactly for arbitrary simple
/// polygons — concave shapes and holes included, in either winding direction.
///
/// # Arguments
/// * `a` - First contour
/// * `b` - Second contour
///
/// # Returns
/// IoU value in [0, 1]
pub fn iou(a: &Contour, b: &Contour) -> f64 {
    iou_regions(&a.to_geo_region(), &b.to_geo_region())
}

fn iou_regions(a: &MultiPolygon<f64>, b: &MultiPolygon<f64>) -> f64 {
    let Some((area_a, area_b, intersection_area)) = intersection_areas(a, b) else {
        return 0.0;
    };

    // Inclusion-exclusion is exact only because both sides are measured on the
    // same region: `to_geo_region` has already differenced the holes out, so
    // `unsigned_area` and the boolean op cannot disagree about what is filled.
    let union_area = area_a + area_b - intersection_area;

    if union_area < EPSILON {
        return 0.0;
    }

    (intersection_area / union_area).clamp(0.0, 1.0)
}

/// Computes a full pairwise IoU matrix between two contour sets.
///
/// Returns an `N x M` matrix where `N = a.len()` and `M = b.len()`.
/// Matrix element `(i, j)` is `iou(&a[i], &b[j])`.
pub fn iou_matrix(a: &[Contour], b: &[Contour]) -> Vec<Vec<f64>> {
    if a.is_empty() {
        return Vec::new();
    }

    if b.is_empty() {
        return vec![Vec::new(); a.len()];
    }

    // Convert once per contour rather than once per pair.
    let a_regions: Vec<MultiPolygon<f64>> = a.iter().map(Contour::to_geo_region).collect();
    let b_regions: Vec<MultiPolygon<f64>> = b.iter().map(Contour::to_geo_region).collect();

    a_regions
        .iter()
        .map(|ra| b_regions.iter().map(|rb| iou_regions(ra, rb)).collect())
        .collect()
}

/// IoU between two axis-aligned bounding boxes.
///
/// Rectangle overlap is a two-interval intersection, so this stays analytic rather
/// than going through general polygon boolean ops.
pub fn bbox_iou(a: &BoundingBox, b: &BoundingBox) -> f64 {
    let intersection = a.intersection(b).map_or(0.0, |r| r.area());

    if intersection < EPSILON {
        return 0.0;
    }

    let union = a.area() + b.area() - intersection;

    if union < EPSILON {
        return 0.0;
    }

    (intersection / union).clamp(0.0, 1.0)
}

/// Pairwise IoU matrix between two sets of bounding boxes.
pub fn bbox_iou_matrix(a: &[BoundingBox], b: &[BoundingBox]) -> Vec<Vec<f64>> {
    a.iter()
        .map(|ba| b.iter().map(|bb| bbox_iou(ba, bb)).collect())
        .collect()
}

/// Greedy non-maximum suppression: the indices of the boxes kept, highest
/// score first.
///
/// Visits the boxes by decreasing score (equal scores by index), keeping each
/// one whose IoU with every box already kept is at most `iou_threshold`, the
/// rule torchvision's `nms` and OpenCV's `NMSBoxes` apply. The caller checks
/// that `scores` is one finite value per box.
pub fn bbox_nms(boxes: &[BoundingBox], scores: &[f64], iou_threshold: f64) -> Vec<usize> {
    debug_assert_eq!(boxes.len(), scores.len());
    let mut order: Vec<usize> = (0..boxes.len()).collect();
    // Stable, so equal scores keep index order.
    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
    let mut kept: Vec<usize> = Vec::new();
    for i in order {
        if kept
            .iter()
            .all(|&k| bbox_iou(&boxes[i], &boxes[k]) <= iou_threshold)
        {
            kept.push(i);
        }
    }
    kept
}

/// A one-to-one correspondence between two sets, aligned with the left set.
///
/// There is deliberately no `left_idx`: entry `i` describes left element `i`,
/// so an explicit index column would be a second copy of the position. Nor are
/// there pair counts — how many pairings a population contains is a question
/// about the population, not about one row, and answering it here produced a
/// number that was wrong for every caller whose population had rows the matcher
/// never saw.
#[derive(Debug, Clone, PartialEq)]
pub struct Correspondence {
    /// Partner in the right set for each left element, `None` when unpaired.
    pub right_idx: Vec<Option<usize>>,
    /// Overlap of the chosen pair, `0.0` where nothing was chosen.
    pub overlap: Vec<f64>,
    /// Whether an unpaired left element cleared the threshold against some
    /// right element that another left element had already claimed: a
    /// repeated hit on one target, which detection conventions (LUNA16,
    /// CAMELYON) ignore rather than count as a false positive. `false` for a
    /// paired element and for a plain miss.
    pub duplicate: Vec<bool>,
}

/// Greedy one-to-one assignment over an overlap matrix.
///
/// Left elements are visited in `order` (natural order when `None`). Each takes
/// the highest-overlap right element not already taken, and keeps it only if
/// that overlap is at least `threshold`. Taking is exclusive: a right element
/// claimed by an earlier visit is unavailable to every later one, so the order
/// is what resolves contention.
///
/// Exact ties go to the **smallest right index**: the scan runs in ascending
/// index order and only a strictly greater overlap displaces the incumbent, so
/// the first maximum wins. This is an exact-equality rule, not a tolerance —
/// an overlap larger by a single ULP is not a tie and does win. (The rule this
/// replaced carried a 1e-12 tie-tolerance arm, which was unreachable for
/// exactly this reason: under an ascending scan the incumbent's index is
/// always the smaller one, so the arm's guard was never true.)
///
/// The threshold bound is **inclusive**: an overlap exactly equal to
/// `threshold` pairs.
///
/// `matrix` is indexed `[left][right]`, as [`iou_matrix`] and
/// [`bbox_iou_matrix`] produce it; its length defines the left set and the
/// length of its rows the right set. Indices in `order` outside the left set
/// are skipped — callers that can name a row should reject them before getting
/// here rather than relying on that.
///
/// The rule carries no notion of what the sets contain. Whether the order means
/// descending confidence, whether a pairing is a "true positive", and how many
/// there are across a population are all the caller's business.
pub fn greedy_assign(
    matrix: &[Vec<f64>],
    threshold: f64,
    order: Option<&[usize]>,
) -> Correspondence {
    let n_left = matrix.len();
    let n_right = matrix.first().map_or(0, Vec::len);

    let mut taken = vec![false; n_right];
    let mut right_idx: Vec<Option<usize>> = vec![None; n_left];
    let mut overlap = vec![0.0; n_left];

    let natural: Vec<usize>;
    let visit: &[usize] = match order {
        Some(indices) => indices,
        None => {
            natural = (0..n_left).collect();
            &natural
        }
    };

    for &left in visit {
        if left >= n_left {
            continue;
        }
        let mut best: Option<usize> = None;
        let mut best_overlap = -1.0_f64;
        for (right, is_taken) in taken.iter().enumerate() {
            if *is_taken {
                continue;
            }
            // Strictly greater, so among equal overlaps the first -- lowest
            // index -- wins. That is the whole tie rule; an explicit tie arm
            // here cannot fire, because the scan is ascending.
            let candidate = matrix[left][right];
            if candidate > best_overlap {
                best_overlap = candidate;
                best = Some(right);
            }
        }

        if let Some(right) = best {
            if best_overlap >= threshold {
                taken[right] = true;
                right_idx[left] = Some(right);
                overlap[left] = best_overlap;
            }
        }
    }

    // A duplicate cleared the threshold against something, but everything it
    // cleared it against was taken by the time it was visited.
    let duplicate = (0..n_left)
        .map(|left| right_idx[left].is_none() && matrix[left].iter().any(|&o| o >= threshold))
        .collect();

    Correspondence {
        right_idx,
        overlap,
        duplicate,
    }
}

/// Computes the Dice coefficient between two contours.
///
/// Dice = 2 * intersection_area / (area_a + area_b)
///
/// # Arguments
/// * `a` - First contour
/// * `b` - Second contour
///
/// # Returns
/// Dice coefficient in [0, 1]
pub fn dice(a: &Contour, b: &Contour) -> f64 {
    let Some((area_a, area_b, intersection_area)) =
        intersection_areas(&a.to_geo_region(), &b.to_geo_region())
    else {
        return 0.0;
    };

    let denominator = area_a + area_b;

    if denominator < EPSILON {
        return 0.0;
    }

    (2.0 * intersection_area / denominator).clamp(0.0, 1.0)
}

/// Computes the Hausdorff distance between two contours.
///
/// The Hausdorff distance is the maximum of the directed Hausdorff distances:
/// H(A, B) = max(h(A, B), h(B, A))
///
/// where h(A, B) = max_{a in A} min_{b in B} d(a, b)
///
/// This is `geo`'s *discrete* Hausdorff distance: the sets are the two contours'
/// **vertices**, not their edges, so two contours tracing the same outline with
/// different vertex spacing are a positive distance apart.
///
/// Every ring is measured, holes included — a hole edge bounds the region exactly
/// as the exterior does. Two shapes with the same outline but different holes are
/// therefore not at distance zero.
///
/// # Arguments
/// * `a` - First contour
/// * `b` - Second contour
///
/// # Returns
/// Hausdorff distance, or `INFINITY` if either contour is empty
pub fn hausdorff_distance(a: &Contour, b: &Contour) -> f64 {
    vertex_hausdorff(a.to_geo_rings(), b.to_geo_rings())
}

/// [`hausdorff_distance`] between two outlines, open or closed: a vertex
/// measure, so whether a path closes changes nothing but which vertices exist.
pub fn hausdorff_distance_outlines(a: &Outline, b: &Outline) -> f64 {
    let rings = |o: &Outline| {
        geo::MultiLineString::new(
            o.paths()
                .map(|(points, _)| {
                    points
                        .iter()
                        .map(|p| geo::coord! { x: p.x, y: p.y })
                        .collect()
                })
                .collect(),
        )
    };
    vertex_hausdorff(rings(a), rings(b))
}

/// Point-to-edge boundary distances between two outlines, both directions.
///
/// Each outline's boundary is sampled ([`measures::sample_outline`]: its
/// vertices, and with `sample_step` points along every edge) and every sample
/// is measured to the *edges* of the other outline — not its vertices, which
/// is what makes two tracings of one outline at different vertex densities
/// distance zero apart (the discrete [`hausdorff_distance`] does not).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoundaryDistances {
    /// Mean distance from `a`'s samples to `b`'s boundary.
    pub mean_a_to_b: f64,
    /// Mean distance from `b`'s samples to `a`'s boundary.
    pub mean_b_to_a: f64,
    /// Average symmetric surface distance: the mean over both sample sets.
    pub assd: f64,
    /// Hausdorff distance: the largest sample distance either way.
    pub hd: f64,
    /// The larger of the two directed 95th percentiles (linear
    /// interpolation, NumPy's default) — MONAI's `percentile=95` convention.
    pub hd95: f64,
}

/// [`BoundaryDistances`] between `a` and `b`, or `None` when either has no
/// vertices (no boundary to measure to).
///
/// With a `frame` (the image, or an inset of it), boundary on the frame or
/// outside it is not measured: samples not strictly inside the frame are
/// dropped from both directions. A region cut off by the image edge then
/// agrees with an annotation that traces only its real boundary. The frame
/// chooses which samples are measured, never what they are measured to: each
/// kept sample is measured to the other side's *whole* boundary, so distances
/// stay continuous as boundary approaches the edge (removing the target's
/// frame side sent a sample a hair inside the frame across the region).
/// `None` too when either side has no sample left inside the frame.
pub fn boundary_distances(
    a: &Outline,
    b: &Outline,
    sample_step: Option<f64>,
    frame: Option<&super::contour::BoundingBox>,
) -> Option<BoundaryDistances> {
    boundary_distances_sets(
        std::slice::from_ref(a),
        std::slice::from_ref(b),
        sample_step,
        frame,
    )
}

/// [`boundary_distances`] between two sets of outlines, each measured as the
/// union of its outlines: every sample of one side is measured to the nearest
/// edge of any outline of the other. This is the surface distance of two
/// masks with several regions (MONAI's), where a per-pair reading would
/// measure each region only against one region of the other side. `None`
/// when either set has no boundary (no outlines, or none with vertices).
pub fn boundary_distances_sets(
    a: &[Outline],
    b: &[Outline],
    sample_step: Option<f64>,
    frame: Option<&super::contour::BoundingBox>,
) -> Option<BoundaryDistances> {
    let directed = |from: &[Outline], to: &[Outline]| -> Option<Vec<f64>> {
        let target = super::measures::PreparedOutline::of(to);
        let d: Vec<f64> = from
            .iter()
            .flat_map(|outline| super::measures::sample_outline(outline, sample_step))
            .filter(|p| frame.is_none_or(|frame| frame.contains_strictly(p)))
            .map(|p| target.distance(&p))
            .collect();
        (!d.is_empty() && d.iter().all(|v| v.is_finite())).then_some(d)
    };
    let (ab, ba) = (directed(a, b)?, directed(b, a)?);
    let mean = |d: &[f64]| d.iter().sum::<f64>() / d.len() as f64;
    let max = |d: &[f64]| d.iter().copied().fold(0.0, f64::max);
    Some(BoundaryDistances {
        mean_a_to_b: mean(&ab),
        mean_b_to_a: mean(&ba),
        assd: (ab.iter().sum::<f64>() + ba.iter().sum::<f64>()) / (ab.len() + ba.len()) as f64,
        hd: max(&ab).max(max(&ba)),
        hd95: percentile(ab, 0.95).max(percentile(ba, 0.95)),
    })
}

/// The `q` quantile of `values` by linear interpolation between order
/// statistics (NumPy's default `percentile` method). `values` is non-empty.
/// Not `kernels::reduction::percentile_of`, whose interpolation rounds the
/// last bits otherwise: this one is NumPy's to the bit nearly always.
fn percentile(mut values: Vec<f64>, q: f64) -> f64 {
    values.sort_by(f64::total_cmp);
    let pos = q * (values.len() - 1) as f64;
    let (lo, hi) = (pos.floor() as usize, pos.ceil() as usize);
    values[lo] + (pos - lo as f64) * (values[hi] - values[lo])
}

/// How much of `target` lies within `tolerance` of `by`: the fraction of
/// `target`'s boundary samples ([`super::measures::sample_outline`]) inside
/// `by` (a closed one; an open polyline bounds no region) or within
/// `tolerance` of its edges, the bound included. An empty target is 0.
///
/// The hit rule for line-shaped ground truth, which overlap cannot score: a
/// polyline has no area, so its IoU with any region is 0.
pub fn coverage(target: &Outline, by: &Outline, tolerance: f64, sample_step: Option<f64>) -> f64 {
    let samples = super::measures::sample_outline(target, sample_step);
    covered_fraction(
        &samples,
        by,
        &super::measures::PreparedOutline::new(by),
        tolerance,
    )
}

/// The fraction of `samples` inside `by` or within `tolerance` of its
/// prepared `edges` — [`coverage`]'s rule, over samples and edges built once.
fn covered_fraction(
    samples: &[super::contour::Point],
    by: &Outline,
    edges: &super::measures::PreparedOutline,
    tolerance: f64,
) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let hit = |p: &super::contour::Point| match by {
        Outline::Closed(region) if super::predicates::contains_point(region, p.x, p.y) => true,
        _ => edges.distance(p) <= tolerance,
    };
    samples.iter().filter(|p| hit(p)).count() as f64 / samples.len() as f64
}

/// [`coverage`] of every target by every candidate, indexed
/// `[candidate][target]` — the matrix [`greedy_assign`] reads. Each target is
/// sampled, and each candidate's edges prepared, once.
pub fn coverage_matrix(
    candidates: &[Outline],
    targets: &[Outline],
    tolerance: f64,
    sample_step: Option<f64>,
) -> Vec<Vec<f64>> {
    let samples: Vec<_> = targets
        .iter()
        .map(|t| super::measures::sample_outline(t, sample_step))
        .collect();
    candidates
        .iter()
        .map(|c| {
            let edges = super::measures::PreparedOutline::new(c);
            samples
                .iter()
                .map(|s| covered_fraction(s, c, &edges, tolerance))
                .collect()
        })
        .collect()
}

/// The discrete Hausdorff distance between two vertex sets, each given as
/// open line strings (a repeated closing vertex would only be walked twice).
fn vertex_hausdorff(a: geo::MultiLineString<f64>, b: geo::MultiLineString<f64>) -> f64 {
    // `geo` folds with `Bounded::min_value()`, so an empty coordinate set yields
    // -f64::MAX rather than propagating emptiness. A distance is never negative.
    let empty = |m: &geo::MultiLineString<f64>| m.0.first().is_none_or(|l| l.0.is_empty());
    if empty(&a) || empty(&b) {
        return f64::INFINITY;
    }
    a.hausdorff_distance(&b)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::contour::{Point, Winding};
    use crate::geometry::transforms;

    fn square_contour(x: f64, y: f64, size: f64) -> Contour {
        Contour::from_tuples(&[(x, y), (x + size, y), (x + size, y + size), (x, y + size)])
    }

    /// The same square as [`square_contour`], wound the other way.
    fn cw_square_contour(x: f64, y: f64, size: f64) -> Contour {
        Contour::from_tuples(&[(x, y), (x, y + size), (x + size, y + size), (x + size, y)])
    }

    /// Concave: a 100x100 square with the top-right quadrant removed. Area 7500.
    fn l_shape(dx: f64, dy: f64) -> Contour {
        Contour::from_tuples(&[
            (dx, dy),
            (dx + 100.0, dy),
            (dx + 100.0, dy + 50.0),
            (dx + 50.0, dy + 50.0),
            (dx + 50.0, dy + 100.0),
            (dx, dy + 100.0),
        ])
    }

    /// Concave with a reflex notch cut into one side. Area 100x100 - 40x60 = 7600.
    fn u_shape() -> Contour {
        Contour::from_tuples(&[
            (0.0, 0.0),
            (100.0, 0.0),
            (100.0, 100.0),
            (70.0, 100.0),
            (70.0, 40.0),
            (30.0, 40.0),
            (30.0, 100.0),
            (0.0, 100.0),
        ])
    }

    /// A 100x100 square with a 50x50 hole. Net area 10000 - 2500 = 7500.
    fn holed_square(hole_winding: Winding) -> Contour {
        let hole = match hole_winding {
            Winding::Clockwise => vec![(25.0, 25.0), (25.0, 75.0), (75.0, 75.0), (75.0, 25.0)],
            Winding::CounterClockwise => {
                vec![(25.0, 25.0), (75.0, 25.0), (75.0, 75.0), (25.0, 75.0)]
            }
        };
        Contour::with_holes(
            vec![
                Point::new(0.0, 0.0),
                Point::new(100.0, 0.0),
                Point::new(100.0, 100.0),
                Point::new(0.0, 100.0),
            ],
            vec![hole.into_iter().map(|(x, y)| Point::new(x, y)).collect()],
        )
    }

    #[test]
    fn test_iou_identical() {
        let a = square_contour(0.0, 0.0, 10.0);
        let b = square_contour(0.0, 0.0, 10.0);
        let iou_val = iou(&a, &b);
        assert!((iou_val - 1.0).abs() < 0.01);
    }

    #[test]
    fn test_iou_no_overlap() {
        let a = square_contour(0.0, 0.0, 10.0);
        let b = square_contour(20.0, 20.0, 10.0);
        let iou_val = iou(&a, &b);
        assert!(iou_val < 0.01);
    }

    #[test]
    fn test_iou_partial_overlap() {
        let a = square_contour(0.0, 0.0, 10.0);
        let b = square_contour(5.0, 5.0, 10.0);
        let iou_val = iou(&a, &b);
        // 25 / (100 + 100 - 25) = 25/175 ≈ 0.143
        assert!(iou_val > 0.1 && iou_val < 0.2);
    }

    #[test]
    fn test_dice_identical() {
        let a = square_contour(0.0, 0.0, 10.0);
        let b = square_contour(0.0, 0.0, 10.0);
        let dice_val = dice(&a, &b);
        assert!((dice_val - 1.0).abs() < 0.01);
    }

    #[test]
    fn test_dice_no_overlap() {
        let a = square_contour(0.0, 0.0, 10.0);
        let b = square_contour(20.0, 20.0, 10.0);
        let dice_val = dice(&a, &b);
        assert!(dice_val < 0.01);
    }

    // --- Winding independence ---
    //
    // `holes` is the only carrier of hole-ness in the contour spec; point order is
    // never interpreted as a hole signal. These pin that as behaviour.

    #[test]
    fn test_iou_cw_identical() {
        let a = cw_square_contour(0.0, 0.0, 10.0);
        assert!((iou(&a, &a) - 1.0).abs() < 1e-9);
    }

    #[test]
    fn test_iou_mixed_winding_identical() {
        let ccw = square_contour(0.0, 0.0, 10.0);
        let cw = cw_square_contour(0.0, 0.0, 10.0);
        assert!((iou(&ccw, &cw) - 1.0).abs() < 1e-9);
        assert!((iou(&cw, &ccw) - 1.0).abs() < 1e-9);
    }

    #[test]
    fn test_iou_is_symmetric() {
        let a = l_shape(0.0, 0.0);
        let b = l_shape(25.0, 25.0);
        assert!((iou(&a, &b) - iou(&b, &a)).abs() < 1e-12);
    }

    #[test]
    fn test_iou_winding_does_not_change_result() {
        let a = l_shape(0.0, 0.0);
        let b = l_shape(25.0, 25.0);
        let flipped_b = transforms::flip(&b);
        assert!((iou(&a, &b) - iou(&a, &flipped_b)).abs() < 1e-9);
    }

    // --- Concave polygons ---
    //
    // Sutherland-Hodgman clipping is only valid for a convex clip polygon, so these
    // are the cases that silently under-reported. Real segmentation contours are
    // essentially never convex.

    #[test]
    fn test_iou_l_shape_identical() {
        let a = l_shape(0.0, 0.0);
        assert!((iou(&a, &a) - 1.0).abs() < 1e-9);
    }

    #[test]
    fn test_iou_u_shape_identical() {
        let a = u_shape();
        assert!((iou(&a, &a) - 1.0).abs() < 1e-9);
    }

    #[test]
    fn test_iou_concave_partial_overlap() {
        // `a` covers x:[0,100] y:[0,50] plus x:[0,50] y:[50,100].
        // `b` is the same shape offset by (25,25): x:[25,125] y:[25,75] plus
        // x:[25,75] y:[75,125]. Overlapping rectangles:
        //   x:[25,100] y:[25,50] = 1875
        //   x:[25,50]  y:[50,75] =  625
        //   x:[25,50]  y:[75,100] = 625
        // giving 3125 of intersection against a union of 7500 + 7500 - 3125.
        let a = l_shape(0.0, 0.0);
        let b = l_shape(25.0, 25.0);
        let expected = 3125.0 / 11875.0;
        assert!((iou(&a, &b) - expected).abs() < 1e-9, "got {}", iou(&a, &b));
    }

    // --- Holes ---
    //
    // `area()` subtracts holes, so the intersection must account for them too or the
    // ratio exceeds 1 (or the union goes negative and the result collapses to 0).

    #[test]
    fn test_iou_holed_identical() {
        for winding in [Winding::Clockwise, Winding::CounterClockwise] {
            let a = holed_square(winding);
            assert!((iou(&a, &a) - 1.0).abs() < 1e-9, "winding {winding:?}");
        }
    }

    #[test]
    fn test_iou_holed_vs_solid() {
        // Asserted for BOTH hole windings on purpose. Only the asymmetric
        // holed-vs-solid comparison can detect a hole being silently ignored — a
        // holed contour against *itself* saturates at 1.0 under the final clamp
        // whatever the intersection does, so identity tests cannot catch it.
        for winding in [Winding::Clockwise, Winding::CounterClockwise] {
            let holed = holed_square(winding);
            let solid = square_contour(0.0, 0.0, 100.0);
            // intersection = the holed shape (7500); union = the solid square (10000).
            assert!(
                (iou(&holed, &solid) - 0.75).abs() < 1e-9,
                "winding {winding:?} gave {}",
                iou(&holed, &solid)
            );
        }
    }

    /// A 100x100 square whose hole contains a further ring.
    ///
    /// Every ring in `holes` is a hole, so the region is the exterior minus the
    /// union of the hole rings: 10000 - 6400 = 3600. The inner ring changes
    /// nothing — it lies inside a part that has already been removed.
    fn nested_holes() -> Contour {
        let ring = |pts: &[(f64, f64)]| pts.iter().map(|&(x, y)| Point::new(x, y)).collect();
        Contour::with_holes(
            ring(&[(0.0, 0.0), (100.0, 0.0), (100.0, 100.0), (0.0, 100.0)]),
            vec![
                ring(&[(10.0, 10.0), (10.0, 90.0), (90.0, 90.0), (90.0, 10.0)]),
                ring(&[(40.0, 40.0), (40.0, 60.0), (60.0, 60.0), (60.0, 40.0)]),
            ],
        )
    }

    #[test]
    fn test_nested_hole_area_is_the_removed_union() {
        // Not 10000 - 6400 - 400: the rings overlap, so subtracting each in turn
        // double-counts. `contains_point` and `rasterize` have always agreed on
        // 3600; this is the value `area` must report too.
        assert!((super::super::measures::area(&nested_holes(), false) - 3600.0).abs() < 1e-9);
    }

    #[test]
    fn test_iou_nested_holes_identical() {
        let a = nested_holes();
        assert!((iou(&a, &a) - 1.0).abs() < 1e-9);
    }

    #[test]
    fn test_iou_nested_holes_vs_solid() {
        // The case the clamp hides: if the boolean op fills the inner ring while
        // `area` subtracts it, the intersection exceeds the smaller area and this
        // ratio comes out too high.
        let nested = nested_holes();
        let solid = square_contour(0.0, 0.0, 100.0);
        assert!(
            (iou(&nested, &solid) - 0.36).abs() < 1e-9,
            "got {}",
            iou(&nested, &solid)
        );
    }

    #[test]
    fn test_dice_nested_holes_vs_solid() {
        let nested = nested_holes();
        let solid = square_contour(0.0, 0.0, 100.0);
        // 2 * 3600 / (3600 + 10000)
        assert!((dice(&nested, &solid) - (7200.0 / 13600.0)).abs() < 1e-9);
    }

    #[test]
    fn test_hausdorff_empty_contour_is_infinite() {
        // Never a finite value, and never negative: `geo` folds with
        // `Bounded::min_value()`, which yields -f64::MAX for an empty coord set.
        let empty = Contour::new(Vec::new());
        let square = square_contour(0.0, 0.0, 10.0);

        assert_eq!(hausdorff_distance(&empty, &square), f64::INFINITY);
        assert_eq!(hausdorff_distance(&square, &empty), f64::INFINITY);
        assert_eq!(hausdorff_distance(&empty, &empty), f64::INFINITY);
    }

    #[test]
    fn test_iou_hole_winding_is_not_a_signal() {
        let cw_hole = holed_square(Winding::Clockwise);
        let ccw_hole = holed_square(Winding::CounterClockwise);
        assert!((iou(&cw_hole, &ccw_hole) - 1.0).abs() < 1e-9);
    }

    // --- Aggregates built on `iou` ---

    #[test]
    fn test_iou_matrix_matches_pairwise() {
        let a = vec![l_shape(0.0, 0.0), u_shape()];
        let b = vec![u_shape(), l_shape(50.0, 50.0)];
        let matrix = iou_matrix(&a, &b);
        for (i, ca) in a.iter().enumerate() {
            for (j, cb) in b.iter().enumerate() {
                assert!((matrix[i][j] - iou(ca, cb)).abs() < 1e-12);
            }
        }
    }

    // --- greedy_assign: the correspondence rule, over a bare matrix ---
    //
    // These go straight at the matrix rather than through contours. The rule
    // used to live in a private fn reachable only via a detection-shaped
    // wrapper, so none of the properties below had a test at all: the
    // tie-break and the ordering were entirely uncovered, and the threshold
    // bound was only ever exercised at 1.0 against 0.5.

    #[test]
    fn test_greedy_assign_visits_in_order() {
        // Two left elements contest one right element. Both clear the
        // threshold, so whoever is visited first takes it.
        let matrix = vec![vec![1.0], vec![0.6]];
        let first = greedy_assign(&matrix, 0.5, Some(&[0, 1]));
        assert_eq!(first.right_idx, vec![Some(0), None]);

        let reversed = greedy_assign(&matrix, 0.5, Some(&[1, 0]));
        assert_eq!(reversed.right_idx, vec![None, Some(0)]);
        // The worse overlap wins when it is visited first -- which is the
        // whole point of taking an order.
        assert_eq!(reversed.overlap, vec![0.0, 0.6]);
    }

    #[test]
    fn test_greedy_assign_defaults_to_natural_order() {
        let matrix = vec![vec![0.6], vec![1.0]];
        assert_eq!(
            greedy_assign(&matrix, 0.5, None).right_idx,
            greedy_assign(&matrix, 0.5, Some(&[0, 1])).right_idx
        );
    }

    #[test]
    fn test_greedy_assign_is_one_to_one() {
        // Three left elements, all over threshold against a single right one.
        let matrix = vec![vec![1.0], vec![0.9], vec![0.8]];
        let got = greedy_assign(&matrix, 0.5, None);
        assert_eq!(got.right_idx, vec![Some(0), None, None]);
        assert_eq!(got.right_idx.iter().filter(|r| r.is_some()).count(), 1);
    }

    #[test]
    fn test_greedy_assign_breaks_ties_to_the_smaller_right_index() {
        let matrix = vec![vec![0.5, 0.5]];
        assert_eq!(greedy_assign(&matrix, 0.25, None).right_idx, vec![Some(0)]);
    }

    #[test]
    fn test_greedy_assign_does_not_treat_a_near_tie_as_a_tie() {
        // One ULP apart is not a tie: the strictly larger overlap wins, even
        // though it sits at the higher index. The rule this replaced carried a
        // 1e-12 tie tolerance suggesting otherwise, but the arm was
        // unreachable under an ascending scan and never ran. Pinned so nobody
        // reintroduces the tolerance believing it was ever in force.
        let larger = 0.5_f64 + f64::EPSILON;
        assert!(larger > 0.5);
        let matrix = vec![vec![0.5, larger]];
        assert_eq!(greedy_assign(&matrix, 0.25, None).right_idx, vec![Some(1)]);
    }

    #[test]
    fn test_greedy_assign_threshold_is_inclusive() {
        let matrix = vec![vec![0.5]];
        assert_eq!(greedy_assign(&matrix, 0.5, None).right_idx, vec![Some(0)]);
        assert_eq!(
            greedy_assign(&matrix, 0.5 + 1e-9, None).right_idx,
            vec![None]
        );
    }

    #[test]
    fn test_greedy_assign_reports_an_unpaired_element_as_zero_overlap() {
        let matrix = vec![vec![0.1]];
        let got = greedy_assign(&matrix, 0.5, None);
        assert_eq!(got.right_idx, vec![None]);
        assert_eq!(got.overlap, vec![0.0]);
    }

    #[test]
    fn test_greedy_assign_handles_empty_sides() {
        // No left elements: the matrix has no rows.
        let empty: Vec<Vec<f64>> = Vec::new();
        let got = greedy_assign(&empty, 0.5, None);
        assert!(got.right_idx.is_empty() && got.overlap.is_empty());

        // No right elements: one empty row per left element, as `iou_matrix`
        // builds it.
        let no_right = vec![Vec::new(), Vec::new()];
        let got = greedy_assign(&no_right, 0.5, None);
        assert_eq!(got.right_idx, vec![None, None]);
        assert_eq!(got.overlap, vec![0.0, 0.0]);
    }

    #[test]
    fn test_greedy_assign_skips_out_of_range_order_entries() {
        let matrix = vec![vec![1.0]];
        assert_eq!(
            greedy_assign(&matrix, 0.5, Some(&[7, 0])).right_idx,
            vec![Some(0)]
        );
    }

    #[test]
    fn test_concave_shapes_correspond_to_themselves() {
        // Replaces the deleted detection-shaped test. Concave shapes are the
        // point: an intersection routine valid only for convex clips gets the
        // self-overlap wrong and the identity fails.
        let shapes = vec![l_shape(0.0, 0.0), u_shape(), l_shape(500.0, 500.0)];
        let got = greedy_assign(&iou_matrix(&shapes, &shapes), 0.5, None);
        assert_eq!(got.right_idx, vec![Some(0), Some(1), Some(2)]);
        for value in got.overlap {
            assert!((value - 1.0).abs() < 1e-9);
        }
    }

    // --- Dice shares the same intersection path ---

    #[test]
    fn test_dice_cw_identical() {
        let a = cw_square_contour(0.0, 0.0, 10.0);
        assert!((dice(&a, &a) - 1.0).abs() < 1e-9);
    }

    #[test]
    fn test_dice_l_shape_identical() {
        let a = l_shape(0.0, 0.0);
        assert!((dice(&a, &a) - 1.0).abs() < 1e-9);
    }

    #[test]
    fn test_dice_holed_identical() {
        let a = holed_square(Winding::Clockwise);
        assert!((dice(&a, &a) - 1.0).abs() < 1e-9);
    }

    #[test]
    fn test_dice_holed_vs_solid() {
        let holed = holed_square(Winding::Clockwise);
        let solid = square_contour(0.0, 0.0, 100.0);
        // 2 * 7500 / (7500 + 10000)
        assert!((dice(&holed, &solid) - (15000.0 / 17500.0)).abs() < 1e-9);
    }

    // --- Bounding boxes ---

    #[test]
    fn test_bbox_iou_identical() {
        let b = BoundingBox::new(10.0, 20.0, 30.0, 40.0);
        assert!((bbox_iou(&b, &b) - 1.0).abs() < 1e-9);
    }

    #[test]
    fn test_bbox_iou_partial() {
        let a = BoundingBox::new(0.0, 0.0, 10.0, 10.0);
        let b = BoundingBox::new(5.0, 5.0, 10.0, 10.0);
        assert!((bbox_iou(&a, &b) - 25.0 / 175.0).abs() < 1e-9);
    }

    #[test]
    fn test_bbox_iou_disjoint() {
        let a = BoundingBox::new(0.0, 0.0, 10.0, 10.0);
        let b = BoundingBox::new(20.0, 20.0, 10.0, 10.0);
        assert_eq!(bbox_iou(&a, &b), 0.0);
    }

    #[test]
    fn test_hausdorff_walks_hole_vertices() {
        // Same exterior, so an exterior-only measure calls these identical. The
        // hole is what distinguishes them: each of its corners is 25*sqrt(2) from
        // the nearest corner of the solid square, and every solid corner has an
        // exact match in the holed contour's exterior.
        for winding in [Winding::Clockwise, Winding::CounterClockwise] {
            let holed = holed_square(winding);
            let solid = square_contour(0.0, 0.0, 100.0);
            let expected = 25.0 * 2.0_f64.sqrt();

            assert!(
                (hausdorff_distance(&holed, &solid) - expected).abs() < 1e-9,
                "winding {winding:?} gave {}",
                hausdorff_distance(&holed, &solid)
            );
            // Symmetric: the max is taken over both directions.
            assert!((hausdorff_distance(&solid, &holed) - expected).abs() < 1e-9);
        }
    }

    #[test]
    fn test_hausdorff_identical_holed_contour_is_zero() {
        let a = holed_square(Winding::Clockwise);
        assert!(hausdorff_distance(&a, &a) < 1e-12);
    }

    #[test]
    fn test_hausdorff_identical() {
        let a = square_contour(0.0, 0.0, 10.0);
        let b = square_contour(0.0, 0.0, 10.0);
        let h = hausdorff_distance(&a, &b);
        assert!(h < 0.01);
    }

    #[test]
    fn test_hausdorff_translated() {
        let a = square_contour(0.0, 0.0, 10.0);
        let b = square_contour(5.0, 0.0, 10.0);
        let h = hausdorff_distance(&a, &b);
        assert!((h - 5.0).abs() < 0.01);
    }
}

#[cfg(test)]
mod boundary_distance_tests {
    use super::*;
    use crate::geometry::contour::{BoundingBox, Outline, Point};

    fn ring(points: &[(f64, f64)]) -> Outline {
        Outline::Closed(Contour::from_tuples(points))
    }

    fn square_with(per_side: usize) -> Outline {
        let step = 100.0 / per_side as f64;
        let side: Vec<f64> = (0..per_side).map(|i| i as f64 * step).collect();
        let mut pts = Vec::new();
        pts.extend(side.iter().map(|&s| (s, 0.0)));
        pts.extend(side.iter().map(|&s| (100.0, s)));
        pts.extend(side.iter().map(|&s| (100.0 - s, 100.0)));
        pts.extend(side.iter().map(|&s| (0.0, 100.0 - s)));
        ring(&pts)
    }

    #[test]
    fn one_outline_at_two_vertex_densities_is_at_distance_zero() {
        // Vertex-to-vertex Hausdorff calls these 50 apart; their boundaries
        // coincide, which is what a point-to-edge measure must report.
        let d = boundary_distances(&square_with(1), &square_with(100), None, None).unwrap();
        assert!(d.hd < 1e-9 && d.hd95 < 1e-9 && d.assd < 1e-9, "{d:?}");
    }

    #[test]
    fn a_uniform_offset_is_measured_exactly() {
        let inner = ring(&[(1.0, 1.0), (9.0, 1.0), (9.0, 9.0), (1.0, 9.0)]);
        let outer = ring(&[(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)]);
        let d = boundary_distances(&inner, &outer, Some(0.5), None).unwrap();
        assert!((d.mean_a_to_b - 1.0).abs() < 1e-12, "{d:?}");
        assert!((d.hd - 2f64.sqrt()).abs() < 1e-12, "{d:?}"); // outer corners
        assert!(d.mean_b_to_a > 1.0 && d.assd > 1.0);
    }

    #[test]
    fn densifying_finds_an_edge_its_vertices_miss() {
        // Every corner of the square lies on the notched outline, but the
        // middle of its bottom edge is away from the notch's flanks.
        let square = ring(&[(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)]);
        let notched = ring(&[
            (0.0, 0.0),
            (4.0, 0.0),
            (5.0, 3.0),
            (6.0, 0.0),
            (10.0, 0.0),
            (10.0, 10.0),
            (0.0, 10.0),
        ]);
        let sparse = boundary_distances(&square, &notched, None, None).unwrap();
        assert_eq!(sparse.mean_a_to_b, 0.0);
        let dense = boundary_distances(&square, &notched, Some(0.5), None).unwrap();
        assert!(dense.mean_a_to_b > 0.0, "{dense:?}");
    }

    #[test]
    fn an_open_polyline_is_sampled_without_a_closing_edge() {
        let line = Outline::Open(vec![Point::new(0.0, 0.0), Point::new(10.0, 0.0)]);
        let square = ring(&[(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)]);
        let d = boundary_distances(&line, &square, Some(1.0), None).unwrap();
        assert_eq!(d.mean_a_to_b, 0.0);
        assert!((d.hd - 10.0).abs() < 1e-12, "{d:?}"); // the far side of the square
    }

    #[test]
    fn hd95_is_the_larger_directed_95th_percentile() {
        let a = Outline::Open((0..=100).map(|i| Point::new(i as f64, 0.0)).collect());
        let b = Outline::Open(vec![Point::new(0.0, 0.0), Point::new(0.0, 1.0)]);
        let d = boundary_distances(&a, &b, None, None).unwrap();
        // a -> b distances are 0..=100 (minus 0's point): 95th percentile is 95.
        assert!((d.hd95 - 95.0).abs() < 1e-9, "{d:?}");
        assert!((d.hd - 100.0).abs() < 1e-9);
    }

    #[test]
    fn an_empty_side_has_no_distances() {
        assert!(boundary_distances(&ring(&[]), &square_with(1), None, None).is_none());
    }

    /// The issue's case: a region filling x 0..50, y 20..80 of a 100 x 100
    /// image runs up the left image edge; its annotation is the same outline
    /// without that side. Only the frame disagrees, so with the frame every
    /// distance is 0 — and without it the frame side is measured as error.
    #[test]
    fn boundary_on_the_frame_is_not_boundary() {
        let region = ring(&[(0.0, 20.0), (50.0, 20.0), (50.0, 80.0), (0.0, 80.0)]);
        let annotation = Outline::Open(vec![
            Point::new(0.0, 20.0),
            Point::new(50.0, 20.0),
            Point::new(50.0, 80.0),
            Point::new(0.0, 80.0),
        ]);
        let frame = BoundingBox::new(0.0, 0.0, 100.0, 100.0);
        let without = boundary_distances(&region, &annotation, Some(1.0), None).unwrap();
        assert!(without.hd > 29.0, "{without:?}");
        let with = boundary_distances(&region, &annotation, Some(1.0), Some(&frame)).unwrap();
        for v in [
            with.mean_a_to_b,
            with.mean_b_to_a,
            with.assd,
            with.hd,
            with.hd95,
        ] {
            assert!(v < 1e-12, "{with:?}");
        }
    }

    /// The frame chooses which samples are measured, not what they are
    /// measured to: a sample just inside the frame is measured to the other
    /// side's whole boundary, frame side included. Removing the target's frame
    /// side instead sent this probe across the region (30, not 1) — a spike
    /// for every annotation drawn a hair inside the image edge.
    #[test]
    fn a_sample_inside_the_frame_is_measured_to_the_whole_target() {
        let region = ring(&[(0.0, 20.0), (50.0, 20.0), (50.0, 80.0), (0.0, 80.0)]);
        // One point 1 px inside the left edge, halfway down the frame side.
        let probe = Outline::Open(vec![Point::new(1.0, 50.0)]);
        let frame = BoundingBox::new(0.0, 0.0, 100.0, 100.0);
        let d = boundary_distances(&probe, &region, None, Some(&frame)).unwrap();
        assert!((d.mean_a_to_b - 1.0).abs() < 1e-12, "{d:?}");
    }

    /// Distances are continuous as boundary approaches the frame: an
    /// annotation ε inside the edge, against a region cut by it, is ε away
    /// in both directions — not 0 on the frame and ~30 just off it.
    #[test]
    fn distances_are_continuous_at_the_frame() {
        let region = ring(&[(0.0, 20.0), (50.0, 20.0), (50.0, 80.0), (0.0, 80.0)]);
        let frame = BoundingBox::new(0.0, 0.0, 100.0, 100.0);
        for eps in [1e-3, 0.5, 1.0] {
            let annotation = ring(&[(eps, 20.0), (50.0, 20.0), (50.0, 80.0), (eps, 80.0)]);
            let d = boundary_distances(&region, &annotation, Some(1.0), Some(&frame)).unwrap();
            assert!(d.hd <= eps + 1e-12, "eps={eps}: {d:?}");
            assert!(d.mean_b_to_a <= eps + 1e-12, "eps={eps}: {d:?}");
        }
    }

    /// An inset frame moves which samples are measured, never what they are
    /// measured to: GT 1.5 px from a region cut at x = 0, with the frame inset
    /// 1 px, is 1.5 away — not measured across the region.
    #[test]
    fn an_inset_frame_does_not_remove_the_target() {
        let region = ring(&[(0.0, 20.0), (50.0, 20.0), (50.0, 80.0), (0.0, 80.0)]);
        let annotation = ring(&[(1.5, 20.0), (50.0, 20.0), (50.0, 80.0), (1.5, 80.0)]);
        let inset = BoundingBox::new(1.0, 1.0, 98.0, 98.0);
        let d = boundary_distances(&region, &annotation, Some(1.0), Some(&inset)).unwrap();
        assert!((d.hd - 1.5).abs() < 1e-12, "{d:?}");
    }

    /// An inset frame is the tolerance: boundary within 1 px of the image
    /// edge is dropped by insetting the frame 1 px.
    #[test]
    fn an_inset_frame_drops_boundary_near_the_edge() {
        let near = ring(&[(0.5, 20.0), (50.0, 20.0), (50.0, 80.0), (0.5, 80.0)]);
        let annotation = Outline::Open(vec![
            Point::new(0.5, 20.0),
            Point::new(50.0, 20.0),
            Point::new(50.0, 80.0),
            Point::new(0.5, 80.0),
        ]);
        let inset = BoundingBox::new(1.0, 1.0, 98.0, 98.0);
        let d = boundary_distances(&near, &annotation, Some(1.0), Some(&inset)).unwrap();
        assert!(d.hd < 1e-12, "{d:?}");
    }

    /// A set is measured as the union of its outlines: every sample of one
    /// side to the nearest edge of *any* outline of the other.
    #[test]
    fn sets_are_measured_as_unions() {
        let a = ring(&[(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)]);
        let b = ring(&[(50.0, 0.0), (60.0, 0.0), (60.0, 10.0), (50.0, 10.0)]);
        let both = [a.clone(), b];
        let same = boundary_distances_sets(&both, &both, Some(1.0), None).unwrap();
        assert!(same.hd < 1e-12, "{same:?}");
        // {a, b} against {a}: b's boundary is 40-50 from a's, a's is on a.
        let d = boundary_distances_sets(&both, std::slice::from_ref(&a), Some(1.0), None).unwrap();
        assert!((d.hd - 50.0).abs() < 1e-12, "{d:?}");
        assert!(d.mean_b_to_a < 1e-12, "{d:?}");
    }

    #[test]
    fn a_set_of_one_is_its_contour() {
        let a = square_with(3);
        let b = ring(&[(1.0, 1.0), (9.0, 1.0), (9.0, 9.0), (1.0, 9.0)]);
        let one = boundary_distances_sets(
            std::slice::from_ref(&a),
            std::slice::from_ref(&b),
            Some(0.5),
            None,
        )
        .unwrap();
        let single = boundary_distances(&a, &b, Some(0.5), None).unwrap();
        assert_eq!(one, single);
    }

    #[test]
    fn an_empty_set_has_no_boundary() {
        assert!(boundary_distances_sets(&[], &[square_with(1)], None, None).is_none());
        assert!(boundary_distances_sets(&[square_with(1)], &[], None, None).is_none());
    }

    /// Nothing left inside the frame is nothing to measure.
    #[test]
    fn an_outline_wholly_on_the_frame_has_no_distances() {
        let edge = Outline::Open(vec![Point::new(0.0, 0.0), Point::new(0.0, 100.0)]);
        let frame = BoundingBox::new(0.0, 0.0, 100.0, 100.0);
        assert!(boundary_distances(&edge, &square_with(1), Some(1.0), Some(&frame)).is_none());
    }
}

#[cfg(test)]
mod coverage_tests {
    use super::*;
    use crate::geometry::contour::{Outline, Point};

    fn region(points: &[(f64, f64)]) -> Outline {
        Outline::Closed(Contour::from_tuples(points))
    }

    fn line(points: &[(f64, f64)]) -> Outline {
        Outline::Open(points.iter().map(|&(x, y)| Point::new(x, y)).collect())
    }

    fn square() -> Outline {
        region(&[(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)])
    }

    #[test]
    fn a_line_inside_a_region_is_fully_covered() {
        let gt = line(&[(2.0, 5.0), (8.0, 5.0)]);
        assert_eq!(coverage(&gt, &square(), 0.0, Some(1.0)), 1.0);
    }

    #[test]
    fn a_line_half_outside_is_half_covered() {
        // Samples at x = 5, 6, ..., 15 (11 points): 5..=10 lie in or on the
        // square, 11..=15 do not.
        let gt = line(&[(5.0, 5.0), (15.0, 5.0)]);
        let c = coverage(&gt, &square(), 0.0, Some(1.0));
        assert!((c - 6.0 / 11.0).abs() < 1e-12, "{c}");
    }

    #[test]
    fn the_tolerance_is_inclusive() {
        // Every sample of the line sits exactly 2 outside the square's right edge.
        let gt = line(&[(12.0, 2.0), (12.0, 8.0)]);
        assert_eq!(coverage(&gt, &square(), 2.0, Some(1.0)), 1.0);
        assert_eq!(coverage(&gt, &square(), 1.999, Some(1.0)), 0.0);
    }

    #[test]
    fn an_open_candidate_covers_by_distance_only() {
        // A polyline candidate bounds no region: only its tolerance band counts.
        let gt = line(&[(0.0, 0.0), (10.0, 0.0)]);
        let cand = line(&[(0.0, 1.0), (5.0, 1.0)]);
        let c = coverage(&gt, &cand, 1.0, Some(1.0));
        assert!((c - 6.0 / 11.0).abs() < 1e-12, "{c}");
    }

    #[test]
    fn the_matrix_is_candidates_by_targets() {
        let gts = [
            line(&[(2.0, 5.0), (8.0, 5.0)]),
            line(&[(50.0, 50.0), (60.0, 50.0)]),
        ];
        let cands = [square()];
        let m = coverage_matrix(&cands, &gts, 0.0, Some(1.0));
        assert_eq!(m, vec![vec![1.0, 0.0]]);
    }

    #[test]
    fn an_empty_target_is_not_covered() {
        assert_eq!(coverage(&line(&[]), &square(), 1.0, None), 0.0);
    }
}

#[cfg(test)]
mod duplicate_tests {
    use super::*;

    #[test]
    fn a_second_hit_on_a_claimed_target_is_a_duplicate() {
        // Both candidates clear the threshold against target 0; the first
        // claims it, the second is left unmatched as a duplicate. The third
        // misses everything and is a plain miss.
        let m = vec![vec![0.9, 0.0], vec![0.8, 0.1], vec![0.2, 0.3]];
        let c = greedy_assign(&m, 0.5, None);
        assert_eq!(c.right_idx, vec![Some(0), None, None]);
        assert_eq!(c.duplicate, vec![false, true, false]);
    }

    #[test]
    fn a_candidate_that_takes_another_target_is_not_a_duplicate() {
        let m = vec![vec![0.9, 0.0], vec![0.8, 0.6]];
        let c = greedy_assign(&m, 0.5, None);
        assert_eq!(c.right_idx, vec![Some(0), Some(1)]);
        assert_eq!(c.duplicate, vec![false, false]);
    }

    #[test]
    fn duplicates_follow_the_visit_order() {
        let m = vec![vec![0.9], vec![0.8]];
        let c = greedy_assign(&m, 0.5, Some(&[1, 0]));
        assert_eq!(c.right_idx, vec![None, Some(0)]);
        assert_eq!(c.duplicate, vec![true, false]);
    }
}

#[cfg(test)]
mod nms_tests {
    use super::*;

    #[test]
    fn overlapping_lower_scores_are_suppressed_and_the_rest_kept_by_score() {
        let boxes = [
            BoundingBox::new(0.0, 0.0, 10.0, 10.0), // 0: kept, top score
            BoundingBox::new(1.0, 1.0, 10.0, 10.0), // 1: IoU 0.68 with 0
            BoundingBox::new(50.0, 50.0, 5.0, 5.0), // 2: alone
            BoundingBox::new(5.0, 0.0, 10.0, 10.0), // 3: IoU 1/3 with 0
        ];
        let scores = [0.9, 0.8, 0.3, 0.7];
        assert_eq!(bbox_nms(&boxes, &scores, 0.5), vec![0, 3, 2]);
        assert_eq!(bbox_nms(&boxes, &scores, 0.3), vec![0, 2]);
        // At the threshold exactly, a box is kept: only IoU above it suppresses.
        let third = bbox_iou(&boxes[0], &boxes[3]);
        assert_eq!(bbox_nms(&boxes, &scores, third), vec![0, 3, 2]);
    }

    #[test]
    fn equal_scores_are_visited_by_index_and_nothing_in_gives_nothing() {
        let same = [BoundingBox::new(0.0, 0.0, 4.0, 4.0); 3];
        assert_eq!(bbox_nms(&same, &[0.5, 0.5, 0.5], 0.5), vec![0]);
        assert!(bbox_nms(&[], &[], 0.5).is_empty());
    }
}
