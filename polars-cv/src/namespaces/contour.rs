//! Contour plugin functions for polars-cv.
//!
//! This module provides Polars expression functions for contour geometry operations,
//! including measures (area, perimeter), predicates (is_convex, contains_point),
//! transforms (translate, scale, simplify), and pairwise comparisons (IoU, Dice).

use polars::prelude::*;

use crate::namespaces::schema::contour_struct_dtype;
use pyo3_polars::derive::polars_expr;

// Import geometry operations from view-buffer
use view_buffer::geometry::{
    contour::{BoundingBox, Contour, Outline, Winding},
    label::score_contours_on_buffer,
    measures, pairwise, predicates, transforms,
};

// `contour_accessor!` is `#[macro_export]`ed, so it lives at the crate root
// regardless of module order; importing it by name avoids depending on
// `arity` being declared before `contour` in `namespaces/mod.rs`.
use crate::catalog::{ColumnRef, Param};
use crate::contour_accessor;
use crate::namespaces::accessor::Form;
use crate::namespaces::arity::{elementwise_field, Arity, ContourOutput};
use crate::namespaces::columns::{BBoxColumn, ContourColumn, PointColumn};
use crate::namespaces::fns::{BBoxFn, ContourFn};
use crate::namespaces::params::{check_range, parsed_as_another, GeomKwargs, GeomParams};
use view_buffer::mode::Wire;

// ============================================================================
// Contour Serialization Helpers
// ============================================================================

/// Convert a Contour to a Polars AnyValue matching CONTOUR_SCHEMA.
///
/// The schema is:
/// - exterior: List[{x: Float64, y: Float64}]
/// - holes: List[List[{x: Float64, y: Float64}]] — the sole carrier of hole-ness;
///   ring winding is never interpreted as a hole signal
/// - is_closed: Boolean — `true`: a [`Contour`] is always a closed region (an
///   open polyline is an `Outline::Open`, written by `contour_array`).
///
/// Test-only: production contour columns are built straight into Arrow by
/// `namespaces::schema::contour_array`. This per-value construction stays as
/// the independent oracle the equivalence tests compare that builder against.
#[cfg(test)]
pub fn contour_to_anyvalue(contour: &view_buffer::geometry::contour::Contour) -> AnyValue<'static> {
    use crate::namespaces::schema::{point_anyvalue, point_struct_dtype};
    // Build exterior points as list of structs
    let exterior_points: Vec<AnyValue> = contour
        .exterior
        .iter()
        .map(|p| point_anyvalue(p.x, p.y))
        .collect();

    // Build holes as list of list of structs
    let holes_list: Vec<AnyValue> = contour
        .holes
        .iter()
        .map(|hole| {
            let hole_points: Vec<AnyValue> =
                hole.iter().map(|p| point_anyvalue(p.x, p.y)).collect();
            // Create a Series from hole points for the inner list
            let point_schema = point_struct_dtype();
            let hole_series = Series::from_any_values_and_dtype(
                PlSmallStr::from_static("hole"),
                &hole_points,
                &point_schema,
                false,
            )
            .unwrap_or_else(|_| Series::new_empty(PlSmallStr::from_static("hole"), &point_schema));
            AnyValue::List(hole_series)
        })
        .collect();

    // Build the exterior series
    let point_schema = point_struct_dtype();
    let exterior_series = Series::from_any_values_and_dtype(
        PlSmallStr::from_static("exterior"),
        &exterior_points,
        &point_schema,
        false,
    )
    .unwrap_or_else(|_| Series::new_empty(PlSmallStr::from_static("exterior"), &point_schema));

    // Build the holes series (list of lists)
    let hole_list_schema = DataType::List(Box::new(point_schema.clone()));
    let holes_series = Series::from_any_values_and_dtype(
        PlSmallStr::from_static("holes"),
        &holes_list,
        &hole_list_schema,
        false,
    )
    .unwrap_or_else(|_| Series::new_empty(PlSmallStr::from_static("holes"), &hole_list_schema));

    // Create the outer contour struct. The field layout is declared once in
    // `namespaces::schema::contour_fields`; this reads it rather than re-spelling it.
    AnyValue::StructOwned(Box::new((
        vec![
            AnyValue::List(exterior_series),
            AnyValue::List(holes_series),
            AnyValue::Boolean(true), // a `Contour` is a closed region
        ],
        crate::namespaces::schema::contour_fields(),
    )))
}

/// An N x M matrix, one row per left member and one entry per right member;
/// a null member's row, or column, is null.
fn matrix_anyvalue(matrix: &[Option<Vec<Option<f64>>>]) -> PolarsResult<AnyValue<'static>> {
    let rows: Vec<AnyValue> = matrix
        .iter()
        .map(|row| match row {
            None => AnyValue::Null,
            Some(row) => AnyValue::List(
                Float64Chunked::from_iter_options(
                    PlSmallStr::from_static("iou_row"),
                    row.iter().copied(),
                )
                .into_series(),
            ),
        })
        .collect();
    let inner_dtype = DataType::List(Box::new(DataType::Float64));
    let row_series = Series::from_any_values_and_dtype(
        PlSmallStr::from_static("iou_rows"),
        &rows,
        &inner_dtype,
        false,
    )?;
    Ok(AnyValue::List(row_series))
}

fn build_pairwise_matrix_series(
    name: PlSmallStr,
    rows: Vec<AnyValue<'static>>,
) -> PolarsResult<Series> {
    let dtype = DataType::List(Box::new(DataType::List(Box::new(DataType::Float64))));
    Series::from_any_values_and_dtype(name, &rows, &dtype, true)
}

fn pairwise_iou_output_type(input_fields: &[Field]) -> PolarsResult<Field> {
    let name = input_fields
        .first()
        .map(|f| f.name().clone())
        .unwrap_or_else(|| PlSmallStr::from_static("pairwise_iou"));
    Ok(Field::new(
        name,
        DataType::List(Box::new(DataType::List(Box::new(DataType::Float64)))),
    ))
}

fn optional_u32_list_anyvalue(values: &[Option<u32>], name: PlSmallStr) -> AnyValue<'static> {
    let series = UInt32Chunked::from_iter_options(name, values.iter().copied()).into_series();
    AnyValue::List(series)
}

/// The `{right_idx, overlap}` struct a correspondence result publishes.
///
/// Declared once, and read by both the output-type function and the row
/// builder below. What this replaced spelled its schema out three times per
/// entry point — six copies between the two — which is precisely how the
/// dtype a query planned against and the value it produced were free to
/// drift apart.
fn correspondence_fields() -> Vec<Field> {
    vec![
        Field::new(
            PlSmallStr::from_static("right_idx"),
            DataType::List(Box::new(DataType::UInt32)),
        ),
        Field::new(
            PlSmallStr::from_static("overlap"),
            DataType::List(Box::new(DataType::Float64)),
        ),
        Field::new(
            PlSmallStr::from_static("duplicate"),
            DataType::List(Box::new(DataType::Boolean)),
        ),
    ]
}

fn correspondence_output_type(input_fields: &[Field]) -> PolarsResult<Field> {
    let name = input_fields
        .first()
        .map(|f| f.name().clone())
        .unwrap_or_else(|| PlSmallStr::from_static("correspond"));
    Ok(Field::new(name, DataType::Struct(correspondence_fields())))
}

/// A row's correspondence, one entry per left member as stored. `result` is
/// over the present members (`left_at[k]` is where present left member `k`
/// sits, `right_at` likewise for the right indices it returns); a null left
/// member's entries are null.
fn correspondence_anyvalue(
    result: &pairwise::Correspondence,
    (left_at, n_left): (&[usize], usize),
    right_at: &[usize],
) -> AnyValue<'static> {
    let mut right = vec![None; n_left];
    let mut overlap = vec![None; n_left];
    let mut duplicate = vec![None; n_left];
    for (k, &at) in left_at.iter().enumerate() {
        right[at] = Some(result.right_idx[k].map(|j| right_at[j] as u32));
        overlap[at] = Some(result.overlap[k]);
        duplicate[at] = Some(result.duplicate[k]);
    }
    let right: Vec<Option<u32>> = right.into_iter().map(Option::flatten).collect();
    AnyValue::StructOwned(Box::new((
        vec![
            optional_u32_list_anyvalue(&right, PlSmallStr::from_static("right_idx")),
            AnyValue::List(
                Float64Chunked::from_iter_options(
                    PlSmallStr::from_static("overlap"),
                    overlap.into_iter(),
                )
                .into_series(),
            ),
            AnyValue::List(
                BooleanChunked::from_iter_options(
                    PlSmallStr::from_static("duplicate"),
                    duplicate.into_iter(),
                )
                .into_series(),
            ),
        ],
        correspondence_fields(),
    )))
}

/// A set's present members, and where each sits in the set as stored: the
/// index-returning functions (correspondence, pairwise IoU) compute over the
/// first and report positions in the second, so a null member keeps its
/// place and every index means the member it names.
fn compact<T>(members: Vec<Option<T>>) -> (Vec<T>, Vec<usize>, usize) {
    let n = members.len();
    let (at, present): (Vec<usize>, Vec<T>) = members
        .into_iter()
        .enumerate()
        .filter_map(|(k, m)| m.map(|m| (k, m)))
        .unzip();
    (present, at, n)
}

/// Parse a per-row walk order: a permutation of `0..n_left`.
///
/// Strict on purpose. A short, long, duplicated or out-of-range order is a
/// caller mistake that would otherwise show up as elements silently never
/// visited — the class of quiet degradation this codebase rejects — so it
/// fails here, naming the row.
fn parse_order_list(value: &AnyValue, n_left: usize) -> PolarsResult<Vec<usize>> {
    let AnyValue::List(series) = value else {
        return Err(crate::namespaces::params::column_error(format!(
            "Expected List[UInt32] for order, got {value:?}"
        )));
    };
    if series.len() != n_left {
        polars_bail!(ComputeError:
            "order length ({}) must match the number of left elements ({})",
            series.len(), n_left
        );
    }
    let mut order = Vec::with_capacity(series.len());
    let mut seen = vec![false; n_left];
    for i in 0..series.len() {
        let item = series.get(i)?;
        let index = item.try_extract::<u32>().map_err(|_| {
            polars_err!(ComputeError:
                "order must contain non-negative integers, found {:?}", item)
        })? as usize;
        if index >= n_left {
            polars_bail!(ComputeError:
                "order entry {} is out of range for {} left elements",
                index, n_left
            );
        }
        if std::mem::replace(&mut seen[index], true) {
            polars_bail!(ComputeError:
                "order repeats entry {}; it must be a permutation", index
            );
        }
        order.push(index);
    }
    Ok(order)
}

/// Drive one correspondence entry point over its rows.
///
/// The contour and bbox accessors differ only in how a row's two sides are read
/// (`sides`: `None` for a null side) and how its overlap matrix is built, so
/// those are the two parameters; everything else —
/// the null handling, the per-row threshold, the order, the output struct —
/// is shared. The two functions this replaced were near-verbatim duplicates.
type Sides<T> = (Option<Vec<Option<T>>>, Option<Vec<Option<T>>>);

fn correspond_rows<T>(
    inputs: &[Series],
    params: &GeomParams,
    (threshold, order): (&Param<f64>, &Option<ColumnRef>),
    sides: impl Fn(usize) -> PolarsResult<Sides<T>> + Sync,
    build_matrix: impl Fn(&GeomParams, usize, &[T], &[T]) -> PolarsResult<Vec<Vec<f64>>> + Sync,
) -> PolarsResult<Series> {
    // `order` is read through its reference: it is optional, so nothing here
    // may read a fixed position.
    let rows = params.map_rows(inputs[0].len(), |params, i| {
        let (Some(left), Some(right)) = sides(i)? else {
            return Ok(None);
        };
        let (left, left_at, n_left) = compact(left);
        let (right, right_at, _) = compact(right);
        // Per-row parameters cannot be range-checked once per batch, so the
        // check names the offending row. A null `threshold` under
        // `on_null="null"` nulls this row instead (`map_rows`).
        let threshold = params.value(threshold, i)?;
        check_range("threshold", threshold, 0.0, 1.0)?;
        // The order is over the set as stored; a null member has no turn.
        let order = match order {
            Some(column) => {
                let value = params.operand_value(column, i)?;
                if value.is_null() {
                    None
                } else {
                    let mut to_present = vec![None; n_left];
                    for (k, &at) in left_at.iter().enumerate() {
                        to_present[at] = Some(k);
                    }
                    Some(
                        parse_order_list(&value, n_left)?
                            .into_iter()
                            .filter_map(|at| to_present[at])
                            .collect::<Vec<_>>(),
                    )
                }
            }
            None => None,
        };
        let matrix = build_matrix(params, i, &left, &right)?;
        let result = pairwise::greedy_assign(&matrix, threshold, order.as_deref());
        Ok(Some(correspondence_anyvalue(
            &result,
            (&left_at, n_left),
            &right_at,
        )))
    })?;
    let rows: Vec<AnyValue> = rows
        .into_iter()
        .map(|r| r.unwrap_or(AnyValue::Null))
        .collect();
    let dtype = DataType::Struct(correspondence_fields());
    Series::from_any_values_and_dtype(inputs[0].name().clone(), &rows, &dtype, true)
}

/// Drive one pairwise-IoU entry point over its rows: the contour and bbox
/// forms differ only in how a row's two sides are read and how the matrix is
/// built.
fn pairwise_rows<T>(
    inputs: &[Series],
    params: &GeomParams,
    sides: impl Fn(usize) -> PolarsResult<Sides<T>> + Sync,
    build_matrix: impl Fn(&[T], &[T]) -> Vec<Vec<f64>> + Sync,
) -> PolarsResult<Series> {
    let rows = params.map_rows(inputs[0].len(), |_, i| {
        let (Some(left), Some(right)) = sides(i)? else {
            return Ok(None);
        };
        let (left, left_at, n_left) = compact(left);
        let (right, right_at, n_right) = compact(right);
        let present = build_matrix(&left, &right);
        // Back to the sets as stored: a null member's row (or column) is null.
        let mut matrix = vec![None; n_left];
        for (k, &at) in left_at.iter().enumerate() {
            let mut row = vec![None; n_right];
            for (j, &right_at) in right_at.iter().enumerate() {
                row[right_at] = Some(present[k][j]);
            }
            matrix[at] = Some(row);
        }
        matrix_anyvalue(&matrix).map(Some)
    })?;
    let rows: Vec<AnyValue> = rows
        .into_iter()
        .map(|r| r.unwrap_or(AnyValue::Null))
        .collect();
    build_pairwise_matrix_series(inputs[0].name().clone(), rows)
}

fn label_reduce_output_type(input_fields: &[Field]) -> PolarsResult<Field> {
    let name = input_fields
        .first()
        .map(|f| f.name().clone())
        .unwrap_or_else(|| PlSmallStr::from_static("label_reduce"));
    Ok(Field::new(
        name,
        DataType::List(Box::new(DataType::Float64)),
    ))
}

// ============================================================================
// Contour Plugin Functions - Pipeline ops
// ============================================================================

// Each runs the pipeline step it is (`namespaces::accessor`): resolved and checked
// per row, executed by the executor's own dispatch, presented per member.
crate::op_accessors! {
    op fn contour_area / contour_area_output_type => "area", Form::Number;
    op fn contour_perimeter / contour_perimeter_output_type => "perimeter", Form::Number;
    op fn contour_centroid / contour_centroid_output_type => "centroid", Form::Point;
    op fn contour_bounding_box / contour_bounding_box_output_type => "bounding_box", Form::BBox;
    op fn contour_convex_hull / contour_convex_hull_output_type => "convex_hull", Form::Contour;
    op fn contour_translate / contour_translate_output_type => "translate", Form::Contour;
    op fn contour_scale / contour_scale_output_type => "scale", Form::Contour;
    op fn contour_simplify / contour_simplify_output_type => "simplify", Form::Contour;
    op fn contour_largest / contour_largest_output_type => "largest", Form::Set;
    op fn contour_boundary / contour_boundary_output_type => "boundary", Form::Set;
    op fn contour_close / contour_close_output_type => "close", Form::Contour;
    op fn contour_offset / contour_offset_output_type => "offset", Form::Set;
    op fn contour_union_all / contour_union_all_output_type => "union_all", Form::Set;
    op fn contour_smooth / contour_smooth_output_type => "smooth", Form::Contour;
    op fn contour_densify / contour_densify_output_type => "densify", Form::Contour;
    op fn contour_stroke / contour_stroke_output_type => "stroke", Form::Set;
}

// ============================================================================
// Contour Plugin Functions - Measures
// ============================================================================

contour_accessor! {
    /// Compute winding direction.
    map fn contour_winding / contour_winding_output_type -> DataType::String;
    reads Contour;
    parse ContourFn::Winding;
    |contour, _params, _row| Ok(AnyValue::StringOwned(
        match measures::contour_winding(contour) {
            Winding::CounterClockwise => "ccw",
            Winding::Clockwise => "cw",
        }
        .into(),
    ))
}

// ============================================================================
// Contour Plugin Functions - Predicates
// ============================================================================

contour_accessor! {
    /// Check if contour is convex.
    map fn contour_is_convex / contour_is_convex_output_type -> DataType::Boolean;
    reads Contour;
    parse ContourFn::IsConvex;
    |contour, _params, _row| Ok(AnyValue::Boolean(predicates::contour_is_convex(contour)))
}

/// Declared type of `contour_contains_point`: one bool per contour.
fn contour_contains_point_output_type(input_fields: &[Field]) -> PolarsResult<Field> {
    elementwise_field(input_fields, "contour_contains_point", DataType::Boolean)
}

/// Check if contour contains a specific point.
///
/// The one accessor with its own row loop. Its second operand is a *point*, not
/// a contour, so neither the `map` arm (one operand) nor the `zip` arm (two
/// contour operands, broadcast) describes it: the arity comes from the contour
/// column alone, while a null point nulls the whole row the way `zip_contours`
/// does rather than each element.
///
/// It still reads the arity through [`Arity::of`] and wraps through
/// [`elementwise_field`] / [`ContourOutput`], so the *decision* and the *wrapping*
/// stay single-authority — only the loop is local.
#[polars_expr(output_type_func=contour_contains_point_output_type)]
fn contour_contains_point(inputs: &[Series], kwargs: GeomKwargs) -> PolarsResult<Series> {
    const NAME: &str = "contour_contains_point";
    let (op, params) = GeomParams::parse::<ContourFn<Wire>>(inputs, kwargs, NAME)?;
    let ContourFn::ContainsPoint { point } = &op else {
        return Err(parsed_as_another(NAME));
    };
    let contours = ContourColumn::new(&inputs[0]);
    let points = PointColumn::new(params.column(point));
    let rows = params.map_rows(inputs[0].len(), |_, i| {
        let Some(p) = points.get(i)? else {
            return Ok(None);
        };
        let Some(row) = contours.row(i)? else {
            return Ok(None);
        };
        // Member-wise: a null contour's answer is null, in its place.
        Ok(Some(
            row.iter()
                .map(|c| {
                    c.as_ref()
                        .map(|c| AnyValue::Boolean(predicates::contains_point(c, p.x, p.y)))
                })
                .collect(),
        ))
    })?;
    AnyValue::column(
        inputs[0].name().clone(),
        rows,
        contours.arity(),
        &DataType::Boolean,
    )
}

// ============================================================================
// Contour Plugin Functions - Pairwise Comparisons
// ============================================================================

/// Compute full pairwise IoU matrix between two contour sets.
#[polars_expr(output_type_func=pairwise_iou_output_type)]
fn contour_pairwise_iou(inputs: &[Series], kwargs: GeomKwargs) -> PolarsResult<Series> {
    const NAME: &str = "contour_pairwise_iou";
    let (op, params) = GeomParams::parse::<ContourFn<Wire>>(inputs, kwargs, NAME)?;
    let ContourFn::PairwiseIou { other } = &op else {
        return Err(parsed_as_another(NAME));
    };
    let (preds, gts) = (
        ContourColumn::new(&inputs[0]),
        ContourColumn::new(params.column(other)),
    );
    pairwise_rows(
        inputs,
        &params,
        |i| Ok((preds.row(i)?, gts.row(i)?)),
        pairwise::iou_matrix,
    )
}

fn contour_single_output_type(input_fields: &[Field]) -> PolarsResult<Field> {
    let input = input_fields
        .first()
        .ok_or_else(|| polars_err!(ComputeError: "contour_single takes a contour column"))?;
    Ok(Field::new(input.name().clone(), contour_struct_dtype()))
}

/// The one contour of each row's set; any other count fails the query.
///
/// A single-contour column is a set of one, so it passes through unchanged.
#[polars_expr(output_type_func=contour_single_output_type)]
fn contour_single(inputs: &[Series], kwargs: GeomKwargs) -> PolarsResult<Series> {
    const NAME: &str = "contour_single";
    let (op, params) = GeomParams::parse::<ContourFn<Wire>>(inputs, kwargs, NAME)?;
    let ContourFn::Single { label } = &op else {
        return Err(parsed_as_another(NAME));
    };
    let contours = ContourColumn::new(&inputs[0]);
    let labels = params.column(label).cast(&DataType::String)?;
    let labels = labels.str()?;
    let label_of = |i: usize| {
        let at = if labels.len() == 1 { 0 } else { i };
        labels
            .get(at)
            .map_or_else(|| "a null label".to_string(), |l| format!("'{l}'"))
    };
    let rows = params.map_rows(inputs[0].len(), |_, i| {
        let Some(row) = contours.outlines(i)? else {
            return Ok(None);
        };
        if row.len() != 1 {
            polars_bail!(ComputeError:
                "{}: {} holds {} contours, not one", NAME, label_of(i), row.len());
        }
        Ok(Some(row))
    })?;
    Outline::column(
        inputs[0].name().clone(),
        rows,
        Arity::Single,
        &contour_struct_dtype(),
    )
}

/// One-to-one correspondence between two contour sets by overlap.
///
/// Generic by construction: it knows about contours and overlap, and nothing
/// about detections, confidence or true positives. `order` is a permutation
/// naming the visit sequence; supplying one derived from confidence is what
/// makes this a detection matcher, and that derivation belongs to the caller.
#[polars_expr(output_type_func=correspondence_output_type)]
fn contour_correspond(inputs: &[Series], kwargs: GeomKwargs) -> PolarsResult<Series> {
    const NAME: &str = "contour_correspond";
    let (op, params) = GeomParams::parse::<ContourFn<Wire>>(inputs, kwargs, NAME)?;
    let ContourFn::Correspond {
        other,
        threshold,
        order,
    } = &op
    else {
        return Err(parsed_as_another(NAME));
    };
    let (left, right) = (
        ContourColumn::new(&inputs[0]),
        ContourColumn::new(params.column(other)),
    );
    correspond_rows(
        inputs,
        &params,
        (threshold, order),
        |i| Ok((left.row(i)?, right.row(i)?)),
        |_, _, l, r| Ok(pairwise::iou_matrix(l, r)),
    )
}

/// One-to-one correspondence by coverage: line-shaped targets included.
#[polars_expr(output_type_func=correspondence_output_type)]
fn contour_correspond_by_coverage(inputs: &[Series], kwargs: GeomKwargs) -> PolarsResult<Series> {
    const NAME: &str = "contour_correspond_by_coverage";
    let (op, params) = GeomParams::parse::<ContourFn<Wire>>(inputs, kwargs, NAME)?;
    let ContourFn::CorrespondByCoverage {
        other,
        tolerance,
        threshold,
        order,
        sample_step,
    } = &op
    else {
        return Err(parsed_as_another(NAME));
    };
    // Outlines on both sides: a polyline target is the point of this rule.
    let (left, right) = (
        ContourColumn::new(&inputs[0]),
        ContourColumn::new(params.column(other)),
    );
    correspond_rows(
        inputs,
        &params,
        (threshold, order),
        |i| Ok((left.outlines(i)?, right.outlines(i)?)),
        |params, i, l, r| {
            let tolerance = params.value(tolerance, i)?;
            if !(tolerance.is_finite() && tolerance >= 0.0) {
                polars_bail!(ComputeError:
                    "{}: tolerance must be a non-negative number, got {}",
                    NAME, tolerance);
            }
            let step = match sample_step {
                Some(step) => {
                    let step = params.value(step, i)?;
                    if !(step.is_finite() && step > 0.0) {
                        polars_bail!(ComputeError:
                            "{}: sample_step must be a positive number, got {}",
                            NAME, step);
                    }
                    Some(step)
                }
                None => None,
            };
            Ok(pairwise::coverage_matrix(l, r, tolerance, step))
        },
    )
}

/// Score each contour against a heatmap using a configurable reduction.
///
/// Delegates to the engine's [`score_contours_on_buffer`] — the same function
/// `Pipeline.label_reduce` reaches through the graph — so the two entry points
/// share their region modes, their reductions and their empty-region fallback.
#[polars_expr(output_type_func=label_reduce_output_type)]
fn contour_label_reduce(inputs: &[Series], kwargs: GeomKwargs) -> PolarsResult<Series> {
    const NAME: &str = "contour_label_reduce";
    let (op, params) = GeomParams::parse::<ContourFn<Wire>>(inputs, kwargs, NAME)?;
    let ContourFn::LabelReduce {
        image,
        reduction,
        region_mode,
    } = &op
    else {
        return Err(parsed_as_another(NAME));
    };
    let contours = ContourColumn::new(&inputs[0]);
    let heatmap_series = params.column(image);
    let rows = params.map_rows(inputs[0].len(), |params, i| {
        // The heatmap decodes as the pipeline's `list`/`array` source does:
        // a grid of values, `[H, W]` or `[H, W, 1]`, refused if jagged or
        // holding a null. A null or empty heatmap is a null row.
        let Some(heatmap) =
            crate::graph::decode::decode_list_or_array_source(heatmap_series, i, None, false)
                .map_err(|e| polars_err!(ComputeError: "label_reduce image: {}", e))?
        else {
            return Ok(None);
        };
        let Some(contours) = contours.row(i)? else {
            return Ok(None);
        };
        // Per-row capable, matching `Pipeline.label_reduce`: neither choice
        // affects the output's shape or dtype.
        let reduction = params.value(reduction, i)?;
        let region_mode = params.value(region_mode, i)?;
        // Member-wise: a null contour's score is null, in its place.
        let (present, at, n) = compact(contours);
        let scores = score_contours_on_buffer(&heatmap, &present, reduction, region_mode)
            .map_err(|err| polars_err!(ComputeError: "{}", err))?;
        let mut placed = vec![None; n];
        for (score, &at) in scores.into_iter().zip(&at) {
            placed[at] = Some(score);
        }
        Ok(Some(AnyValue::List(
            Float64Chunked::from_iter_options(
                PlSmallStr::from_static("scores"),
                placed.into_iter(),
            )
            .into_series(),
        )))
    })?;
    let rows: Vec<AnyValue> = rows
        .into_iter()
        .map(|r| r.unwrap_or(AnyValue::Null))
        .collect();
    let dtype = DataType::List(Box::new(DataType::Float64));
    Series::from_any_values_and_dtype(inputs[0].name().clone(), &rows, &dtype, true)
}

contour_accessor! {
    /// Compute IoU between two contours, broadcasting a set against a single.
    zip fn contour_iou / contour_iou_output_type -> DataType::Float64;
    reads Contour;
    parse ContourFn::Iou { other };
    |a, b, _params, _row| Ok(AnyValue::Float64(pairwise::iou(a, b)))
}

contour_accessor! {
    /// Compute Dice coefficient between two contours.
    zip fn contour_dice / contour_dice_output_type -> DataType::Float64;
    reads Contour;
    parse ContourFn::Dice { other };
    |a, b, _params, _row| Ok(AnyValue::Float64(pairwise::dice(a, b)))
}

contour_accessor! {
    /// Compute Hausdorff distance between two contours.
    zip fn contour_hausdorff / contour_hausdorff_output_type -> DataType::Float64;
    reads Outline;
    parse ContourFn::Hausdorff { other };
    |a, b, _params, _row| Ok(AnyValue::Float64(pairwise::hausdorff_distance_outlines(a, b)))
}

fn coords_dtype() -> DataType {
    DataType::List(Box::new(DataType::Array(Box::new(DataType::Float64), 2)))
}

contour_accessor! {
    /// The contour's points as coordinate pairs.
    map fn contour_to_coords / contour_to_coords_output_type -> coords_dtype();
    reads Outline;
    parse ContourFn::ToCoords { order };
    |outline, params, row| {
        if !outline.holes().is_empty() {
            polars_bail!(ComputeError:
                "to_coords: a contour with holes has no single coordinate list; \
                 read its rings from the struct's exterior and holes"
            );
        }
        let order = params.value(order, row)?;
        let pairs: Vec<Option<[f64; 2]>> =
            outline.exterior().iter().map(|p| Some(order.pair(p))).collect();
        let series = <[f64; 2] as crate::namespaces::point::PointOutput>::series(
            PlSmallStr::from_static("coords"),
            pairs,
        )?;
        Ok(AnyValue::List(series))
    }
}

/// The fields of `contour_boundary_distances`'s struct, in order.
const BOUNDARY_DISTANCE_FIELDS: [&str; 5] = ["mean_a_to_b", "mean_b_to_a", "assd", "hd", "hd95"];

fn boundary_distance_fields() -> Vec<Field> {
    BOUNDARY_DISTANCE_FIELDS
        .iter()
        .map(|name| Field::new(PlSmallStr::from_static(name), DataType::Float64))
        .collect()
}

fn boundary_distances_dtype() -> DataType {
    DataType::Struct(boundary_distance_fields())
}

contour_accessor! {
    /// Point-to-edge boundary distances between two contours, broadcasting a
    /// set against a single.
    zip fn contour_boundary_distances / contour_boundary_distances_output_type
        -> boundary_distances_dtype();
    reads Outline;
    parse ContourFn::BoundaryDistances { other, sample_step, frame };
    |a, b, params, row| {
        let Some((step, frame)) = boundary_options(params, sample_step, frame, row)? else {
            return Ok(AnyValue::Null);
        };
        Ok(boundary_distances_anyvalue(pairwise::boundary_distances(
            a,
            b,
            step,
            frame.as_ref(),
        )))
    }
}

/// A boundary-distance row's `sample_step` and `frame`, checked; `None` for a
/// null frame (a null operand, so a null result). Shared by the per-contour
/// and the set-level accessor, which read the same options.
fn boundary_options(
    params: &GeomParams,
    sample_step: &Option<Param<f64>>,
    frame: &Option<ColumnRef>,
    row: usize,
) -> PolarsResult<Option<(Option<f64>, Option<BoundingBox>)>> {
    let step = match sample_step {
        Some(step) => {
            let step = params.value(step, row)?;
            if !(step.is_finite() && step > 0.0) {
                polars_bail!(ComputeError:
                    "boundary_distances: sample_step must be a positive number, \
                     got {}", step);
            }
            Some(step)
        }
        None => None,
    };
    let frame = match params.optional_column(frame) {
        None => None,
        Some(column) => match BBoxColumn::new(column).single(row)? {
            None => return Ok(None),
            Some(f) if f.width > 0.0 && f.height > 0.0 => Some(f),
            Some(f) => polars_bail!(ComputeError:
                "boundary_distances: the frame must have a positive width and \
                 height, got {} x {}", f.width, f.height),
        },
    };
    Ok(Some((step, frame)))
}

fn boundary_distances_anyvalue(d: Option<pairwise::BoundaryDistances>) -> AnyValue<'static> {
    match d {
        None => AnyValue::Null,
        Some(d) => AnyValue::StructOwned(Box::new((
            [d.mean_a_to_b, d.mean_b_to_a, d.assd, d.hd, d.hd95]
                .into_iter()
                .map(AnyValue::Float64)
                .collect(),
            boundary_distance_fields(),
        ))),
    }
}

fn set_boundary_distances_output_type(input_fields: &[Field]) -> PolarsResult<Field> {
    let name = input_fields
        .first()
        .map(|f| f.name().clone())
        .unwrap_or_else(|| PlSmallStr::from_static("set_boundary_distances"));
    Ok(Field::new(name, boundary_distances_dtype()))
}

/// Boundary distances between two contour sets, each read as one boundary
/// (the union of its outlines). Set-level, like `pairwise_iou`: a
/// single-contour column is a set of one, and the result is one struct per
/// row whichever arity came in.
#[polars_expr(output_type_func=set_boundary_distances_output_type)]
fn contour_set_boundary_distances(inputs: &[Series], kwargs: GeomKwargs) -> PolarsResult<Series> {
    const NAME: &str = "contour_set_boundary_distances";
    let (op, params) = GeomParams::parse::<ContourFn<Wire>>(inputs, kwargs, NAME)?;
    let ContourFn::SetBoundaryDistances {
        other,
        sample_step,
        frame,
    } = &op
    else {
        return Err(parsed_as_another(NAME));
    };
    let (left, right) = (
        ContourColumn::new(&inputs[0]),
        ContourColumn::new(params.column(other)),
    );
    let rows = params.map_rows(inputs[0].len(), |params, i| {
        let (Some(a), Some(b)) = (left.outlines(i)?, right.outlines(i)?) else {
            return Ok(None);
        };
        let Some((step, frame)) = boundary_options(params, sample_step, frame, i)? else {
            return Ok(None);
        };
        // Set-wise: distances between the two sets' boundaries, which a
        // null member adds nothing to.
        let (a, b) = (
            crate::namespaces::columns::present(a),
            crate::namespaces::columns::present(b),
        );
        Ok(Some(boundary_distances_anyvalue(
            pairwise::boundary_distances_sets(&a, &b, step, frame.as_ref()),
        )))
    })?;
    let rows: Vec<AnyValue> = rows
        .into_iter()
        .map(|r| r.unwrap_or(AnyValue::Null))
        .collect();
    Series::from_any_values_and_dtype(
        inputs[0].name().clone(),
        &rows,
        &boundary_distances_dtype(),
        true,
    )
}

// ============================================================================
// Contour Plugin Functions - Transforms
// ============================================================================

// A transform's element type is the canonical contour struct
// (`namespaces::schema::contour_struct_dtype`), whatever layout came in: a result in
// the input's own layout could not hold what that layout lacks (a hole a
// union makes, a line's `is_closed = false`), and casting to it lost them.

contour_accessor! {
    /// Flip contour (reverse winding).
    map fn contour_flip / contour_flip_output_type -> contour_struct_dtype();
    reads Outline;
    parse ContourFn::Flip;
    |outline, _params, _row| Ok(outline.map_points(transforms::flip))
}

contour_accessor! {
    /// Close an open line along the image frame into a region.
    map fn contour_close_along_border / contour_close_along_border_output_type
        -> contour_struct_dtype();
    reads Outline;
    parse ContourFn::CloseAlongBorder { width, height, arc, max_snap };
    |outline, params, row| {
        let Outline::Open(line) = outline else {
            polars_bail!(ComputeError:
                "close_along_border: the contour is already closed; it \
                 takes an open line (is_closed = false)"
            );
        };
        transforms::close_along_border(
            line,
            params.value(width, row)?,
            params.value(height, row)?,
            params.value(arc, row)?,
            params.value(max_snap, row)?,
        )
        .map_err(|e| polars_err!(ComputeError: "close_along_border: {}", e))
    }
}

contour_accessor! {
    /// Normalize contour coordinates to [0, 1] range.
    map fn contour_normalize / contour_normalize_output_type
        -> contour_struct_dtype();
    reads Outline;
    parse ContourFn::Normalize { width, height };
    |outline, params, row| {
        let ref_width = params.value(width, row)?;
        let ref_height = params.value(height, row)?;
        Ok(outline.map_points(|c| transforms::normalize(c, ref_width, ref_height)))
    }
}

contour_accessor! {
    /// Convert normalized coordinates to absolute pixel coordinates.
    map fn contour_to_absolute / contour_to_absolute_output_type
        -> contour_struct_dtype();
    reads Outline;
    parse ContourFn::ToAbsolute { width, height };
    |outline, params, row| {
        let ref_width = params.value(width, row)?;
        let ref_height = params.value(height, row)?;
        Ok(outline.map_points(|c| transforms::to_absolute(c, ref_width, ref_height)))
    }
}

contour_accessor! {
    /// Ensure contour has specified winding direction.
    map fn contour_ensure_winding / contour_ensure_winding_output_type
        -> contour_struct_dtype();
    reads Contour;
    parse ContourFn::EnsureWinding { direction };
    |contour, params, row| {
        // Per-row capable: the winding a ring is rewound to changes the
        // vertex order, not the output's shape, rank or dtype.
        //
        // `direction` is required, so there is no default to fall back to.
        // The match this replaced fell back to counter-clockwise for
        // anything it did not recognise, which meant `ensure_winding("CW")`
        // returned the *opposite* of what was asked for, silently.
        let direction = params.value(direction, row)?;
        Ok(transforms::ensure_winding(contour, direction))
    }
}

// ============================================================================
// BBox Matching Plugin Functions
// ============================================================================

/// Pairwise IoU matrix between two sets of bounding boxes.
#[polars_expr(output_type_func=pairwise_iou_output_type)]
fn bbox_pairwise_iou(inputs: &[Series], kwargs: GeomKwargs) -> PolarsResult<Series> {
    const NAME: &str = "bbox_pairwise_iou";
    let (op, params) = GeomParams::parse::<BBoxFn<Wire>>(inputs, kwargs, NAME)?;
    let BBoxFn::PairwiseIou { other } = &op else {
        return Err(parsed_as_another(NAME));
    };
    let (preds, gts) = (
        BBoxColumn::new(&inputs[0]),
        BBoxColumn::new(params.column(other)),
    );
    pairwise_rows(
        inputs,
        &params,
        |i| Ok((preds.row(i)?, gts.row(i)?)),
        pairwise::bbox_iou_matrix,
    )
}

/// One-to-one correspondence between two bbox sets by overlap.
///
/// The bbox half of [`contour_correspond`], sharing its driver so the two
/// cannot disagree about the rule, the threshold, the order or the output.
#[polars_expr(output_type_func=correspondence_output_type)]
fn bbox_correspond(inputs: &[Series], kwargs: GeomKwargs) -> PolarsResult<Series> {
    const NAME: &str = "bbox_correspond";
    let (op, params) = GeomParams::parse::<BBoxFn<Wire>>(inputs, kwargs, NAME)?;
    let BBoxFn::Correspond {
        other,
        threshold,
        order,
    } = &op
    else {
        return Err(parsed_as_another(NAME));
    };
    let (left, right) = (
        BBoxColumn::new(&inputs[0]),
        BBoxColumn::new(params.column(other)),
    );
    correspond_rows(
        inputs,
        &params,
        (threshold, order),
        |i| Ok((left.row(i)?, right.row(i)?)),
        |_, _, l, r| Ok(pairwise::bbox_iou_matrix(l, r)),
    )
}

#[cfg(test)]
mod named_param_tests {
    //! The string parameters and the argument/input binding, through the one
    //! parse every geometry function makes.
    //!
    //! `ensure_winding` and `scale(origin=)` used to parse by hand and end in
    //! `_ => <default>`, so `ensure_winding("CW")` returned *counter*-clockwise
    //! — the opposite of the request — and `scale(origin="top_left")` scaled
    //! about the centroid. Both silently. They are now typed fields of their
    //! definitions, read through `NAMED` like every other string parameter.

    use super::*;
    use view_buffer::geometry::ops::ScaleOrigin;
    use view_buffer::mode::WireOps;
    use view_buffer::GeometryOp;

    fn parse<'a, F: WireOps>(
        inputs: &'a [Series],
        name: &str,
        args: serde_json::Value,
    ) -> PolarsResult<(F, GeomParams<'a>)> {
        let kwargs: GeomKwargs = serde_json::from_value(
            serde_json::json!({"args": args, "on_null": "raise", "on_error": "raise"}),
        )
        .expect("the kwargs envelope parses");
        GeomParams::parse::<F>(inputs, kwargs, name)
    }

    fn one_column() -> [Series; 1] {
        [Series::new("c".into(), &[0i32])]
    }

    fn winding(name: &str) -> PolarsResult<ContourFn<Wire>> {
        let inputs = one_column();
        parse::<ContourFn<Wire>>(
            &inputs,
            "contour_ensure_winding",
            serde_json::json!({"direction": name}),
        )
        .map(|(op, _)| op)
    }

    #[test]
    fn a_required_parameter_rejects_a_name_the_table_does_not_hold() {
        let err = winding("CW")
            .expect_err("a miscased spelling must be rejected, not guessed")
            .to_string();
        assert!(err.contains("CW"), "the value must be named: {err}");
        assert!(
            err.contains("ccw") && err.contains("cw"),
            "the accepted spellings must be listed: {err}"
        );
    }

    #[test]
    fn a_required_parameter_has_no_default_to_fall_back_to() {
        let inputs = one_column();
        let err =
            parse::<ContourFn<Wire>>(&inputs, "contour_ensure_winding", serde_json::json!({}))
                .err()
                .expect("an absent required field is refused")
                .to_string();
        assert!(err.contains("direction"), "{err}");
    }

    #[test]
    fn the_long_winding_spellings_resolve_to_the_short_ones() {
        // Aliases in `NAMED` rather than a second table: the plugin has always
        // accepted these, and dropping them to tidy the list would have removed
        // working behaviour.
        for (name, expected) in [
            ("ccw", Winding::CounterClockwise),
            ("counterclockwise", Winding::CounterClockwise),
            ("cw", Winding::Clockwise),
            ("clockwise", Winding::Clockwise),
        ] {
            assert_eq!(
                winding(name).unwrap(),
                ContourFn::EnsureWinding {
                    direction: Param::Lit(expected)
                },
                "{name}"
            );
        }
    }

    #[test]
    fn every_scale_origin_resolves_and_an_unknown_one_does_not() {
        let inputs = one_column();
        let scale = |origin: &str| {
            parse::<GeometryOp<Wire>>(
                &inputs,
                "contour_scale",
                serde_json::json!({"sx": 2.0, "sy": 2.0, "origin": origin}),
            )
            .map(|(op, _)| op)
        };
        for (name, expected) in [
            ("centroid", ScaleOrigin::Centroid),
            ("bbox_center", ScaleOrigin::BBoxCenter),
            ("origin", ScaleOrigin::Origin),
        ] {
            let Ok(GeometryOp::Scale { origin, .. }) = scale(name) else {
                panic!("'{name}' parses as a scale");
            };
            assert_eq!(origin, Param::Lit(expected), "{name}");
        }
        let err = scale("top_left")
            .expect_err("a plausible name from another library must be rejected")
            .to_string();
        assert!(
            err.contains("top_left") && err.contains("bbox_center"),
            "{err}"
        );
    }

    /// `.contour.scale` is the pipeline op `contour_scale`, so the two cannot
    /// declare different defaults: the one declared is the centroid.
    #[test]
    fn the_accessor_and_the_op_share_one_origin_default() {
        let scale = crate::namespaces::fns::geom_catalog()
            .into_iter()
            .find(|d| d.namespace == "contour" && d.function.python == "scale")
            .expect("`.contour.scale` is catalogued");
        assert_eq!(scale.function.name, "contour_scale");
        let origin = scale
            .function
            .fields
            .iter()
            .find(|f| f.name == "origin")
            .unwrap();
        assert_eq!(origin.default, Some(serde_json::json!("centroid")));
    }

    /// Every input past the namespace's own column must be read by exactly
    /// one field: an unclaimed one is an operand that was dropped.
    #[test]
    fn every_extra_input_must_be_claimed_by_a_field() {
        let inputs = [
            Series::new("c".into(), &[0i32]),
            Series::new("w".into(), &[2.0f64]),
        ];
        let normalize = |width: serde_json::Value| {
            parse::<ContourFn<Wire>>(
                &inputs,
                "contour_normalize",
                serde_json::json!({"width": width, "height": 1.0}),
            )
            .map(|_| ())
        };
        assert!(normalize(serde_json::json!({"$slot": 1})).is_ok());
        let err = normalize(serde_json::json!(2.0)).unwrap_err().to_string();
        assert!(err.contains("exactly once"), "{err}");
        let err = normalize(serde_json::json!({"$slot": 2}))
            .unwrap_err()
            .to_string();
        assert!(err.contains("'width' reads input 2"), "{err}");
    }
}
