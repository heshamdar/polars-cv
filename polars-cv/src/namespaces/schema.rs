//! The one declaration of each geometry struct — point, contour, bbox — the
//! geometry surfaces publish.
//!
//! `namespaces/contour.rs`, `namespaces/point.rs` and `geometry/schemas.py` read these declarations
//! rather than spelling out the `{x, y}` point, the contour `{exterior, holes,
//! is_closed}` layout or a per-row bbox parser themselves. Dtypes, op names and
//! enum variants all have a named authority and a bidirectional parity guard,
//! and so do these: a copy that drifted would only show as a confusing dtype
//! error at query time.
//!
//! Rust reads [`point_fields`] / [`contour_fields`] / [`bbox_fields`]; Python
//! holds `POINT_SCHEMA` / `CONTOUR_SCHEMA` / `BBOX_SCHEMA` to them through the
//! `point_schema` / `contour_schema` / `bbox_schema` FFIs — a runtime
//! accessor plus a parity test, rather than a generated file, so `polars_cv.geometry` still
//! imports with no compiled extension present.
//!
//! A contour *is* built from [`point_fields`] (its rings are lists of points),
//! so [`contour_fields`] composes them. A bbox is deliberately *not*: it begins
//! `x, y` by coincidence of meaning, not by sharing the point schema, and
//! chaining them would silently drag a point rename into the bbox wire format.

use polars::prelude::*;
use polars_arrow::array::{Array, BooleanArray, ListArray, PrimitiveArray, StructArray};
use polars_arrow::offset::Offsets;

/// The field names of an `{x, y}` point, in wire order.
///
/// Separate from [`point_fields`] so the FFI can publish the names without
/// constructing polars types, and so a rename has exactly one site.
pub(crate) const POINT_FIELD_NAMES: [&str; 2] = ["x", "y"];

/// The spellings an *input* point struct may give each coordinate, in axis
/// order, the canonical [`POINT_FIELD_NAMES`] first.
///
/// **The single authority for "is this a point?".** Read by the geometry
/// column readers (`namespaces::columns`), which parse by these names, and by
/// [`is_point_dtype`](crate::namespaces::arity::is_point_dtype), which decides from
/// the dtype whether a `List` is one contour's ring or a set of contours.
pub(crate) const POINT_FIELD_SPELLINGS: [&[&str]; 2] =
    [&[POINT_FIELD_NAMES[0], "X"], &[POINT_FIELD_NAMES[1], "Y"]];

/// The `{x, y}` fields a point-valued result publishes.
///
/// **This is the declaration.** Every other point struct in the plugin is
/// built from it — see the module docs for why a second one is a bug.
pub(crate) fn point_fields() -> Vec<Field> {
    vec![
        Field::new(PlSmallStr::from_static("x"), DataType::Float64),
        Field::new(PlSmallStr::from_static("y"), DataType::Float64),
    ]
}

/// The `{x, y}` struct dtype a point-valued result publishes.
pub(crate) fn point_struct_dtype() -> DataType {
    DataType::Struct(point_fields())
}

/// One point as a struct value matching [`point_struct_dtype`], for the
/// oracle that the column builders are compared with
/// (`namespaces::contour::contour_to_anyvalue`).
#[cfg(test)]
pub(crate) fn point_anyvalue(x: f64, y: f64) -> AnyValue<'static> {
    AnyValue::StructOwned(Box::new((
        vec![AnyValue::Float64(x), AnyValue::Float64(y)],
        point_fields(),
    )))
}

/// The field names of a contour `{exterior, holes, is_closed}`, in wire order.
///
/// Separate from [`contour_fields`] so the FFI can publish the names without
/// constructing polars types, and so a rename has exactly one site.
pub(crate) const CONTOUR_FIELD_NAMES: [&str; 3] = ["exterior", "holes", "is_closed"];

/// The `{exterior, holes, is_closed}` fields a contour-valued result publishes.
///
/// **This is the declaration.** `ContourValues` (the column builder),
/// `contour_to_anyvalue` (its test oracle) and the test helper that
/// needs this layout all read it.
///
/// Composed from [`point_fields`] — a contour genuinely *is* built of points, so
/// `exterior` is a list of them and each hole a ring of them. A bbox, by
/// contrast, is deliberately *not* built from the point fields (see the module
/// docs); the composition here is honest, chaining a bbox to them would not be.
pub(crate) fn contour_fields() -> Vec<Field> {
    let point = point_struct_dtype();
    vec![
        Field::new(
            PlSmallStr::from_static("exterior"),
            DataType::List(Box::new(point.clone())),
        ),
        Field::new(
            PlSmallStr::from_static("holes"),
            DataType::List(Box::new(DataType::List(Box::new(point)))),
        ),
        Field::new(PlSmallStr::from_static("is_closed"), DataType::Boolean),
    ]
}

/// The `{exterior, holes, is_closed}` struct dtype every contour-valued
/// result publishes, whatever layout its input had.
pub(crate) fn contour_struct_dtype() -> DataType {
    DataType::Struct(contour_fields())
}

/// A growing column of contours, straight in Arrow's layout: one flat `x`/`y`
/// buffer for every point of the exteriors and one for the holes', with where
/// each ring ends, and each contour's holes.
#[derive(Default)]
pub(crate) struct ContourValues {
    exterior: Rings,
    holes: Rings,
    /// Where each contour's rings end in `holes`.
    hole_ends: Vec<i64>,
    is_closed: Vec<bool>,
}

/// Rings one after the other.
#[derive(Default)]
struct Rings {
    x: Vec<f64>,
    y: Vec<f64>,
    /// Where each ring's points end.
    ends: Vec<i64>,
}

impl Rings {
    fn push(&mut self, ring: &[view_buffer::geometry::Point]) {
        self.x.extend(ring.iter().map(|p| p.x));
        self.y.extend(ring.iter().map(|p| p.y));
        self.ends.push(self.x.len() as i64);
    }

    fn truncate(&mut self, rings: usize) {
        self.ends.truncate(rings);
        let points = last(&self.ends) as usize;
        self.x.truncate(points);
        self.y.truncate(points);
    }

    fn append(&mut self, other: Self) {
        extend_ends(&mut self.ends, &other.ends);
        self.x.extend_from_slice(&other.x);
        self.y.extend_from_slice(&other.y);
    }

    /// The `List({x, y})` array of the rings.
    fn into_array(self) -> PolarsResult<Box<dyn Array>> {
        let points = StructArray::try_new(
            arrow(&point_struct_dtype()),
            self.x.len(),
            vec![
                PrimitiveArray::from_vec(self.x).boxed(),
                PrimitiveArray::from_vec(self.y).boxed(),
            ],
            None,
        )?;
        list(self.ends, points.boxed())
    }
}

fn arrow(dtype: &DataType) -> ArrowDataType {
    dtype.to_arrow(CompatLevel::newest())
}

pub(crate) fn last(ends: &[i64]) -> i64 {
    ends.last().copied().unwrap_or(0)
}

/// `more`, ends counted from 0, after `ends`.
pub(crate) fn extend_ends(ends: &mut Vec<i64>, more: &[i64]) {
    let start = last(ends);
    ends.extend(more.iter().map(|end| start + end));
}

/// The lists of `values` that end at `ends`.
pub(crate) fn list(mut ends: Vec<i64>, values: Box<dyn Array>) -> PolarsResult<Box<dyn Array>> {
    ends.insert(0, 0);
    let dtype = ListArray::<i64>::default_datatype(values.dtype().clone());
    let offsets = Offsets::<i64>::try_from(ends)?;
    Ok(ListArray::<i64>::try_new(dtype, offsets.into(), values, None)?.boxed())
}

impl ContourValues {
    pub(crate) fn push(&mut self, contour: &impl ContourParts) {
        self.exterior.push(contour.exterior());
        contour
            .holes()
            .iter()
            .for_each(|hole| self.holes.push(hole));
        self.hole_ends.push(self.holes.ends.len() as i64);
        self.is_closed.push(contour.is_closed());
    }

    /// A stand-in, for a null.
    pub(crate) fn push_empty(&mut self) {
        self.push(&view_buffer::geometry::Contour::new(Vec::new()));
    }

    /// Take back all but the first `len` contours.
    pub(crate) fn truncate(&mut self, len: usize) {
        self.exterior.truncate(len);
        self.hole_ends.truncate(len);
        self.holes.truncate(last(&self.hole_ends) as usize);
        self.is_closed.truncate(len);
    }

    /// `other`'s contours after these.
    pub(crate) fn append(&mut self, other: Self) {
        self.exterior.append(other.exterior);
        self.holes.append(other.holes);
        extend_ends(&mut self.hole_ends, &other.hole_ends);
        self.is_closed.extend(other.is_closed);
    }

    /// The array of the contours, as [`contour_fields`] declares them: each
    /// declared field is matched by name to the array that fills it, and one
    /// this does not know is an error, so a schema change cannot be
    /// half-applied here.
    pub(crate) fn into_array(self) -> PolarsResult<Box<dyn Array>> {
        let len = self.is_closed.len();
        let fields = contour_fields();
        let mut exterior = Some(self.exterior);
        let mut holes = Some((self.hole_ends, self.holes));
        let values = fields
            .iter()
            .map(|field| match field.name().as_str() {
                "exterior" => exterior.take().unwrap_or_default().into_array(),
                "holes" => {
                    let (ends, rings) = holes.take().unwrap_or_default();
                    list(ends, rings.into_array()?)
                }
                "is_closed" => Ok(BooleanArray::from_slice(&self.is_closed).boxed()),
                other => polars_bail!(ComputeError:
                    "contour field '{other}' is declared in contour_fields but \
                     ContourValues does not build it"),
            })
            .collect::<PolarsResult<Vec<_>>>()?;
        let dtype = arrow(&DataType::Struct(fields));
        Ok(StructArray::try_new(dtype, len, values, None)?.boxed())
    }
}

/// The array of `contours` ([`ContourValues`]).
pub(crate) fn contour_array<'a, C: ContourParts + 'a>(
    contours: impl Iterator<Item = &'a C>,
) -> PolarsResult<Box<dyn Array>> {
    let mut values = ContourValues::default();
    contours.for_each(|contour| values.push(contour));
    values.into_array()
}

/// What [`ContourValues`] writes of a contour: its rings and whether it closes.
///
/// A [`Contour`](view_buffer::geometry::Contour) is a closed region; an
/// [`Outline`](view_buffer::geometry::contour::Outline) may be an open
/// polyline, which is published with `is_closed = false`.
pub(crate) trait ContourParts {
    fn exterior(&self) -> &[view_buffer::geometry::Point];
    fn holes(&self) -> &[Vec<view_buffer::geometry::Point>];
    fn is_closed(&self) -> bool;
}

impl ContourParts for view_buffer::geometry::Contour {
    fn exterior(&self) -> &[view_buffer::geometry::Point] {
        &self.exterior
    }
    fn holes(&self) -> &[Vec<view_buffer::geometry::Point>] {
        &self.holes
    }
    fn is_closed(&self) -> bool {
        true
    }
}

impl ContourParts for view_buffer::geometry::contour::Outline {
    fn exterior(&self) -> &[view_buffer::geometry::Point] {
        self.exterior()
    }
    fn holes(&self) -> &[Vec<view_buffer::geometry::Point>] {
        self.holes()
    }
    fn is_closed(&self) -> bool {
        self.is_closed()
    }
}

/// The field names of a bbox `{x, y, width, height}`, in wire order.
///
/// Independent of [`POINT_FIELD_NAMES`] on purpose: a bbox begins `x, y` by
/// coincidence of meaning, not by sharing the point schema, and chaining the
/// two would drag a point rename into the bbox wire format.
pub(crate) const BBOX_FIELD_NAMES: [&str; 4] = ["x", "y", "width", "height"];

/// The `{x, y, width, height}` fields a bbox-valued result publishes.
pub(crate) fn bbox_fields() -> Vec<Field> {
    vec![
        Field::new(PlSmallStr::from_static("x"), DataType::Float64),
        Field::new(PlSmallStr::from_static("y"), DataType::Float64),
        Field::new(PlSmallStr::from_static("width"), DataType::Float64),
        Field::new(PlSmallStr::from_static("height"), DataType::Float64),
    ]
}

/// The `{x, y, width, height}` struct dtype a bbox-valued result publishes.
pub(crate) fn bbox_struct_dtype() -> DataType {
    DataType::Struct(bbox_fields())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::namespaces::arity::Arity;
    use crate::namespaces::members::MemberOutput;
    use view_buffer::geometry::contour::BoundingBox;

    #[test]
    fn the_names_and_the_fields_agree() {
        // The FFI publishes `POINT_FIELD_NAMES` while Rust callers build
        // `point_fields()`. Nothing else compares the two, so a rename applied
        // to one alone would let Python check a schema Rust does not produce.
        let fields = point_fields();
        let built: Vec<&str> = fields.iter().map(|f| f.name().as_str()).collect();
        assert_eq!(built, POINT_FIELD_NAMES.to_vec());
    }

    #[test]
    fn a_point_value_matches_the_published_dtype() {
        let DataType::Struct(fields) = point_struct_dtype() else {
            panic!("point_struct_dtype must be a struct");
        };
        let AnyValue::StructOwned(payload) = point_anyvalue(1.0, 2.0) else {
            panic!("point_anyvalue must be an owned struct");
        };
        assert_eq!(payload.1, fields);
        assert_eq!(payload.0.len(), fields.len());
    }

    #[test]
    fn contour_names_and_fields_agree() {
        // Same guard the point struct has: the FFI publishes
        // `CONTOUR_FIELD_NAMES`, Rust builds `contour_fields()`, and nothing
        // else compares the two.
        let fields = contour_fields();
        let built: Vec<&str> = fields.iter().map(|f| f.name().as_str()).collect();
        assert_eq!(built, CONTOUR_FIELD_NAMES.to_vec());
    }

    #[test]
    fn a_contour_value_matches_the_published_dtype() {
        // `contour_to_anyvalue` (in `namespaces/contour.rs`) builds its struct from
        // `contour_fields()`; hold its output to that declaration so a future
        // divergence fails here.
        use view_buffer::geometry::contour::{Contour, Point};
        let fields = contour_fields();
        let contour = Contour::new(vec![
            Point::new(0.0, 0.0),
            Point::new(1.0, 0.0),
            Point::new(1.0, 1.0),
        ]);
        let AnyValue::StructOwned(payload) =
            crate::namespaces::contour::contour_to_anyvalue(&contour)
        else {
            panic!("contour_to_anyvalue must be an owned struct");
        };
        assert_eq!(payload.1, fields);
    }

    #[test]
    fn bbox_names_and_fields_agree() {
        let fields = bbox_fields();
        let built: Vec<&str> = fields.iter().map(|f| f.name().as_str()).collect();
        assert_eq!(built, BBOX_FIELD_NAMES.to_vec());
    }

    #[test]
    fn an_emitted_bbox_reads_back() {
        // Emit via the authority, read via the one bbox reader: the two agree.
        let source = BoundingBox::new(5.0, 6.0, 7.0, 8.0);
        let column = BoundingBox::column(
            "b".into(),
            vec![Some(vec![Some(source)]), None],
            Arity::Single,
            &bbox_struct_dtype(),
        )
        .unwrap();
        let reader = crate::namespaces::columns::BBoxColumn::new(&column);
        assert_eq!(reader.single(0).unwrap(), Some(source));
        assert_eq!(reader.single(1).unwrap(), None);
    }
}
