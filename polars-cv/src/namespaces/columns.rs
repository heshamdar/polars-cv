//! Geometry columns read straight from their Arrow arrays: the one reader per
//! geometry type (`ContourColumn`, `PointColumn`, `BBoxColumn`).
//!
//! Every consumer of a contour, point
//! or bbox column — the `.contour`/`.point`/`.bbox` functions, the
//! pipeline's `contour` source and `label_reduce` — reads rows through
//! [`ContourColumn`], [`PointColumn`] or [`BBoxColumn`], so the accepted
//! forms, null handling and error text cannot diverge between them.
//!
//! A value's numeric fields are found by name (a struct's field order means
//! nothing) and must be `Float64`; a null, NaN or infinite field in a
//! non-null value is an error naming the row, never a stand-in `0.0` or a
//! position nothing has.
//!
//! It replaced a parser over `AnyValue`s, which built a `Series` per ring and
//! per point list: 98 allocations for a two-contour row that reading the
//! arrays does in 6 (`reading_a_row_allocates_only_its_contours`).
//!
//! Accepted forms, per row:
//! - a contour struct: an `exterior: List[{x, y}]` field, an optional
//!   `holes: List[List[{x, y}]]` and an optional `is_closed: Boolean` (absent
//!   or null reads as closed, as absent or null `holes` reads as none; only an
//!   explicit `false` opens it). A struct without `exterior` is refused, not
//!   guessed at;
//! - a bare `List[{x, y}]`, one contour without holes;
//! - a `List` of either, a contour set ([`Arity::Set`]), whose null elements
//!   are skipped.
//!
//! An open contour (`is_closed = false`) is a polyline: it is read as an
//! [`Outline::Open`], for the functions that measure a boundary, and refused
//! by [`ContourColumn::row`] and
//! [`ReadContour`](crate::namespaces::arity::ReadContour), which hand the
//! region functions (area, overlap, containment, rasterizing) a [`Contour`] —
//! a closed region — or nothing. An open contour with holes is refused by both.
//!
//! A function of each member reads them one by one
//! ([`MemberColumn::each`]), a contour into one outline's memory; one of the
//! whole set reads a row's members at once.
//!
//! A point's coordinates are its `x`/`X` and `y`/`Y` fields
//! ([`POINT_FIELD_SPELLINGS`]). A bbox's are [`BBOX_FIELD_NAMES`]. The
//! column's layout is resolved once. One that no row can be read through is
//! refused as the query is planned ([`check_column_type`]).

use polars::prelude::*;
use polars_arrow::array::{Array, BooleanArray, ListArray, PrimitiveArray, StructArray};
use view_buffer::geometry::contour::{Contour, Outline, Point};

use view_buffer::geometry::contour::BoundingBox;
use view_buffer::mode::ColumnKind;

use crate::namespaces::arity::{is_point_dtype, Arity};
use crate::namespaces::members::MemberColumn;
use crate::namespaces::params::column_error;
use crate::namespaces::schema::{BBOX_FIELD_NAMES, POINT_FIELD_SPELLINGS};

/// A contour column's rows, each as the contours it holds.
pub(crate) struct ContourColumn<'a> {
    arity: Arity,
    /// Per chunk: the array and its reader (or why it cannot be read).
    chunks: Chunks<'a, Result<Rows<'a>, String>>,
}

/// How one chunk's rows hold their contours.
enum Rows<'a> {
    /// One contour per row, the chunk's `index`th.
    Single(Contours<'a>),
    /// A list of contours per row.
    Set(&'a ListArray<i64>, &'a dyn Array, Contours<'a>),
}

/// An array of contours, read by index.
enum Contours<'a> {
    Struct {
        exterior: Rings<'a>,
        /// Per contour, a list of hole rings (or why those rings cannot be
        /// read, which matters only to a contour that has one).
        holes: Option<(&'a ListArray<i64>, Result<Rings<'a>, String>)>,
        /// The `is_closed` flags, when the struct has the field.
        is_closed: Option<&'a BooleanArray>,
    },
    Ring(Rings<'a>),
}

/// An array of point rings, read by index.
///
/// The ring offsets are always readable; the points are checked only when a
/// ring that holds some is read, so an empty ring of any type (a `List(Null)`
/// that Polars inferred from `[]`) is simply empty.
struct Rings<'a> {
    list: &'a ListArray<i64>,
    points: Result<Points<'a>, String>,
}

/// A point struct array and its `x`/`y` coordinate arrays.
type Points<'a> = Fields<'a, 2>;

/// A struct array and its named `Float64` field arrays, with their names.
type Fields<'a, const N: usize> = (
    &'a StructArray,
    [(&'static str, &'a PrimitiveArray<f64>); N],
);

/// A set's members without its null ones, for a result that does not refer
/// to members by position (a union, a containment test, a distance between
/// sets). The set readers keep a null member's place so that each caller
/// says, here or with [`all_present`], what a missing member means.
pub(crate) fn present<T>(members: Vec<Option<T>>) -> Vec<T> {
    members.into_iter().flatten().collect()
}

/// A set's members, refusing a null one, for a result that holds one entry
/// per member and has no null to give it (a crop stack, a pipeline's contour
/// set, a reduction per region). `what` names a member in the error.
pub(crate) fn all_present<T>(members: Vec<Option<T>>, what: &str) -> PolarsResult<Vec<T>> {
    members
        .into_iter()
        .enumerate()
        .map(|(k, member)| {
            member.ok_or_else(|| {
                polars_err!(ComputeError:
                    "{what} {k} of the row is null, and this result has a place for \
                     every {what} but no null to put there: drop the nulls first \
                     (`.list.drop_nulls()`)"
                )
            })
        })
        .collect()
}

impl<'a> ContourColumn<'a> {
    /// Resolve `series`'s layout, chunk by chunk. Reads no rows.
    pub(crate) fn new(series: &'a Series) -> Self {
        let dtype = series.dtype();
        let arity = Arity::of(dtype);
        let chunks = Chunks::new(series, |chunk| {
            let rows = match (arity, dtype) {
                (Arity::Set, DataType::List(elem)) => {
                    downcast::<ListArray<i64>>(chunk, "a contour set").and_then(|list| {
                        let values = list.values().as_ref();
                        Ok(Rows::Set(list, values, contours(values, elem)?))
                    })
                }
                _ => contours(chunk, dtype).map(Rows::Single),
            };
            rows
        });
        ContourColumn { arity, chunks }
    }

    /// Row `i`'s contours — exactly one for a single-contour column — or
    /// `None` for a null row; a null contour inside a set is `None` in its
    /// place, as for [`Self::outlines`]. Every one is a closed region: an
    /// open contour is refused, since the region functions that read rows
    /// this way have nothing to measure on a polyline. Boundary functions
    /// read [`Self::outlines`] instead.
    pub(crate) fn row(&self, row: usize) -> PolarsResult<Option<Vec<Option<Contour>>>> {
        let Some(outlines) = self.outlines(row)? else {
            return Ok(None);
        };
        // The one region rule, shared with the pipeline's region ops.
        outlines
            .into_iter()
            .map(|outline| {
                outline
                    .map(|o| {
                        o.into_region()
                            .map_err(|e| polars_err!(ComputeError: "{}", e))
                    })
                    .transpose()
            })
            .collect::<PolarsResult<_>>()
            .map(Some)
    }

    /// Row `i`'s contours as outlines — closed regions and open polylines
    /// alike — or `None` for a null row. A null contour inside a set is
    /// `None` in its place, so a result lines up with the set it was computed
    /// from: each caller decides what a missing member means
    /// ([`present`], [`all_present`]).
    ///
    /// For a function of the whole set; one of each member reads them one by
    /// one ([`MemberColumn::each`]).
    pub(crate) fn outlines(&self, row: usize) -> PolarsResult<Option<Vec<Option<Outline>>>> {
        let mut outlines = Vec::new();
        let present = self.each_at(row, |contours, j| {
            outlines.push(match j {
                Some(j) => {
                    let mut outline = Outline::Open(Vec::new());
                    contours
                        .read(j, &mut outline)
                        .map_err(ReadError::into_error)?;
                    Some(outline)
                }
                None => None,
            });
            Ok(())
        })?;
        Ok(present.then_some(outlines))
    }

    /// Call `f` for each contour of row `row`: the array it is in and its
    /// index there, or `None` for a null one. `false` for a null row.
    #[inline]
    fn each_at(
        &self,
        row: usize,
        mut f: impl FnMut(&Contours<'a>, Option<usize>) -> PolarsResult<()>,
    ) -> PolarsResult<bool> {
        let ((array, rows), i) = self.chunks.locate(row)?;
        if !array.is_valid(i) {
            return Ok(false);
        }
        match rows {
            Err(msg) => return Err(column_error(msg)),
            Ok(Rows::Single(contours)) => f(contours, Some(i))?,
            Ok(Rows::Set(list, values, contours)) => {
                let (start, end) = list.offsets().start_end(i);
                for j in start..end {
                    f(contours, values.is_valid(j).then_some(j))?;
                }
            }
        }
        Ok(true)
    }

    /// Row `row`'s one contour, for a function of a single contour, or `None`
    /// for a null row. A contour set is refused: which of its contours is
    /// meant has no default. ([`ReadContour::one`](crate::namespaces::arity::ReadContour::one) reads it
    /// as a region.)
    pub(crate) fn single(&self, row: usize) -> PolarsResult<Option<Outline>> {
        one_per_row(self.arity, "contour").map_err(column_error)?;
        Ok(self.outlines(row)?.and_then(|mut v| v.pop().flatten()))
    }
}

impl MemberColumn for ContourColumn<'_> {
    type Member = Outline;
    type Scratch = OutlineBuffer;

    fn arity(&self) -> Arity {
        self.arity
    }

    #[inline]
    fn each(
        &self,
        row: usize,
        OutlineBuffer(outline): &mut OutlineBuffer,
        mut f: impl FnMut(Option<&Outline>) -> PolarsResult<()>,
    ) -> PolarsResult<bool> {
        self.each_at(row, |contours, j| match j {
            Some(j) => {
                contours.read(j, outline).map_err(ReadError::into_error)?;
                f(Some(outline))
            }
            None => f(None),
        })
    }
}

/// The outline one member after another is read into.
pub(crate) struct OutlineBuffer(Outline);

impl Default for OutlineBuffer {
    fn default() -> Self {
        OutlineBuffer(Outline::Open(Vec::new()))
    }
}

impl Contours<'_> {
    /// Read the `j`th contour into `outline`, whose memory it takes over.
    fn read(&self, j: usize, outline: &mut Outline) -> Result<(), ReadError> {
        let (mut points, mut rings) = match std::mem::replace(outline, Outline::Open(Vec::new())) {
            Outline::Closed(old) => (old.exterior, old.holes),
            Outline::Open(old) => (old, Vec::new()),
        };
        let closed = match self {
            Contours::Ring(ring) => {
                ring.read(j, &mut points)?;
                rings.clear();
                true
            }
            Contours::Struct {
                exterior,
                holes,
                is_closed,
            } => {
                let mut count = 0;
                if let Some((per_contour, holes)) = holes {
                    let (start, end) = per_contour.offsets().start_end(j);
                    for r in (start..end).filter(|&r| per_contour.values().is_valid(r)) {
                        let holes = holes
                            .as_ref()
                            .map_err(|msg| ReadError::Layout(msg.clone()))?;
                        if count == rings.len() {
                            rings.push(Vec::new());
                        }
                        holes.read(r, &mut rings[count])?;
                        count += 1;
                    }
                }
                rings.truncate(count);
                // Unspecified — no field, or a null one, which is what a dict
                // without the key becomes under CONTOUR_SCHEMA — is closed, as
                // unspecified `holes` is none: only an explicit `false` opens.
                let closed = match is_closed {
                    Some(flags) if flags.is_valid(j) => flags.value(j),
                    _ => true,
                };
                if !closed && count > 0 {
                    return Err(ReadError::Value(
                        "an open contour (is_closed = false) has holes, but a polyline \
                         bounds no region for a hole to be cut from"
                            .to_string(),
                    ));
                }
                exterior.read(j, &mut points)?;
                closed
            }
        };
        *outline = if closed {
            Outline::Closed(Contour::with_holes(points, rings))
        } else {
            Outline::Open(points)
        };
        Ok(())
    }
}

impl Rings<'_> {
    /// Read the `j`th ring's points into `ring`. A null point, or a point with
    /// a null coordinate, is refused: it has no position, and reading one as
    /// the origin (as this once did) moves the ring silently.
    fn read(&self, j: usize, ring: &mut Vec<Point>) -> Result<(), ReadError> {
        ring.clear();
        let (start, end) = self.list.offsets().start_end(j);
        if start == end {
            return Ok(());
        }
        let points = self
            .points
            .as_ref()
            .map_err(|msg| ReadError::Layout(msg.clone()))?;
        if let Some([xs, ys]) = plain_values(points, start..end) {
            ring.extend(xs.iter().zip(ys).map(|(&x, &y)| Point::new(x, y)));
            return Ok(());
        }
        // One of them is not a position: which, and why.
        ring.reserve(end - start);
        for k in start..end {
            if !points.0.is_valid(k) {
                return Err(ReadError::Value("a contour point is null".to_string()));
            }
            let [x, y] = values(points, k, "contour point")?;
            ring.push(Point::new(x, y));
        }
        Ok(())
    }
}

/// The values of structs `range` where they lie, a slice per field, if every
/// one is present and finite.
fn plain_values<'a, const N: usize>(
    (structs, fields): &Fields<'a, N>,
    range: std::ops::Range<usize>,
) -> Option<[&'a [f64]; N]> {
    if structs.null_count() > 0 || fields.iter().any(|(_, array)| array.null_count() > 0) {
        return None;
    }
    let slices = fields.map(|(_, array)| &array.values().as_slice()[range.clone()]);
    // Without stopping at the first, so that it runs on vectors.
    let finite = |values: &[f64]| values.iter().fold(true, |all, v| all & v.is_finite());
    slices.iter().all(|values| finite(values)).then_some(slices)
}

/// Why a contour could not be read: its column's layout — known before any
/// row, but reported only for a row that has a value to read (so an all-null
/// column of any dtype reads as nulls) — or the value itself.
enum ReadError {
    Layout(String),
    Value(String),
}

impl From<String> for ReadError {
    /// A value's own fields (`values`) are the value's fault.
    fn from(msg: String) -> Self {
        ReadError::Value(msg)
    }
}

impl ReadError {
    /// The error: a layout is the column's ([`column_error`]), raised under
    /// every `on_error` policy; a value is the row's (which the row loop,
    /// `GeomParams::map_rows`, names).
    fn into_error(self) -> PolarsError {
        match self {
            ReadError::Layout(msg) => column_error(msg),
            ReadError::Value(msg) => polars_err!(ComputeError: "{}", msg),
        }
    }
}

fn downcast<'a, T: 'static>(array: &'a dyn Array, what: &str) -> Result<&'a T, String> {
    array
        .as_any()
        .downcast_ref::<T>()
        .ok_or_else(|| format!("internal: {what} is not stored as expected"))
}

/// An array of `dtype` contours: contour structs or bare rings.
fn contours<'a>(array: &'a dyn Array, dtype: &DataType) -> Result<Contours<'a>, String> {
    match dtype {
        DataType::Struct(fields) => {
            let st = downcast::<StructArray>(array, "a contour struct")?;
            let field = |name: &str| fields.iter().position(|f| f.name() == name);
            let exterior_idx = field("exterior")
                .ok_or_else(|| "Contour struct has no 'exterior' field".to_string())?;
            let DataType::List(point) = fields[exterior_idx].dtype() else {
                return Err("exterior field must be List[Point]".to_string());
            };
            let exterior = rings(st.values()[exterior_idx].as_ref(), point)?;
            let holes = match field("holes") {
                None => None,
                Some(idx) => {
                    let DataType::List(ring) = fields[idx].dtype() else {
                        return Err("holes field must be List[List[Point]]".to_string());
                    };
                    let per_contour =
                        downcast::<ListArray<i64>>(st.values()[idx].as_ref(), "holes")?;
                    let rings = match ring.as_ref() {
                        DataType::List(point) => rings(per_contour.values().as_ref(), point),
                        _ => Err("holes field must be List[List[Point]]".to_string()),
                    };
                    Some((per_contour, rings))
                }
            };
            let is_closed = match field("is_closed") {
                None => None,
                Some(idx) => match fields[idx].dtype() {
                    DataType::Boolean => Some(downcast::<BooleanArray>(
                        st.values()[idx].as_ref(),
                        "is_closed",
                    )?),
                    other => return Err(format!("is_closed field must be Boolean, got {other}")),
                },
            };
            Ok(Contours::Struct {
                exterior,
                holes,
                is_closed,
            })
        }
        DataType::List(point) if is_point_dtype(point) => Ok(Contours::Ring(rings(array, point)?)),
        other => Err(format!("Expected Struct or List for contour, got {other}")),
    }
}

/// An array of rings of `point` structs. Points of no type (a `List(Null)`,
/// which Polars makes of `[]`) are an error only for a ring that has one.
fn rings<'a>(array: &'a dyn Array, point: &DataType) -> Result<Rings<'a>, String> {
    let list = downcast::<ListArray<i64>>(array, "a point ring")?;
    let points = coordinates(list.values().as_ref(), point);
    match points {
        Err(msg) if *point != DataType::Null => Err(msg),
        points => Ok(Rings { list, points }),
    }
}

/// The `x` and `y` arrays of an array of `point` structs, by field name.
fn coordinates<'a>(array: &'a dyn Array, point: &DataType) -> Result<Points<'a>, String> {
    named_f64(array, point, POINT_FIELD_SPELLINGS, "Point")
}

/// The `Float64` field arrays of an array of `dtype` structs, the `i`th
/// found under any of `spellings[i]` (the first being its name in errors).
fn named_f64<'a, const N: usize>(
    array: &'a dyn Array,
    dtype: &DataType,
    spellings: [&[&'static str]; N],
    what: &str,
) -> Result<Fields<'a, N>, String> {
    let DataType::Struct(fields) = dtype else {
        return Err(format!(
            "Expected Struct for {}, got {dtype}",
            what.to_lowercase()
        ));
    };
    let st = downcast::<StructArray>(array, what)?;
    let arrays = spellings.map(|names| {
        let name = names[0];
        let idx = fields
            .iter()
            .position(|f| names.contains(&f.name().as_str()))
            .ok_or_else(|| format!("{what} struct missing '{name}' field"))?;
        if fields[idx].dtype() != &DataType::Float64 {
            return Err(format!("{name} field must be f64"));
        }
        downcast::<PrimitiveArray<f64>>(st.values()[idx].as_ref(), "a coordinate")
            .map(|array| (name, array))
    });
    let mut found = Vec::with_capacity(N);
    for array in arrays {
        found.push(array?);
    }
    let found: [_; N] = found
        .try_into()
        .map_err(|_| "internal: field count".to_string())?;
    Ok((st, found))
}

/// The fields of struct `k`: a null field is an error, not a stand-in 0.0,
/// and so is a NaN or infinite one, which has no position either.
fn values<const N: usize>(
    fields: &Fields<'_, N>,
    k: usize,
    what: &str,
) -> Result<[f64; N], String> {
    let mut out = [0.0; N];
    for (slot, (name, array)) in out.iter_mut().zip(&fields.1) {
        let v = array
            .get(k)
            .ok_or_else(|| format!("a {what} has a null {name}"))?;
        if !v.is_finite() {
            return Err(format!("a {what} has a non-finite {name} ({v})"));
        }
        *slot = v;
    }
    Ok(out)
}

/// Refuse a column of `dtype` that holds no `kind` in any row, as its reader
/// would refuse it on the first row with a value: asked of an empty column of
/// that type, so there is no second list of the accepted forms.
pub(crate) fn check_column_type(kind: ColumnKind, dtype: &DataType) -> Result<(), String> {
    let empty = Series::new_empty(PlSmallStr::EMPTY, dtype);
    match kind {
        ColumnKind::Contours => ContourColumn::new(&empty).chunks.layout(),
        ColumnKind::OneContour => {
            one_per_row(Arity::of(dtype), "contour")?;
            ContourColumn::new(&empty).chunks.layout()
        }
        ColumnKind::Points => PointColumn::new(&empty).0.chunks.layout(),
        ColumnKind::OnePoint => {
            one_per_row(Arity::of_points(dtype), "point")?;
            PointColumn::new(&empty).0.chunks.layout()
        }
        ColumnKind::BBoxes => BBoxColumn::new(&empty).0.chunks.layout(),
        ColumnKind::OneBBox => {
            one_per_row(Arity::of_bboxes(dtype), "bbox")?;
            BBoxColumn::new(&empty).0.chunks.layout()
        }
        ColumnKind::BBoxSet if Arity::of_bboxes(dtype) == Arity::Single => Err(format!(
            "expected a set of boxes per row (List[BBOX_SCHEMA]), got {dtype}; \
             group one box per row into lists first (`.implode()` over an \
             image's rows)"
        )),
        ColumnKind::BBoxSet => BBoxColumn::new(&empty).0.chunks.layout(),
        ColumnKind::Regions => match RegionColumn::new(&empty) {
            RegionColumn::BBoxes(column) => column.0.chunks.layout(),
            RegionColumn::Contours(column) => column.chunks.layout(),
        },
        ColumnKind::Grid => crate::graph::decode::check_grid_type(dtype, None),
        ColumnKind::Numbers => match dtype {
            DataType::List(inner) | DataType::Array(inner, _)
                if inner.is_primitive_numeric() || **inner == DataType::Null =>
            {
                Ok(())
            }
            other => Err(format!(
                "expected a column of lists of numbers, got {other}"
            )),
        },
        ColumnKind::Text => Ok(()),
    }
}

/// Refuse a set per row where one `what` per row is read: which of the set is
/// meant has no default.
fn one_per_row(arity: Arity, what: &str) -> Result<(), String> {
    match arity {
        Arity::Single => Ok(()),
        Arity::Set => Err(format!(
            "expected one {what} per row, got a {what} set: .explode() it first"
        )),
    }
}

/// A column's chunks, each with what its reader resolved from it, and the
/// one way a row is located in them.
///
/// **Scalar broadcasting**: a one-row column — a literal operand, or one the
/// optimiser folded back into a literal — is that row for every row, as
/// [`ParamCol`](crate::params::ParamCol) reads a one-row parameter. Without it
/// every operand built from literals failed with "row 1 out of bounds".
struct Chunks<'a, T> {
    chunks: Vec<(&'a dyn Array, T)>,
    broadcast: bool,
}

impl<'a, T> Chunks<'a, T> {
    /// Resolve each of `series`'s chunks with `resolve`.
    fn new(series: &'a Series, resolve: impl Fn(&'a dyn Array) -> T) -> Self {
        Chunks {
            chunks: series
                .chunks()
                .iter()
                .map(|chunk| {
                    let chunk = chunk.as_ref();
                    (chunk, resolve(chunk))
                })
                .collect(),
            broadcast: series.len() == 1,
        }
    }

    /// The chunk holding column row `row`, and the row's index within it.
    fn locate(&self, row: usize) -> PolarsResult<(&(&'a dyn Array, T), usize)> {
        let mut i = if self.broadcast { 0 } else { row };
        for chunk in &self.chunks {
            if i < chunk.0.len() {
                return Ok((chunk, i));
            }
            i -= chunk.0.len();
        }
        polars_bail!(OutOfBounds: "internal: a geometry row past the column's end")
    }
}

impl<T> Chunks<'_, Result<T, String>> {
    /// Why no row of the column can be read, if none can.
    fn layout(&self) -> Result<(), String> {
        self.chunks
            .iter()
            .try_for_each(|(_, rows)| rows.as_ref().map(drop).map_err(String::clone))
    }
}

/// A column of structs of `N` numbers, one per row or a list of them
/// ([`Arity::Set`]): what a point and a box column both are.
struct Structs<'a, const N: usize> {
    arity: Arity,
    chunks: Chunks<'a, Result<StructRows<'a, N>, String>>,
}

enum StructRows<'a, const N: usize> {
    Single(Fields<'a, N>),
    Set(&'a ListArray<i64>, Fields<'a, N>),
}

impl<'a, const N: usize> Structs<'a, N> {
    /// Resolve `series`'s layout, chunk by chunk: the structs' fields by
    /// their `spellings`. Reads no rows.
    fn new(series: &'a Series, arity: Arity, spellings: [&[&'static str]; N], what: &str) -> Self {
        let dtype = series.dtype();
        let chunks = Chunks::new(series, |chunk| match (arity, dtype) {
            (Arity::Set, DataType::List(elem)) => {
                let list = downcast::<ListArray<i64>>(chunk, "a geometry set")?;
                named_f64(list.values().as_ref(), elem, spellings, what)
                    .map(|fields| StructRows::Set(list, fields))
            }
            _ => named_f64(chunk, dtype, spellings, what).map(StructRows::Single),
        });
        Structs { arity, chunks }
    }

    /// Call `f` with each struct of row `row`, read by `read`, a null one as
    /// `None`. `false` for a null row.
    #[inline]
    fn each<T>(
        &self,
        row: usize,
        read: impl Fn(&Fields<'a, N>, usize) -> Result<T, String>,
        mut f: impl FnMut(Option<&T>) -> PolarsResult<()>,
    ) -> PolarsResult<bool> {
        let ((array, rows), i) = self.chunks.locate(row)?;
        if !array.is_valid(i) {
            return Ok(false);
        }
        let read = |fields, k| read(fields, k).map_err(|msg| polars_err!(ComputeError: "{}", msg));
        match rows {
            Err(msg) => return Err(column_error(msg)),
            Ok(StructRows::Single(fields)) => f(Some(&read(fields, i)?))?,
            Ok(StructRows::Set(list, fields)) => {
                let (start, end) = list.offsets().start_end(i);
                for k in start..end {
                    if fields.0.is_valid(k) {
                        f(Some(&read(fields, k)?))?;
                    } else {
                        f(None)?;
                    }
                }
            }
        }
        Ok(true)
    }
}

/// Row `row`'s one member, for an operand of one per row (a rotation's
/// origin, a frame), or `None` for a null row. A set is refused.
fn one_of<M: MemberColumn<Scratch = ()>>(
    column: &M,
    row: usize,
    what: &str,
) -> PolarsResult<Option<M::Member>>
where
    M::Member: Copy,
{
    one_per_row(column.arity(), what).map_err(column_error)?;
    let mut one = None;
    column.each(row, &mut (), |member| {
        one = member.copied();
        Ok(())
    })?;
    Ok(one)
}

/// A point column's rows: one `{x, y}` struct per row, or a point set
/// (`List({x, y})`, [`Arity::Set`]) per row.
pub(crate) struct PointColumn<'a>(Structs<'a, 2>);

impl<'a> PointColumn<'a> {
    /// Resolve `series`'s layout. Reads no rows.
    pub(crate) fn new(series: &'a Series) -> Self {
        let arity = Arity::of_points(series.dtype());
        PointColumn(Structs::new(series, arity, POINT_FIELD_SPELLINGS, "Point"))
    }

    /// Row `row`'s one point ([`one_of`]).
    pub(crate) fn get(&self, row: usize) -> PolarsResult<Option<Point>> {
        one_of(self, row, "point")
    }
}

impl MemberColumn for PointColumn<'_> {
    type Member = Point;
    type Scratch = ();

    fn arity(&self) -> Arity {
        self.0.arity
    }

    #[inline]
    fn each(
        &self,
        row: usize,
        _: &mut (),
        f: impl FnMut(Option<&Point>) -> PolarsResult<()>,
    ) -> PolarsResult<bool> {
        self.0.each(
            row,
            |points, k| values(points, k, "point").map(|[x, y]| Point::new(x, y)),
            f,
        )
    }
}

/// Bbox `k` of an array of bbox structs.
///
/// A negative size is refused, as a non-finite field is: it is no box, and
/// it comes from corner data (`xyxy`) read as corner-and-size or the
/// reverse, which every reader would otherwise score or crop as if it were
/// meant. A zero size is a degenerate box, and is read.
fn bbox_at(fields: &Fields<'_, 4>, k: usize) -> Result<BoundingBox, String> {
    let [x, y, w, h] = values(fields, k, "bbox")?;
    for (name, size) in [("width", w), ("height", h)] {
        if size < 0.0 {
            return Err(format!(
                "a bbox has a negative {name} ({size}); a bbox is \
                 {{x, y, width, height}}, so check the format its coordinates \
                 were read in (`bbox_from_coords(format=)`, `box_format=`)"
            ));
        }
    }
    Ok(BoundingBox::new(x, y, w, h))
}

/// A bbox column's rows: one `{x, y, width, height}` struct per row, or a
/// list of them ([`Arity::Set`]).
pub(crate) struct BBoxColumn<'a>(Structs<'a, 4>);

impl<'a> BBoxColumn<'a> {
    /// Resolve `series`'s layout. Reads no rows.
    pub(crate) fn new(series: &'a Series) -> Self {
        let spellings: [&[&'static str]; 4] =
            std::array::from_fn(|i| std::slice::from_ref(&BBOX_FIELD_NAMES[i]));
        let arity = Arity::of_bboxes(series.dtype());
        BBoxColumn(Structs::new(series, arity, spellings, "BBox"))
    }

    /// Row `row`'s bboxes — exactly one for a single-bbox column — or `None`
    /// for a null row. A null box inside a set is `None` in its place, as for
    /// [`ContourColumn::outlines`].
    pub(crate) fn row(&self, row: usize) -> PolarsResult<Option<Vec<Option<BoundingBox>>>> {
        let mut boxes = Vec::new();
        let present = self.each(row, &mut (), |b| {
            boxes.push(b.copied());
            Ok(())
        })?;
        Ok(present.then_some(boxes))
    }

    /// Row `row`'s one bbox ([`one_of`]).
    pub(crate) fn single(&self, row: usize) -> PolarsResult<Option<BoundingBox>> {
        one_of(self, row, "bbox")
    }
}

impl MemberColumn for BBoxColumn<'_> {
    type Member = BoundingBox;
    type Scratch = ();

    fn arity(&self) -> Arity {
        self.0.arity
    }

    #[inline]
    fn each(
        &self,
        row: usize,
        _: &mut (),
        f: impl FnMut(Option<&BoundingBox>) -> PolarsResult<()>,
    ) -> PolarsResult<bool> {
        self.0.each(row, bbox_at, f)
    }
}

/// A column of regions: bboxes or contours (regions or lines), one or a list
/// per row, each read as the box it occupies — a bbox as it is, a contour as
/// its bounding box. Which it holds is read from the dtype (a struct with the
/// bbox fields is a bbox; anything else is read as contours), as every
/// geometry column's layout is.
pub(crate) enum RegionColumn<'a> {
    BBoxes(BBoxColumn<'a>),
    Contours(ContourColumn<'a>),
}

impl<'a> RegionColumn<'a> {
    /// Resolve `series`'s layout. Reads no rows.
    pub(crate) fn new(series: &'a Series) -> Self {
        let elem = match series.dtype() {
            DataType::List(inner) => inner.as_ref(),
            dtype => dtype,
        };
        if crate::namespaces::arity::is_bbox_dtype(elem) {
            RegionColumn::BBoxes(BBoxColumn::new(series))
        } else {
            RegionColumn::Contours(ContourColumn::new(series))
        }
    }

    /// Row `row`'s boxes, in order, or `None` for a null row; a null member
    /// is `None` in its place. A contour with no point has no box and is
    /// refused.
    pub(crate) fn row(&self, row: usize) -> PolarsResult<Option<Vec<Option<BoundingBox>>>> {
        match self {
            RegionColumn::BBoxes(column) => column.row(row),
            RegionColumn::Contours(column) => {
                let Some(outlines) = column.outlines(row)? else {
                    return Ok(None);
                };
                outlines
                    .iter()
                    .enumerate()
                    .map(|(k, outline)| {
                        outline
                            .as_ref()
                            .map(|o| {
                                o.bounding_box().ok_or_else(|| {
                                    polars_err!(ComputeError: "region {k} is a contour with no points")
                                })
                            })
                            .transpose()
                    })
                    .collect::<PolarsResult<_>>()
                    .map(Some)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use polars::prelude::*;
    use view_buffer::geometry::contour::{Contour, Point};

    use super::ContourColumn;
    use crate::namespaces::arity::Arity;
    use crate::namespaces::members::MemberOutput;

    fn square(x0: f64, with_hole: bool) -> Contour {
        let exterior = vec![
            Point::new(x0, 0.0),
            Point::new(x0 + 10.0, 0.0),
            Point::new(x0 + 10.0, 10.0),
            Point::new(x0, 10.0),
        ];
        if with_hole {
            Contour::with_holes(
                exterior,
                vec![
                    vec![
                        Point::new(x0 + 4.0, 4.0),
                        Point::new(x0 + 6.0, 4.0),
                        Point::new(x0 + 6.0, 6.0),
                    ],
                    vec![
                        Point::new(x0 + 1.0, 1.0),
                        Point::new(x0 + 2.0, 1.0),
                        Point::new(x0 + 2.0, 2.0),
                    ],
                ],
            )
        } else {
            Contour::new(exterior)
        }
    }

    /// A column in the canonical schema, written by the contour writer.
    fn written(rows: Vec<Option<Vec<Contour>>>, arity: Arity) -> Series {
        let elem = crate::namespaces::schema::contour_struct_dtype();
        let rows = rows
            .into_iter()
            .map(|r| r.map(|members| members.into_iter().map(Some).collect()))
            .collect();
        Contour::column("c".into(), rows, arity, &elem).unwrap()
    }

    /// Every row's members, each present ([`read_members`] keeps a null one).
    fn read_all(series: &Series) -> Vec<Option<Vec<Contour>>> {
        read_members(series)
            .into_iter()
            .map(|r| {
                r.map(|members| {
                    members
                        .into_iter()
                        .map(|m| m.expect("a null member"))
                        .collect()
                })
            })
            .collect()
    }

    fn read_members(series: &Series) -> Vec<Option<Vec<Option<Contour>>>> {
        let column = ContourColumn::new(series);
        (0..series.len()).map(|i| column.row(i).unwrap()).collect()
    }

    #[test]
    fn single_contours_round_trip() {
        let rows = vec![
            Some(vec![square(0.0, true)]),
            None,
            Some(vec![square(20.0, false)]),
        ];
        assert_eq!(read_all(&written(rows.clone(), Arity::Single)), rows);
    }

    #[test]
    fn contour_sets_round_trip() {
        let rows = vec![
            Some(vec![square(0.0, true), square(20.0, false)]),
            None,
            Some(vec![]),
            Some(vec![square(40.0, true)]),
        ];
        assert_eq!(read_all(&written(rows.clone(), Arity::Set)), rows);
    }

    #[test]
    fn sliced_and_multi_chunk_columns_read_the_right_rows() {
        let rows: Vec<Option<Vec<Contour>>> = (0..6)
            .map(|i| Some(vec![square(i as f64 * 20.0, i % 2 == 0)]))
            .collect();
        let whole = written(rows.clone(), Arity::Set);
        assert_eq!(read_all(&whole.slice(2, 3)), rows[2..5].to_vec());

        let mut chunked = written(rows[..2].to_vec(), Arity::Single);
        chunked
            .append(&written(rows[2..].to_vec(), Arity::Single))
            .unwrap();
        assert_eq!(chunked.chunks().len(), 2);
        assert_eq!(read_all(&chunked), rows);
    }

    /// A struct Series of points with the given field names and values.
    fn points(names: [&str; 2], xs: &[Option<f64>], ys: &[Option<f64>]) -> Series {
        let a = Series::new(names[0].into(), xs);
        let b = Series::new(names[1].into(), ys);
        StructChunked::from_series("p".into(), xs.len(), [a, b].iter())
            .unwrap()
            .into_series()
    }

    /// A column of bare rings (one `List[{x, y}]` per row).
    fn rings(rows: Vec<Option<Series>>) -> Series {
        let dtype = rows.iter().flatten().next().unwrap().dtype().clone();
        let values: Vec<AnyValue> = rows
            .into_iter()
            .map(|r| r.map_or(AnyValue::Null, AnyValue::List))
            .collect();
        Series::from_any_values_and_dtype(
            "r".into(),
            &values,
            &DataType::List(Box::new(dtype)),
            true,
        )
        .unwrap()
    }

    #[test]
    fn a_bare_ring_is_one_contour_with_its_points_read_by_name() {
        let ring = |names| points(names, &[Some(1.0), Some(2.0)], &[Some(3.0), Some(4.0)]);
        let expected = Contour::new(vec![Point::new(1.0, 3.0), Point::new(2.0, 4.0)]);
        for names in [["x", "y"], ["X", "Y"]] {
            let col = rings(vec![Some(ring(names)), None]);
            assert_eq!(
                read_all(&col),
                vec![Some(vec![expected.clone()]), None],
                "{names:?}"
            );
        }
        // Field order does not decide which coordinate is which.
        let swapped = points(["y", "x"], &[Some(3.0), Some(4.0)], &[Some(1.0), Some(2.0)]);
        assert_eq!(
            read_all(&rings(vec![Some(swapped)])),
            vec![Some(vec![expected])]
        );
    }

    #[test]
    fn a_set_of_bare_rings_and_its_null_elements() {
        let ring = points(["x", "y"], &[Some(1.0), Some(2.0)], &[Some(3.0), Some(4.0)]);
        let set_dtype = DataType::List(Box::new(ring.dtype().clone()));
        let inner = Series::from_any_values_and_dtype(
            "s".into(),
            &[
                AnyValue::List(ring.clone()),
                AnyValue::Null,
                AnyValue::List(ring),
            ],
            &set_dtype,
            true,
        )
        .unwrap();
        let col = Series::from_any_values_and_dtype(
            "c".into(),
            &[AnyValue::List(inner)],
            &DataType::List(Box::new(set_dtype)),
            true,
        )
        .unwrap();
        let one = Contour::new(vec![Point::new(1.0, 3.0), Point::new(2.0, 4.0)]);
        // A null contour inside a set keeps its place, so that a result
        // computed member by member lines up with the set.
        assert_eq!(
            read_members(&col),
            vec![Some(vec![Some(one.clone()), None, Some(one)])]
        );
    }

    #[test]
    fn a_struct_without_an_exterior_is_refused_on_a_non_null_row() {
        let ring = points(["x", "y"], &[Some(1.0)], &[Some(2.0)]);
        let renamed = StructChunked::from_series(
            "c".into(),
            1,
            [Series::new("points".into(), &[AnyValue::List(ring)])].iter(),
        )
        .unwrap()
        .into_series();
        let err = ContourColumn::new(&renamed).row(0).unwrap_err().to_string();
        assert!(err.contains("'exterior'"), "{err}");
        // A null row of an unreadable column is still just null.
        let nulls = Series::full_null("c".into(), 2, renamed.dtype());
        assert_eq!(read_all(&nulls), vec![None, None]);
    }

    /// A point with no coordinate is not a point at the origin: a null `x`
    /// or `y`, or a null point in a ring, is refused, naming the row.
    #[test]
    fn a_null_coordinate_is_refused() {
        let ok = points(["x", "y"], &[Some(1.0), Some(2.0)], &[Some(3.0), Some(4.0)]);
        for (xs, ys) in [
            ([Some(1.0), None], [Some(3.0), Some(4.0)]),
            ([Some(1.0), Some(2.0)], [None, Some(4.0)]),
        ] {
            let col = rings(vec![Some(ok.clone()), Some(points(["x", "y"], &xs, &ys))]);
            let column = ContourColumn::new(&col);
            assert!(column.row(0).is_ok());
            let err = column.row(1).unwrap_err().to_string();
            // The reader names no row: the row loop does (`GeomParams::map_rows`).
            assert!(err.contains("null") && !err.contains("(row"), "{err}");
        }
        // A null point struct in the ring.
        let null_point =
            Series::from_any_values_and_dtype("p".into(), &[AnyValue::Null], ok.dtype(), true)
                .unwrap();
        let mut ring = ok.clone();
        ring.append(&null_point).unwrap();
        let err = ContourColumn::new(&rings(vec![Some(ring)]))
            .row(0)
            .unwrap_err()
            .to_string();
        assert!(err.contains("null"), "{err}");
    }

    /// A coordinate that is NaN or infinite has no position, so it is
    /// refused like a null one, by every consumer: a NaN vertex panicked
    /// `convex_hull`, `iou`, `dice` and `simplify` in the geometry library,
    /// made `hausdorff_distance` `f64::MAX`, and left the bbox, winding and
    /// convexity finite but wrong.
    #[test]
    fn a_non_finite_coordinate_is_refused() {
        let ok = points(["x", "y"], &[Some(1.0), Some(2.0)], &[Some(3.0), Some(4.0)]);
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            // The bad coordinate is in the second point (row 1 as points).
            for (xs, ys) in [
                ([Some(1.0), Some(bad)], [Some(3.0), Some(4.0)]),
                ([Some(1.0), Some(2.0)], [Some(3.0), Some(bad)]),
            ] {
                let col = rings(vec![Some(ok.clone()), Some(points(["x", "y"], &xs, &ys))]);
                let column = ContourColumn::new(&col);
                assert!(column.row(0).is_ok());
                let err = column.row(1).unwrap_err().to_string();
                assert!(err.contains("non-finite") && !err.contains("(row"), "{err}");
                let pts = points(["x", "y"], &xs, &ys);
                let err = PointColumn::new(&pts).get(1).unwrap_err().to_string();
                assert!(err.contains("non-finite"), "{bad}: {err}");
            }
        }
    }

    #[test]
    fn coordinates_that_are_not_f64_are_refused() {
        let ring = Series::new("x".into(), &[1i64]);
        let pts = StructChunked::from_series(
            "p".into(),
            1,
            [ring, Series::new("y".into(), &[2i64])].iter(),
        )
        .unwrap()
        .into_series();
        let err = ContourColumn::new(&rings(vec![Some(pts)]))
            .row(0)
            .unwrap_err()
            .to_string();
        assert!(err.contains("f64"), "{err}");
    }

    /// A contour struct built from empty lists (`{"holes": []}` in Python)
    /// gets a `holes: List(Null)` field: an empty ring list of no particular
    /// type. That reads as no holes; a ring layout is checked only against a
    /// ring that has points to read.
    #[test]
    fn empty_rings_of_any_type_read_as_empty() {
        let ring = points(["x", "y"], &[Some(1.0), Some(2.0)], &[Some(3.0), Some(4.0)]);
        let empty = Series::new_empty("".into(), &DataType::Null);
        let contour = |exterior: Series, holes: Series| {
            StructChunked::from_series(
                "c".into(),
                1,
                [
                    Series::new("exterior".into(), &[AnyValue::List(exterior)]),
                    Series::new("holes".into(), &[AnyValue::List(holes)]),
                ]
                .iter(),
            )
            .unwrap()
            .into_series()
        };
        let col = contour(ring.clone(), empty.clone());
        assert!(
            matches!(col.dtype(), DataType::Struct(f) if f[1].dtype() == &DataType::List(Box::new(DataType::Null)))
        );
        let expected = Contour::new(vec![Point::new(1.0, 3.0), Point::new(2.0, 4.0)]);
        assert_eq!(read_all(&col), vec![Some(vec![expected])]);

        let col = contour(empty.clone(), empty);
        assert_eq!(read_all(&col), vec![Some(vec![Contour::new(vec![])])]);

        // A hole that does hold something must be a ring of points.
        let bad_hole = Series::new(
            "".into(),
            &[AnyValue::List(Series::new("".into(), &[1i64]))],
        );
        let err = ContourColumn::new(&contour(ring, bad_hole))
            .row(0)
            .unwrap_err()
            .to_string();
        assert!(err.contains("Expected Struct for point"), "{err}");
    }

    /// Reading a row allocates the contours and nothing else: the row's
    /// `Vec<Contour>`, and one `Vec<Point>` per ring (plus the `holes` vector
    /// of a contour that has holes). No per-row `Series`/`AnyValue` scaffolding.
    #[test]
    fn reading_a_row_allocates_only_its_contours() {
        // A 40-point exterior, so a ring vector that grew instead of being
        // sized up front would show as extra reallocations.
        let big = Contour::new(
            (0..40)
                .map(|i| Point::new(i as f64, (i * i) as f64))
                .collect(),
        );
        let rows = vec![Some(vec![big, square(20.0, true)])];
        let col = written(rows, Arity::Set);
        let column = ContourColumn::new(&col);
        let (row, allocations) = crate::test_alloc::large_allocations(1, || column.row(0));
        assert!(row.unwrap().is_some());
        // 1 (row) + 1 (first exterior) + 1 (second exterior) + 1 (its holes)
        // + 2 (two hole rings).
        assert_eq!(allocations, 6);
    }

    // ---- points and bboxes -------------------------------------------------

    use super::{BBoxColumn, PointColumn};
    use view_buffer::geometry::contour::BoundingBox;

    fn read_points(series: &Series) -> PolarsResult<Vec<Option<Point>>> {
        let column = PointColumn::new(series);
        (0..series.len()).map(|i| column.get(i)).collect()
    }

    #[test]
    fn points_are_read_by_field_name() {
        let expected = vec![Some(Point::new(1.0, 3.0)), Some(Point::new(2.0, 4.0))];
        for names in [["x", "y"], ["X", "Y"]] {
            let col = points(names, &[Some(1.0), Some(2.0)], &[Some(3.0), Some(4.0)]);
            assert_eq!(read_points(&col).unwrap(), expected, "{names:?}");
        }
        // Position does not decide the axis: `{y, x}` is not `{x, y}`.
        let swapped = points(["y", "x"], &[Some(3.0), Some(4.0)], &[Some(1.0), Some(2.0)]);
        assert_eq!(read_points(&swapped).unwrap(), expected);
    }

    #[test]
    fn a_null_point_row_is_none_and_a_null_coordinate_an_error() {
        let col = points(["x", "y"], &[Some(1.0), Some(2.0)], &[Some(3.0), Some(4.0)]);
        let nulls = Series::full_null("p".into(), 1, col.dtype());
        let mut with_null_row = col.clone();
        with_null_row.append(&nulls).unwrap();
        assert_eq!(with_null_row.chunks().len(), 2);
        assert_eq!(
            read_points(&with_null_row).unwrap(),
            vec![Some(Point::new(1.0, 3.0)), Some(Point::new(2.0, 4.0)), None]
        );
        let col = points(["x", "y"], &[Some(1.0), None], &[Some(3.0), Some(4.0)]);
        let err = PointColumn::new(&col).get(1).unwrap_err().to_string();
        assert!(err.contains("null x") && !err.contains("(row"), "{err}");
    }

    #[test]
    fn a_point_needs_f64_x_and_y() {
        let ints = StructChunked::from_series(
            "p".into(),
            1,
            [
                Series::new("x".into(), &[1i64]),
                Series::new("y".into(), &[2i64]),
            ]
            .iter(),
        )
        .unwrap()
        .into_series();
        let err = PointColumn::new(&ints).get(0).unwrap_err().to_string();
        assert!(err.contains("f64"), "{err}");
        let only_x =
            StructChunked::from_series("p".into(), 1, [Series::new("x".into(), &[1.0])].iter())
                .unwrap()
                .into_series();
        let err = PointColumn::new(&only_x).get(0).unwrap_err().to_string();
        assert!(err.contains("'y'"), "{err}");
    }

    /// A bbox struct column with fields in the given order.
    fn bboxes(names: [&str; 4], values: [&[Option<f64>]; 4]) -> Series {
        let fields: Vec<Series> = names
            .iter()
            .zip(values)
            .map(|(n, v)| Series::new((*n).into(), v))
            .collect();
        StructChunked::from_series("b".into(), values[0].len(), fields.iter())
            .unwrap()
            .into_series()
    }

    #[test]
    fn bboxes_are_read_by_field_name_single_or_as_a_set() {
        let col = bboxes(
            ["height", "width", "y", "x"],
            [&[Some(4.0)], &[Some(3.0)], &[Some(2.0)], &[Some(1.0)]],
        );
        let expected = BoundingBox::new(1.0, 2.0, 3.0, 4.0);
        let column = BBoxColumn::new(&col);
        assert_eq!(column.single(0).unwrap(), Some(expected));
        assert_eq!(column.row(0).unwrap(), Some(vec![Some(expected)]));

        let set = Series::new("s".into(), &[AnyValue::List(col.clone()), AnyValue::Null]);
        let column = BBoxColumn::new(&set);
        assert_eq!(column.row(0).unwrap(), Some(vec![Some(expected)]));
        assert_eq!(column.row(1).unwrap(), None);
        assert!(column.single(0).is_err(), "a set has no single bbox");
    }

    /// A negative size is no box: the usual cause is corner data (`xyxy`)
    /// read as corner-and-size, or the reverse, which scored every such box
    /// as a 0-IoU false positive. A zero size is a degenerate box,
    /// which annotation sets do hold, and is read.
    #[test]
    fn a_bbox_of_negative_size_is_refused_and_one_of_zero_size_is_read() {
        for (w, h, field) in [(-10.0, 4.0, "width"), (3.0, -0.5, "height")] {
            let col = bboxes(
                ["x", "y", "width", "height"],
                [&[Some(1.0)], &[Some(2.0)], &[Some(w)], &[Some(h)]],
            );
            let err = BBoxColumn::new(&col).single(0).unwrap_err().to_string();
            assert!(err.contains(&format!("negative {field}")), "{err}");
            assert!(err.contains("format"), "names the likely cause: {err}");
        }
        let col = bboxes(
            ["x", "y", "width", "height"],
            [&[Some(1.0)], &[Some(2.0)], &[Some(0.0)], &[Some(0.0)]],
        );
        let zero = BoundingBox::new(1.0, 2.0, 0.0, 0.0);
        assert_eq!(BBoxColumn::new(&col).single(0).unwrap(), Some(zero));
    }

    #[test]
    fn a_bbox_with_a_null_or_missing_field_is_refused() {
        let col = bboxes(
            ["x", "y", "width", "height"],
            [&[Some(1.0)], &[Some(2.0)], &[None], &[Some(4.0)]],
        );
        let err = BBoxColumn::new(&col).single(0).unwrap_err().to_string();
        assert!(err.contains("null width") && !err.contains("(row"), "{err}");
        let three = StructChunked::from_series(
            "b".into(),
            1,
            ["x", "y", "width"]
                .iter()
                .map(|n| Series::new((*n).into(), &[1.0]))
                .collect::<Vec<_>>()
                .iter(),
        )
        .unwrap()
        .into_series();
        let err = BBoxColumn::new(&three).single(0).unwrap_err().to_string();
        assert!(err.contains("'height'"), "{err}");
    }
}
