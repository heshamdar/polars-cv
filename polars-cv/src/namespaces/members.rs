//! The geometry functions' member-wise results: one per contour, point or box
//! of a row, computed as the column is read and written straight into the
//! result's arrays.
//!
//! A geometry column holds one member per row or a set of them
//! ([`Arity`]), and a member-wise function (an area, a transform, a test)
//! gives one result per member in the same arity. [`map_members`] runs one over
//! a column and [`zip_members`] over two, reading each member through its
//! column's [`MemberColumn::each`] and pushing each result onto the growing
//! column of its type ([`MemberOutput`]). Nothing is held per row, so what a
//! row costs is reading it and computing its result: a vector per row, one
//! per result and a value for each number made these ten times as slow.
//!
//! A null member's result is null, in its place. A row that fails under
//! `on_error("null")`, or reads a null parameter under `on_null("null")`, is
//! null whatever its earlier members gave.

use polars::prelude::*;
use polars_arrow::array::{
    Array, BooleanArray, FixedSizeListArray, ListArray, PrimitiveArray, StructArray, Utf8ViewArray,
};
use polars_arrow::bitmap::{Bitmap, MutableBitmap};
use polars_arrow::offset::Offsets;
use view_buffer::geometry::contour::{BoundingBox, Contour, Outline, Point};

use crate::namespaces::arity::Arity;
use crate::namespaces::params::GeomParams;
use crate::namespaces::schema::{
    bbox_struct_dtype, contour_struct_dtype, extend_ends, last, list, point_struct_dtype,
    ContourValues,
};

// ============================================================================
// Reading members
// ============================================================================

/// A geometry column read member by member.
pub(crate) trait MemberColumn: Sync {
    type Member;
    /// Where a member is read to, kept from row to row so that its memory is.
    type Scratch: Default;

    fn arity(&self) -> Arity;

    /// Call `f` with each member of row `row`, a null one as `None`. `false`,
    /// with no call, for a null row.
    fn each(
        &self,
        row: usize,
        scratch: &mut Self::Scratch,
        f: impl FnMut(Option<&Self::Member>) -> PolarsResult<()>,
    ) -> PolarsResult<bool>;
}

// ============================================================================
// Collecting results
// ============================================================================

/// A result per member, and the arrays a column of them is built in.
pub(crate) trait MemberOutput: Sized + Send {
    /// The values pushed so far. A null one has a stand-in, under a cleared
    /// validity bit.
    type Values: Default + Send;

    /// Make room for `members` more, where one's size is known.
    fn reserve(_values: &mut Self::Values, _members: usize) {}
    fn push(values: &mut Self::Values, value: Option<Self>);
    /// Take back all but the first `len` values.
    fn truncate(values: &mut Self::Values, len: usize);
    /// `other`'s values after `values`'.
    fn append(values: &mut Self::Values, other: Self::Values);
    /// The array of the values, of type `elem`.
    fn array(
        values: Self::Values,
        elem: &DataType,
        validity: Option<Bitmap>,
    ) -> PolarsResult<Box<dyn Array>>;

    /// The column of `rows` — per row `None` (a null row) or a result per
    /// member — in `arity`, for a result that is not computed member by member.
    fn column(
        name: PlSmallStr,
        rows: Vec<Option<Vec<Option<Self>>>>,
        arity: Arity,
        elem: &DataType,
    ) -> PolarsResult<Series> {
        let mut members = Members::new(arity, rows.len());
        for row in rows {
            match row {
                Some(results) => {
                    results.into_iter().for_each(|r| members.push(r));
                    members.end_row()?;
                }
                None => members.null_row(),
            }
        }
        members.into_series(name, elem)
    }
}

/// A growing column of member results.
pub(crate) struct Members<T: MemberOutput> {
    arity: Arity,
    values: T::Values,
    /// Whether each member's result is not null.
    valid: MutableBitmap,
    /// The rows ended.
    rows: usize,
    /// For a set per row, where each row's members end and whether it is not
    /// null.
    ends: Vec<usize>,
    valid_rows: MutableBitmap,
}

impl<T: MemberOutput> Members<T> {
    /// None yet, of `rows` to come.
    fn new(arity: Arity, rows: usize) -> Self {
        let mut values = T::Values::default();
        if arity == Arity::Single {
            T::reserve(&mut values, rows);
        }
        Members {
            arity,
            values,
            valid: MutableBitmap::new(),
            rows: 0,
            ends: Vec::new(),
            valid_rows: MutableBitmap::new(),
        }
    }

    #[inline]
    fn push(&mut self, value: Option<T>) {
        self.valid.push(value.is_some());
        T::push(&mut self.values, value);
    }

    /// End a row, whose members have been pushed.
    #[inline]
    fn end_row(&mut self) -> PolarsResult<()> {
        self.rows += 1;
        if self.arity == Arity::Set {
            self.ends.push(self.valid.len());
            self.valid_rows.push(true);
        } else if self.valid.len() != self.rows {
            polars_bail!(ComputeError:
                "internal: a row of one member gave another number of results");
        }
        Ok(())
    }

    /// End a row as null, taking back what was pushed for it.
    fn null_row(&mut self) {
        let start = match self.arity {
            Arity::Single => self.rows,
            Arity::Set => self.ends.last().copied().unwrap_or(0),
        };
        if self.valid.len() > start {
            truncate_bits(&mut self.valid, start);
            T::truncate(&mut self.values, start);
        }
        self.rows += 1;
        if self.arity == Arity::Set {
            self.ends.push(start);
            self.valid_rows.push(false);
        } else {
            self.push(None);
        }
    }

    /// The rows of `other` after these.
    fn append(&mut self, other: Self) {
        let start = self.valid.len();
        self.rows += other.rows;
        self.ends.extend(other.ends.iter().map(|end| start + end));
        self.valid.extend_from_bitmap(&other.valid.freeze());
        self.valid_rows
            .extend_from_bitmap(&other.valid_rows.freeze());
        T::append(&mut self.values, other.values);
    }

    /// The column, of the type declared for results of type `elem`.
    fn into_series(self, name: PlSmallStr, elem: &DataType) -> PolarsResult<Series> {
        let some_null = |bits: MutableBitmap| {
            let bits = bits.freeze();
            (bits.unset_bits() > 0).then_some(bits)
        };
        let members = T::array(self.values, elem, some_null(self.valid))?;
        let array = match self.arity {
            Arity::Single => members,
            Arity::Set => {
                let mut start = 0;
                let lengths = self
                    .ends
                    .iter()
                    .map(|&end| end - std::mem::replace(&mut start, end));
                let offsets = Offsets::<i64>::try_from_lengths(lengths)?;
                ListArray::<i64>::try_new(
                    ListArray::<i64>::default_datatype(members.dtype().clone()),
                    offsets.into(),
                    members,
                    some_null(self.valid_rows),
                )?
                .boxed()
            }
        };
        let series = Series::from_arrow(name, array)?;
        let declared = self.arity.wrap(elem.clone());
        if series.dtype() != &declared {
            polars_bail!(ComputeError:
                "internal: a geometry result is declared {declared:?}, but built as {:?}",
                series.dtype()
            );
        }
        Ok(series)
    }
}

/// All but the first `len` bits taken back: a row's, so a few.
fn truncate_bits(bits: &mut MutableBitmap, len: usize) {
    while bits.len() > len {
        bits.pop();
    }
}

/// `N` numbers per member, each in a column of its own.
pub(crate) struct Numbers<const N: usize>([Vec<f64>; N]);

impl<const N: usize> Default for Numbers<N> {
    fn default() -> Self {
        Numbers(std::array::from_fn(|_| Vec::new()))
    }
}

impl<const N: usize> Numbers<N> {
    #[inline]
    fn push(&mut self, row: [f64; N]) {
        for (column, v) in self.0.iter_mut().zip(row) {
            column.push(v);
        }
    }
    fn truncate(&mut self, len: usize) {
        self.0.iter_mut().for_each(|column| column.truncate(len));
    }
    fn append(&mut self, other: Self) {
        for (column, more) in self.0.iter_mut().zip(other.0) {
            column.extend_from_slice(&more);
        }
    }
    /// The struct `dtype`, a field per column.
    fn into_struct(
        self,
        dtype: &DataType,
        validity: Option<Bitmap>,
    ) -> PolarsResult<Box<dyn Array>> {
        let len = self.0[0].len();
        // A null struct's fields are null too, as Polars makes them.
        let fields = self
            .0
            .map(|column| {
                PrimitiveArray::from_vec(column)
                    .with_validity(validity.clone())
                    .boxed()
            })
            .to_vec();
        let dtype = dtype.to_arrow(CompatLevel::newest());
        Ok(StructArray::try_new(dtype, len, fields, validity)?.boxed())
    }
}

/// The [`MemberOutput`] of a type that is `N` numbers, each in a column of its
/// own; `$array` builds the array of them.
macro_rules! numbers {
    ($t:ty, $n:literal, |$v:ident| $row:expr, |$values:ident, $elem:ident, $validity:ident| $array:expr) => {
        impl MemberOutput for $t {
            type Values = Numbers<$n>;
            fn reserve(values: &mut Self::Values, members: usize) {
                values
                    .0
                    .iter_mut()
                    .for_each(|column| column.reserve(members));
            }
            #[inline]
            fn push(values: &mut Self::Values, value: Option<Self>) {
                values.push(value.map_or([0.0; $n], |$v| $row));
            }
            fn truncate(values: &mut Self::Values, len: usize) {
                values.truncate(len);
            }
            fn append(values: &mut Self::Values, other: Self::Values) {
                values.append(other);
            }
            fn array(
                $values: Self::Values,
                $elem: &DataType,
                $validity: Option<Bitmap>,
            ) -> PolarsResult<Box<dyn Array>> {
                $array
            }
        }
    };
}

numbers!(f64, 1, |v| [v], |values, _elem, validity| {
    let [column] = values.0;
    Ok(PrimitiveArray::from_vec(column)
        .with_validity(validity)
        .boxed())
});
numbers!(Point, 2, |p| [p.x, p.y], |values, elem, validity| values
    .into_struct(elem, validity));
numbers!(
    BoundingBox,
    4,
    |b| [b.x, b.y, b.width, b.height],
    |values, elem, validity| values.into_struct(elem, validity)
);

/// A fixed number of values, `Array(Float64, N)`, one after the other.
impl<const N: usize> MemberOutput for [f64; N] {
    type Values = Vec<f64>;
    fn reserve(values: &mut Self::Values, members: usize) {
        values.reserve(members * N);
    }
    #[inline]
    fn push(values: &mut Self::Values, value: Option<Self>) {
        values.extend_from_slice(&value.unwrap_or([0.0; N]));
    }
    fn truncate(values: &mut Self::Values, len: usize) {
        values.truncate(len * N);
    }
    fn append(values: &mut Self::Values, other: Self::Values) {
        values.extend_from_slice(&other);
    }
    fn array(
        values: Self::Values,
        elem: &DataType,
        validity: Option<Bitmap>,
    ) -> PolarsResult<Box<dyn Array>> {
        let len = values.len() / N;
        let dtype = elem.to_arrow(CompatLevel::newest());
        // A null member's values are null too, as its fields are in a struct:
        // `arr.get` of Polars 2.0 reads them whatever the member is.
        let each: Option<Bitmap> = validity
            .as_ref()
            .map(|bits| bits.iter().flat_map(|bit| [bit; N]).collect());
        let values = PrimitiveArray::from_vec(values).with_validity(each).boxed();
        Ok(FixedSizeListArray::try_new(dtype, len, values, validity)?.boxed())
    }
}

/// A list of pairs, `List(Array(Float64, 2))`: a flat array of them, and where
/// each member's end.
impl MemberOutput for Vec<[f64; 2]> {
    type Values = (Vec<f64>, Vec<i64>);
    fn push((flat, ends): &mut Self::Values, value: Option<Self>) {
        flat.extend(value.iter().flatten().flatten());
        ends.push((flat.len() / 2) as i64);
    }
    fn truncate((flat, ends): &mut Self::Values, len: usize) {
        ends.truncate(len);
        flat.truncate(2 * last(ends) as usize);
    }
    fn append((flat, ends): &mut Self::Values, other: Self::Values) {
        flat.extend_from_slice(&other.0);
        extend_ends(ends, &other.1);
    }
    fn array(
        (flat, ends): Self::Values,
        _elem: &DataType,
        validity: Option<Bitmap>,
    ) -> PolarsResult<Box<dyn Array>> {
        let pairs = <[f64; 2]>::array(flat, &<[f64; 2]>::dtype(), None)?;
        Ok(list(ends, pairs)?.with_validity(validity))
    }
}

impl MemberOutput for bool {
    type Values = MutableBitmap;
    #[inline]
    fn push(values: &mut Self::Values, value: Option<Self>) {
        values.push(value.unwrap_or(false));
    }
    fn truncate(values: &mut Self::Values, len: usize) {
        truncate_bits(values, len);
    }
    fn append(values: &mut Self::Values, other: Self::Values) {
        values.extend_from_bitmap(&other.freeze());
    }
    fn array(
        values: Self::Values,
        _elem: &DataType,
        validity: Option<Bitmap>,
    ) -> PolarsResult<Box<dyn Array>> {
        let dtype = ArrowDataType::Boolean;
        Ok(BooleanArray::try_new(dtype, values.freeze(), validity)?.boxed())
    }
}

/// A name out of a few.
impl MemberOutput for &'static str {
    type Values = Vec<&'static str>;
    fn push(values: &mut Self::Values, value: Option<Self>) {
        values.push(value.unwrap_or(""));
    }
    fn truncate(values: &mut Self::Values, len: usize) {
        values.truncate(len);
    }
    fn append(values: &mut Self::Values, other: Self::Values) {
        values.extend(other);
    }
    fn array(
        values: Self::Values,
        _elem: &DataType,
        validity: Option<Bitmap>,
    ) -> PolarsResult<Box<dyn Array>> {
        Ok(Utf8ViewArray::from_slice_values(values)
            .with_validity(validity)
            .boxed())
    }
}

macro_rules! contours {
    ($t:ty) => {
        impl MemberOutput for $t {
            type Values = ContourValues;
            fn push(values: &mut Self::Values, value: Option<Self>) {
                match &value {
                    Some(contour) => values.push(contour),
                    None => values.push_empty(),
                }
            }
            fn truncate(values: &mut Self::Values, len: usize) {
                values.truncate(len);
            }
            fn append(values: &mut Self::Values, other: Self::Values) {
                values.append(other);
            }
            fn array(
                values: Self::Values,
                _elem: &DataType,
                validity: Option<Bitmap>,
            ) -> PolarsResult<Box<dyn Array>> {
                Ok(values.into_array()?.with_validity(validity))
            }
        }
    };
}
contours!(Contour);
contours!(Outline);

/// Anything else: a list, or a struct of its own.
impl MemberOutput for AnyValue<'static> {
    type Values = Vec<AnyValue<'static>>;
    fn push(values: &mut Self::Values, value: Option<Self>) {
        values.push(value.unwrap_or(AnyValue::Null));
    }
    fn truncate(values: &mut Self::Values, len: usize) {
        values.truncate(len);
    }
    fn append(values: &mut Self::Values, other: Self::Values) {
        values.extend(other);
    }
    fn array(
        values: Self::Values,
        elem: &DataType,
        _validity: Option<Bitmap>,
    ) -> PolarsResult<Box<dyn Array>> {
        // A null is a value of its own here.
        Series::from_any_values_and_dtype(PlSmallStr::EMPTY, &values, elem, true)
            .map(|s| s.rechunk().to_arrow(0, CompatLevel::newest()))
    }
}

/// The type of a column's elements where the result's type says it.
pub(crate) trait TypedOutput: MemberOutput {
    fn dtype() -> DataType;
}
impl TypedOutput for f64 {
    fn dtype() -> DataType {
        DataType::Float64
    }
}
impl TypedOutput for bool {
    fn dtype() -> DataType {
        DataType::Boolean
    }
}
impl TypedOutput for Point {
    fn dtype() -> DataType {
        point_struct_dtype()
    }
}
impl TypedOutput for BoundingBox {
    fn dtype() -> DataType {
        bbox_struct_dtype()
    }
}
impl TypedOutput for Outline {
    fn dtype() -> DataType {
        contour_struct_dtype()
    }
}
impl<const N: usize> TypedOutput for [f64; N] {
    fn dtype() -> DataType {
        DataType::Array(Box::new(DataType::Float64), N)
    }
}

// ============================================================================
// The row loops
// ============================================================================

/// Run `row` for every row, in ranges over the plugin's thread pool, each
/// growing a column of its own and keeping its scratch from row to row. `row`
/// pushes its members' results and says whether the row has a value.
fn collect_rows<S: Default, T: MemberOutput>(
    (name, len): (PlSmallStr, usize),
    params: &GeomParams,
    arity: Arity,
    elem: &DataType,
    row: impl Fn(&GeomParams, usize, &mut S, &mut Members<T>) -> PolarsResult<bool> + Sync,
) -> PolarsResult<Series> {
    let parts = params.map_ranges(len, |params, range| {
        let (mut scratch, mut members) = (S::default(), Members::new(arity, range.len()));
        for i in range {
            let run = || row(params, i, &mut scratch, &mut members);
            match params.at_row(i, len, run)? {
                Some(true) => members.end_row()?,
                Some(false) | None => members.null_row(),
            }
        }
        Ok(members)
    })?;
    let mut parts = parts.into_iter();
    let mut all = parts.next().unwrap_or_else(|| Members::new(arity, 0));
    parts.for_each(|part| all.append(part));
    all.into_series(name, elem)
}

/// **The one row loop of the member-wise functions of a column.** `context`
/// reads what a row's members share (per-row parameters, an operand of one
/// per row), as the row's first member is reached, so a null row reads
/// nothing; `None` nulls the row, as a null operand does. `f` gives each
/// member's result, a null one its own null.
pub(crate) fn map_members<M: MemberColumn, C, T: MemberOutput>(
    series: &Series,
    column: &M,
    params: &GeomParams,
    elem: &DataType,
    context: impl Fn(&GeomParams, usize) -> PolarsResult<Option<C>> + Sync,
    f: impl Fn(&C, &M::Member, &GeomParams, usize) -> PolarsResult<Option<T>> + Sync,
) -> PolarsResult<Series> {
    let named = (series.name().clone(), series.len());
    let row = |params: &GeomParams, i, scratch: &mut M::Scratch, out: &mut Members<T>| {
        let mut shared: Option<Option<C>> = None;
        let present = column.each(i, scratch, |member| {
            if shared.is_none() {
                shared = Some(context(params, i)?);
            }
            out.push(match (&shared, member) {
                (Some(Some(c)), Some(m)) => f(c, m, params, i)?,
                _ => None,
            });
            Ok(())
        })?;
        // A set of none reads them too: a null one nulls its row as well.
        if present && shared.is_none() {
            shared = Some(context(params, i)?);
        }
        Ok(present && !matches!(shared, Some(None)))
    };
    collect_rows(named, params, column.arity(), elem, row)
}

/// **The one row loop of the member-wise functions of two columns.** A set on
/// either side is matched with the other side's one member, which is read
/// once; `f` gets the operands in their order. (A set on both was refused as
/// the query was planned.) A null on either side is a null result.
pub(crate) fn zip_members<M: MemberColumn, T: MemberOutput>(
    series: &Series,
    (a, b): (&M, &M),
    arity: Arity,
    params: &GeomParams,
    elem: &DataType,
    f: impl Fn(&M::Member, &M::Member, &GeomParams, usize) -> PolarsResult<Option<T>> + Sync,
) -> PolarsResult<Series> {
    // The side of one member per row, then the side that may be a set.
    let swapped = a.arity() == Arity::Set;
    let (one, many) = if swapped { (b, a) } else { (a, b) };
    let named = (series.name().clone(), series.len());
    let row = |params: &GeomParams,
               i,
               (first, second): &mut (M::Scratch, M::Scratch),
               out: &mut Members<T>| {
        let mut matched = false;
        let present = one.each(i, first, |x| {
            matched = many.each(i, second, |y| {
                out.push(match (x, y) {
                    (Some(x), Some(y)) if swapped => f(y, x, params, i)?,
                    (Some(x), Some(y)) => f(x, y, params, i)?,
                    _ => None,
                });
                Ok(())
            })?;
            Ok(())
        })?;
        Ok(present && matched)
    };
    collect_rows(named, params, arity, elem, row)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::namespaces::columns::ContourColumn;
    use crate::namespaces::fns::ContourFn;
    use view_buffer::mode::Wire;

    fn square(x: f64, holes: usize) -> Contour {
        let ring = |x: f64, side: f64| {
            vec![
                Point::new(x, 0.0),
                Point::new(x + side, 0.0),
                Point::new(x + side, side),
                Point::new(x, side),
            ]
        };
        let holes = (0..holes).map(|h| ring(x + 1.0 + 2.0 * h as f64, 1.0));
        Contour::with_holes(ring(x, 20.0), holes.collect())
    }

    fn column(rows: Vec<Option<Vec<Option<Contour>>>>, arity: Arity) -> Series {
        Contour::column("c".into(), rows, arity, &contour_struct_dtype()).unwrap()
    }

    fn params<'a>(inputs: &'a [Series], on_error: &str) -> GeomParams<'a> {
        let kwargs = serde_json::from_value(serde_json::json!({
            "args": {}, "on_null": "raise", "on_error": on_error
        }))
        .unwrap();
        GeomParams::parse::<ContourFn<Wire>>(inputs, kwargs, "contour_flip")
            .unwrap()
            .1
    }

    /// Each member's result from its first x: an error for a negative one.
    fn starts(series: &Series, on_error: &str) -> PolarsResult<Series> {
        let inputs = [series.clone()];
        map_members(
            series,
            &ContourColumn::new(series),
            &params(&inputs, on_error),
            &contour_struct_dtype(),
            |_, _| Ok(Some(())),
            |(), outline, _, _| {
                polars_ensure!(outline.exterior()[0].x >= 0.0, ComputeError: "negative");
                Ok(Some(outline.clone()))
            },
        )
    }

    /// A row that fails after some of its members, under `on_error="null"`,
    /// is a null row, and the rows after it keep their own members.
    #[test]
    fn a_row_that_fails_part_way_leaves_nothing_behind() {
        let set = |xs: &[f64]| Some(xs.iter().map(|&x| Some(square(x, 1))).collect());
        let rows = vec![
            set(&[1.0, 2.0]),
            set(&[3.0, 4.0, -1.0, 5.0]),
            set(&[]),
            None,
            set(&[6.0]),
        ];
        let mut expected = rows.clone();
        expected[1] = None;
        let input = column(rows, Arity::Set);
        let out = starts(&input, "null").unwrap();
        assert!(out.equals_missing(&column(expected, Arity::Set)), "{out}");
        assert!(starts(&input, "raise").is_err());

        let single = |x: f64| Some(vec![Some(square(x, 2))]);
        let input = column(vec![single(1.0), single(-1.0), single(2.0)], Arity::Single);
        let expected = column(vec![single(1.0), None, single(2.0)], Arity::Single);
        let out = starts(&input, "null").unwrap();
        assert!(out.equals_missing(&expected), "{out}");
    }

    /// Members are read into one outline: none keeps a point or a hole of the
    /// one before it.
    #[test]
    fn a_member_keeps_nothing_of_the_one_before() {
        let members = [3, 0, 2, 1, 0].map(|holes| Some(square(holes as f64, holes)));
        let input = column(vec![Some(members.to_vec())], Arity::Set);
        assert!(starts(&input, "raise").unwrap().equals_missing(&input));
    }

    /// A null result's numbers are null as well, in a struct and in an array:
    /// a reader that looks at them alone finds no stand-in 0.
    #[test]
    fn a_null_result_holds_no_numbers() {
        let rows = || vec![Some(vec![Some([1.0, 2.0])]), None];
        let pairs = <[f64; 2]>::column("p".into(), rows(), Arity::Single, &<[f64; 2]>::dtype());
        let pairs = pairs.unwrap();
        let inner = pairs.array().unwrap().get_inner();
        assert_eq!((inner.len(), inner.null_count()), (4, 2));

        let rows = vec![Some(vec![Some(Point::new(1.0, 2.0))]), None];
        let points = Point::column("p".into(), rows, Arity::Single, &Point::dtype()).unwrap();
        for field in points.struct_().unwrap().fields_as_series() {
            assert_eq!(field.null_count(), 1);
        }
    }

    /// What a member-wise call allocates does not grow with its rows, but for
    /// the arrays themselves.
    #[test]
    fn a_member_wise_call_allocates_nothing_per_row() {
        let _pool = crate::row_split::exclusive_pool();
        let _busy: Vec<_> = (0..64).map(|_| crate::row_split::split()).collect();
        let allocations = |rows: usize| {
            let input = column(
                (0..rows)
                    .map(|i| Some(vec![Some(square(i as f64, 0))]))
                    .collect(),
                Arity::Single,
            );
            let inputs = [input.clone()];
            let params = params(&inputs, "raise");
            let (out, count) = crate::test_alloc::large_allocations(1, || {
                map_members(
                    &input,
                    &ContourColumn::new(&input),
                    &params,
                    &bbox_struct_dtype(),
                    |_, _| Ok(Some(())),
                    |(), outline, _, _| Ok(outline.bounding_box()),
                )
            });
            assert_eq!(out.unwrap().len(), rows);
            count
        };
        let (few, many) = (allocations(1_000), allocations(8_000));
        // The ranges' arrays, not 7,000 more.
        assert!(many < few + 1_000, "{few} for 1,000 rows, {many} for 8,000");
    }
}
