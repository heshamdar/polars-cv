//! Per-row parameter resolution for the geometry namespaces.
//!
//! The `.contour` / `.point` / `.bbox` accessors are standalone
//! `#[polars_expr]` functions rather than `vb_graph` graph nodes, but they use
//! the same per-row mechanism as every typed op: a kwarg is a
//! [`Param<T>`](crate::catalog::Param) — the literal value, or `{"$slot": n}`
//! naming the plugin input that holds it per row — and an optional data
//! operand (`point.rotate`'s `origin`, `correspond`'s `order`) is a
//! [`ColumnRef`]. Each function's arguments are its typed definition
//! (`namespaces::fns`), parsed strictly by name; the generated Python accessor appends
//! each expression as an input and writes its position into its field, so
//! nothing is looked up by name.
//!
//! Reading is delegated to [`crate::params::ParamCol`], so these namespaces
//! inherit the same dtype coverage, scalar broadcasting (a length-1 series from
//! an aggregation applies to every row) and [`NullParamPolicy`] the graph
//! engine uses. The policy arrives as an `on_null` kwarg (set from Python by
//! `_GeomNamespace.on_null`) and is applied by [`GeomParams::row`], which each
//! row loop wraps its parameter resolution in.

use crate::catalog::ParamExt as _;
use polars::prelude::*;
use serde::Deserialize;
use view_buffer::mode::{ColumnKind, RowInput, Wire, WireOps};
use view_buffer::naming::WireScalar;
use view_buffer::GeometryOp;

use crate::catalog::{ColumnRef, Literal, Param};
use crate::graph::RowErrorPolicy;
use crate::params::{NullParamPolicy, ParamCtx};

/// A geometry plugin call's kwargs: the function's own wire fields, and the
/// null and error policies (`_GeomNamespace.on_null` / `.on_error`) every
/// call carries.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GeomKwargs {
    args: serde_json::Map<String, serde_json::Value>,
    on_null: Literal<NullParamPolicy>,
    on_error: Literal<RowErrorPolicy>,
}

/// Per-row resolver over one plugin call's inputs.
pub struct GeomParams<'a> {
    inputs: &'a [Series],
    policy: NullParamPolicy,
    on_error: RowErrorPolicy,
    ctx: ParamCtx<'a>,
}

/// What a [`GeomParams`] is made from, shareable across threads.
///
/// A `GeomParams` carries its row's null-parameter flag in a `Cell`, so it
/// belongs to one thread; a call split over the pool
/// ([`run_split`](crate::row_split::run_split)) hands each row range this
/// instead, and the range makes its own with [`params`](Self::params).
#[derive(Clone, Copy)]
pub struct SharedParams<'a> {
    inputs: &'a [Series],
    policy: NullParamPolicy,
    on_error: RowErrorPolicy,
}

impl<'a> SharedParams<'a> {
    /// A `GeomParams` of its own, for one thread's rows.
    pub fn params(&self) -> GeomParams<'a> {
        GeomParams {
            inputs: self.inputs,
            policy: self.policy,
            on_error: self.on_error,
            ctx: ParamCtx::with_null_policy(self.inputs, self.policy),
        }
    }
}

impl<'a> GeomParams<'a> {
    /// Parse the call's arguments as the function `name` of family `F` —
    /// strictly: an unknown or missing field, a wrong type and a per-row value
    /// for a structural field are refused, naming the field — and wrap its
    /// inputs.
    ///
    /// Checks the arguments' slots against the inputs up front, because both
    /// ways they can disagree fail badly otherwise: a slot past the end would
    /// panic on a raw index, and an input no slot claims means an operand or
    /// parameter was dropped between the builder and here — a quietly wrong
    /// result rather than an error. The slots come from the definition's
    /// derived visitor, so there is no list of them to keep.
    pub fn parse<F: WireOps>(
        inputs: &'a [Series],
        kwargs: GeomKwargs,
        name: &str,
    ) -> PolarsResult<(F, Self)> {
        let op = F::from_wire(name, serde_json::Value::Object(kwargs.args))
            .ok_or_else(|| polars_err!(ComputeError: "'{}' is not a function of its family", name))?
            .map_err(|e| polars_err!(ComputeError: "{}: {}", name, e))?;
        let mut claimed: Vec<usize> = Vec::new();
        let mut bad: Option<(&'static str, usize)> = None;
        op.visit_inputs(&mut |field, input| {
            // A `this` field claims no input; resolving it finds no buffer.
            if let Some(slot) = input.slot() {
                if slot == 0 || slot >= inputs.len() {
                    bad.get_or_insert((field, slot));
                }
                claimed.push(slot);
            }
        });
        if let Some((field, slot)) = bad {
            polars_bail!(ComputeError:
                "'{}' reads input {} but the call has {} inputs; the expression \
                 was built by an incompatible version",
                field, slot, inputs.len()
            );
        }
        // Index 0 is the namespace's own column; every other input must be
        // claimed exactly once.
        claimed.sort_unstable();
        if claimed != (1..inputs.len()).collect::<Vec<_>>() {
            polars_bail!(ComputeError:
                "call has {} inputs but its arguments read {:?}; every operand \
                 and per-row parameter must be passed exactly once",
                inputs.len(), claimed
            );
        }
        let on_error = kwargs.on_error.get();
        if on_error == RowErrorPolicy::NullWithMessage {
            polars_bail!(ComputeError:
                "{}: on_error='null_with_message' needs a struct output to carry \
                 the message, which a geometry function does not have; use 'null'",
                name
            );
        }
        let shared = SharedParams {
            inputs,
            policy: kwargs.on_null.get(),
            on_error,
        };
        Ok((op, shared.params()))
    }

    /// Run `row(params, i)` for every row `0..len`, split over the plugin's
    /// thread pool ([`run_split`](crate::row_split::run_split)), and return
    /// the rows in order.
    ///
    /// For a function whose result is a row's; a member's is collected by
    /// [`members`](crate::namespaces::members). Each row range
    /// resolves parameters through its own `GeomParams` (the null flag is per
    /// thread), and each row runs under [`row`](Self::row): `Ok(None)` is a
    /// null row (a null input), and so is a null per-row parameter under
    /// `on_null="null"`. The first failing range's error is the earliest
    /// failing row's, as a sequential loop would report. A row's error is
    /// named here, once, by [`crate::row_ref`] (a column error is about no
    /// row and is left as it is); `row` names none of its own.
    pub fn map_rows<T: Send>(
        &self,
        len: usize,
        row: impl Fn(&GeomParams, usize) -> PolarsResult<Option<T>> + Sync,
    ) -> PolarsResult<Vec<Option<T>>> {
        let parts = self.map_ranges(len, |params, range| {
            range
                .map(|i| {
                    params
                        .at_row(i, len, || row(params, i))
                        .map(Option::flatten)
                })
                .collect::<PolarsResult<Vec<_>>>()
        })?;
        let mut rows = Vec::with_capacity(len);
        parts.into_iter().for_each(|part| rows.extend(part));
        Ok(rows)
    }

    /// Run `run` on contiguous ranges of the rows `0..len`, split over the
    /// plugin's thread pool, and return what each gave, in row order. Each
    /// range has a `GeomParams` of its own. The first failing range's error is
    /// the earliest failing row's, as a sequential loop would report.
    pub fn map_ranges<A: Send>(
        &self,
        len: usize,
        run: impl Fn(&GeomParams, std::ops::Range<usize>) -> PolarsResult<A> + Sync,
    ) -> PolarsResult<Vec<A>> {
        let shared = self.shared();
        crate::row_split::run_split(len, |_, range| run(&shared.params(), range))
            .into_iter()
            .collect()
    }

    /// Row `i` of `len` under the call's policies ([`row`](Self::row)), its
    /// error naming it (a column error is about no row, and is left as it is).
    #[inline]
    pub fn at_row<T>(
        &self,
        i: usize,
        len: usize,
        f: impl FnOnce() -> PolarsResult<T>,
    ) -> PolarsResult<Option<T>> {
        self.row(f).map_err(|e| match e {
            PolarsError::SchemaMismatch(_) => e,
            e => e.wrap_msg(|m| crate::row_ref::at_row(m, i, len)),
        })
    }

    /// What another thread's rows need to make their own `GeomParams`.
    pub fn shared(&self) -> SharedParams<'a> {
        SharedParams {
            inputs: self.inputs,
            policy: self.policy,
            on_error: self.on_error,
        }
    }

    /// Resolve one row's parameters, applying the call's [`NullParamPolicy`].
    ///
    /// Returns `Ok(None)` when `f` failed *because* a per-row parameter was null
    /// and the policy asks for a null result — the caller pushes its null for
    /// that row, exactly as it already does for null input data. Every other
    /// error propagates unchanged.
    ///
    /// Wrapping resolution in this one helper is what keeps the policy a shared
    /// mechanism: no geometry function re-implements null handling.
    pub fn row<T>(&self, f: impl FnOnce() -> PolarsResult<T>) -> PolarsResult<Option<T>> {
        self.ctx.clear_null();
        match f() {
            Ok(value) => Ok(Some(value)),
            Err(_) if self.ctx.took_null() => Ok(None),
            // A row's data refused under `on_error="null"`: that row is null.
            // A `SchemaMismatch` is about the column — its arity or layout —
            // which no row could get past, so it raises under every policy
            // rather than nulling the whole column ([`column_error`]).
            Err(e)
                if self.on_error == RowErrorPolicy::Null
                    && !matches!(e, PolarsError::SchemaMismatch(_)) =>
            {
                Ok(None)
            }
            Err(e) => Err(e),
        }
    }

    /// A parameter's value at `row`.
    pub fn value<T: WireScalar>(&self, param: &Param<T>, row: usize) -> PolarsResult<T> {
        param.resolve(row, &self.ctx)
    }

    /// The pipeline step an op-backed accessor runs, resolved as the
    /// pipeline resolves its step (`TypedOp::resolve`): every per-row field
    /// read for `row`, then the op's own check with every value known.
    /// `None` resolves an op with no per-row field, once for the call.
    pub fn step(&self, op: &GeometryOp<Wire>, row: Option<usize>) -> PolarsResult<GeometryOp> {
        let values = crate::catalog::param::RowValues {
            row: row.unwrap_or(0),
            ctx: &self.ctx,
            // A geometry has no buffer for a `this` field to read.
            shape: None,
        };
        let step: GeometryOp = view_buffer::mode::Resolve::resolve(op, &values)?;
        step.check()
            .map_err(|e| polars_err!(ComputeError: "{}", e))?;
        Ok(step)
    }

    /// A data operand's input series.
    pub fn column<K>(&self, column: &ColumnRef<K>) -> &'a Series {
        &self.inputs[column.0]
    }

    /// A data operand's row `row` as a value, after scalar broadcasting (a
    /// one-row operand is every row's), through [`ParamCol::at`] — for an
    /// operand no geometry reader reads (`correspond`'s `order`).
    ///
    /// [`ParamCol::at`]: crate::params::ParamCol::at
    pub fn operand_value<K>(
        &self,
        column: &ColumnRef<K>,
        row: usize,
    ) -> PolarsResult<AnyValue<'a>> {
        let (series, idx) = self.ctx.col(column.0)?.at(row);
        series.get(idx)
    }

    /// An optional data operand's input series, when the caller gave one.
    pub fn optional_column<K>(&self, column: &Option<ColumnRef<K>>) -> Option<&'a Series> {
        column.as_ref().map(|c| self.column(c))
    }
}

/// A family of geometry functions.
pub(crate) trait GeomFamily: WireOps {
    /// What the family's own column, a call's input 0, holds.
    const COLUMN: ColumnKind;
}

impl GeomFamily for GeometryOp<Wire> {
    const COLUMN: ColumnKind = ColumnKind::Contours;
}

/// **The one output-type function of the geometry functions**, run as Polars
/// plans a query: the output's field, named for the call's first column, of
/// the type `dtype` gives from the inputs'.
///
/// Refuses first what no row could make right: arguments that are not the
/// function's, an input column of a type its field cannot read
/// ([`check_input_type`](crate::params::check_input_type)), and inputs `dtype`
/// refuses together (a set on both sides).
pub(crate) fn output_field<F: GeomFamily>(
    fields: &[Field],
    kwargs: GeomKwargs,
    name: &str,
    dtype: impl FnOnce(&[DataType]) -> PolarsResult<DataType>,
) -> PolarsResult<Field> {
    let empty: Vec<Series> = fields
        .iter()
        .map(|f| Series::new_empty(f.name().clone(), f.dtype()))
        .collect();
    let Some(own) = fields.first() else {
        polars_bail!(ComputeError: "{name} takes a column");
    };
    let (op, _) = GeomParams::parse::<F>(&empty, kwargs, name)?;
    let check = |input: RowInput, field: &Field| {
        crate::params::check_input_type(input, field.dtype())
            .map_err(|e| column_error(format!("{name}: column '{}': {e}", field.name())))
    };
    check(RowInput::Column(0, F::COLUMN), own)?;
    let mut checked = Ok(());
    op.visit_inputs(&mut |_, input| {
        if let (Ok(()), Some(slot)) = (&checked, input.slot()) {
            checked = check(input, &fields[slot]);
        }
    });
    checked?;
    let dtypes: Vec<DataType> = fields.iter().map(|f| f.dtype().clone()).collect();
    Ok(Field::new(own.name().clone(), dtype(&dtypes)?))
}

/// An error about an operand **column** — an arity a function cannot take, a
/// layout no reader understands — rather than one row's data. It raises under
/// every `on_error` policy ([`GeomParams::row`]): no row of such a column could
/// succeed, so nulling it would turn a broken query into an all-null result.
pub fn column_error(msg: impl std::fmt::Display) -> PolarsError {
    PolarsError::SchemaMismatch(msg.to_string().into())
}

/// The error for a function whose arguments parsed as another function of
/// its family — impossible, since [`GeomParams::parse`] parses by the
/// function's own name, but refused rather than panicked on.
pub fn parsed_as_another(name: &str) -> PolarsError {
    polars_err!(ComputeError: "internal: '{}' parsed as another function", name)
}

/// Validate a resolved parameter that must lie within an inclusive range.
///
/// Per-row parameters cannot be range-checked once per batch, so the check
/// moves into the row loop (whose [`GeomParams::map_rows`] names the row).
pub fn check_range(name: &str, value: f64, lo: f64, hi: f64) -> PolarsResult<()> {
    if !(lo..=hi).contains(&value) {
        polars_bail!(ComputeError:
            "{} must be in [{}, {}], got {}", name, lo, hi, value
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::namespaces::fns::PointFn;
    use view_buffer::mode::Wire;

    fn params<'a>(inputs: &'a [Series], on_error: &str) -> PolarsResult<GeomParams<'a>> {
        let kwargs: GeomKwargs = serde_json::from_value(serde_json::json!({
            "args": {},
            "on_null": "raise",
            "on_error": on_error,
        }))
        .expect("the kwargs envelope parses");
        GeomParams::parse::<PointFn<Wire>>(inputs, kwargs, "point_x").map(|(_, p)| p)
    }

    fn column() -> [Series; 1] {
        [Series::new("p".into(), [1.0f64])]
    }

    /// Under `"null"` a row's own error is that row's null; under `"raise"`
    /// it fails the call.
    #[test]
    fn a_row_error_is_null_only_under_null() {
        let inputs = column();
        let failing = || -> PolarsResult<()> { polars_bail!(ComputeError: "bad row") };
        assert!(params(&inputs, "raise").unwrap().row(failing).is_err());
        assert_eq!(params(&inputs, "null").unwrap().row(failing).unwrap(), None);
    }

    /// An error about the column is no row's to null: it raises under both.
    #[test]
    fn a_column_error_raises_under_every_policy() {
        let inputs = column();
        for policy in ["raise", "null"] {
            let result = params(&inputs, policy)
                .unwrap()
                .row(|| -> PolarsResult<()> { Err(column_error("a contour set")) });
            assert!(
                matches!(result, Err(PolarsError::SchemaMismatch(_))),
                "{policy}"
            );
        }
    }

    /// An accessor's output has no struct to carry `_error` in.
    #[test]
    fn null_with_message_is_refused() {
        let inputs = column();
        let err = params(&inputs, "null_with_message").err().expect("refused");
        assert!(err.to_string().contains("null_with_message"), "{err}");
    }
}
