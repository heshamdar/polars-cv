//! The op-backed `.contour` accessors: each is a pipeline step, run as one.
//!
//! An accessor whose function is a pipeline op (`.contour.offset(...)` is
//! `Pipeline.offset(...)`) parses the op's definition, resolves it per row
//! through [`GeomParams::step`] (the op's check, as `TypedOp::resolve` runs
//! it) and executes it with [`execute_member`] on each of the row's outlines,
//! or [`execute_geometry_op`] on them all, as the pipeline's executor does. So
//! the two surfaces cannot answer, refuse or name a refusal differently; each
//! accessor's only code is how it presents the step's output, its [`Form`].
//!
//! [`op_accessors!`](crate::op_accessors) declares them, and in the same
//! statement [`OP_ACCESSORS`](crate::namespaces::contour::OP_ACCESSORS), the table the
//! geometry catalogue and the build check read.

use polars::prelude::*;
use std::borrow::Cow;
use std::sync::Arc;

use crate::graph::node_output::NodeOutput;
use view_buffer::geometry::contour::Outline;
use view_buffer::mode::Wire;
use view_buffer::GeometryOp;

use crate::namespaces::arity::Arity;
use crate::namespaces::columns::{present, ContourColumn};
use crate::namespaces::exec::{
    check_member_step, execute_geometry_op, execute_member, Member, Over,
};
use crate::namespaces::members::{map_members, MemberOutput, TypedOutput};
use crate::namespaces::params::{output_field, GeomKwargs, GeomParams};
use crate::namespaces::schema::{bbox_struct_dtype, contour_struct_dtype, point_struct_dtype};

/// How an op-backed accessor presents its step's output. The pipeline gives
/// a measure as one flat vector per row; an accessor gives one value per
/// member, in the column's own arity.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Form {
    /// A number per member (`area`).
    Number,
    /// An `{x, y}` point per member (`centroid`).
    Point,
    /// An `{x, y, width, height}` box per member (`bounding_box`).
    BBox,
    /// A contour per member (`translate`), in the column's arity.
    Contour,
    /// A contour set per row, whatever arity came in (`offset`): how many
    /// is the data's.
    Set,
}

impl Form {
    /// One member's type.
    fn elem(self) -> DataType {
        match self {
            Form::Number => DataType::Float64,
            Form::Point => point_struct_dtype(),
            Form::BBox => bbox_struct_dtype(),
            Form::Contour | Form::Set => contour_struct_dtype(),
        }
    }

    /// The result's arity over an input column of `input`.
    fn arity(self, input: &DataType) -> Arity {
        match self {
            Form::Set => Arity::Set,
            _ => Arity::of(input),
        }
    }
}

/// The form of the op-backed accessor `name`, from [`OP_ACCESSORS`].
///
/// [`OP_ACCESSORS`]: crate::namespaces::contour::OP_ACCESSORS
fn form_of(name: &str) -> PolarsResult<Form> {
    crate::namespaces::contour::OP_ACCESSORS
        .iter()
        .find(|(op, _, _)| *op == name)
        .map(|(_, _, form)| *form)
        .ok_or_else(
            || polars_err!(ComputeError: "internal: '{}' is not an op-backed accessor", name),
        )
}

/// The declared output of the op-backed accessor `name`.
pub(crate) fn field(
    fields: &[Field],
    kwargs: GeomKwargs,
    name: &'static str,
) -> PolarsResult<Field> {
    let form = form_of(name)?;
    output_field::<GeometryOp<Wire>>(fields, kwargs, name, |inputs| {
        Ok(form.arity(&inputs[0]).wrap(form.elem()))
    })
}

/// Run the op-backed accessor `name`: each row's outlines through the step
/// its arguments resolve to for that row, presented in its [`Form`].
pub(crate) fn run(
    inputs: &[Series],
    kwargs: GeomKwargs,
    name: &'static str,
) -> PolarsResult<Series> {
    let (op, params) = GeomParams::parse::<GeometryOp<Wire>>(inputs, kwargs, name)?;
    let steps = Steps::new(&op, &params)?;
    let run = Run {
        series: &inputs[0],
        params: &params,
        steps: &steps,
        name,
    };
    match form_of(name)? {
        Form::Number => run.members(|m| match m {
            Member::Number(v) => Ok(v),
            other => Err(other),
        }),
        Form::Point => run.members(|m| match m {
            Member::Point(p) => Ok(p),
            other => Err(other),
        }),
        Form::BBox => run.members(|m| match m {
            Member::BBox(b) => Ok(b),
            other => Err(other),
        }),
        Form::Contour if Over::of(&op) != Over::Member => run.sets(Arity::of(inputs[0].dtype())),
        Form::Contour => run.members(|m| match m {
            Member::Outline(o) => Ok(o),
            other => Err(other),
        }),
        Form::Set => run.sets(Arity::Set),
    }
}

/// The step of each row, resolved as the pipeline resolves its step: once
/// when no field is per-row (its literals were checked as the expression was
/// built), else per row.
struct Steps<'a> {
    op: &'a GeometryOp<Wire>,
    fixed: Option<GeometryOp>,
}

impl<'a> Steps<'a> {
    fn new(op: &'a GeometryOp<Wire>, params: &GeomParams) -> PolarsResult<Self> {
        let mut per_row = false;
        op.visit_inputs(&mut |_, _| per_row = true);
        let fixed = if per_row {
            None
        } else {
            Some(params.step(op, None)?)
        };
        Ok(Steps { op, fixed })
    }

    fn at(&self, params: &GeomParams, row: usize) -> PolarsResult<Cow<'_, GeometryOp>> {
        match &self.fixed {
            Some(step) => Ok(Cow::Borrowed(step)),
            None => params.step(self.op, Some(row)).map(Cow::Owned),
        }
    }
}

/// One call of an op-backed accessor.
struct Run<'a> {
    series: &'a Series,
    params: &'a GeomParams<'a>,
    steps: &'a Steps<'a>,
    name: &'static str,
}

impl Run<'_> {
    /// The column of a member-wise step's results, each `present`ed.
    fn members<T: TypedOutput>(
        &self,
        present: impl Fn(Member) -> Result<T, Member> + Sync,
    ) -> PolarsResult<Series> {
        let Run {
            series,
            params,
            steps,
            name,
        } = *self;
        let step = |params: &GeomParams, row| {
            let step = steps.at(params, row)?;
            check_member_step(&step).map_err(refused)?;
            Ok(Some(step))
        };
        map_members(
            series,
            &ContourColumn::new(series),
            params,
            &T::dtype(),
            step,
            |step, outline, _, _| {
                let member = execute_member(step, outline).map_err(refused)?;
                present(member).map(Some).map_err(|other| {
                    polars_err!(ComputeError:
                        "internal: {} produced {other:?}, which its form does not present",
                        name)
                })
            },
        )
    }

    /// The column of the contours a step makes of each row's whole set, its
    /// null members left out. A step with a result per member ([`Over::Members`])
    /// then has a null in each one's place, and the column's own arity; one
    /// over the set makes as many as the data gives, and ignores them.
    fn sets(&self, arity: Arity) -> PolarsResult<Series> {
        let Run {
            series,
            params,
            steps,
            name,
        } = *self;
        let column = ContourColumn::new(series);
        let rows = params.map_rows(series.len(), |params, row| {
            let Some(outlines) = column.outlines(row)? else {
                return Ok(None);
            };
            let step = steps.at(params, row)?;
            let slots: Vec<bool> = outlines.iter().map(Option::is_some).collect();
            let set = NodeOutput::from_contours(present(outlines));
            let made = match execute_geometry_op(set, &step).map_err(refused)? {
                NodeOutput::Contours { members, .. } => Arc::unwrap_or_clone(members),
                other => polars_bail!(ComputeError:
                    "internal: {} produced {:?}, not contours", name, other.domain()),
            };
            let over = Over::of(&step);
            let members = slots.iter().filter(|present| **present).count();
            if over != Over::Set && made.len() != members {
                polars_bail!(ComputeError:
                    "internal: {} gave {} results for {members} members", name, made.len());
            }
            let mut made = made.into_iter();
            Ok(Some(match over {
                Over::Set => made.map(Some).collect(),
                Over::Member | Over::Members => slots
                    .into_iter()
                    .map(|present| if present { made.next() } else { None })
                    .collect(),
            }))
        })?;
        Outline::column(series.name().clone(), rows, arity, &contour_struct_dtype())
    }
}

fn refused(message: String) -> PolarsError {
    polars_err!(ComputeError: "{}", message)
}

/// Declare the op-backed `.contour` accessors and, in the same statement,
/// [`OP_ACCESSORS`](crate::namespaces::contour::OP_ACCESSORS): each line is the plugin
/// function (named for its op), its output-type function, its Python method
/// and its [`Form`]. A function and its table entry cannot be written apart.
#[macro_export]
macro_rules! op_accessors {
    ($($(#[$meta:meta])* op fn $name:ident / $out_ty:ident => $method:literal, $form:expr;)*) => {
        /// The `.contour` accessor methods that are pipeline ops:
        /// `(op, method, form)`. Each is that [`GeometryOp`] variant — its
        /// fields, defaults and doc — run as the pipeline's step
        /// (`crate::namespaces::accessor`).
        pub const OP_ACCESSORS: &[(&str, &str, $crate::namespaces::accessor::Form)] =
            &[$((stringify!($name), $method, $form)),*];
        $(
            fn $out_ty(
                fields: &[Field],
                kwargs: $crate::namespaces::params::GeomKwargs,
            ) -> PolarsResult<Field> {
                $crate::namespaces::accessor::field(fields, kwargs, stringify!($name))
            }
            $(#[$meta])*
            #[polars_expr(output_type_func_with_kwargs=$out_ty)]
            fn $name(
                inputs: &[Series],
                kwargs: $crate::namespaces::params::GeomKwargs,
            ) -> PolarsResult<Series> {
                $crate::namespaces::accessor::run(inputs, kwargs, stringify!($name))
            }
        )*
    };
}
